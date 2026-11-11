"""The release of one alignment against the Ensembl EPO ancestral sequence over
every chromosome: MAP agreement by stratum, and the unfolded spectra of the
sampled haplotypes under the release and under EPO (autosomes summed, chrX and
chrY apart), as sfsutils spectra.

Outputs a JSON with the merged tables, a Markdown report and a PDF of the
autosomal spectra at the positions EPO calls in upper case.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sfsutils  # noqa: E402

try:
    in_json = list(snakemake.input.json)  # type: ignore[name-defined]
    out_json = snakemake.output.json  # type: ignore[name-defined]
    out_md = snakemake.output.md  # type: ignore[name-defined]
    out_pdf = snakemake.output.pdf  # type: ignore[name-defined]
except NameError:
    chroms = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
    in_json = [f"results/data/aa_validation_t2t_{c}.json" for c in chroms]
    out_json = "results/reports/aa_validation_t2t.json"
    out_md = "results/reports/aa_validation_t2t.md"
    out_pdf = "results/reports/aa_validation_t2t_sfs.pdf"

per = [json.load(open(p, encoding="utf-8")) for p in in_json]
groups = {"autosomes": [d for d in per if d["chrom"] not in ("chrX", "chrY")],
          "chrX": [d for d in per if d["chrom"] == "chrX"],
          "chrY": [d for d in per if d["chrom"] == "chrY"]}

spectra = {g: {k: np.sum([d["spectra"][k] for d in ds], axis=0).tolist()
               for k in ds[0]["spectra"]} for g, ds in groups.items() if ds}


def agreement(ds, **match):
    """Pooled MAP agreement and mean posterior on EPO's base over the records
    matching every given stratum."""
    n = agree = mass = 0
    for d in ds:
        for r in d["agreement"]:
            if all(r[k] == v for k, v in match.items()):
                n += r["n"]
                agree += r["agree"]
                mass += r["mass"]
    return dict(n=n, agree=agree / n if n else float("nan"), mass=mass / n if n else float("nan"))


strata = [("all positions", {}),
          ("sample run", dict(run="sample")),
          ("sample run, polymorphic", dict(run="sample", polymorphic=True)),
          ("sample run, monomorphic", dict(run="sample", polymorphic=False)),
          ("reference run", dict(run="reference")),
          ("non-CpG", dict(cpg=False)),
          ("CpG", dict(cpg=True)),
          ("EPO high confidence", dict(epo_high=True)),
          ("EPO low confidence", dict(epo_high=False))]
table = {g: {label: agreement(ds, **m) for label, m in strata} for g, ds in groups.items() if ds}
totals = {g: dict(n_annotated=sum(d["n_annotated"] for d in ds),
                  n_sample_run=sum(d["n_sample_run"] for d in ds),
                  n_confident=sum(d["n_confident"] for d in ds),
                  n_polymorphic=sum(d["n_polymorphic"] for d in ds),
                  n_epo_called=sum(d["n_epo_called"] for d in ds),
                  n_epo_only=sum(d["n_epo_only"] for d in ds)) for g, ds in groups.items() if ds}

Path(out_json).parent.mkdir(parents=True, exist_ok=True)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(dict(totals=totals, agreement=table, spectra=spectra), f, indent=1)

lines = ["# Release against the Ensembl EPO ancestral sequence", ""]
for g in table:
    t = totals[g]
    lines += [f"## {g}", "",
              f"Annotated by the release: {t['n_annotated']:,}. Called by EPO: {t['n_epo_called']:,}, "
              f"of which the release leaves {t['n_epo_only']:,} unannotated.", "",
              "| positions both annotate | n | MAP agreement with EPO | mean posterior on EPO's base |",
              "|---|---|---|---|"]
    for label, r in table[g].items():
        lines.append(f"| {label} | {r['n']:,} | {100 * r['agree']:.3f}% | {r['mass']:.4f} |")
    s = spectra[g]
    lines += ["", "Unfolded spectrum of the sampled haplotypes, derived-allele count k "
              "(k = n: divergence sites), positions of the sample run with every haplotype called.", "",
              "| position set | spectrum | sites | polymorphic (0 < k < n) | k = n | k = n - 1 |",
              "|---|---|---|---|---|---|"]
    for name, v in s.items():
        v = np.asarray(v)
        est, pset = name.split("_", 1)
        if pset.endswith("cpg"):
            continue
        lines.append(f"| {pset} | {est} | {v.sum():,.0f} | {v[1:-1].sum():,.0f} | "
                     f"{v[-1]:,.0f} | {v[-2]:,.0f} |")
    lines += ["", "Highest class (k = n - 1) and divergence sites (k = n) by CpG context, "
              "positions EPO calls in upper case.", "",
              "| context | spectrum | k = n - 1 | % vs release posterior | k = n | % vs release posterior |",
              "|---|---|---|---|---|---|"]
    for context in ("noncpg", "cpg"):
        base = np.asarray(s[f"posterior_epo_high_{context}"])
        for est in ("posterior", "map", "epo"):
            v = np.asarray(s[f"{est}_epo_high_{context}"])
            lines.append(f"| {context} | {est} | {v[-2]:,.0f} | {100 * (v[-2] / base[-2] - 1):+.1f} | "
                         f"{v[-1]:,.0f} | {100 * (v[-1] / base[-1] - 1):+.1f} |")
    lines.append("")
Path(out_md).write_text("\n".join(lines), encoding="utf-8")

auto = spectra["autosomes"]
sp = sfsutils.Spectra.from_spectra({
    "release, posterior-weighted": sfsutils.Spectrum(auto["posterior_epo_high"]),
    "release, MAP": sfsutils.Spectrum(auto["map_epo_high"]),
    "EPO": sfsutils.Spectrum(auto["epo_epo_high"])})
fig, ax = plt.subplots(figsize=(7, 3))
sp.plot(show=False, ax=ax, log_scale=True)
fig.tight_layout()
fig.savefig(out_pdf)
print(f"report_aa_release_validation: -> {out_md}", flush=True)
