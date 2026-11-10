"""Chromosome-1 pilot of the ancestral-allele release against the
manuscript's EPO comparison.

Sums the per-segment comparisons and reports, by CpG context, the
high-frequency classes (derived allele on more than half of the
haplotypes), the highest class (all but one), and the divergence count of
each estimate as a percent difference from the manuscript's estimate, with
the MAP agreement of each release alignment with it and the per-run runtime.
"""
import json
from pathlib import Path

import numpy as np

try:
    in_regions = list(snakemake.input.regions)  # type: ignore[name-defined]
    in_runs = list(snakemake.input.runs)  # type: ignore[name-defined]
    out_json = snakemake.output.json  # type: ignore[name-defined]
    out_md = snakemake.output.md  # type: ignore[name-defined]
except NameError:
    import glob

    in_regions = sorted(glob.glob("results/data/aa_pilot_chr1_*.json"))
    in_runs = sorted(glob.glob("results/data/aa_local_tree_*_chr1_*.npz"))
    out_json = "results/reports/aa_pilot.json"
    out_md = "results/reports/aa_pilot.md"

total: dict = {}
agreement: dict = {}
n_rows = n_common = 0
for path in in_regions:
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    n_rows += r["n_rows"]
    n_common += r["n_common"]
    for est, classes in r["summary"].items():
        for cls, s in classes.items():
            t = total.setdefault(est, {}).setdefault(cls, dict(
                spectrum=np.zeros(len(s["spectrum_weighted"])), divergence=0.0,
                spectrum_map=np.zeros(len(s["spectrum_map"])), divergence_map=0))
            t["spectrum"] += s["spectrum_weighted"]
            t["spectrum_map"] += s["spectrum_map"]
            t["divergence"] += s["divergence_weighted"]
            t["divergence_map"] += s["divergence_map"]
    for name, a in r["agreement"].items():
        acc = agreement.setdefault(name, dict.fromkeys(a, 0))
        for k, v in a.items():
            acc[k] += v

n = len(next(iter(total["manuscript"].values()))["spectrum"]) - 1
high = slice(n // 2 + 1, n)


def stats(t: dict, weighted: bool) -> dict:
    """High-frequency, highest-class and divergence counts of one estimate."""
    spec = t["spectrum"] if weighted else t["spectrum_map"]
    return dict(high=float(spec[high].sum()), highest=float(spec[n - 1]),
                divergence=float(t["divergence"] if weighted else t["divergence_map"]))


table = {}
for est, classes in total.items():
    weighted = est != "ensembl_epo"
    table[est] = {cls: stats(t, weighted) for cls, t in classes.items()}
ref = table["manuscript"]
deviation = {est: {cls: {k: 100.0 * (v / ref[cls][k] - 1.0) for k, v in s.items()}
                   for cls, s in classes.items()} for est, classes in table.items()}

runtimes: dict = {}
for path in in_runs:
    name = Path(path).stem.removeprefix("aa_local_tree_")
    aln, run = name.split("_", 1)[0], "_".join(name.rsplit("_", 2)[-2:])
    runtimes.setdefault(f"{aln} {run}", []).append(float(np.load(path)["seconds"]))
runtime_summary = {k: dict(n=len(v), mean_min=float(np.mean(v)) / 60, max_min=float(np.max(v)) / 60)
                   for k, v in sorted(runtimes.items())}

out = dict(n_rows=n_rows, n_common=n_common, n_haplotypes=n, counts=table,
           percent_vs_manuscript=deviation, agreement=agreement, runtime=runtime_summary)
Path(out_json).parent.mkdir(parents=True, exist_ok=True)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

lines = [
    f"Positions: {n_common:,} of the manuscript's {n_rows:,} chr1 EPO-panel rows are "
    "annotated from the haplotypes under both release alignments.",
    "",
    "Counts per estimate, and percent difference from the manuscript's local-tree estimate "
    "(mutation map, ingroup MRCA at polymorphic and ingroup--Pan at fixed sites). "
    f"High frequency: derived allele on more than {n // 2} of {n} haplotypes; highest: on {n - 1}. "
    "Ensembl EPO counts are MAP, all others posterior-weighted.",
    "",
    "| estimate | context | high-frequency sites | % vs manuscript | highest class | % vs manuscript "
    "| divergence sites | % vs manuscript |",
    "|---|---|---|---|---|---|---|---|",
]
for est, classes in table.items():
    for cls, s in classes.items():
        d = deviation[est][cls]
        lines.append(f"| {est} | {cls} | {s['high']:,.0f} | {d['high']:+.2f} | {s['highest']:,.0f} "
                     f"| {d['highest']:+.2f} | {s['divergence']:,.0f} | {d['divergence']:+.2f} |")
lines += ["", "| release alignment | MAP agreement with manuscript, all common sites "
          "| at sites polymorphic in the 20 haplotypes | mean squared posterior difference / 2 |",
          "|---|---|---|---|"]
for name, a in agreement.items():
    lines.append(f"| {name} | {100 * a['map_agreement'] / a['n']:.3f}% of {a['n']:,} "
                 f"| {100 * a['map_agreement_polymorphic'] / max(a['n_polymorphic'], 1):.3f}% of "
                 f"{a['n_polymorphic']:,} | {a['squared_difference'] / a['n']:.2e} |")
lines += ["", "| alignment and run | segments | mean wall time (min) | slowest (min) |", "|---|---|---|---|"]
for k, v in runtime_summary.items():
    lines.append(f"| {k} | {v['n']} | {v['mean_min']:.1f} | {v['max_min']:.1f} |")
with open(out_md, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
