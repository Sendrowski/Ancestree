"""The release configuration under the outgroups of each alignment against
the simulated truth, summed over the replicates.

Per scenario, position set and rate class: the posterior-weighted counts of
high-frequency sites (derived allele on more than half of the haplotypes, at
the sample MRCA), of the highest class (derived on all but one) and of
divergence sites (the sample fixed for a base other than the one at the MRCA
of the sample with chimpanzee and bonobo), each as a percent deviation from
the true count, and the mean per-site Brier score at polymorphic and at fixed
positions. Standard errors are delete-one-replicate jackknife estimates.
The ``epo_rows`` set also gives the difference between the T2T and EPO
estimates, the analogue of the chr1 comparison of the two release
alignments, next to that comparison when its report is given.
"""
import json
from pathlib import Path

import numpy as np

try:
    in_replicates = list(snakemake.input.replicates)  # type: ignore[name-defined]
    in_pilot = snakemake.input.get("pilot") or None  # type: ignore[name-defined]
    out_json = snakemake.output.json  # type: ignore[name-defined]
    out_md = snakemake.output.md  # type: ignore[name-defined]
    scenarios = dict(snakemake.params.scenarios)  # type: ignore[name-defined]
    config = dict(snakemake.params.config)  # type: ignore[name-defined]
except NameError:
    import glob
    in_replicates = sorted(glob.glob("results/data/aa_simulation_summary_seed*.json"))
    in_pilot = "results/reports/aa_pilot.json"
    out_json = "results/reports/aa_simulation.json"
    out_md = "results/reports/aa_simulation.md"
    scenarios = dict(epo=[], epo_subset=[], t2t=[])
    config = json.loads(Path(out_json).read_text(encoding="utf-8"))["config"]

reps = [json.loads(Path(p).read_text(encoding="utf-8")) for p in in_replicates]
R = len(reps)
n = reps[0]["n_haplotypes"]
SETS = ["common", "epo_rows"]
CLASSES = ["normal", "hypermutable"]
METRICS = ["high", "highest", "divergence"]


def metrics(entry: dict, kind: str = "weighted") -> dict:
    """High-frequency, highest-class and divergence counts of one summary."""
    s = np.asarray(entry["spectrum_" + kind])
    return dict(high=float(s[n // 2 + 1:n].sum()), highest=float(s[n - 1]),
                divergence=float(entry["divergence_" + kind]))


def per_rep(get) -> np.ndarray:
    return np.array([get(r) for r in reps], float)


def jackknife(num: np.ndarray, den: np.ndarray, f) -> float:
    """Jackknife SE of ``f(sum num, sum den)`` over replicates."""
    tn, td = num.sum(0), den.sum(0)
    vals = np.array([f(tn - num[i], td - den[i]) for i in range(R)])
    return float(np.sqrt((R - 1) / R * ((vals - vals.mean()) ** 2).sum()))


pct = lambda a, b: 100.0 * (a - b) / b
out = dict(n_replicates=R, n_haplotypes=n, scenarios=scenarios, config=config,
           n_annotated={s: int(sum(r["n_annotated"][s] for r in reps)) for s in scenarios},
           n_positions=int(sum(r["n_positions"] for r in reps)),
           seconds={s: {run: dict(mean=float(np.mean([r["seconds"][s][run] for r in reps])),
                                  max=float(np.max([r["seconds"][s][run] for r in reps])))
                        for run in reps[0]["seconds"][s]} for s in scenarios},
           results={}, differences={}, t2t_vs_epo_estimate={})
for st in SETS:
    for c in CLASSES:
        truth = {m: per_rep(lambda r: metrics(r["truth"][st][c])[m]) for m in METRICS}
        for s in scenarios:
            row = dict(n_positions=int(per_rep(lambda r: r["truth"][st][c]["n_positions"]).sum()))
            for m in METRICS:
                for kind in ("weighted", "map"):
                    est = per_rep(lambda r: metrics(r["scenarios"][s][st][c], kind)[m])
                    row[f"{m}_{kind}"] = dict(
                        truth=float(truth[m].sum()), estimate=float(est.sum()),
                        percent_deviation=pct(est.sum(), truth[m].sum()),
                        se=jackknife(est, truth[m], pct))
            for b in ("brier_polymorphic", "brier_fixed"):
                tot = per_rep(lambda r: r["scenarios"][s][st][c][b]["total"])
                cnt = per_rep(lambda r: r["scenarios"][s][st][c][b]["n"])
                row[b] = dict(mean=float(tot.sum() / cnt.sum()), n=int(cnt.sum()),
                              se=jackknife(tot, cnt, lambda a, d: a / d))
            out["results"][f"{s}|{st}|{c}"] = row
        # Paired differences between scenarios, in percent of the truth.
        for a, b in (("t2t", "epo"), ("epo_subset", "epo"), ("t2t", "epo_subset")):
            d = {}
            for m in METRICS:
                ea = per_rep(lambda r: metrics(r["scenarios"][a][st][c])[m])
                eb = per_rep(lambda r: metrics(r["scenarios"][b][st][c])[m])
                d[m] = dict(points=100.0 * (ea.sum() - eb.sum()) / truth[m].sum(),
                            se=jackknife(ea - eb, truth[m], lambda x, y: 100.0 * x / y))
            for br in ("brier_polymorphic", "brier_fixed"):
                ta = per_rep(lambda r: r["scenarios"][a][st][c][br]["total"])
                tb = per_rep(lambda r: r["scenarios"][b][st][c][br]["total"])
                cnt = per_rep(lambda r: r["scenarios"][a][st][c][br]["n"])
                d[br] = dict(difference=float((ta.sum() - tb.sum()) / cnt.sum()),
                             relative_percent=pct(ta.sum(), tb.sum()),
                             se=jackknife(ta - tb, cnt, lambda x, y: x / y))
            out["differences"][f"{a}-{b}|{st}|{c}"] = d
        if st == "epo_rows":
            e = {}
            for m in METRICS:
                ea = per_rep(lambda r: metrics(r["scenarios"]["t2t"][st][c])[m])
                eb = per_rep(lambda r: metrics(r["scenarios"]["epo"][st][c])[m])
                e[m] = dict(percent=pct(ea.sum(), eb.sum()), se=jackknife(ea, eb, pct))
            out["t2t_vs_epo_estimate"][c] = e

pilot = None
if in_pilot:
    pilot_json = json.loads(Path(in_pilot).read_text(encoding="utf-8"))
    p = pilot_json["counts"]
    pilot = {c: {m: pct(p["t2t"][k][m], p["epo"][k][m]) for m in METRICS}
             for c, k in (("normal", "non-CpG"), ("hypermutable", "CpG"))}
    out["chr1_t2t_vs_epo_release_percent"] = pilot

Path(out_json).parent.mkdir(parents=True, exist_ok=True)
Path(out_json).write_text(json.dumps(out, indent=1), encoding="utf-8")

NAMES = dict(epo="EPO, 9 outgroups", epo_subset="EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon)",
             t2t="T2T-apes, 6 outgroups")
CLASS_NAMES = dict(normal="normal-rate (non-CpG analogue)", hypermutable="hypermutable (CpG analogue)")
SET_NAMES = dict(
    common="all positions annotated under all three scenarios",
    epo_rows="positions that are rows of the EPO scenario (sample or an aligned EPO outgroup "
             "carries a second base), the analogue of the chr1 comparison")
L = []
L.append("# Simulated ancestral-allele release: EPO vs T2T-apes outgroups\n")
L.append(f"{R} replicates of {config['length']:,} bp, {n} ingroup haplotypes, "
         "one joint msprime genealogy per replicate carrying every outgroup of both alignments, "
         f"so all scenarios share the truth. Release configuration: local-tree mode, "
         f"{config['n_ensemble']}-member ensemble, posterior at the ingroup MRCA at "
         "sample-polymorphic positions and at the ingroup-Pan MRCA (sample plus chimpanzee and "
         "bonobo) at sample-fixed positions (invariant positions via "
         f"{config['n_representatives']} representatives per pattern), one rate per site class "
         f"(every {config['period']}th site {config['fast_ratio']:g}x faster). EPO and EPO-subset "
         "outgroups carry the EPO gaps of "
         "the matched chr1 chunk; T2T outgroups carry the T2T-apes gaps at the same positions.\n")
L.append("Counts are posterior-weighted sums. High-frequency: derived allele on "
         f"{n // 2 + 1}-{n - 1} of {n} haplotypes at the ingroup MRCA; highest class: on {n - 1} "
         f"of {n}; divergence: sites the {n} haplotypes have fixed for a base other than the "
         "ingroup-Pan MRCA base. Percent "
         "deviation = 100 x (estimate - truth) / truth (0 is best). Brier score per site = sum "
         "over the four bases of (posterior - true indicator)^2, mean over the stated number of "
         "sites (lower is better); polymorphic = two bases among the haplotypes, fixed = one. "
         "+- values are delete-one-replicate jackknife standard errors.\n")
L.append(f"Positions: {out['n_positions']:,} in total; annotated per scenario "
         + ", ".join(f"{NAMES[s]} {v:,}" for s, v in out["n_annotated"].items()) + ".\n")
for st in SETS:
    L.append(f"\n## Against the truth, {SET_NAMES[st]}\n")
    L.append("| scenario | rate class | positions | true high-frequency sites | high-frequency % deviation | "
             "true highest-class sites | highest-class % deviation | true divergence sites | "
             "divergence % deviation | mean Brier, polymorphic sites (n sites) | "
             "mean Brier, fixed sites (n sites) |")
    L.append("|" + "---|" * 11)
    for s in scenarios:
        for c in CLASSES:
            r = out["results"][f"{s}|{st}|{c}"]
            cells = [NAMES[s], CLASS_NAMES[c], f"{r['n_positions']:,}"]
            for m in METRICS:
                v = r[f"{m}_weighted"]
                cells += [f"{v['truth']:,.0f}", f"{v['percent_deviation']:+.3f} +- {v['se']:.3f}"]
            for b in ("brier_polymorphic", "brier_fixed"):
                v = r[b]
                cells.append(f"{v['mean']:.6f} +- {v['se']:.6f} ({v['n']:,})")
            L.append("| " + " | ".join(cells) + " |")
    L.append(f"\nPaired differences between scenarios, {st}: count differences in percentage "
             "points of the true count (estimate A minus estimate B, divided by truth); Brier "
             "differences as mean Brier of A minus mean Brier of B over the same sites, with the "
             "relative change in percent.\n")
    L.append("| A minus B | rate class | high-frequency (points) | highest class (points) | "
             "divergence (points) | Brier polymorphic, A - B (relative %) | Brier fixed, A - B (relative %) |")
    L.append("|" + "---|" * 7)
    for pair in ("t2t-epo", "epo_subset-epo", "t2t-epo_subset"):
        for c in CLASSES:
            d = out["differences"][f"{pair}|{st}|{c}"]
            a, b = pair.split("-")
            cells = [f"{NAMES[a]} - {NAMES[b]}", CLASS_NAMES[c]]
            cells += [f"{d[m]['points']:+.3f} +- {d[m]['se']:.3f}" for m in METRICS]
            cells += [f"{d[x]['difference']:+.2e} +- {d[x]['se']:.1e} ({d[x]['relative_percent']:+.2f}%)"
                      for x in ("brier_polymorphic", "brier_fixed")]
            L.append("| " + " | ".join(cells) + " |")
L.append("\n## T2T estimate vs EPO estimate over the EPO rows, simulation and chr1 data\n")
L.append("100 x (T2T estimate - EPO estimate) / EPO estimate. Simulation: positions that are "
         "rows of the EPO scenario."
         + (f" chr1 data: release posteriors over the {pilot_json['n_common']:,} EPO-panel "
            f"rows of MSL chr1 annotated under both alignments ({in_pilot}); "
            "normal-rate corresponds to non-CpG and hypermutable to CpG." if pilot else "")
         + "\n")
L.append("| rate class | high-frequency, simulation | high-frequency, chr1 | highest class, simulation | "
         "highest class, chr1 | divergence, simulation | divergence, chr1 |")
L.append("|" + "---|" * 7)
for c in CLASSES:
    cells = [CLASS_NAMES[c]]
    for m in METRICS:
        v = out["t2t_vs_epo_estimate"][c][m]
        cells += [f"{v['percent']:+.3f} +- {v['se']:.3f}",
                  f"{pilot[c][m]:+.3f}" if pilot else "n/a"]
    L.append("| " + " | ".join(cells) + " |")
L.append("\n## Wall time per shard (minutes)\n")
L.append("| scenario | run | mean | slowest |")
L.append("|---|---|---|---|")
for s in scenarios:
    for run, v in out["seconds"][s].items():
        L.append(f"| {NAMES[s]} | {run} | {v['mean'] / 60:.2f} | {v['max'] / 60:.2f} |")
Path(out_md).write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"report_aa_simulation: {R} replicates -> {out_md}", flush=True)
