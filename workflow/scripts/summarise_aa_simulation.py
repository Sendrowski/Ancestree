"""Spectra, divergence counts and Brier sums of every scenario of one
simulated replicate against the truth.

Each scenario's estimate is assembled as the release assembles it: the
``mrca`` run at positions polymorphic in the sample, the ``pan`` run at the
other rows and the ``patterns`` run's pattern posterior at invariant
positions. The truth is the simulated base at the sample MRCA at polymorphic
positions and at the MRCA of the sample with chimpanzee and bonobo elsewhere.
Two position sets are scored, both restricted to positions every scenario
annotates (``common``): all of them, and the rows of the ``epo`` scenario
(``epo_rows``), the analogue of the chr1 comparison of the release
alignments over the rows of the EPO panel. The per-site Brier score is
summed over the positions with two bases in the sample and over the
positions the sample has fixed.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _epo_common import summarise  # noqa: E402

try:
    scenarios = list(snakemake.params.scenarios)  # type: ignore[name-defined]
    runs = list(snakemake.params.runs)  # type: ignore[name-defined]
    in_panels = dict(zip(scenarios, snakemake.input.panels))  # type: ignore[name-defined]
    in_runs = dict(zip([(s, r) for s in scenarios for r in runs], snakemake.input.runs))  # type: ignore[name-defined]
    out_json = snakemake.output.json  # type: ignore[name-defined]
except NameError:
    seed = 1
    scenarios, runs = ["epo", "epo_subset", "t2t"], ["mrca", "pan", "patterns"]
    in_panels = {s: f"results/data/aa_simulation_panel_{s}_seed{seed}.npz" for s in scenarios}
    in_runs = {(s, r): f"results/data/aa_simulation_local_tree_{s}_seed{seed}_{r}.npz"
               for s in scenarios for r in runs}
    out_json = f"results/data/aa_simulation_summary_seed{seed}.json"


def one_hot(states: np.ndarray) -> np.ndarray:
    out = np.zeros((len(states), 4))
    out[np.arange(len(states)), states] = 1.0
    return out


panels = {s: np.load(p) for s, p in in_panels.items()}
ref = panels[scenarios[0]]
counts = ref["counts"].astype(np.int64)
fast = ref["fast"]
for s in scenarios:
    assert np.array_equal(panels[s]["counts"], ref["counts"])
    assert np.array_equal(panels[s]["truth_node"], ref["truth_node"])
n = int(counts.sum(1)[0])
n_alleles = (counts > 0).sum(1)
polymorphic, fixed, two = n_alleles >= 2, n_alleles == 1, n_alleles == 2
truth = one_hot(np.where(polymorphic, ref["truth_mrca"], ref["truth_node"]))

estimates, seconds = {}, {}
for s in scenarios:
    p = panels[s]
    run = {r: np.load(in_runs[s, r]) for r in runs}
    seconds[s] = {r: float(run[r]["seconds"]) for r in runs}
    post = np.full((len(counts), 4), np.nan)
    row, pattern = p["row_of"], p["pattern_of"]
    at = polymorphic & (row >= 0)
    post[at] = run["mrca"]["post"][row[at]]
    at = ~polymorphic & (row >= 0)
    post[at] = run["pan"]["post"][row[at]]
    at = pattern >= 0
    post[at] = run["patterns"]["pattern_post"][pattern[at]]
    estimates[s] = post

common = np.logical_and.reduce([~np.isnan(e[:, 0]) for e in estimates.values()])
sets = {"common": common, "epo_rows": common & (panels["epo"]["row_of"] >= 0)}
classes = {"normal": ~fast, "hypermutable": fast}


def score(post: np.ndarray) -> dict:
    """Summary of one posterior matrix over every set and class."""
    out = {}
    sq = ((post - truth) ** 2).sum(1)
    for name, mask in sets.items():
        entry = summarise(post, counts, {c: m & mask for c, m in classes.items()}, n)
        for c, m in classes.items():
            entry[c]["brier_polymorphic"] = dict(total=float(sq[two & m & mask].sum()),
                                                 n=int((two & m & mask).sum()))
            entry[c]["brier_fixed"] = dict(total=float(sq[fixed & m & mask].sum()),
                                           n=int((fixed & m & mask).sum()))
            entry[c]["n_positions"] = int((m & mask).sum())
        out[name] = entry
    return out


result = dict(
    n_haplotypes=n, n_positions=int(len(counts)),
    n_annotated={s: int((~np.isnan(e[:, 0])).sum()) for s, e in estimates.items()},
    seconds=seconds, truth=score(truth),
    scenarios={s: score(np.nan_to_num(e)) for s, e in estimates.items()})
Path(out_json).parent.mkdir(parents=True, exist_ok=True)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=1)
print(f"summarise_aa_simulation: {int(common.sum()):,} common positions, "
      f"{int(sets['epo_rows'].sum()):,} EPO rows -> {out_json}", flush=True)
