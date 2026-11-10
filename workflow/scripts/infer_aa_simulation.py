"""Local-tree posteriors of one release run on a simulated scenario panel.

The runs mirror the sample runs of ``infer_aa_local_tree.py``: ``mrca``
scores the rows at the common ancestor of the sampled haplotypes, ``pan``
scores them at the common ancestor of these and the Pan species, and
``patterns`` scores the rows and the representative positions of every
invariant pattern at that node, the mean over the representatives giving the
pattern's posterior. Rates take one value per site class with mean ``mu``
over the positions.

Output schema (``.npz``): ``post`` (n_rows, 4) float32 over A/C/G/T,
``pattern_post`` (n_patterns, 4) float32, NaN unless the run scores
patterns, ``seconds`` and ``n_sites``.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _epo_common import interval_rate_map, local_tree_posteriors  # noqa: E402

from ancestree import STATES, BaseComposition, HKY, Site  # noqa: E402

try:
    in_npz = snakemake.input.npz  # type: ignore[name-defined]
    in_meta = snakemake.input.meta  # type: ignore[name-defined]
    out_npz = snakemake.output.npz  # type: ignore[name-defined]
    run = str(snakemake.wildcards.aa_sim_run)  # type: ignore[name-defined]
    pan = list(snakemake.params.pan)  # type: ignore[name-defined]
    n_ensemble = int(snakemake.params.n_ensemble)  # type: ignore[name-defined]
    threads = int(snakemake.threads)  # type: ignore[name-defined]
except NameError:
    seed, scenario, run = 1, "t2t", "patterns"
    in_npz = f"results/data/aa_simulation_panel_{scenario}_seed{seed}.npz"
    in_meta = f"results/data/aa_simulation_panel_{scenario}_seed{seed}_meta.json"
    out_npz = f"results/data/aa_simulation_local_tree_{scenario}_seed{seed}_{run}.npz"
    pan = ["pan_troglodytes", "pan_paniscus"]
    n_ensemble, threads = 64, 2

import numba  # noqa: E402

numba.set_num_threads(max(1, min(threads, numba.config.NUMBA_NUM_THREADS)))

panel = np.load(in_npz)
with open(in_meta, encoding="utf-8") as f:
    meta = json.load(f)
length = int(meta["sequence_length"])
species_names = list(meta["outgroups"])
n_hap = int(meta["n_haplotypes"])
tips = [f"h{i}" for i in range(n_hap)]
names = tips + species_names
alleles = np.column_stack([panel["sample"], panel["species"]])


def site(pos: int, row: np.ndarray) -> Site:
    """A panel column as a site, its alleles the bases its tips carry."""
    seen = np.unique(row[row >= 0])
    return Site(chrom="1", pos=int(pos), alleles=tuple(STATES[i] for i in seen),
                tip_alleles={n: (STATES[a] if a >= 0 else None) for n, a in zip(names, row)})


sites = [(int(p), "row", k, alleles[k]) for k, p in enumerate(panel["pos"])]
n_patterns = len(panel["pattern_base"])
if run == "patterns":
    for q in range(n_patterns):
        b, present = int(panel["pattern_base"][q]), int(panel["pattern_present"][q])
        out = np.array([b if present >> j & 1 else -1 for j in range(len(species_names))], np.int8)
        row = np.concatenate([np.full(n_hap, b, np.int8), out])
        for r in panel["pattern_reps"][q]:
            if r > 0:
                sites.append((int(r), "pattern", q, row))
sites.sort(key=lambda s: s[0])

mu, ratio = float(meta["mu"]), float(meta["rate_ratio"])
share = meta["n_eligible_fast"] / meta["n_eligible"]
slow = mu / (1.0 - share + share * ratio)
kwargs = dict(
    model=HKY(kappa=float(meta["kappa"])),
    base_composition=BaseComposition.from_n_target_sites(
        int(meta["n_eligible"]), stationary=np.asarray(meta["pi"])),
    rec_rate=1e-8, sequence_length=length, n_ensemble=n_ensemble, mu=slow,
    mutation_map=interval_rate_map(panel["fast_start"], panel["fast_end"], length,
                                   slow * ratio, slow))
ingroup = tips + ([p for p in pan if p in species_names] if run != "mrca" else [])

t0 = time.perf_counter()
posteriors = local_tree_posteriors([site(p, row) for p, _, _, row in sites], names, ingroup,
                                   **kwargs)
post = np.full((len(panel["pos"]), 4), np.nan, np.float32)
sums, counts = np.zeros((n_patterns, 4)), np.zeros(n_patterns)
for (_, kind, k, _), p in zip(sites, posteriors):
    vec = [float(p[s]) for s in STATES]
    if kind == "row":
        post[k] = vec
    else:
        sums[k] += vec
        counts[k] += 1
pattern_post = np.full((n_patterns, 4), np.nan, np.float32)
pattern_post[counts > 0] = sums[counts > 0] / counts[counts > 0, None]
seconds = time.perf_counter() - t0
Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out_npz, post=post, pattern_post=pattern_post, seconds=seconds,
                    n_sites=len(sites))
print(f"infer_aa_simulation: {run}, {len(panel['pos']):,} rows and "
      f"{int((counts > 0).sum()):,} patterns ({len(sites):,} sites) in {seconds:.0f}s "
      f"-> {out_npz}", flush=True)
