"""Local-tree posteriors of one run of the ancestral-allele release on a
segment panel.

The run ``<tips>_<node>`` takes the sampled haplotypes over the aligned
in-mask positions (``sample``) or the reference sequence over every aligned
position (``reference``) as the ingroup, with every outgroup of the panel, and
reports at the common ancestor of the ingroup tips (``mrca``) or of these and
the Pan species (``pan``). The run scores its varying rows. The
``sample_patterns`` and ``reference_pan`` runs, at the Pan node, also score
every invariant pattern of their tips at the pattern's representative
positions, the mean over these giving the pattern's posterior. With missing
calls among the haplotypes, the listed sites set each pair's called fraction,
so the sample rows come from runs that list no pattern.

Mutation rates follow the Roulette map rescaled to mean ``mu`` over the run's
positions, or, where no map is given (chrX, chrY), two classes with the CpG
context ``cpg_rate_ratio`` times faster and the same mean. Recombination
follows the HapMap map, with the constant ``rec_rate`` where the map has no
data or no map is given (chrY).

Output schema (``.npz``): ``post`` (n_rows, 4) float32 over A/C/G/T, NaN at
rows the run does not score, ``pattern_post`` (n_patterns, 4) float32, NaN at
patterns of the other run, and ``seconds``.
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
    # Optional inputs, declared as lists of at most one path.
    in_rec_map = next(iter(snakemake.input.rec_map), None)  # type: ignore[name-defined]
    in_roulette = next(iter(snakemake.input.roulette), None)  # type: ignore[name-defined]
    out_npz = snakemake.output.npz  # type: ignore[name-defined]
    run = str(snakemake.wildcards.aa_run)  # type: ignore[name-defined]
    pan = list(snakemake.params.pan)  # type: ignore[name-defined]
    n_ensemble = int(snakemake.params.n_ensemble)  # type: ignore[name-defined]
    cpg_rate_ratio = float(snakemake.params.cpg_rate_ratio)  # type: ignore[name-defined]
    rec_rate = float(snakemake.params.rec_rate)  # type: ignore[name-defined]
    threads = int(snakemake.threads)  # type: ignore[name-defined]
except NameError:
    tag, run = "t2t_chr1_143750000_150M", "sample_pan"
    in_npz = f"results/data/aa_panel_{tag}.npz"
    in_meta = f"results/data/aa_panel_{tag}_meta.json"
    in_rec_map = "external/genetic_maps/HapMapII_GRCh38/genetic_map_Hg38_chr1.txt"
    in_roulette = "results/data/roulette_chr1_143750000_150M.npz"
    out_npz = f"results/data/aa_local_tree_{tag}_{run}.npz"
    pan = ["GCA_028858775.2", "GCA_029289425.2"]
    n_ensemble, threads = 64, 2
    cpg_rate_ratio, rec_rate = 4.15, 1e-12

import numba  # noqa: E402

numba.set_num_threads(max(1, min(threads, numba.config.NUMBA_NUM_THREADS)))

tips_kind, node = run.split("_")
with_patterns = node == "patterns" or tips_kind == "reference"
node = "pan" if node == "patterns" else node
panel = dict(np.load(in_npz, allow_pickle=True))
with open(in_meta, encoding="utf-8") as f:
    meta = json.load(f)
length = int(meta["sequence_length"])
species_names = list(panel["species_names"].astype(str))
run_id = 0 if tips_kind == "sample" else 1

if tips_kind == "sample":
    tips = [f"h{i}" for i in range(panel["sample"].shape[1])]
    human = panel["sample"]
    access = panel["access_sample"]
    scored = panel["masked"]
else:
    tips = ["homo_sapiens"]
    human = panel["reference"][:, None]
    access = panel["access_reference"]
    scored = np.ones(len(panel["pos"]), bool)
names = tips + species_names
alleles = np.column_stack([human, panel["species"]])


def site(pos: int, row: np.ndarray) -> Site:
    """A panel column as a site, its alleles the bases its tips carry."""
    seen = np.unique(row[row >= 0])
    return Site(chrom="1", pos=int(pos), alleles=tuple(STATES[i] for i in seen),
                tip_alleles={n: (STATES[a] if a >= 0 else None) for n, a in zip(names, row)})


rows = [k for k in np.flatnonzero(scored)
        if np.unique(alleles[k][alleles[k] >= 0]).size > 1]
sites = [(int(panel["pos"][k]), "row", k, alleles[k]) for k in rows]
patterns = np.flatnonzero(panel["pattern_run"] == run_id) if with_patterns else np.zeros(0, int)
n_out = len(species_names)
for p in patterns:
    base = int(panel["pattern_base"][p])
    present = int(panel["pattern_present"][p])
    out = np.array([base if present >> j & 1 else -1 for j in range(n_out)], np.int8)
    for r in panel["pattern_reps"][p]:
        if r < 0:
            continue
        if tips_kind == "sample":
            hum = np.full(len(tips), base, np.int8)
        else:
            hum = np.array([base], np.int8)
        sites.append((int(r), "pattern", int(p), np.concatenate([hum, out])))
sites.sort(key=lambda s: s[0])

t0 = time.perf_counter()
eligible = np.zeros(length, bool)
for lo, hi in access:
    eligible[lo:hi] = True
mu = float(meta["mu"])
posteriors = []
if eligible.any() and sites:
    kwargs = dict(
        model=HKY(kappa=float(meta["kappa"])),
        base_composition=BaseComposition.from_n_target_sites(
            max(int(eligible.sum()), 1), stationary=np.asarray(meta["pi"])),
        rec_rate=rec_rate, sequence_length=length, n_ensemble=n_ensemble, mu=mu,
        accessibility=[tuple(map(int, iv)) for iv in access])
    import msprime

    start = int(meta["start"])
    if in_rec_map:
        rec = msprime.RateMap.read_hapmap(in_rec_map, position_col=1, rate_col=2)
        if rec.sequence_length < start + length:
            rec = msprime.RateMap.read_hapmap(in_rec_map, position_col=1, rate_col=2,
                                              sequence_length=start + length)
        rec = msprime.RateMap(position=rec.position,
                              rate=np.where(np.isnan(rec.rate), rec_rate, rec.rate))
        kwargs["recombination_map"] = rec.slice(left=start, right=start + length, trim=True)
    if in_roulette:
        rate = np.load(in_roulette)["rate"].astype(np.float64)
        known = eligible & np.isfinite(rate)
        rate = np.where(np.isfinite(rate), rate, np.nanmean(rate[known]))
        rate *= mu / rate[eligible].mean()
        kwargs["mutation_map"] = msprime.RateMap(
            position=np.arange(length + 1, dtype=float), rate=rate)
    else:
        fast = np.zeros(length, bool)
        for lo, hi in zip(panel["fast_start"], panel["fast_end"]):
            fast[lo:hi] = True
        share = (fast & eligible).sum() / eligible.sum()
        slow = mu / (1.0 - share + share * cpg_rate_ratio)
        kwargs["mu"] = slow
        kwargs["mutation_map"] = interval_rate_map(
            panel["fast_start"], panel["fast_end"], length, slow * cpg_rate_ratio, slow)

    ingroup = tips + ([p for p in pan if p in species_names] if node == "pan" else [])
    site_objs = [site(pos, row) for pos, _, _, row in sites]
    posteriors = local_tree_posteriors(site_objs, names, ingroup, **kwargs)

post = np.full((len(panel["pos"]), 4), np.nan, np.float32)
sums = np.zeros((len(panel["pattern_base"]), 4))
counts = np.zeros(len(panel["pattern_base"]))
for (_, kind, k, _), p in zip(sites, posteriors):
    vec = [float(p[s]) for s in STATES]
    if kind == "row":
        post[k] = vec
    else:
        sums[k] += vec
        counts[k] += 1
pattern_post = np.full((len(counts), 4), np.nan, np.float32)
pattern_post[counts > 0] = sums[counts > 0] / counts[counts > 0, None]
seconds = time.perf_counter() - t0
Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out_npz, post=post, pattern_post=pattern_post, seconds=seconds,
                    n_sites=len(sites))
print(f"infer_aa_local_tree: {run}, {len(rows):,} rows and {len(patterns):,} patterns "
      f"({len(sites):,} sites) in {seconds:.0f}s -> {out_npz}", flush=True)
