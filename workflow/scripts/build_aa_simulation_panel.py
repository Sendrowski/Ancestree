"""Release panel of one scenario of one simulated replicate, with the truth.

The rows and invariant patterns follow ``build_aa_panel.py`` for the sample
run: a row is a position at which the sample and the aligned outgroups of the
scenario carry two or more bases, an invariant pattern groups the other
positions with at least one aligned outgroup by base, aligned-outgroup set and
rate class, and lists up to ``n_representatives`` evenly spaced positions.
Outgroup bases are set missing in the gap pattern of the scenario's
alignment. A position without a simulated site carries a base drawn from the
stationary frequencies on every tip.

Output schema (``.npz``), positions 1-based:

- ``pos`` (N,) int32, ``sample`` (N, n_haplotypes) int8, ``species`` (N, k)
  int8: the rows, ``-1`` where an outgroup is unaligned
- ``row_of`` / ``pattern_of`` (L,) int32 — row or pattern of every position,
  ``-1`` if none
- ``counts`` (L, 4) uint8 — copies of each base in the sample
- ``truth_mrca`` / ``truth_node`` (L,) int8 — simulated base at the sample
  MRCA and at the MRCA of the sample with chimpanzee and bonobo
- ``pattern_base`` / ``pattern_present`` / ``pattern_fast`` (P,) and
  ``pattern_reps`` (P, n_representatives) int32 positions, ``-1`` padded
- ``fast_start`` / ``fast_end`` — half-open runs of hypermutable positions
"""
import json
from pathlib import Path

import msprime
import numpy as np
import tskit

try:
    in_trees = snakemake.input.trees  # type: ignore[name-defined]
    in_meta = snakemake.input.meta  # type: ignore[name-defined]
    in_gaps = snakemake.input.gaps  # type: ignore[name-defined]
    out_npz = snakemake.output.npz  # type: ignore[name-defined]
    out_meta = snakemake.output.meta  # type: ignore[name-defined]
    outgroups = list(snakemake.params.outgroups)  # type: ignore[name-defined]
    all_outgroups = list(snakemake.params.all_outgroups)  # type: ignore[name-defined]
    gap_species = list(snakemake.params.gap_species)  # type: ignore[name-defined]
    n_reps = int(snakemake.params.n_representatives)  # type: ignore[name-defined]
except NameError:
    seed, scenario = 1, "t2t"
    in_trees = f"results/data/aa_simulation_seed{seed}.trees"
    in_meta = f"results/data/aa_simulation_seed{seed}_meta.json"
    in_gaps = f"results/data/aa_simulation_t2t_gaps_seed{seed}.npz"
    out_npz = f"results/data/aa_simulation_panel_{scenario}_seed{seed}.npz"
    out_meta = f"results/data/aa_simulation_panel_{scenario}_seed{seed}_meta.json"
    gap_species = outgroups = [
        "pan_troglodytes", "pan_paniscus", "gorilla_gorilla", "pongo_abelii",
        "pongo_pygmaeus", "symphalangus_syndactylus"]
    all_outgroups = [
        "pan_troglodytes", "pan_paniscus", "gorilla_gorilla", "pongo_abelii",
        "nomascus_leucogenys", "macaca_mulatta", "macaca_fascicularis",
        "chlorocebus_sabaeus", "microcebus_murinus", "pongo_pygmaeus",
        "symphalangus_syndactylus"]
    n_reps = 16

ts = tskit.load(in_trees)
with open(in_meta, encoding="utf-8") as f:
    cfg = json.load(f)
assert cfg["outgroups"] == all_outgroups
n_hap, length, period = int(cfg["n_haplotypes"]), int(cfg["length"]), int(cfg["period"])
pi = np.asarray(cfg["pi"], float)
samples = ts.samples()
sample_nodes = samples[:n_hap]
outgroup_nodes = samples[n_hap + 1 + np.array([all_outgroups.index(s) for s in outgroups])]
pan_nodes = samples[n_hap + 1 + np.array([all_outgroups.index(s)
                                          for s in ("pan_troglodytes", "pan_paniscus")])]
k = len(outgroups)
BASE = {"A": 0, "C": 1, "G": 2, "T": 3}

# Every position starts with one base on every tip and node.
rng = np.random.default_rng(int(cfg["seed"]))
base = rng.choice(4, size=length, p=pi / pi.sum()).astype(np.int8)
sample = np.repeat(base[:, None], n_hap, axis=1)
species = np.repeat(base[:, None], k, axis=1)
truth_mrca, truth_node = base.copy(), base.copy()

tips = np.concatenate([sample_nodes, outgroup_nodes])
for var in ts.variants(samples=tips):
    lut = np.array([BASE[a] for a in var.alleles], np.int8)
    g = lut[var.genotypes]
    p = int(var.site.position)
    sample[p], species[p] = g[:n_hap], g[n_hap:]


def state_at(tree, site, node) -> int:
    """Simulated base at ``node``."""
    by_node = {m.node: m for m in site.mutations}
    while node != tskit.NULL:
        if node in by_node:
            return BASE[by_node[node].derived_state]
        node = tree.parent(node)
    return BASE[site.ancestral_state]


for tree in ts.trees():
    if tree.num_sites == 0:
        continue
    mrca = tree.mrca(*sample_nodes)
    node = tree.mrca(*sample_nodes, *pan_nodes)
    for site in tree.sites():
        p = int(site.position)
        truth_mrca[p] = state_at(tree, site, mrca)
        truth_node[p] = state_at(tree, site, node)

gaps = np.load(in_gaps)["gaps"][:, [gap_species.index(s) for s in outgroups]]
assert gaps.shape == (length, k)
species[gaps] = -1

fast = np.arange(length) % period == 0
counts = np.stack([(sample == b).sum(1) for b in range(4)], axis=1).astype(np.uint8)
present_any = species >= 0
spec_min = np.where(present_any, species, 99).min(1)
spec_max = species.max(1)
s_min, s_max = sample.min(1), sample.max(1)
varies = (s_max > s_min) | (present_any.any(1) & ((spec_max > s_min) | (spec_min < s_max)))
rows = np.flatnonzero(varies)
row_of = np.full(length, -1, np.int32)
row_of[rows] = np.arange(len(rows))

invariant = ~varies & present_any.any(1)
present = (present_any * (1 << np.arange(k))).sum(1).astype(np.int64)
key = (sample[:, 0].astype(np.int64) * (1 << 12) + present) * 2 + fast
idx = np.flatnonzero(invariant)
keys, inverse = np.unique(key[idx], return_inverse=True)
pattern_of = np.full(length, -1, np.int32)
pattern_of[idx] = inverse
reps = np.full((len(keys), n_reps), -1, np.int32)
order = np.argsort(inverse, kind="stable")
bounds = np.searchsorted(inverse[order], np.arange(len(keys) + 1))
for q in range(len(keys)):
    members = idx[order[bounds[q]:bounds[q + 1]]]
    pick = np.unique(np.linspace(0, len(members) - 1, min(n_reps, len(members))).round().astype(int))
    reps[q, :len(pick)] = members[pick] + 1
first = idx[order[bounds[:-1]]]

fast_positions = np.flatnonzero(fast)
# Mutations that keep the base are not substitutions.
P = np.asarray(msprime.HKY(kappa=float(cfg["kappa"]), equilibrium_frequencies=list(pi))
               .transition_matrix)
non_silent = float((pi * (1.0 - np.diag(P))).sum())
ratio = float(cfg["fast_ratio"])
mean_rate = float(cfg["mu"]) * non_silent * (period - 1 + ratio) / period

Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    out_npz, pos=(rows + 1).astype(np.int32), sample=sample[rows], species=species[rows],
    row_of=row_of, pattern_of=pattern_of, counts=counts, fast=fast,
    truth_mrca=truth_mrca, truth_node=truth_node,
    pattern_base=sample[first, 0], pattern_present=present[first].astype(np.int32),
    pattern_fast=fast[first], pattern_reps=reps,
    fast_start=fast_positions + 1, fast_end=fast_positions + 2)
meta = dict(
    start=0, sequence_length=length + 1, n_haplotypes=n_hap, outgroups=outgroups,
    n_rows=int(len(rows)), n_patterns=int(len(keys)), n_invariant=int(invariant.sum()),
    n_unannotated=int((~varies & ~present_any.any(1)).sum()),
    n_eligible=length, n_eligible_fast=int(fast.sum()),
    mu=mean_rate, rate_ratio=ratio, kappa=float(cfg["kappa"]), pi=pi.tolist(),
    non_silent_fraction=non_silent, missing_fraction=gaps.mean(0).tolist())
with open(out_meta, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(f"build_aa_simulation_panel: {k} outgroups, {len(rows):,} rows, {len(keys):,} patterns "
      f"over {int(invariant.sum()):,} invariant positions, {meta['n_unannotated']:,} unannotated",
      flush=True)
