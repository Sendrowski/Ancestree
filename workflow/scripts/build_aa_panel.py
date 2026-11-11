"""Site panel of one segment for the genome-wide ancestral-allele release.

Combines the sampled 1000 Genomes haplotypes, the 1000 Genomes strict
accessibility mask and one primate alignment projected onto GRCh38. A position
is aligned where one alignment block covers it with a human base. Inside the
mask the haplotypes are the ingroup (the sample run), outside it the reference
sequence alone (the reference run). A segment with fewer than
``min_sample_bp`` aligned positions inside the mask takes the reference run
throughout. Positions in the ``excluded`` intervals (the chrY PARs, which the
chrX segments carry) are left unaligned. A position is in CpG context where
the reference or an outgroup has a CpG there, read across the segment's
edges.

Rows are the aligned positions that vary within their run's tips: the
haplotypes and outgroups inside the mask, the reference and outgroups outside
it. Every other aligned position with at least one outgroup is invariant and
belongs to a pattern, its base, the set of outgroups aligned there, its CpG
context and its run. Each pattern lists up to ``n_representatives``
positions spread over the segment, at which the inference scores it.

Output schema (``.npz``), index ``r`` holding position ``start + r``,
``r`` in ``1..end - start``:

- ``pos``        (N,) int32 — row positions relative to the segment start
- ``sample``     (N, n_hap) int8 — base per haplotype, −1 missing
- ``reference``  (N,) int8 — GRCh38 base
- ``species``    (N, n_out) int8 — base per outgroup, −1 unaligned
- ``masked``     (N,) bool — scored by the sample run
- ``fast``       (N,) bool — CpG context
- ``access_sample`` (M, 2) int64 — half-open runs of aligned in-mask positions
- ``access_reference`` (M', 2) int64 — half-open runs of aligned positions
- ``fast_start`` / ``fast_end`` — half-open runs of CpG-context positions
- ``ref_all``    (L,) int8 — GRCh38 base at every index, −1 unaligned
- ``n_out_all``  (L,) int8 — outgroups aligned at every index
- ``masked_all`` / ``fast_all`` (L,) bool
- ``polymorphic_all`` (L,) bool — the haplotypes carry two bases
- ``pattern_all`` (L,) int32 — invariant pattern of every index, −1 if none
- ``pattern_base`` / ``pattern_present`` / ``pattern_fast`` / ``pattern_run``
  (P,) — each pattern's base, outgroup bit mask, CpG context and run
  (0 sample, 1 reference)
- ``pattern_reps`` (P, n_representatives) int32 — representative indices,
  −1 padded
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _epo_common import sites_from_rows  # noqa: E402

from ancestree import BaseComposition  # noqa: E402

try:
    in_haplotypes = snakemake.input.haplotypes  # type: ignore[name-defined]
    in_mask = snakemake.input.mask  # type: ignore[name-defined]
    in_alignment = list(snakemake.input.alignment)  # type: ignore[name-defined]
    out_npz = snakemake.output.npz  # type: ignore[name-defined]
    out_meta = snakemake.output.meta  # type: ignore[name-defined]
    chrom = str(snakemake.params.chrom)  # type: ignore[name-defined]
    start, end = int(snakemake.params.start), int(snakemake.params.end)  # type: ignore[name-defined]
    mu = float(snakemake.params.mu)  # type: ignore[name-defined]
    n_reps = int(snakemake.params.n_representatives)  # type: ignore[name-defined]
    min_sample_bp = int(snakemake.params.min_sample_bp)  # type: ignore[name-defined]
    excluded = [tuple(iv) for iv in snakemake.params.excluded]  # type: ignore[name-defined]
except NameError:
    chrom, start, end = "chr1", 143_750_000, 150_000_000
    in_haplotypes = f"results/data/aa_1kg_haplotypes_{chrom}.npz"
    in_mask = "external/aa_release/20160622.allChr.mask.bed"
    in_alignment = [f"results/data/aa_t2t_alignment_{chrom}.npz"]
    out_npz = f"results/data/aa_panel_t2t_{chrom}_143750000_150M.npz"
    out_meta = f"results/data/aa_panel_t2t_{chrom}_143750000_150M_meta.json"
    mu, n_reps, min_sample_bp = 1.25e-8, 16, 5_000
    excluded = []

size = end - start + 1
# Positions start and end + 1 flank the segment for the CpG context only.
span = size + 1

species_names = None
species = reference = None
n_blocks = np.zeros(span, np.int8)
for path in in_alignment:
    aln = np.load(path, allow_pickle=True)
    names = list(aln["species_names"].astype(str))
    if species_names is None:
        species_names = names
        species = np.full((span, len(names)), -1, np.int8)
        reference = np.full(span, -1, np.int8)
    assert names == species_names
    inside = (aln["pos"] >= start) & (aln["pos"] <= end + 1)
    r = aln["pos"][inside] - start
    species[r] = aln["species"][inside]
    reference[r] = aln["human"][inside]
    n_blocks[r] += 1
aligned = (reference >= 0) & (n_blocks == 1)
reference = np.where(aligned, reference, -1)
species[~aligned] = -1

fast = np.zeros(span, bool)
for seq in [reference] + [species[:, j] for j in range(species.shape[1])]:
    fast[:-1] |= (seq[:-1] == 1) & (seq[1:] == 2)
    fast[1:] |= (seq[1:] == 2) & (seq[:-1] == 1)

fast, aligned, reference, species = fast[:size], aligned[:size], reference[:size], species[:size]
aligned[0] = False
for lo, hi in excluded:  # 1-based inclusive
    aligned[max(lo - start, 0):max(min(hi - start + 1, size), 0)] = False
reference = np.where(aligned, reference, -1)
species[~aligned] = -1
n_out_all = (species >= 0).sum(1).astype(np.int8)

masked = np.zeros(size, bool)
with open(in_mask, encoding="utf-8") as f:
    for line in f:
        c, lo, hi = line.split("\t", 3)[:3]
        if c != chrom:
            continue
        lo, hi = int(lo), int(hi)  # 0-based half-open, position = 0-based + 1
        a, b = max(lo + 1 - start, 1), min(hi - start, size - 1)
        if a <= b:
            masked[a:b + 1] = True

haps = np.load(in_haplotypes, allow_pickle=True)
n_hap = haps["hap"].shape[1]
sample = np.repeat(reference[:, None], n_hap, axis=1)
inside = (haps["pos"] > start) & (haps["pos"] <= end)
r = haps["pos"][inside] - start
ref_mismatch = aligned[r] & (haps["ref"][inside] >= 0) & (haps["ref"][inside] != reference[r])
sample[r] = haps["hap"][inside]
sample[~aligned] = -1
# A VCF reference base that disagrees with the alignment's leaves the position
# out of the sample run.
masked[r[ref_mismatch]] = False

if (aligned & masked).sum() < min_sample_bp:
    masked[:] = False
in_sample = aligned & masked
in_reference = aligned & ~masked


def varies(tips: np.ndarray) -> np.ndarray:
    """Whether the called bases of each row's tips differ."""
    first = np.where(tips >= 0, tips, 99).min(1, keepdims=True)
    return ((tips >= 0) & (tips != first)).any(1)


sample_tips = np.concatenate([sample, species], axis=1)
reference_tips = np.concatenate([reference[:, None], species], axis=1)
varies_sample = in_sample & varies(sample_tips)
varies_reference = aligned & varies(reference_tips)
rows = np.flatnonzero(varies_sample | varies_reference)
called = np.where(sample >= 0, sample, 99)
polymorphic = in_sample & ((sample >= 0) & (sample != called.min(1, keepdims=True))).any(1)

# Invariant patterns: base, outgroups present, CpG context and run.
present = ((species >= 0) * (1 << np.arange(species.shape[1]))).sum(1).astype(np.int32)
invariant = (n_out_all > 0) & ((in_sample & ~varies_sample) | (in_reference & ~varies_reference))
invariant &= np.where(in_sample, (sample_tips >= 0).any(1), True)
run = np.where(in_sample, 0, 1)
base_all = np.where(in_sample, np.where(sample_tips >= 0, sample_tips, 99).min(1), reference)
base_all = np.where(base_all == 99, -1, base_all).astype(np.int8)
key = ((base_all.astype(np.int64) * (1 << 12) + present) * 2 + fast) * 2 + run
pattern_all = np.full(size, -1, np.int32)
idx = np.flatnonzero(invariant)
keys, inverse = np.unique(key[idx], return_inverse=True)
pattern_all[idx] = inverse
reps = np.full((len(keys), n_reps), -1, np.int32)
order = np.argsort(inverse, kind="stable")
bounds = np.searchsorted(inverse[order], np.arange(len(keys) + 1))
for p in range(len(keys)):
    members = idx[order[bounds[p]:bounds[p + 1]]]
    pick = np.unique(np.linspace(0, len(members) - 1, min(n_reps, len(members))).round().astype(int))
    reps[p, :len(pick)] = members[pick]
first = idx[order[bounds[:-1]]] if len(keys) else np.zeros(0, np.int64)


def runs(mask: np.ndarray) -> np.ndarray:
    """Half-open ``(start, end)`` runs of the true entries of ``mask``."""
    where = np.flatnonzero(mask)
    if where.size == 0:
        return np.zeros((0, 2), np.int64)
    breaks = np.flatnonzero(np.diff(where) > 1)
    return np.column_stack([np.concatenate([[where[0]], where[breaks + 1]]),
                            np.concatenate([where[breaks], [where[-1]]]) + 1])


fast_runs = runs(fast)
n_sample = int(in_sample.sum())

# HKY from the sample run: base frequencies of the reference over the aligned
# in-mask positions (over all aligned positions where the mask leaves none),
# kappa from the transition/transversion ratio R at its variant rows, which
# HKY expects to be kappa (pi_A pi_G + pi_C pi_T) / (pi_R pi_Y).
base_counts = np.bincount(reference[in_sample], minlength=4)[:4]
if base_counts.sum() == 0:
    base_counts = np.bincount(reference[aligned], minlength=4)[:4]
pi = (base_counts / base_counts.sum()).tolist() if base_counts.sum() else [0.25] * 4
kappa = 25.0 / 6.0
srows = np.flatnonzero(varies_sample)
if len(srows):
    tip_names = [f"h{i}" for i in range(n_hap)] + list(species_names)
    variant_sites, _ = sites_from_rows(srows, sample_tips[srows], tip_names)
    tally = BaseComposition.from_polymorphic_sites(variant_sites)
    a, c, g, t = pi
    kappa = float(tally.n_ts / tally.n_tv * (a + g) * (c + t) / (a * g + c * t))

Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    out_npz, pos=rows.astype(np.int32), sample=sample[rows], reference=reference[rows],
    species=species[rows], masked=masked[rows] & aligned[rows], fast=fast[rows],
    access_sample=runs(in_sample), access_reference=runs(aligned),
    fast_start=fast_runs[:, 0], fast_end=fast_runs[:, 1],
    ref_all=reference, n_out_all=n_out_all, masked_all=in_sample, fast_all=fast,
    polymorphic_all=polymorphic, pattern_all=pattern_all,
    pattern_base=base_all[first], pattern_present=present[first],
    pattern_fast=fast[first], pattern_run=run[first].astype(np.int8), pattern_reps=reps,
    species_names=np.asarray(species_names))
meta = dict(
    chrom=chrom, start=start, end=end, sequence_length=size, n_haplotypes=n_hap,
    species=list(species_names), n_rows=int(len(rows)),
    n_aligned=int(aligned.sum()), n_sample=n_sample,
    n_eligible=n_sample, n_eligible_fast=int((in_sample & fast).sum()),
    n_reference_mismatch=int(ref_mismatch.sum()),
    n_polymorphic=int(polymorphic.sum()), n_patterns=int(len(keys)),
    n_invariant=int(invariant.sum()), n_no_outgroup=int((aligned & (n_out_all == 0)).sum()),
    mu=mu, kappa=kappa, pi=pi,
)
with open(out_meta, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(f"build_aa_panel: {json.dumps(meta)}", flush=True)
