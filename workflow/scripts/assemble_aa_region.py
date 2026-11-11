"""Ancestral-allele estimates of every annotated position of one segment.

A position is annotated where the alignment covers it in one block and at
least one outgroup is aligned. At the positions the panel assigns to the
sample run (inside the strict mask, unless the segment holds too little of it)
the estimate is that of the sample run, at the MRCA of the sampled haplotypes
where they carry two bases and at their common ancestor with the Pan species
otherwise. Elsewhere it is that of the reference run at the common ancestor of
the reference and the Pan species. Invariant positions take their pattern's
posterior, scored in a run of their own for the sample.

Outputs a gzipped TSV chunk with the release columns (no header) and an
``.npz`` with the same content for downstream reports: ``pos`` (1-based),
``ref``, ``post`` (n, 4) float32, ``node`` (0 ingroup MRCA, 1 ingroup--Pan),
``ingroup`` (0 sample, 1 reference), ``cpg`` and ``n_out``.
"""
import gzip
import json
from pathlib import Path

import numpy as np

try:
    in_npz = snakemake.input.npz  # type: ignore[name-defined]
    in_meta = snakemake.input.meta  # type: ignore[name-defined]
    in_runs = dict(zip(snakemake.params.runs, snakemake.input.runs))  # type: ignore[name-defined]
    out_tsv = snakemake.output.tsv  # type: ignore[name-defined]
    out_npz = snakemake.output.npz  # type: ignore[name-defined]
except NameError:
    tag = "t2t_chr1_143750000_150M"
    in_npz = f"results/data/aa_panel_{tag}.npz"
    in_meta = f"results/data/aa_panel_{tag}_meta.json"
    in_runs = {r: f"results/data/aa_local_tree_{tag}_{r}.npz"
               for r in ("sample_mrca", "sample_pan", "sample_patterns", "reference_pan")}
    out_tsv = f"results/data/aa_release_{tag}.tsv.gz"
    out_npz = f"results/data/aa_release_{tag}.npz"

panel = dict(np.load(in_npz, allow_pickle=True))
with open(in_meta, encoding="utf-8") as f:
    meta = json.load(f)
runs = {name: np.load(path) for name, path in in_runs.items()}
start, length = int(meta["start"]), int(meta["sequence_length"])

ref = panel["ref_all"]
n_out = panel["n_out_all"]
in_sample = panel["masked_all"]
polymorphic = panel["polymorphic_all"]
pattern = panel["pattern_all"]
annotated = (ref >= 0) & (n_out > 0)
annotated[0] = False

post = np.full((length, 4), np.nan, np.float32)
row_index = np.full(length, -1, np.int64)
row_index[panel["pos"]] = np.arange(len(panel["pos"]))
is_row = row_index >= 0

node = np.where(in_sample & polymorphic, 0, 1).astype(np.int8)
source = np.where(in_sample, np.where(polymorphic, "sample_mrca", "sample_pan"), "reference_pan")
for name in ("sample_mrca", "sample_pan", "reference_pan"):
    take = annotated & (source == name)
    rows = take & (pattern < 0) & is_row
    post[rows] = runs[name]["post"][row_index[rows]]
    pats = take & (pattern >= 0)
    pattern_run = "sample_patterns" if name.startswith("sample") else name
    post[pats] = runs[pattern_run]["pattern_post"][pattern[pats]]

missing = annotated & np.isnan(post).any(1)
keep = annotated & ~missing
idx = np.flatnonzero(keep)
p = post[idx]
p = p / p.sum(1, keepdims=True)
aa = p.argmax(1)
Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out_npz, pos=(start + idx).astype(np.int64), ref=ref[idx], post=p,
                    node=node[idx], ingroup=(~in_sample[idx]).astype(np.int8),
                    cpg=panel["fast_all"][idx], n_out=n_out[idx])

bases = np.array(list("ACGT"))
chrom = meta["chrom"]
with gzip.open(out_tsv, "wt", encoding="utf-8", compresslevel=6) as f:
    cols = [np.full(len(idx), chrom), (start + idx).astype(str), bases[ref[idx]], bases[aa],
            *(np.char.mod("%.3f", p[:, j]) for j in range(4)),
            np.where(node[idx] == 0, "mrca", "pan"),
            np.where(in_sample[idx], "msl", "ref"),
            panel["fast_all"][idx].astype(np.int8).astype(str), n_out[idx].astype(str)]
    for chunk in range(0, len(idx), 1_000_000):
        sl = slice(chunk, chunk + 1_000_000)
        f.write("\n".join("\t".join(r) for r in zip(*(c[sl] for c in cols))))
        f.write("\n" if len(idx[sl]) else "")
print(f"assemble_aa_region: {len(idx):,} positions annotated, {int(missing.sum()):,} "
      f"without a posterior -> {out_tsv}", flush=True)
