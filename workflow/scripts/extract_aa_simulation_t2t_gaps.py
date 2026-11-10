"""T2T-apes gap mask of one simulated replicate, taken from an analysed chr1
chunk.

Position ``i`` of the replicate carries the T2T-apes gaps of the ``i``-th
eligible position of the chunk's EPO panel, the positions whose EPO gaps
``extract_epo_simulation_gaps.py`` takes, so both alignments contribute gaps
at the same human positions. A position the T2T-apes alignment does not
cover is missing in every outgroup.

Output schema (``.npz``):

- ``gaps`` (length, 6) bool — outgroup missing, in the alignment's column order
- ``species_names`` (6,) str — GenBank accession of each column
"""
import json
from pathlib import Path

import numpy as np

try:
    in_region_meta = snakemake.input.region_meta  # type: ignore[name-defined]
    in_panel = snakemake.input.panel  # type: ignore[name-defined]
    in_alignment = snakemake.input.alignment  # type: ignore[name-defined]
    out_npz = snakemake.output.npz  # type: ignore[name-defined]
    length = int(snakemake.params.length)  # type: ignore[name-defined]
except NameError:
    region = "chr1_6250000_12500000"
    in_region_meta = f"results/data/msl_polymorphic_{region}_meta.json"
    in_panel = f"results/data/epo_panel_{region}.npz"
    in_alignment = "results/data/aa_t2t_alignment_chr1.npz"
    out_npz = "results/data/aa_simulation_t2t_gaps_seed1.npz"
    length = 2_000_000

with open(in_region_meta, encoding="utf-8") as f:
    region_meta = json.load(f)
start, end = int(region_meta["start"]), int(region_meta["end"])
size = end - start + 1

aln = np.load(in_alignment, allow_pickle=True)
names = aln["species_names"].astype(str)
pos = aln["pos"]
lo, hi = np.searchsorted(pos, [start + 1, end + 1])
species = np.full((size, len(names)), -1, np.int8)
species[pos[lo:hi] - start] = aln["species"][lo:hi]

eligible = np.concatenate([np.arange(a, b) for a, b in np.load(in_panel)["access"]])
if len(eligible) < length:
    raise ValueError(f"{len(eligible):,} eligible positions in {start}-{end}, {length:,} needed")
gaps = species[eligible[:length]] < 0

Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out_npz, gaps=gaps, species_names=names)
print(f"extract_aa_simulation_t2t_gaps: missing fraction per outgroup "
      f"{dict(zip(names.tolist(), gaps.mean(0).round(4).tolist()))} over {length:,} positions "
      f"-> {out_npz}", flush=True)
