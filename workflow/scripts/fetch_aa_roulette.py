"""Roulette germline mutation rates (Seplyarskiy et al. 2023) over one
segment of the ancestral-allele release.

Each position gets the sum of the ``MR`` estimates of its three possible
substitutions, read from the chromosome's downloaded Roulette VCF through its
index. Positions the model leaves out are NaN. Index ``r`` holds position
``start + r``, as in the segment's panel.
"""
from pathlib import Path

import numpy as np
from cyvcf2 import VCF

try:
    in_vcf = snakemake.input.vcf  # type: ignore[name-defined]
    out_npz = snakemake.output.npz  # type: ignore[name-defined]
    chrom = str(snakemake.params.chrom)  # type: ignore[name-defined]
    start, end = int(snakemake.params.start), int(snakemake.params.end)  # type: ignore[name-defined]
except NameError:
    chrom, start, end = "chr2", 0, 6_250_000
    in_vcf = f"external/aa_release/roulette/{chrom}.vcf.bgz"
    out_npz = f"results/data/aa_roulette_{chrom}_0_6250000.npz"

size = end - start + 1
rate = np.zeros(size, np.float64)
seen = np.zeros(size, bool)
for record in VCF(in_vcf)(f"{chrom.removeprefix('chr')}:{start + 1}-{end}"):
    r = record.POS - start
    if 0 < r < size:
        rate[r] += record.INFO.get("MR")
        seen[r] = True
rate[~seen] = np.nan
Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out_npz, rate=rate.astype(np.float32))
print(f"fetch_aa_roulette: {int(seen.sum()):,} of {size - 1:,} positions -> {out_npz}", flush=True)
