"""Haplotypes of a few samples from one 1000 Genomes phased chromosome VCF.

Every PASS SNP record at which a sampled haplotype carries an alternative
allele gives that haplotype's base. Split multiallelic records at one position
combine, a haplotype carrying the alternative of two records there being
missing. A sampled haplotype carrying a deletion is missing at the deleted
positions, and every sampled haplotype is missing at a position with a
failing SNP record or a missing genotype. At an indel or complex record each
carrier is missing at the reference bases its own allele deletes or changes,
so unsplit multiallelic records (chrY) are read allele by allele. A
haplotype with a missing genotype there is missing at the bases any allele
deletes or changes. With ``ploidy`` 1 (chrY) each sample is one haplotype, its
first allele, and missing where a second called allele differs.

Output schema (``.npz``), positions 1-based:

- ``pos``      (N,) int32 — positions with a non-reference or missing base
- ``ref``      (N,) int8  — reference base, A=0/C=1/G=2/T=3
- ``hap``      (N, ploidy * n_samples) int8 — base per haplotype, −1 missing
- ``samples``  (n_samples,) str
"""
import json
import time
from pathlib import Path

import numpy as np
from cyvcf2 import VCF

try:
    in_vcf = snakemake.input.vcf  # type: ignore[name-defined]
    out_npz = snakemake.output.npz  # type: ignore[name-defined]
    out_meta = snakemake.output.meta  # type: ignore[name-defined]
    samples = list(snakemake.params.samples)  # type: ignore[name-defined]
    ploidy = int(snakemake.params.ploidy)  # type: ignore[name-defined]
except NameError:
    in_vcf = "external/aa_release/1kg_phased/chr1.vcf.gz"
    out_npz = "results/data/aa_1kg_haplotypes_chr1.npz"
    out_meta = "results/data/aa_1kg_haplotypes_chr1_meta.json"
    samples = ["HG03052", "HG03054", "HG03055", "HG03057", "HG03058",
               "HG03060", "HG03061", "HG03063", "HG03064", "HG03066"]
    ploidy = 2

CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
t0 = time.perf_counter()
vcf = VCF(in_vcf, samples=samples, gts012=False)
order = [vcf.samples.index(s) for s in samples]
n_hap = ploidy * len(samples)

#: position -> [ref, base per haplotype], -1 where missing.
rows: dict[int, np.ndarray] = {}
counts = dict(snp=0, snp_failed=0, indel=0, conflicts=0)


def row(pos: int, ref: int) -> np.ndarray:
    """The base row of ``pos``, every haplotype starting at the reference."""
    r = rows.get(pos)
    if r is None:
        r = np.full(n_hap + 1, ref, np.int8)
        rows[pos] = r
    return r


for rec in vcf:
    calls = np.asarray(rec.genotype.array())[order]  # alleles, then the phase flag
    if ploidy == 1:
        gt = calls[:, 0]
        if rec.ploidy == 2:
            het = (calls[:, 1] >= 0) & (calls[:, 1] != calls[:, 0])
            gt = np.where(het, -1, gt)
    else:
        gt = calls[:, :2].reshape(-1)  # (n_hap,)
    ref = rec.REF.upper()
    alts = [a.upper() for a in rec.ALT]
    is_snp = len(ref) == 1 and all(len(a) == 1 for a in alts)
    if is_snp:
        if ref not in CODE:
            continue
        passed = rec.FILTER is None
        if not passed:
            counts["snp_failed"] += 1
            r = row(rec.POS, CODE[ref])
            r[1:] = -1
            continue
        counts["snp"] += 1
        if (gt == 0).all():
            continue
        r = row(rec.POS, CODE[ref])
        for h in np.flatnonzero(gt != 0):
            a = int(gt[h])
            base = CODE.get(alts[a - 1], -1) if a > 0 else -1
            if r[1 + h] == -1:
                continue
            if r[1 + h] != CODE[ref] and base >= 0:
                r[1 + h] = -1
                counts["conflicts"] += 1
            else:
                r[1 + h] = base
    else:
        # Indel or complex record: each carrier is missing at the reference
        # bases its own allele deletes or changes, a missing genotype at
        # those of any allele.
        counts["indel"] += 1
        for h in np.flatnonzero(gt != 0):
            a = int(gt[h])
            changing = [alts[a - 1]] if a > 0 else alts
            for offset in range(len(ref)):
                if all(offset < len(alt) and alt[offset] == ref[offset] for alt in changing):
                    continue
                r = row(rec.POS + offset, CODE.get(ref[offset], -1))
                r[1 + h] = -1

pos = np.fromiter(sorted(rows), dtype=np.int32, count=len(rows))
table = np.stack([rows[p] for p in pos]) if len(pos) else np.zeros((0, n_hap + 1), np.int8)
Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out_npz, pos=pos, ref=table[:, 0], hap=table[:, 1:],
                    samples=np.asarray(samples))
meta = dict(n_positions=int(len(pos)), **counts,
            n_missing_calls=int((table[:, 1:] == -1).sum()),
            elapsed_seconds=time.perf_counter() - t0, in_vcf=str(in_vcf))
with open(out_meta, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(f"extract_1kg_haplotypes: {json.dumps(meta)}", flush=True)
