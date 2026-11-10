"""Release files of one chromosome from its segments' estimates.

Writes the bgzipped, tabix-indexed TSV, with one header line naming the
columns, and the ancestral sequence as FASTA in the convention of the Ensembl
ancestral-sequence files: the most probable base, upper case where its
posterior is at least ``min_confidence`` and lower case below, and ``N``
where no estimate exists.
"""
import gzip
import subprocess
from pathlib import Path

import numpy as np

try:
    in_tsv = list(snakemake.input.tsv)  # type: ignore[name-defined]
    in_npz = list(snakemake.input.npz)  # type: ignore[name-defined]
    out_tsv = snakemake.output.tsv  # type: ignore[name-defined]
    out_fasta = snakemake.output.fasta  # type: ignore[name-defined]
    chrom = str(snakemake.params.chrom)  # type: ignore[name-defined]
    length = int(snakemake.params.length)  # type: ignore[name-defined]
    min_confidence = float(snakemake.params.min_confidence)  # type: ignore[name-defined]
except NameError:
    import glob

    chrom, length, min_confidence = "chr1", 248_956_422, 0.9
    in_tsv = sorted(glob.glob(f"results/data/aa_release_epo_{chrom}_*.tsv.gz"))
    in_npz = [p.replace(".tsv.gz", ".npz") for p in in_tsv]
    out_tsv = f"results/release/{chrom}.aa.tsv.gz"
    out_fasta = f"results/release/{chrom}.aa.fa.gz"

HEADER = "#CHROM\tPOS\tREF\tAA\tP_A\tP_C\tP_G\tP_T\tNODE\tINGROUP\tCPG\tN_OUT\n"


def start_of(path: str) -> int:
    """First position of a segment file, read from its name."""
    lo = Path(path).name.split("_")[-2]
    return int(lo[:-1]) * 1_000_000 if lo.endswith("M") else int(lo)


Path(out_tsv).parent.mkdir(parents=True, exist_ok=True)
with open(out_tsv, "wb") as out:
    bgzip = subprocess.Popen(["bgzip", "-c"], stdin=subprocess.PIPE, stdout=out)
    bgzip.stdin.write(HEADER.encode())
    for path in sorted(in_tsv, key=start_of):
        with gzip.open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                bgzip.stdin.write(block)
    bgzip.stdin.close()
    assert bgzip.wait() == 0
subprocess.run(["tabix", "-f", "-s", "1", "-b", "2", "-e", "2", out_tsv], check=True)

sequence = np.full(length, ord("N"), np.uint8)
upper = np.frombuffer(b"ACGT", np.uint8)
lower = np.frombuffer(b"acgt", np.uint8)
for path in in_npz:
    seg = np.load(path)
    post = seg["post"]
    best = post.argmax(1)
    confident = post[np.arange(len(best)), best] >= min_confidence
    sequence[seg["pos"] - 1] = np.where(confident, upper[best], lower[best])
with gzip.open(out_fasta, "wb", compresslevel=6) as f:
    f.write(f">{chrom}\n".encode())
    for i in range(0, length, 60):
        f.write(sequence[i:i + 60].tobytes() + b"\n")
print(f"make_aa_chrom_release: {chrom}, {int((sequence != ord('N')).sum()):,} of {length:,} "
      f"positions annotated -> {out_tsv}, {out_fasta}", flush=True)
