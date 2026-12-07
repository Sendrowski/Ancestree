"""The README's annotation recipe run on one chromosome of the 1000 Genomes
VCF, and the annotated VCF read back through sfsutils.

The VCF is restricted to the release's MSL samples, keeping every record, and
annotated by the recipe, which must return as many records as it was given.
The check counts the SNV records, those the recipe annotates and those whose
``AA`` or first ``REF`` base differs from the release table. The annotated VCF
is then restricted to biallelic SNVs polymorphic in the samples and to the
strict accessibility mask, and parsed with sfsutils, polarising each site by
its ``AA_prob``. The spectrum's polymorphic bins are set against the release
validation's posterior-weighted spectrum of the same chromosome, which counts
the same mask but also positions at which every haplotype carries the
reference base.

Output: a JSON with ``n_records``, ``n_snv``, ``n_annotated``,
``n_aa_mismatch``, ``n_ref_mismatch``,
``sfsutils`` and ``validation`` (polymorphic bins ``1..n-1``) and
``max_relative_difference`` over those bins.
"""
import gzip
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

try:
    in_tsv = snakemake.input.tsv  # type: ignore[name-defined]
    in_vcf = snakemake.input.vcf  # type: ignore[name-defined]
    in_mask = snakemake.input.mask  # type: ignore[name-defined]
    in_recipe = snakemake.input.recipe  # type: ignore[name-defined]
    in_validation = snakemake.input.validation  # type: ignore[name-defined]
    out_json = snakemake.output.json  # type: ignore[name-defined]
    samples = list(snakemake.params.samples)  # type: ignore[name-defined]
    chrom = snakemake.params.chrom  # type: ignore[name-defined]
except NameError:
    chrom = "chr21"
    in_tsv = f"results/aa_release/t2t/{chrom}.aa.tsv.gz"
    in_vcf = f"external/aa_release/1kg_phased/{chrom}.vcf.gz"
    in_mask = "external/aa_release/20160622.allChr.mask.bed"
    in_recipe = "workflow/scripts/aa_annotate_vcf.sh"
    in_validation = f"results/data/aa_validation_t2t_{chrom}.json"
    out_json = "results/data/aa_recipe_check_t2t.json"
    samples = ["HG03052", "HG03054", "HG03055", "HG03057", "HG03058",
               "HG03061", "HG03064", "HG03069", "HG03072", "HG03073"]

import sfsutils  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    subset = Path(tmp) / "subset.vcf.gz"
    subprocess.run(["bcftools", "view", "-s", ",".join(samples), "-Oz", "-o", str(subset), in_vcf],
                   check=True)
    subprocess.run(["bcftools", "index", "-t", str(subset)], check=True)
    annotated = Path(tmp) / "annotated.vcf.gz"
    subprocess.run(["bash", in_recipe, in_tsv, str(subset), str(annotated)], check=True)
    n_in, n_records = (int(subprocess.run(["bcftools", "index", "-n", str(p)], check=True,
                                          capture_output=True, text=True).stdout)
                       for p in (subset, annotated))
    if n_records != n_in:
        raise RuntimeError(f"the recipe returned {n_records:,} of {n_in:,} records")

    query = subprocess.run(["bcftools", "query", "-i", 'TYPE="snp"', "-f", "%POS\t%REF\t%INFO/AA\n",
                            str(annotated)], check=True, capture_output=True, text=True).stdout.splitlines()
    rows = [line.split("\t") for line in query]
    n_snv = len(rows)
    annotated_rows = [(int(p), ref[0], aa) for p, ref, aa in rows if aa != "."]

    positions = {p for p, _, _ in annotated_rows}
    table = {}
    with gzip.open(in_tsv, "rt", encoding="utf-8") as f:
        next(f)
        for line in f:
            fields = line.split("\t", 4)
            pos = int(fields[1])
            if pos in positions:
                table[pos] = (fields[2], fields[3])
    n_mismatch = sum(table.get(p, (None, None))[1] != aa for p, _, aa in annotated_rows)
    n_ref_mismatch = sum(table.get(p, (None, None))[0] != ref for p, ref, _ in annotated_rows)

    mask = Path(tmp) / "mask.bed"
    with open(in_mask, encoding="utf-8") as f, open(mask, "w", encoding="utf-8") as g:
        g.writelines(line for line in f if line.split("\t", 1)[0] == chrom)
    snvs = Path(tmp) / "snvs.vcf.gz"
    subprocess.run(["bcftools", "view", "-T", str(mask), "-r", chrom, "-m2", "-M2", "-v", "snps",
                    "-c", "1", "-C", str(2 * len(samples) - 1), "-Oz", "-o", str(snvs), str(annotated)],
                   check=True)

    n = 2 * len(samples)
    parser = sfsutils.Parser(str(snvs), n=n, include_samples=samples,
                             polarize_probabilistically=True, cache=False)
    sfs = parser.parse().all.to_numpy()

validation = np.asarray(json.load(open(in_validation, encoding="utf-8"))["spectra"]["posterior_all"])
poly = slice(1, n)
rel = np.abs(sfs[poly] / validation[poly] - 1)
out = dict(chrom=chrom, n_records=n_records, n_snv=n_snv, n_annotated=len(annotated_rows),
           n_aa_mismatch=int(n_mismatch), n_ref_mismatch=int(n_ref_mismatch), sfsutils=sfs[poly].tolist(),
           validation=validation[poly].tolist(), max_relative_difference=float(rel.max()))
Path(out_json).parent.mkdir(parents=True, exist_ok=True)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print(f"check_aa_release_recipe: {n_records:,} records returned, {len(annotated_rows):,} of {n_snv:,} "
      f"SNV records annotated, "
      f"{n_mismatch} AA mismatches, max relative spectrum difference {rel.max():.4f}", flush=True)
