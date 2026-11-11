"""The README's annotation recipe run on one chromosome of the 1000 Genomes
VCF, and the annotated VCF read back through sfsutils.

The VCF is restricted to the release's MSL samples, to biallelic SNVs and to
the strict accessibility mask, then annotated by the recipe. The check counts
the records the recipe annotates and those whose ``AA`` or ``REF`` differs from
the release table, and parses the annotated VCF with sfsutils, polarising each
site by its ``AA_prob``. The spectrum's polymorphic bins are set against the
release validation's posterior-weighted spectrum of the same chromosome, which
counts the same mask but also positions at which every haplotype carries the
reference base.

Output: a JSON with ``n_records``, ``n_annotated``, ``n_aa_mismatch``,
``n_ref_mismatch``,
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
    mask = Path(tmp) / "mask.bed"
    with open(in_mask, encoding="utf-8") as f, open(mask, "w", encoding="utf-8") as g:
        g.writelines(line for line in f if line.split("\t", 1)[0] == chrom)
    subset = Path(tmp) / "subset.vcf.gz"
    view = subprocess.Popen(["bcftools", "view", "-s", ",".join(samples), "-T", str(mask),
                             "-r", chrom, "-m2", "-M2", "-v", "snps", "-Ou", in_vcf],
                            stdout=subprocess.PIPE)
    subprocess.run(["bcftools", "view", "-c", "1", "-C", str(2 * len(samples) - 1),
                    "-Oz", "-o", str(subset)], stdin=view.stdout, check=True)
    assert view.wait() == 0
    subprocess.run(["bcftools", "index", "-t", str(subset)], check=True)
    annotated = Path(tmp) / "annotated.vcf.gz"
    subprocess.run(["bash", in_recipe, in_tsv, str(subset), str(annotated)], check=True)

    query = subprocess.run(["bcftools", "query", "-f", "%POS\t%REF\t%INFO/AA\n", str(annotated)],
                           check=True, capture_output=True, text=True).stdout.splitlines()
    rows = [line.split("\t") for line in query]
    n_records = len(rows)
    annotated_rows = {int(p): (ref, aa) for p, ref, aa in rows if aa != "."}

    table = {}
    with gzip.open(in_tsv, "rt", encoding="utf-8") as f:
        next(f)
        for line in f:
            fields = line.split("\t", 4)
            pos = int(fields[1])
            if pos in annotated_rows:
                table[pos] = (fields[2], fields[3])
    n_mismatch = sum(table.get(p, (None, None))[1] != aa for p, (_, aa) in annotated_rows.items())
    n_ref_mismatch = sum(table.get(p, (None, None))[0] != ref
                         for p, (ref, _) in annotated_rows.items())

    n = 2 * len(samples)
    parser = sfsutils.Parser(str(annotated), n=n, include_samples=samples,
                             polarize_probabilistically=True, cache=False)
    sfs = parser.parse().all.to_numpy()

validation = np.asarray(json.load(open(in_validation, encoding="utf-8"))["spectra"]["posterior_all"])
poly = slice(1, n)
rel = np.abs(sfs[poly] / validation[poly] - 1)
out = dict(chrom=chrom, n_records=n_records, n_annotated=len(annotated_rows),
           n_aa_mismatch=int(n_mismatch), n_ref_mismatch=int(n_ref_mismatch), sfsutils=sfs[poly].tolist(),
           validation=validation[poly].tolist(), max_relative_difference=float(rel.max()))
Path(out_json).parent.mkdir(parents=True, exist_ok=True)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print(f"check_aa_release_recipe: {len(annotated_rows):,} of {n_records:,} records annotated, "
      f"{n_mismatch} AA mismatches, max relative spectrum difference {rel.max():.4f}", flush=True)
