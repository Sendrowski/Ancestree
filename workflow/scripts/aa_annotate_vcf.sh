#!/usr/bin/env bash
# Annotate a GRCh38 VCF with the ancestral alleles of one chromosome's release
# table, as the INFO fields AA (MAP base), AA_prob (its posterior) and AA_post
# (posterior over A,C,G,T). SNV records are annotated by position, so the VCF
# must be on GRCh38, whose base the table's REF column holds. Other records
# pass through unannotated. Needs bcftools, bgzip and tabix.
#
# usage: aa_annotate_vcf.sh <chrom>.aa.tsv.gz <in.vcf.gz> <out.vcf.gz>
set -euo pipefail
tsv=$1
vcf=$2
out=$3
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

zcat "$tsv" | awk -F'\t' -v OFS='\t' 'NR > 1 {
    print $1, $2, $3, $4, $(4 + index("ACGT", $4)), $5 "," $6 "," $7 "," $8
}' | bgzip > "$tmp/aa.tab.gz"
tabix -s 1 -b 2 -e 2 "$tmp/aa.tab.gz"

cat > "$tmp/header.txt" <<'HEADER'
##INFO=<ID=AA,Number=1,Type=String,Description="Inferred ancestral allele (ancestree)">
##INFO=<ID=AA_prob,Number=1,Type=Float,Description="Posterior probability of the inferred ancestral allele (ancestree)">
##INFO=<ID=AA_post,Number=4,Type=Float,Description="Posterior over A,C,G,T (ancestree)">
HEADER

bcftools annotate -a "$tmp/aa.tab.gz" -h "$tmp/header.txt" \
    -c CHROM,POS,-,INFO/AA,INFO/AA_prob,INFO/AA_post -i 'TYPE="snp"' -k -Oz -o "$out" "$vcf"
bcftools index -t "$out"
