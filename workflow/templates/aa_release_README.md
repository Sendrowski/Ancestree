# Human ancestral alleles, GRCh38, from T2T ape genomes

Posterior probabilities of the ancestral base at {n_annotated} positions of the
human reference genome GRCh38 (chr1-22, chrX, chrY), inferred with
[Ancestree](https://github.com/Sendrowski/Ancestree) in local-tree mode.

## Files

Per chromosome:

- `<chrom>.aa.tsv.gz` (bgzipped) and `<chrom>.aa.tsv.gz.tbi` (tabix index):
  one row per annotated position.
- `<chrom>.aa.fa.gz`: the ancestral sequence in the convention of the Ensembl
  ancestral-allele files. Each position holds the most probable (MAP) base, in
  upper case where its posterior is at least {min_confidence} and in lower case
  below. `N` marks positions without an estimate.

Also included: `MD5SUMS` and `provenance.tar.gz`, the workflow, scripts and
environment specifications at the commit the release was built from.

Coordinates are GRCh38, 1-based, and chromosome names follow the 1000 Genomes
VCFs (`chr1`, ..., `chrX`, `chrY`).

## Table columns

| column | content |
|---|---|
| `#CHROM` | chromosome |
| `POS` | 1-based GRCh38 position |
| `REF` | GRCh38 base |
| `AA` | MAP ancestral base |
| `P_A`, `P_C`, `P_G`, `P_T` | posterior probability of each base being ancestral |
| `NODE` | focal node of the estimate: `mrca`, the most recent common ancestor of the sampled haplotypes, or `pan`, the common ancestor of humans and the Pan species |
| `INGROUP` | `msl`, the sampled haplotypes, inside the strict accessibility mask, or `ref`, the GRCh38 base alone, outside it |
| `CPG` | `1` where the position is in CpG context in the reference or any aligned outgroup |
| `N_OUT` | number of aligned outgroups |

`INGROUP = ref` always comes with `NODE = pan`. `NODE = mrca` marks the
positions at which the sampled haplotypes carry two bases.

## Method

- Ingroup: {n_haplotypes} haplotypes of 10 MSL individuals (Mende, Sierra
  Leone) from the high-coverage 1000 Genomes release (Byrska-Bishop et al.
  2022), inside the 1000 Genomes strict accessibility mask. Outside the mask,
  and in segments with fewer than {min_sample_bp} bp of aligned mask sequence,
  the GRCh38 base alone ({pct_reference} of positions). chrX uses 10 MSL
  females, and chrY one haplotype from each of 20 MSL males.
- Outgroups: chimpanzee, bonobo, gorilla, Sumatran and Bornean orangutans and
  siamang, from the T2T-apes Cactus alignment referenced to hg38
  (`8-t2t-apes-2023v2.hg38.maf.gz`; Yoo et al. 2025). A position is annotated
  where exactly one alignment block covers it and at least one outgroup is
  aligned.
- Model: HKY substitution model with the Roulette germline mutation map
  (Seplyarskiy et al. 2023) and the HapMap II recombination map. Local trees
  are inferred from the haplotypes along the genome and the posterior is
  averaged over an ensemble of sampled genealogies.
- Focal node: the haplotypes' MRCA where they carry two bases, the human-Pan
  ancestor elsewhere.

## Annotating a VCF

The following script writes the INFO fields `AA` (MAP base), `AA_prob` (its
posterior) and `AA_post` (posterior over A, C, G, T), which tools such as
sfsutils and fastDFE read. SNV records are annotated by position, so the VCF
must be on GRCh38.

```bash
{recipe}
```

The release workflow runs this script on the {check_chrom} 1000 Genomes VCF,
restricted to the sampled individuals, biallelic SNVs and the strict mask: it
annotates {check_annotated} of {check_records} records, with {check_mismatch}
differing from the table in `AA` and {check_ref_mismatch} in `REF`. The spectrum sfsutils then computes differs by at
most {check_diff} per polymorphic bin from the release's own.

## Validation

- {pct_confident} of the annotated positions have a MAP posterior of at least
  0.9. {pct_sample} are estimated from the sampled haplotypes.
- On the {n_both} autosomal positions that both annotate, the MAP base agrees
  with the Ensembl GRCh38 ancestral sequence (release 112) at {agree_all}: at
  {agree_poly} of the positions polymorphic in the sampled haplotypes and at
  {agree_cpg} of those in CpG context.
- At positions where Ensembl reports high confidence, the Ensembl alleles count
  {epo_highest_noncpg} (non-CpG) and {epo_highest_cpg} (CpG) more sites in the
  highest derived-allele class of the sampled haplotypes than the
  posterior-weighted release, and {epo_div_noncpg} and {epo_div_cpg} more
  divergence sites. These differences follow from the focal node, the CpG
  mutation rate and the posterior weighting, and are analysed in the
  accompanying manuscript.

## Known limitations

Measured on simulations matched to the data, in which the true ancestral
states are known:

- Counts of divergence sites (fixed derived in the sample) summed from the
  posteriors fall short of the truth by less than 0.4%.
- At CpG-like hypermutable sites, the posterior-weighted count of the highest
  derived-allele class exceeds the truth by about 18%, so this class is the
  least certain in CpG context.
- Outside the strict mask the estimates carry no information on human
  variation. Most population-genetic analyses exclude these regions.

Use the posteriors rather than the MAP base wherever the downstream analysis
allows it: spectrum counts summed from the posteriors are closer to the
truth than counts of MAP bases.

## Citation and licence

Please cite the Ancestree manuscript (in preparation) and the data sources
above. The data are released under CC BY 4.0.

Built from Ancestree commit {commit}.
