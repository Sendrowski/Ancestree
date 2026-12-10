# Human ancestral alleles, GRCh38, from T2T ape genomes

Posterior probabilities of the ancestral base at {n_annotated} positions of the
human reference genome GRCh38 (chr1-22, chrX, chrY), inferred with
[Ancestree](https://github.com/Sendrowski/Ancestree).

## Method

Ancestree places the human samples (the ingroup) and the outgroups on a local
genealogy at every position and computes the posterior probability of each
base at a chosen ancestral node, the focal node.

- Ingroup. Inside the 1000 Genomes strict accessibility mask, where short-read
  genotypes are reliable, the ingroup is {n_haplotypes} haplotypes from the
  MSL population (Mende in Sierra Leone) of the high-coverage 1000 Genomes
  release (Byrska-Bishop et al. 2022): 10 individuals on the autosomes and
  chrX, and one haplotype from each of 20 males on chrY. Outside the mask the
  ingroup is the GRCh38 base alone ({pct_reference} of positions).
- Outgroups. Chimpanzee, bonobo, gorilla, Sumatran and Bornean orangutans and
  siamang, read from the T2T-apes Cactus alignment referenced to hg38
  (`8-t2t-apes-2023v2.hg38.maf.gz`; Yoo et al. 2025). A position is annotated
  where exactly one alignment block covers it and at least one outgroup is
  aligned. The chrY pseudoautosomal regions are left unannotated, since chrX
  carries them.
- Focal node. The most recent common ancestor (MRCA) of the haplotypes where
  they carry two bases, and the common ancestor of humans and the Pan species
  elsewhere.
- Model. The HKY substitution model, with mutation rates from the Roulette
  germline mutation map (Seplyarskiy et al. 2023) on the autosomes. On chrX and
  chrY, sites in CpG context mutate {cpg_rate_ratio} times faster than other
  sites. Recombination follows the HapMap II map, with a constant 1e-8 per bp
  where the map has no data and a near-zero rate on chrY. Local genealogies are
  inferred from the haplotypes, and the posterior is averaged over
  {n_ensemble} sampled genealogies.
- Segments. Each chromosome is inferred in segments of 6.25 Mb. A segment with
  fewer than {min_sample_bp} bp of aligned sequence inside the mask uses the
  GRCh38 base alone throughout.

## Files

All coordinates are 1-based GRCh38, and chromosome names follow the 1000
Genomes VCFs (`chr1`, ..., `chrX`, `chrY`). For each chromosome:

- `<chrom>.aa.tsv.gz`, bgzipped with tabix index `<chrom>.aa.tsv.gz.tbi`, one
  row per annotated position (columns below).
- `<chrom>.aa.fa.gz`, the ancestral sequence in the convention of the Ensembl
  ancestral-allele files. Each position holds the most probable base, the
  maximum a posteriori (MAP) base, in upper case where its posterior is at
  least {min_confidence} and in lower case below. `N` marks positions without
  an estimate.

`MD5SUMS` lists the checksums and `provenance.tar.gz` holds the workflow,
scripts and environment specifications of the commit the release was built
from.

| column | content |
|---|---|
| `#CHROM` | chromosome |
| `POS` | position |
| `REF` | GRCh38 base |
| `AA` | MAP ancestral base |
| `P_A`, `P_C`, `P_G`, `P_T` | posterior probability that each base is ancestral |
| `NODE` | focal node: `mrca` (the haplotypes carry two bases) or `pan` |
| `INGROUP` | `msl` (the haplotypes) or `ref` (the GRCh38 base alone) |
| `CPG` | `1` where the reference or an aligned outgroup has a CpG at the position |
| `N_OUT` | number of aligned outgroups |

`INGROUP = ref` always comes with `NODE = pan`.

## Annotating a VCF

The script below adds the INFO fields `AA` (MAP base), `AA_prob` (its
posterior) and `AA_post` (posterior over A, C, G, T) to a GRCh38 VCF, the
fields that sfsutils and fastDFE read. It annotates SNV records by position
and passes every other record through unannotated.

```bash
{recipe}
```

The release workflow tests the script on the {check_chrom} 1000 Genomes VCF,
restricted to the sampled individuals. It returns all {check_records} records
and annotates {check_annotated} of the {check_snv} SNV records, of which
{check_mismatch} differ from the table in `AA` and {check_ref_mismatch} in `REF`. The
site frequency spectrum sfsutils computes from the annotated biallelic SNVs in
the strict mask agrees with the release's own to within {check_diff} in every
polymorphic class.

## Validation

{pct_confident} of the annotated positions have a MAP posterior of at least
0.9, and {pct_sample} are estimated from the haplotypes.

The comparison with the Ensembl GRCh38 ancestral sequence (release 112) covers
the {n_both} autosomal positions that both annotate. The MAP base agrees with
Ensembl's at {agree_all} of them, at {agree_poly} of the positions where the
haplotypes carry two bases and at {agree_cpg} of the positions in CpG context.

Each position falls into a class by the number of the {n_haplotypes}
haplotypes that carry the derived (non-ancestral) base. The release spreads a
position over these classes by its posterior probabilities, while Ensembl
assigns it to one class. At positions where Ensembl reports high confidence,
Ensembl places more sites in the class with one ancestral haplotype, the
highest derived class: {epo_highest_noncpg} outside CpG context and
{epo_highest_cpg} within it. It places {epo_div_noncpg} and {epo_div_cpg} more
in the class in which every haplotype carries the derived base, the divergence
sites. The accompanying manuscript traces these differences to the focal node,
the CpG mutation rate and the posterior weighting, and, at divergence sites,
partly to the alignment. Along chr1, the windows in which the chimpanzee bases
of EPO and T2T-apes differ at more than {chimp_threshold} of positions hold
{chimp_excess_share} of the excess EPO divergence.

## Known limitations

A simulation matched to the release, with the same outgroups and known
ancestral states, gives the following deviations of the posterior-weighted
counts from the truth:

| class | sites of normal mutation rate | CpG-like hypermutable sites |
|---|---|---|
| highest derived class | {sim_highest_normal} | {sim_highest_hypermutable} |
| divergence sites | {sim_div_normal} | {sim_div_hypermutable} |

The highest derived class at CpG sites is the least reliable. In the
simulation, counts of MAP bases come closer to the truth there
({sim_highest_hypermutable_map}), while the posterior-weighted counts do better
in the other three classes, so the posteriors are preferable wherever the
downstream analysis allows.
Outside the strict mask the estimates say nothing about human variation, and
most population-genetic analyses exclude these regions.

## Citation and licence

Please cite the Ancestree manuscript (in preparation) and the data sources
above. The data are released under CC BY 4.0.

Built with Ancestree {version}, commit {commit}.
