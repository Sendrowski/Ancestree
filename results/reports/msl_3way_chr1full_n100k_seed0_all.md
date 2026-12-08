# B13 MSL real-data 3-way comparison

MSL chr1 SNPs in the population VCF: **1,140,085**

All pairwise comparisons below are restricted to positions called by Ancestree-VCF, so each method is evaluated on the same site set and the three pairwise numbers are directly comparable.

## Sites called per method

| Method | Full call set | Restricted to Ancestree-VCF positions | Full coverage (% of MSL SNPs) |
|---|---:|---:|---:|
| ancestree_vcf | 1,140,085 | 1,140,085 | 100.00% |
| polarbear | 687,338 | 687,338 | 60.29% |
| estsfs | 985,038 | 985,038 | 86.40% |

**Ancestree-VCF calls 63,111 sites that NEITHER PolarBEAR nor est-sfs call** (5.5% of Ancestree's set). These are ingroup-polymorphic MSL SNPs that PolarBEAR's parsimony filter and est-sfs's biallelic / data-format filters exclude from their headline call sets.

## Pairwise agreement (on the restricted overlap)

| A | B | Overlap | Hard agree | Hard rate | Soft (mean P(B's MAP) under A's posterior) |
|---|---|---:|---:|---:|---:|
| ancestree_vcf | polarbear | 687,338 | 665,925 | 0.9688 | 0.9606 |
| ancestree_vcf | estsfs | 985,038 | 977,430 | 0.9923 | 0.9793 |
| polarbear | estsfs | 595,402 | 571,551 | 0.9599 | — |

## 3-way overlap: 595,402 sites

All three methods agree on **571,456** / 595,402 = **95.98%**

## Per-region agreement

### exon (49,367 SNPs)

| A | B | Overlap | Agree | Rate |
|---|---|---:|---:|---:|
| ancestree_vcf | polarbear | 30,103 | 29,302 | 0.9734 |
| ancestree_vcf | estsfs | 44,523 | 44,165 | 0.9920 |
| polarbear | estsfs | 27,253 | 26,293 | 0.9648 |

### UTR_3 (14,389 SNPs)

| A | B | Overlap | Agree | Rate |
|---|---|---:|---:|---:|
| ancestree_vcf | polarbear | 8,659 | 8,425 | 0.9730 |
| ancestree_vcf | estsfs | 13,233 | 13,136 | 0.9927 |
| polarbear | estsfs | 8,006 | 7,725 | 0.9649 |

### UTR_5 (2,231 SNPs)

| A | B | Overlap | Agree | Rate |
|---|---|---:|---:|---:|
| ancestree_vcf | polarbear | 1,309 | 1,284 | 0.9809 |
| ancestree_vcf | estsfs | 2,048 | 2,034 | 0.9932 |
| polarbear | estsfs | 1,213 | 1,182 | 0.9744 |

### intron (641,329 SNPs)

| A | B | Overlap | Agree | Rate |
|---|---|---:|---:|---:|
| ancestree_vcf | polarbear | 388,777 | 376,954 | 0.9696 |
| ancestree_vcf | estsfs | 566,583 | 562,123 | 0.9921 |
| polarbear | estsfs | 344,022 | 330,515 | 0.9607 |

### intergenic (432,769 SNPs)

| A | B | Overlap | Agree | Rate |
|---|---|---:|---:|---:|
| ancestree_vcf | polarbear | 258,490 | 249,960 | 0.9670 |
| ancestree_vcf | estsfs | 358,651 | 355,972 | 0.9925 |
| polarbear | estsfs | 214,908 | 205,836 | 0.9578 |

### synonymous (3,002 SNPs)

| A | B | Overlap | Agree | Rate |
|---|---|---:|---:|---:|
| ancestree_vcf | polarbear | 1,787 | 1,732 | 0.9692 |
| ancestree_vcf | estsfs | 2,870 | 2,835 | 0.9878 |
| polarbear | estsfs | 1,714 | 1,640 | 0.9568 |

### non_synonymous (6,833 SNPs)

| A | B | Overlap | Agree | Rate |
|---|---|---:|---:|---:|
| ancestree_vcf | polarbear | 4,547 | 4,485 | 0.9864 |
| ancestree_vcf | estsfs | 6,430 | 6,396 | 0.9947 |
| polarbear | estsfs | 4,288 | 4,210 | 0.9818 |

