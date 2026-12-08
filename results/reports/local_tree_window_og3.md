# Local-tree window-size + recombination-misspecification benchmark

One neutral msprime ARG (ingroup-only, 20 haplotypes, L=20,000,000 bp, mu=1.25e-08, true rec_rate=1e-08, Ne=30,000, JC69, seed=42): 1,090,338 sites, 83,067 true local trees.

`LocalTreeInference` is run per cell and scored against the msprime ancestral truth. Each cell shows **Brier / MAP / P(true)** (Brier lower = better). The three sweeps are independent 1-D slices through the same origin (window=8snp, r=r_true, mu=mu_true); the true-ARG ceiling scores the genuine simulated genealogy through `ARGBasedInference`.

## Window size x assumed recombination rate (mu well-specified)

| window (SNPs) | 0.1*r_true | r_true | 10*r_true | runtime |
| --- | --- | --- | --- | --- |
| 1 | 0.013 / 0.992 / 0.991 | 0.004 / 0.997 / 0.996 | 0.005 / 0.997 / 0.996 | 22.9m |
| 2 | 0.013 / 0.992 / 0.991 | 0.004 / 0.998 / 0.996 | 0.004 / 0.997 / 0.996 | 14.1m |
| 5 | 0.013 / 0.992 / 0.991 | 0.004 / 0.998 / 0.996 | 0.004 / 0.997 / 0.996 | 7.9m |
| 10 | 0.014 / 0.992 / 0.991 | 0.004 / 0.997 / 0.996 | 0.004 / 0.997 / 0.996 | 7.7m |
| 25 | 0.014 / 0.991 / 0.990 | 0.005 / 0.997 / 0.996 | 0.005 / 0.997 / 0.996 | 6.1m |
| 50 | 0.016 / 0.990 / 0.989 | 0.007 / 0.996 / 0.994 | 0.006 / 0.997 / 0.995 | 6.0m |
| 100 | 0.019 / 0.988 / 0.987 | 0.012 / 0.993 / 0.992 | 0.009 / 0.994 / 0.993 | 6.1m |
| 200 | 0.028 / 0.982 / 0.981 | 0.023 / 0.986 / 0.985 | 0.019 / 0.989 / 0.987 | 6.3m |
| 400 | 0.041 / 0.974 / 0.974 | 0.039 / 0.976 / 0.975 | 0.039 / 0.977 / 0.975 | 5.9m |
| 1000 | 0.071 / 0.959 / 0.958 | 0.072 / 0.958 / 0.957 | 0.075 / 0.957 / 0.955 | 5.7m |
| 2000 | 0.099 / 0.944 / 0.943 | 0.102 / 0.942 / 0.941 | 0.111 / 0.937 / 0.936 | 6.6m |
| **true ARG (ceiling)** | 0.002 / 0.999 / 0.998 | 0.002 / 0.999 / 0.998 | 0.002 / 0.999 / 0.998 | 56.6s |

## Assumed mutation rate (window=8 SNPs, r=r_true)

The inference's assumed `mu` is swept as a multiple of the true simulation mu; the true mu (and the simulated data) are unchanged. A misspecified mu rescales the inferred TMRCAs through both the emission rate and the time-grid calibration.

| assumed mu | 0.01*mu_true | 0.1*mu_true | mu_true | 10*mu_true | 100*mu_true | runtime |
| --- | --- | --- | --- | --- | --- | --- |
| Brier / MAP / P(true) | 0.004 / 0.997 / 0.996 | 0.004 / 0.997 / 0.996 | 0.004 / 0.997 / 0.996 | 0.013 / 0.992 / 0.991 | 0.029 / 0.983 / 0.981 | 14.2m |
| **true ARG (ceiling)** | 0.002 / 0.999 / 0.998 | 0.002 / 0.999 / 0.998 | 0.002 / 0.999 / 0.998 | 0.002 / 0.999 / 0.998 | 0.002 / 0.999 / 0.998 | 56.6s |

## Phasing switch-error rate (window=8 SNPs, r=r_true, mu=mu_true)

A switch-error process is injected into the ingroup genotypes fed to inference: consecutive haplotypes are paired into pseudo-diploids and a per-pair phase orientation flips with the given probability at each heterozygous site. The msprime ancestral truth (and ingroup allele frequencies) are unchanged. `0%` = perfectly phased; `1%` is the rate used in the main-text robustness section.

| switch rate | 0% | 5% | 10% | 20% | 50% | runtime |
| --- | --- | --- | --- | --- | --- | --- |
| Brier / MAP / P(true) | 0.004 / 0.997 / 0.996 | 0.005 / 0.997 / 0.996 | 0.006 / 0.997 / 0.995 | 0.008 / 0.995 / 0.994 | 0.014 / 0.990 / 0.989 | 13.8m |
| **true ARG (ceiling)** | 0.002 / 0.999 / 0.998 | 0.002 / 0.999 / 0.998 | 0.002 / 0.999 / 0.998 | 0.002 / 0.999 / 0.998 | 0.002 / 0.999 / 0.998 | 56.6s |
