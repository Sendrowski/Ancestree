# Local-tree window-size + recombination-misspecification benchmark

One neutral msprime ARG (ingroup-only, 20 haplotypes, L=20,000,000 bp, mu=1.25e-08, true rec_rate=1e-08, Ne=30,000, JC69, seed=42): 1,090,338 sites, 83,067 true local trees.

`LocalTreeInference` is run per cell and scored against the msprime ancestral truth. Each cell shows **Brier / MAP / P(true)** (Brier lower = better). The three sweeps are independent 1-D slices through the same origin (window=8snp, r=r_true, mu=mu_true); the true-ARG ceiling scores the genuine simulated genealogy through `ARGBasedInference`.

## Window size x assumed recombination rate (mu well-specified)

| window (SNPs) | 0.1*r_true | r_true | 10*r_true | runtime |
| --- | --- | --- | --- | --- |
| 1 | 0.017 / 0.990 / 0.988 | 0.006 / 0.996 / 0.994 | 0.007 / 0.996 / 0.994 | 4.3m |
| 2 | 0.017 / 0.990 / 0.988 | 0.006 / 0.996 / 0.995 | 0.007 / 0.996 / 0.994 | 3.3m |
| 5 | 0.018 / 0.990 / 0.988 | 0.007 / 0.996 / 0.994 | 0.008 / 0.995 / 0.993 | 2.4m |
| 10 | 0.020 / 0.988 / 0.986 | 0.009 / 0.994 / 0.993 | 0.008 / 0.995 / 0.993 | 2.1m |
| 25 | 0.027 / 0.983 / 0.982 | 0.019 / 0.989 / 0.987 | 0.016 / 0.991 / 0.988 | 2.0m |
| 50 | 0.039 / 0.976 / 0.975 | 0.035 / 0.979 / 0.977 | 0.031 / 0.982 / 0.979 | 2.0m |
| 100 | 0.058 / 0.966 / 0.964 | 0.056 / 0.968 / 0.966 | 0.052 / 0.969 / 0.967 | 1.8m |
| 200 | 0.082 / 0.953 / 0.951 | 0.083 / 0.953 / 0.951 | 0.081 / 0.954 / 0.951 | 1.8m |
| 400 | 0.111 / 0.938 / 0.936 | 0.117 / 0.935 / 0.933 | 0.118 / 0.934 / 0.932 | 1.8m |
| 1000 | 0.155 / 0.915 / 0.914 | 0.160 / 0.912 / 0.911 | 0.162 / 0.912 / 0.910 | 1.9m |
| 2000 | 0.182 / 0.901 / 0.900 | 0.182 / 0.901 / 0.900 | 0.192 / 0.896 / 0.895 | 1.8m |
| **true ARG (ceiling)** | 0.003 / 0.998 / 0.997 | 0.003 / 0.998 / 0.997 | 0.003 / 0.998 / 0.997 | 46.3s |

## Assumed mutation rate (window=8 SNPs, r=r_true)

The inference's assumed `mu` is swept as a multiple of the true simulation mu; the true mu (and the simulated data) are unchanged. A misspecified mu rescales the inferred TMRCAs through both the emission rate and the time-grid calibration.

| assumed mu | 0.01*mu_true | 0.1*mu_true | mu_true | 10*mu_true | 100*mu_true | runtime |
| --- | --- | --- | --- | --- | --- | --- |
| Brier / MAP / P(true) | 0.009 / 0.995 / 0.993 | 0.008 / 0.995 / 0.993 | 0.008 / 0.995 / 0.993 | 0.019 / 0.988 / 0.987 | 0.037 / 0.978 / 0.976 | 3.5m |
| **true ARG (ceiling)** | 0.003 / 0.998 / 0.997 | 0.003 / 0.998 / 0.997 | 0.003 / 0.998 / 0.997 | 0.003 / 0.998 / 0.997 | 0.003 / 0.998 / 0.997 | 46.3s |

## Phasing switch-error rate (window=8 SNPs, r=r_true, mu=mu_true)

A switch-error process is injected into the ingroup genotypes fed to inference: consecutive haplotypes are paired into pseudo-diploids and a per-pair phase orientation flips with the given probability at each heterozygous site. The msprime ancestral truth (and ingroup allele frequencies) are unchanged. `0%` = perfectly phased; `1%` is the rate used in the main-text robustness section.

| switch rate | 0% | 5% | 10% | 20% | 50% | runtime |
| --- | --- | --- | --- | --- | --- | --- |
| Brier / MAP / P(true) | 0.008 / 0.995 / 0.993 | 0.010 / 0.994 / 0.992 | 0.012 / 0.993 / 0.991 | 0.017 / 0.989 / 0.988 | 0.033 / 0.978 / 0.978 | 3.8m |
| **true ARG (ceiling)** | 0.003 / 0.998 / 0.997 | 0.003 / 0.998 / 0.997 | 0.003 / 0.998 / 0.997 | 0.003 / 0.998 / 0.997 | 0.003 / 0.998 / 0.997 | 46.3s |
