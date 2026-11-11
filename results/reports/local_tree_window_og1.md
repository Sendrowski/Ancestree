# Local-tree window-size + recombination-misspecification benchmark

One neutral msprime ARG (ingroup-only, 20 haplotypes, L=20,000,000 bp, mu=1.25e-08, true rec_rate=1e-08, Ne=30,000, JC69, seed=42): 1,153,635 sites, 164,621 true local trees.

`LocalTreeInference` is run per cell and scored against the msprime ancestral truth. Each cell shows **Brier / MAP / P(true)** (Brier lower = better). The three sweeps are independent 1-D slices through the same origin (window=8snp, r=r_true, mu=mu_true); the true-ARG ceiling scores the genuine simulated genealogy through `ARGBasedInference`.

## Window size x assumed recombination rate (mu well-specified)

| window (SNPs) | 0.1*r_true | r_true | 10*r_true | runtime |
| --- | --- | --- | --- | --- |
| 1 | 0.018 / 0.989 / 0.987 | 0.009 / 0.995 / 0.993 | 0.009 / 0.995 / 0.993 | 6.5m |
| 2 | 0.019 / 0.989 / 0.987 | 0.010 / 0.994 / 0.992 | 0.010 / 0.995 / 0.992 | 4.4m |
| 5 | 0.023 / 0.986 / 0.984 | 0.014 / 0.992 / 0.990 | 0.014 / 0.992 / 0.989 | 2.8m |
| 10 | 0.023 / 0.986 / 0.984 | 0.016 / 0.990 / 0.988 | 0.015 / 0.991 / 0.989 | 2.8m |
| 25 | 0.034 / 0.979 / 0.978 | 0.028 / 0.983 / 0.981 | 0.026 / 0.984 / 0.982 | 2.3m |
| 50 | 0.048 / 0.970 / 0.969 | 0.047 / 0.972 / 0.970 | 0.045 / 0.974 / 0.971 | 2.4m |
| 100 | 0.070 / 0.959 / 0.957 | 0.070 / 0.959 / 0.957 | 0.068 / 0.961 / 0.958 | 2.3m |
| 200 | 0.097 / 0.944 / 0.943 | 0.102 / 0.943 / 0.940 | 0.102 / 0.942 / 0.940 | 2.4m |
| 400 | 0.128 / 0.928 / 0.926 | 0.135 / 0.925 / 0.923 | 0.138 / 0.923 / 0.921 | 2.4m |
| 1000 | 0.167 / 0.908 / 0.907 | 0.173 / 0.905 / 0.904 | 0.178 / 0.903 / 0.901 | 2.5m |
| 2000 | 0.186 / 0.898 / 0.897 | 0.190 / 0.897 / 0.895 | 0.196 / 0.893 / 0.892 | 2.5m |
| **true ARG (ceiling)** | 0.005 / 0.997 / 0.995 | 0.005 / 0.997 / 0.995 | 0.005 / 0.997 / 0.995 | 1.0m |

## Assumed mutation rate (window=8 SNPs, r=r_true)

The inference's assumed `mu` is swept as a multiple of the true simulation mu; the true mu (and the simulated data) are unchanged. A misspecified mu rescales the inferred TMRCAs through both the emission rate and the time-grid calibration.

| assumed mu | 0.01*mu_true | 0.1*mu_true | mu_true | 10*mu_true | 100*mu_true | runtime |
| --- | --- | --- | --- | --- | --- | --- |
| Brier / MAP / P(true) | 0.014 / 0.992 / 0.989 | 0.013 / 0.992 / 0.990 | 0.014 / 0.992 / 0.989 | 0.022 / 0.986 / 0.985 | 0.038 / 0.978 / 0.975 | 4.7m |
| **true ARG (ceiling)** | 0.005 / 0.997 / 0.995 | 0.005 / 0.997 / 0.995 | 0.005 / 0.997 / 0.995 | 0.005 / 0.997 / 0.995 | 0.005 / 0.997 / 0.995 | 1.0m |

## Phasing switch-error rate (window=8 SNPs, r=r_true, mu=mu_true)

A switch-error process is injected into the ingroup genotypes fed to inference: consecutive haplotypes are paired into pseudo-diploids and a per-pair phase orientation flips with the given probability at each heterozygous site. The msprime ancestral truth (and ingroup allele frequencies) are unchanged. `0%` = perfectly phased; `1%` is the rate used in the main-text robustness section.

| switch rate | 0% | 5% | 10% | 20% | 50% | runtime |
| --- | --- | --- | --- | --- | --- | --- |
| Brier / MAP / P(true) | 0.014 / 0.992 / 0.989 | 0.016 / 0.990 / 0.988 | 0.019 / 0.989 / 0.986 | 0.025 / 0.984 / 0.982 | 0.040 / 0.973 / 0.973 | 4.8m |
| **true ARG (ceiling)** | 0.005 / 0.997 / 0.995 | 0.005 / 0.997 / 0.995 | 0.005 / 0.997 / 0.995 | 0.005 / 0.997 / 0.995 | 0.005 / 0.997 / 0.995 | 1.0m |
