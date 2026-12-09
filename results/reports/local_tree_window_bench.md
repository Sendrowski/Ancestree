# Local-tree window-size + recombination-misspecification benchmark

One neutral msprime ARG (ingroup-only, 20 haplotypes, L=100,000,000 bp, mu=1.25e-08, true rec_rate=1e-08, Ne=30,000, JC69, seed=42): 265,079 sites, 174,446 true local trees.

`LocalTreeInference` is run per cell and scored against the msprime ancestral truth. Each cell shows **Brier / MAP / P(true)** (Brier lower = better). The three sweeps are independent 1-D slices through the same origin (window=8snp, r=r_true, mu=mu_true); the true-ARG ceiling scores the genuine simulated genealogy through `ARGBasedInference`.

## Window size x assumed recombination rate (mu well-specified)

| window (SNPs) | 0.1*r_true | r_true | 10*r_true | runtime |
| --- | --- | --- | --- | --- |
| 1 | 0.209 / 0.844 / 0.809 | 0.212 / 0.843 / 0.774 | 0.253 / 0.830 / 0.713 | 32.0m |
| 2 | 0.210 / 0.844 / 0.809 | 0.212 / 0.843 / 0.781 | 0.242 / 0.830 / 0.742 | 19.4m |
| 5 | 0.215 / 0.843 / 0.812 | 0.217 / 0.841 / 0.796 | 0.231 / 0.833 / 0.782 | 8.1m |
| 10 | 0.224 / 0.842 / 0.815 | 0.224 / 0.841 / 0.812 | 0.227 / 0.838 / 0.808 | 8.9m |
| 25 | 0.244 / 0.837 / 0.818 | 0.244 / 0.838 / 0.820 | 0.244 / 0.838 / 0.819 | 6.7m |
| 50 | 0.264 / 0.833 / 0.818 | 0.265 / 0.834 / 0.821 | 0.264 / 0.834 / 0.821 | 7.1m |
| 100 | 0.285 / 0.828 / 0.817 | 0.287 / 0.829 / 0.819 | 0.287 / 0.828 / 0.819 | 6.6m |
| 200 | 0.306 / 0.822 / 0.814 | 0.309 / 0.823 / 0.815 | 0.310 / 0.822 / 0.815 | 6.3m |
| 400 | 0.325 / 0.817 / 0.810 | 0.328 / 0.817 / 0.811 | 0.328 / 0.817 / 0.812 | 6.3m |
| 1000 | 0.345 / 0.811 / 0.806 | 0.346 / 0.811 / 0.807 | 0.347 / 0.810 / 0.807 | 6.7m |
| 2000 | 0.356 / 0.807 / 0.803 | 0.356 / 0.807 / 0.805 | 0.357 / 0.808 / 0.805 | 6.9m |
| **true ARG (ceiling)** | 0.165 / 0.859 / 0.835 | 0.165 / 0.859 / 0.835 | 0.165 / 0.859 / 0.835 | 34.2s |

## Assumed mutation rate (window=8 SNPs, r=r_true)

The inference's assumed `mu` is swept as a multiple of the true simulation mu; the true mu (and the simulated data) are unchanged. A misspecified mu rescales the inferred TMRCAs through both the emission rate and the time-grid calibration.

| assumed mu | 0.01*mu_true | 0.1*mu_true | mu_true | 10*mu_true | 100*mu_true | runtime |
| --- | --- | --- | --- | --- | --- | --- |
| Brier / MAP / P(true) | 0.229 / 0.835 / 0.797 | 0.226 / 0.837 / 0.801 | 0.221 / 0.841 / 0.808 | 0.221 / 0.842 / 0.814 | 0.235 / 0.838 / 0.816 | 14.6m |
| **true ARG (ceiling)** | 0.165 / 0.859 / 0.835 | 0.165 / 0.859 / 0.835 | 0.165 / 0.859 / 0.835 | 0.165 / 0.859 / 0.835 | 0.165 / 0.859 / 0.835 | 34.2s |

## Phasing switch-error rate (window=8 SNPs, r=r_true, mu=mu_true)

A switch-error process is injected into the ingroup genotypes fed to inference: consecutive haplotypes are paired into pseudo-diploids and a per-pair phase orientation flips with the given probability at each heterozygous site. The msprime ancestral truth (and ingroup allele frequencies) are unchanged. `0%` = perfectly phased; `1%` is the rate used in the main-text robustness section.

| switch rate | 0% | 5% | 10% | 20% | 50% | runtime |
| --- | --- | --- | --- | --- | --- | --- |
| Brier / MAP / P(true) | 0.221 / 0.841 / 0.808 | 0.229 / 0.835 / 0.801 | 0.237 / 0.830 / 0.795 | 0.253 / 0.823 / 0.788 | 0.277 / 0.813 / 0.780 | 15.3m |
| **true ARG (ceiling)** | 0.165 / 0.859 / 0.835 | 0.165 / 0.859 / 0.835 | 0.165 / 0.859 / 0.835 | 0.165 / 0.859 / 0.835 | 0.165 / 0.859 / 0.835 | 34.2s |
