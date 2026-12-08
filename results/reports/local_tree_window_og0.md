# Local-tree window-size + recombination-misspecification benchmark

One neutral msprime ARG (ingroup-only, 20 haplotypes, L=20,000,000 bp, mu=1.25e-08, true rec_rate=1e-08, Ne=30,000, JC69, seed=42): 1,090,338 sites, 83,067 true local trees.

`LocalTreeInference` is run per cell and scored against the msprime ancestral truth. Each cell shows **Brier / MAP / P(true)** (Brier lower = better). The three sweeps are independent 1-D slices through the same origin (window=8snp, r=r_true, mu=mu_true); the true-ARG ceiling scores the genuine simulated genealogy through `ARGBasedInference`.

## Window size x assumed recombination rate (mu well-specified)

| window (SNPs) | 0.1*r_true | r_true | 10*r_true | runtime |
| --- | --- | --- | --- | --- |
| 1 | 0.212 / 0.841 / 0.807 | 0.214 / 0.839 / 0.774 | 0.256 / 0.826 / 0.712 | 1.8m |
| 2 | 0.213 / 0.841 / 0.808 | 0.215 / 0.839 / 0.780 | 0.245 / 0.826 / 0.741 | 1.5m |
| 5 | 0.218 / 0.840 / 0.810 | 0.220 / 0.837 / 0.795 | 0.233 / 0.830 / 0.781 | 1.2m |
| 10 | 0.227 / 0.838 / 0.813 | 0.227 / 0.837 / 0.809 | 0.230 / 0.836 / 0.806 | 1.4m |
| 25 | 0.250 / 0.834 / 0.815 | 0.249 / 0.836 / 0.817 | 0.249 / 0.835 / 0.816 | 1.2m |
| 50 | 0.265 / 0.832 / 0.818 | 0.265 / 0.834 / 0.820 | 0.265 / 0.833 / 0.820 | 1.2m |
| 100 | 0.286 / 0.826 / 0.816 | 0.287 / 0.827 / 0.818 | 0.288 / 0.827 / 0.818 | 1.3m |
| 200 | 0.307 / 0.822 / 0.814 | 0.310 / 0.822 / 0.815 | 0.310 / 0.821 / 0.815 | 1.2m |
| 400 | 0.324 / 0.818 / 0.811 | 0.326 / 0.818 / 0.812 | 0.327 / 0.818 / 0.812 | 1.1m |
| 1000 | 0.342 / 0.811 / 0.806 | 0.342 / 0.812 / 0.808 | 0.341 / 0.813 / 0.809 | 1.2m |
| 2000 | 0.350 / 0.808 / 0.805 | 0.349 / 0.811 / 0.807 | 0.350 / 0.810 / 0.807 | 1.3m |
| **true ARG (ceiling)** | 0.166 / 0.856 / 0.834 | 0.166 / 0.856 / 0.834 | 0.166 / 0.856 / 0.834 | 40.2s |

## Assumed mutation rate (window=8 SNPs, r=r_true)

The inference's assumed `mu` is swept as a multiple of the true simulation mu; the true mu (and the simulated data) are unchanged. A misspecified mu rescales the inferred TMRCAs through both the emission rate and the time-grid calibration.

| assumed mu | 0.01*mu_true | 0.1*mu_true | mu_true | 10*mu_true | 100*mu_true | runtime |
| --- | --- | --- | --- | --- | --- | --- |
| Brier / MAP / P(true) | 0.230 / 0.833 / 0.796 | 0.228 / 0.835 / 0.801 | 0.223 / 0.838 / 0.806 | 0.224 / 0.839 / 0.813 | 0.237 / 0.836 / 0.815 | 2.2m |
| **true ARG (ceiling)** | 0.166 / 0.856 / 0.834 | 0.166 / 0.856 / 0.834 | 0.166 / 0.856 / 0.834 | 0.166 / 0.856 / 0.834 | 0.166 / 0.856 / 0.834 | 40.2s |

## Phasing switch-error rate (window=8 SNPs, r=r_true, mu=mu_true)

A switch-error process is injected into the ingroup genotypes fed to inference: consecutive haplotypes are paired into pseudo-diploids and a per-pair phase orientation flips with the given probability at each heterozygous site. The msprime ancestral truth (and ingroup allele frequencies) are unchanged. `0%` = perfectly phased; `1%` is the rate used in the main-text robustness section.

| switch rate | 0% | 5% | 10% | 20% | 50% | runtime |
| --- | --- | --- | --- | --- | --- | --- |
| Brier / MAP / P(true) | 0.223 / 0.838 / 0.806 | 0.232 / 0.831 / 0.799 | 0.242 / 0.826 / 0.794 | 0.256 / 0.820 / 0.787 | 0.281 / 0.810 / 0.778 | 2.3m |
| **true ARG (ceiling)** | 0.166 / 0.856 / 0.834 | 0.166 / 0.856 / 0.834 | 0.166 / 0.856 / 0.834 | 0.166 / 0.856 / 0.834 | 0.166 / 0.856 / 0.834 | 40.2s |
