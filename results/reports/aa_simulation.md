# Simulated ancestral-allele release: EPO vs T2T-apes outgroups

35 replicates of 2,000,000 bp, 20 ingroup haplotypes, one joint msprime genealogy per replicate carrying every outgroup of both alignments, so all scenarios share the truth. Release configuration: local-tree mode, 64-member ensemble, posterior at the ingroup MRCA at sample-polymorphic positions and at the ingroup-Pan MRCA (sample plus chimpanzee and bonobo) at sample-fixed positions (invariant positions via 16 representatives per pattern), one rate per site class (every 20th site 10x faster). EPO and EPO-subset outgroups carry the EPO gaps of the matched chr1 chunk; T2T outgroups carry the T2T-apes gaps at the same positions.

Counts are posterior-weighted sums. High-frequency: derived allele on 11-19 of 20 haplotypes at the ingroup MRCA; highest class: on 19 of 20; divergence: sites the 20 haplotypes have fixed for a base other than the ingroup-Pan MRCA base. Percent deviation = 100 x (estimate - truth) / truth (0 is best). Brier score per site = sum over the four bases of (posterior - true indicator)^2, mean over the stated number of sites (lower is better); polymorphic = two bases among the haplotypes, fixed = one. +- values are delete-one-replicate jackknife standard errors.

Positions: 70,000,000 in total; annotated per scenario EPO, 9 outgroups 69,995,941, EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) 69,949,985, T2T-apes, 6 outgroups 69,884,664.


## Against the truth, all positions annotated under all three scenarios

| scenario | rate class | positions | true high-frequency sites | high-frequency % deviation | true highest-class sites | highest-class % deviation | true divergence sites | divergence % deviation | mean Brier, polymorphic sites (n sites) | mean Brier, fixed sites (n sites) |
|---|---|---|---|---|---|---|---|---|---|---|
| EPO, 9 outgroups | normal-rate (non-CpG analogue) | 66,342,728 | 34,974 | -0.024 +- 0.065 | 3,085 | +1.235 +- 0.332 | 214,995 | -0.583 +- 0.060 | 0.004675 +- 0.000231 (199,341) | 0.000161 +- 0.000010 (66,143,250) |
| EPO, 9 outgroups | hypermutable (CpG analogue) | 3,492,012 | 18,399 | +1.892 +- 0.204 | 1,613 | +10.082 +- 1.254 | 107,932 | -1.720 +- 0.105 | 0.031605 +- 0.000634 (103,338) | 0.006049 +- 0.000118 (3,387,984) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | normal-rate (non-CpG analogue) | 66,342,728 | 34,974 | -0.094 +- 0.064 | 3,085 | +0.880 +- 0.327 | 214,995 | -0.578 +- 0.059 | 0.005100 +- 0.000256 (199,341) | 0.000186 +- 0.000011 (66,143,250) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | hypermutable (CpG analogue) | 3,492,012 | 18,399 | +1.808 +- 0.231 | 1,613 | +9.335 +- 1.187 | 107,932 | -0.622 +- 0.110 | 0.031745 +- 0.000657 (103,338) | 0.006221 +- 0.000128 (3,387,984) |
| T2T-apes, 6 outgroups | normal-rate (non-CpG analogue) | 66,342,728 | 34,974 | -0.051 +- 0.062 | 3,085 | +1.029 +- 0.352 | 214,995 | -0.578 +- 0.053 | 0.005170 +- 0.000255 (199,341) | 0.000148 +- 0.000020 (66,143,250) |
| T2T-apes, 6 outgroups | hypermutable (CpG analogue) | 3,492,012 | 18,399 | +1.749 +- 0.221 | 1,613 | +9.364 +- 1.190 | 107,932 | -0.592 +- 0.105 | 0.031830 +- 0.000612 (103,338) | 0.005800 +- 0.000207 (3,387,984) |

Paired differences between scenarios, common: count differences in percentage points of the true count (estimate A minus estimate B, divided by truth); Brier differences as mean Brier of A minus mean Brier of B over the same sites, with the relative change in percent.

| A minus B | rate class | high-frequency (points) | highest class (points) | divergence (points) | Brier polymorphic, A - B (relative %) | Brier fixed, A - B (relative %) |
|---|---|---|---|---|---|---|
| T2T-apes, 6 outgroups - EPO, 9 outgroups | normal-rate (non-CpG analogue) | -0.027 +- 0.031 | -0.206 +- 0.124 | +0.005 +- 0.053 | +4.94e-04 +- 1.2e-04 (+10.58%) | -1.31e-05 +- 1.8e-05 (-8.13%) |
| T2T-apes, 6 outgroups - EPO, 9 outgroups | hypermutable (CpG analogue) | -0.143 +- 0.077 | -0.718 +- 0.427 | +1.127 +- 0.045 | +2.25e-04 +- 3.3e-04 (+0.71%) | -2.48e-04 +- 1.8e-04 (-4.10%) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) - EPO, 9 outgroups | normal-rate (non-CpG analogue) | -0.070 +- 0.027 | -0.355 +- 0.124 | +0.004 +- 0.026 | +4.25e-04 +- 1.8e-04 (+9.09%) | +2.56e-05 +- 1.4e-06 (+15.90%) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) - EPO, 9 outgroups | hypermutable (CpG analogue) | -0.085 +- 0.072 | -0.747 +- 0.317 | +1.098 +- 0.027 | +1.40e-04 +- 1.7e-04 (+0.44%) | +1.72e-04 +- 1.9e-05 (+2.85%) |
| T2T-apes, 6 outgroups - EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | normal-rate (non-CpG analogue) | +0.043 +- 0.035 | +0.149 +- 0.136 | +0.001 +- 0.042 | +6.95e-05 +- 1.8e-04 (+1.36%) | -3.86e-05 +- 1.9e-05 (-20.73%) |
| T2T-apes, 6 outgroups - EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | hypermutable (CpG analogue) | -0.059 +- 0.092 | +0.029 +- 0.378 | +0.030 +- 0.043 | +8.49e-05 +- 3.4e-04 (+0.27%) | -4.20e-04 +- 1.8e-04 (-6.76%) |

## Against the truth, positions that are rows of the EPO scenario (sample or an aligned EPO outgroup carries a second base), the analogue of the chr1 comparison

| scenario | rate class | positions | true high-frequency sites | high-frequency % deviation | true highest-class sites | highest-class % deviation | true divergence sites | divergence % deviation | mean Brier, polymorphic sites (n sites) | mean Brier, fixed sites (n sites) |
|---|---|---|---|---|---|---|---|---|---|---|
| EPO, 9 outgroups | normal-rate (non-CpG analogue) | 11,475,923 | 34,974 | -0.024 +- 0.065 | 3,085 | +1.235 +- 0.332 | 214,977 | -0.581 +- 0.060 | 0.004675 +- 0.000231 (199,341) | 0.000939 +- 0.000066 (11,276,445) |
| EPO, 9 outgroups | hypermutable (CpG analogue) | 2,550,718 | 18,399 | +1.892 +- 0.204 | 1,613 | +10.082 +- 1.254 | 107,862 | -1.705 +- 0.106 | 0.031605 +- 0.000634 (103,338) | 0.008318 +- 0.000195 (2,446,690) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | normal-rate (non-CpG analogue) | 11,475,923 | 34,974 | -0.094 +- 0.064 | 3,085 | +0.880 +- 0.327 | 214,977 | -0.576 +- 0.059 | 0.005100 +- 0.000256 (199,341) | 0.001089 +- 0.000071 (11,276,445) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | hypermutable (CpG analogue) | 2,550,718 | 18,399 | +1.808 +- 0.231 | 1,613 | +9.335 +- 1.187 | 107,862 | -0.607 +- 0.110 | 0.031745 +- 0.000657 (103,338) | 0.008557 +- 0.000212 (2,446,690) |
| T2T-apes, 6 outgroups | normal-rate (non-CpG analogue) | 11,475,923 | 34,974 | -0.051 +- 0.062 | 3,085 | +1.029 +- 0.352 | 214,977 | -0.695 +- 0.074 | 0.005170 +- 0.000255 (199,341) | 0.000856 +- 0.000118 (11,276,445) |
| T2T-apes, 6 outgroups | hypermutable (CpG analogue) | 2,550,718 | 18,399 | +1.749 +- 0.221 | 1,613 | +9.364 +- 1.190 | 107,862 | -0.694 +- 0.114 | 0.031830 +- 0.000612 (103,338) | 0.007969 +- 0.000296 (2,446,690) |

Paired differences between scenarios, epo_rows: count differences in percentage points of the true count (estimate A minus estimate B, divided by truth); Brier differences as mean Brier of A minus mean Brier of B over the same sites, with the relative change in percent.

| A minus B | rate class | high-frequency (points) | highest class (points) | divergence (points) | Brier polymorphic, A - B (relative %) | Brier fixed, A - B (relative %) |
|---|---|---|---|---|---|---|
| T2T-apes, 6 outgroups - EPO, 9 outgroups | normal-rate (non-CpG analogue) | -0.027 +- 0.031 | -0.206 +- 0.124 | -0.114 +- 0.070 | +4.94e-04 +- 1.2e-04 (+10.58%) | -8.32e-05 +- 1.1e-04 (-8.86%) |
| T2T-apes, 6 outgroups - EPO, 9 outgroups | hypermutable (CpG analogue) | -0.143 +- 0.077 | -0.718 +- 0.427 | +1.011 +- 0.064 | +2.25e-04 +- 3.3e-04 (+0.71%) | -3.49e-04 +- 2.5e-04 (-4.20%) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) - EPO, 9 outgroups | normal-rate (non-CpG analogue) | -0.070 +- 0.027 | -0.355 +- 0.124 | +0.005 +- 0.026 | +4.25e-04 +- 1.8e-04 (+9.09%) | +1.50e-04 +- 9.0e-06 (+15.96%) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) - EPO, 9 outgroups | hypermutable (CpG analogue) | -0.085 +- 0.072 | -0.747 +- 0.317 | +1.098 +- 0.027 | +1.40e-04 +- 1.7e-04 (+0.44%) | +2.39e-04 +- 2.7e-05 (+2.87%) |
| T2T-apes, 6 outgroups - EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | normal-rate (non-CpG analogue) | +0.043 +- 0.035 | +0.149 +- 0.136 | -0.119 +- 0.071 | +6.95e-05 +- 1.8e-04 (+1.36%) | -2.33e-04 +- 1.1e-04 (-21.40%) |
| T2T-apes, 6 outgroups - EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | hypermutable (CpG analogue) | -0.059 +- 0.092 | +0.029 +- 0.378 | -0.088 +- 0.064 | +8.49e-05 +- 3.4e-04 (+0.27%) | -5.88e-04 +- 2.5e-04 (-6.87%) |

## T2T estimate vs EPO estimate over the EPO rows, simulation and chr1 data

100 x (T2T estimate - EPO estimate) / EPO estimate. Simulation: positions that are rows of the EPO scenario. chr1 data: release posteriors over the 32,533,379 EPO-panel rows of MSL chr1 annotated under both alignments (results/reports/aa_pilot.json); normal-rate corresponds to non-CpG and hypermutable to CpG.

| rate class | high-frequency, simulation | high-frequency, chr1 | highest class, simulation | highest class, chr1 | divergence, simulation | divergence, chr1 |
|---|---|---|---|---|---|---|
| normal-rate (non-CpG analogue) | -0.027 +- 0.031 | -0.522 | -0.204 +- 0.122 | -2.484 | -0.115 +- 0.071 | -3.721 |
| hypermutable (CpG analogue) | -0.141 +- 0.075 | -1.227 | -0.652 +- 0.385 | -3.438 | +1.028 +- 0.065 | -1.514 |

## Wall time per shard (minutes)

| scenario | run | mean | slowest |
|---|---|---|---|
| EPO, 9 outgroups | mrca | 2.27 | 2.60 |
| EPO, 9 outgroups | pan | 2.28 | 2.70 |
| EPO, 9 outgroups | patterns | 2.30 | 2.62 |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | mrca | 0.59 | 0.80 |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | pan | 0.62 | 1.07 |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | patterns | 0.60 | 0.64 |
| T2T-apes, 6 outgroups | mrca | 0.66 | 0.72 |
| T2T-apes, 6 outgroups | pan | 0.66 | 1.12 |
| T2T-apes, 6 outgroups | patterns | 0.70 | 1.33 |
