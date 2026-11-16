# Simulated ancestral-allele release: EPO vs T2T-apes outgroups

35 replicates of 2,000,000 bp, 20 ingroup haplotypes, one joint msprime genealogy per replicate carrying every outgroup of both alignments, so all scenarios share the truth. Release configuration: local-tree mode, 64-member ensemble, 10 Mb chunks, posterior at the ingroup MRCA at sample-polymorphic positions and at the ingroup-Pan MRCA (sample plus chimpanzee and bonobo) at sample-fixed positions (invariant positions via 16 representatives per pattern), one rate per site class (every 20th site 10x faster). EPO and EPO-subset outgroups carry the EPO gaps of the matched chr1 chunk; T2T outgroups carry the T2T-apes gaps at the same positions.

Counts are posterior-weighted sums. High-frequency: derived allele on 11-19 of 20 haplotypes at the ingroup MRCA; highest class: on 19 of 20; divergence: sites the 20 haplotypes have fixed for a base other than the ingroup-Pan MRCA base. Percent deviation = 100 x (estimate - truth) / truth (0 is best). Brier score per site = sum over the four bases of (posterior - true indicator)^2, mean over the stated number of sites (lower is better); polymorphic = two bases among the haplotypes, fixed = one. +- values are delete-one-replicate jackknife standard errors.

Positions: 70,000,000 in total; annotated per scenario EPO, 9 outgroups 69,995,941, EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) 69,949,934, T2T-apes, 6 outgroups 69,884,619.


## Against the truth, all positions annotated under all three scenarios

| scenario | rate class | positions | true high-frequency sites | high-frequency % deviation | true highest-class sites | highest-class % deviation | true divergence sites | divergence % deviation | mean Brier, polymorphic sites (n sites) | mean Brier, fixed sites (n sites) |
|---|---|---|---|---|---|---|---|---|---|---|
| EPO, 9 outgroups | normal-rate (non-CpG analogue) | 66,342,669 | 34,783 | +0.125 +- 0.077 | 2,906 | +1.487 +- 0.392 | 391,015 | -0.429 +- 0.030 | 0.007177 +- 0.000232 (199,346) | 0.000255 +- 0.000015 (66,143,188) |
| EPO, 9 outgroups | hypermutable (CpG analogue) | 3,491,975 | 18,240 | +3.299 +- 0.318 | 1,554 | +17.291 +- 1.386 | 193,203 | -1.447 +- 0.059 | 0.048237 +- 0.000479 (103,083) | 0.012057 +- 0.000194 (3,388,202) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | normal-rate (non-CpG analogue) | 66,342,669 | 34,783 | -0.007 +- 0.079 | 2,906 | +0.976 +- 0.384 | 391,015 | -0.285 +- 0.028 | 0.007489 +- 0.000248 (199,346) | 0.000272 +- 0.000016 (66,143,188) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | hypermutable (CpG analogue) | 3,491,975 | 18,240 | +2.744 +- 0.311 | 1,554 | +15.259 +- 1.246 | 193,203 | -0.474 +- 0.062 | 0.048262 +- 0.000498 (103,083) | 0.012438 +- 0.000212 (3,388,202) |
| T2T-apes, 6 outgroups | normal-rate (non-CpG analogue) | 66,342,669 | 34,783 | -0.023 +- 0.095 | 2,906 | +0.947 +- 0.447 | 391,015 | -0.304 +- 0.027 | 0.007507 +- 0.000266 (199,346) | 0.000215 +- 0.000032 (66,143,188) |
| T2T-apes, 6 outgroups | hypermutable (CpG analogue) | 3,491,975 | 18,240 | +2.867 +- 0.300 | 1,554 | +15.322 +- 1.370 | 193,203 | -0.464 +- 0.047 | 0.047833 +- 0.000573 (103,083) | 0.011687 +- 0.000357 (3,388,202) |

Paired differences between scenarios, common: count differences in percentage points of the true count (estimate A minus estimate B, divided by truth); Brier differences as mean Brier of A minus mean Brier of B over the same sites, with the relative change in percent.

| A minus B | rate class | high-frequency (points) | highest class (points) | divergence (points) | Brier polymorphic, A - B (relative %) | Brier fixed, A - B (relative %) |
|---|---|---|---|---|---|---|
| T2T-apes, 6 outgroups - EPO, 9 outgroups | normal-rate (non-CpG analogue) | -0.148 +- 0.038 | -0.540 +- 0.182 | +0.124 +- 0.026 | +3.30e-04 +- 1.2e-04 (+4.59%) | -3.97e-05 +- 3.0e-05 (-15.57%) |
| T2T-apes, 6 outgroups - EPO, 9 outgroups | hypermutable (CpG analogue) | -0.432 +- 0.071 | -1.969 +- 0.558 | +0.983 +- 0.035 | -4.04e-04 +- 4.0e-04 (-0.84%) | -3.70e-04 +- 3.0e-04 (-3.07%) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) - EPO, 9 outgroups | normal-rate (non-CpG analogue) | -0.132 +- 0.037 | -0.511 +- 0.177 | +0.144 +- 0.012 | +3.12e-04 +- 1.4e-04 (+4.34%) | +1.69e-05 +- 2.6e-06 (+6.63%) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) - EPO, 9 outgroups | hypermutable (CpG analogue) | -0.556 +- 0.096 | -2.032 +- 0.485 | +0.974 +- 0.021 | +2.53e-05 +- 2.0e-04 (+0.05%) | +3.81e-04 +- 3.3e-05 (+3.16%) |
| T2T-apes, 6 outgroups - EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | normal-rate (non-CpG analogue) | -0.016 +- 0.043 | -0.029 +- 0.165 | -0.020 +- 0.023 | +1.80e-05 +- 1.5e-04 (+0.24%) | -5.66e-05 +- 3.1e-05 (-20.81%) |
| T2T-apes, 6 outgroups - EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | hypermutable (CpG analogue) | +0.123 +- 0.083 | +0.063 +- 0.479 | +0.009 +- 0.031 | -4.29e-04 +- 3.5e-04 (-0.89%) | -7.52e-04 +- 2.9e-04 (-6.04%) |

## Against the truth, positions that are rows of the EPO scenario (sample or an aligned EPO outgroup carries a second base), the analogue of the chr1 comparison

| scenario | rate class | positions | true high-frequency sites | high-frequency % deviation | true highest-class sites | highest-class % deviation | true divergence sites | divergence % deviation | mean Brier, polymorphic sites (n sites) | mean Brier, fixed sites (n sites) |
|---|---|---|---|---|---|---|---|---|---|---|
| EPO, 9 outgroups | normal-rate (non-CpG analogue) | 10,936,687 | 34,783 | +0.125 +- 0.077 | 2,906 | +1.487 +- 0.392 | 390,986 | -0.428 +- 0.030 | 0.007177 +- 0.000232 (199,346) | 0.001567 +- 0.000100 (10,737,206) |
| EPO, 9 outgroups | hypermutable (CpG analogue) | 2,671,445 | 18,240 | +3.299 +- 0.318 | 1,554 | +17.291 +- 1.386 | 193,067 | -1.439 +- 0.059 | 0.048237 +- 0.000479 (103,083) | 0.015804 +- 0.000301 (2,567,672) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | normal-rate (non-CpG analogue) | 10,936,687 | 34,783 | -0.007 +- 0.079 | 2,906 | +0.976 +- 0.384 | 390,986 | -0.285 +- 0.028 | 0.007489 +- 0.000248 (199,346) | 0.001671 +- 0.000110 (10,737,206) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | hypermutable (CpG analogue) | 2,671,445 | 18,240 | +2.744 +- 0.311 | 1,554 | +15.259 +- 1.246 | 193,067 | -0.468 +- 0.061 | 0.048262 +- 0.000498 (103,083) | 0.016307 +- 0.000323 (2,567,672) |
| T2T-apes, 6 outgroups | normal-rate (non-CpG analogue) | 10,936,687 | 34,783 | -0.023 +- 0.095 | 2,906 | +0.947 +- 0.447 | 390,986 | -0.418 +- 0.066 | 0.007507 +- 0.000266 (199,346) | 0.001306 +- 0.000195 (10,737,206) |
| T2T-apes, 6 outgroups | hypermutable (CpG analogue) | 2,671,445 | 18,240 | +2.867 +- 0.300 | 1,554 | +15.322 +- 1.370 | 193,067 | -0.567 +- 0.074 | 0.047833 +- 0.000573 (103,083) | 0.015309 +- 0.000473 (2,567,672) |

Paired differences between scenarios, epo_rows: count differences in percentage points of the true count (estimate A minus estimate B, divided by truth); Brier differences as mean Brier of A minus mean Brier of B over the same sites, with the relative change in percent.

| A minus B | rate class | high-frequency (points) | highest class (points) | divergence (points) | Brier polymorphic, A - B (relative %) | Brier fixed, A - B (relative %) |
|---|---|---|---|---|---|---|
| T2T-apes, 6 outgroups - EPO, 9 outgroups | normal-rate (non-CpG analogue) | -0.148 +- 0.038 | -0.540 +- 0.182 | +0.010 +- 0.064 | +3.30e-04 +- 1.2e-04 (+4.59%) | -2.61e-04 +- 1.8e-04 (-16.64%) |
| T2T-apes, 6 outgroups - EPO, 9 outgroups | hypermutable (CpG analogue) | -0.432 +- 0.071 | -1.969 +- 0.558 | +0.872 +- 0.061 | -4.04e-04 +- 4.0e-04 (-0.84%) | -4.95e-04 +- 3.9e-04 (-3.13%) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) - EPO, 9 outgroups | normal-rate (non-CpG analogue) | -0.132 +- 0.037 | -0.511 +- 0.177 | +0.143 +- 0.012 | +3.12e-04 +- 1.4e-04 (+4.34%) | +1.04e-04 +- 1.6e-05 (+6.65%) |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) - EPO, 9 outgroups | hypermutable (CpG analogue) | -0.556 +- 0.096 | -2.032 +- 0.485 | +0.971 +- 0.021 | +2.53e-05 +- 2.0e-04 (+0.05%) | +5.03e-04 +- 4.4e-05 (+3.18%) |
| T2T-apes, 6 outgroups - EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | normal-rate (non-CpG analogue) | -0.016 +- 0.043 | -0.029 +- 0.165 | -0.133 +- 0.062 | +1.80e-05 +- 1.5e-04 (+0.24%) | -3.65e-04 +- 1.9e-04 (-21.84%) |
| T2T-apes, 6 outgroups - EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | hypermutable (CpG analogue) | +0.123 +- 0.083 | +0.063 +- 0.479 | -0.099 +- 0.054 | -4.29e-04 +- 3.5e-04 (-0.89%) | -9.98e-04 +- 3.8e-04 (-6.12%) |

## T2T estimate vs EPO estimate over the EPO rows, simulation and chr1 data

100 x (T2T estimate - EPO estimate) / EPO estimate. Simulation: positions that are rows of the EPO scenario. chr1 data: release posteriors over the 32,533,379 EPO-panel rows of MSL chr1 annotated under both alignments (results/reports/aa_pilot.json); normal-rate corresponds to non-CpG and hypermutable to CpG.

| rate class | high-frequency, simulation | high-frequency, chr1 | highest class, simulation | highest class, chr1 | divergence, simulation | divergence, chr1 |
|---|---|---|---|---|---|---|
| normal-rate (non-CpG analogue) | -0.148 +- 0.038 | -0.523 | -0.533 +- 0.180 | -2.484 | +0.010 +- 0.064 | -3.694 |
| hypermutable (CpG analogue) | -0.419 +- 0.068 | -1.224 | -1.679 +- 0.471 | -3.438 | +0.885 +- 0.062 | -1.512 |

## Wall time per shard (minutes)

| scenario | run | mean | slowest |
|---|---|---|---|
| EPO, 9 outgroups | mrca | 2.75 | 3.09 |
| EPO, 9 outgroups | pan | 2.74 | 3.02 |
| EPO, 9 outgroups | patterns | 2.75 | 3.00 |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | mrca | 1.04 | 1.23 |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | pan | 1.02 | 1.23 |
| EPO subset, 5 outgroups (C, B, G, Sumatran O, gibbon) | patterns | 1.05 | 1.27 |
| T2T-apes, 6 outgroups | mrca | 1.13 | 1.36 |
| T2T-apes, 6 outgroups | pan | 1.15 | 1.31 |
| T2T-apes, 6 outgroups | patterns | 1.14 | 1.36 |
