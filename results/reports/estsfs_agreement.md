# B3 — Ancestree (FixedTreeInference) vs fastDFE est-sfs

## Simulation matrix
- ploidy: `1` (haploid throughout)
- ingroup: `40` haps (Ne=10000)
- outgroups: 3 nested splits at `[50000.0, 100000.0, 150000.0]` gens
  (each outgroup contributes 1 haploid sample, Ne_out=100000)
- sequence length: `2e+06`
- mutation rate: `1e-08` per-site per-gen
- recombination rate: `1e-08`
- sim sweeps: ``sim`` ∈ ``['jc', 'hky2', 'gtr']``. Per-sim Ts/Tv (effective κ): {'jc': 1.0, 'hky2': 2.0, 'gtr': 4.0}.
  The ``gtr`` sim uses skewed equilibrium π=(0.3, 0.2, 0.2, 0.3) on top of
  transition-biased exchangeability rates.
- inference subsets to ``n_out`` ∈ ``[1, 2, 3]`` closest outgroups
- seed: `42`

## Ground truth (`I → outgroup_k` divergence, substitutions per site)
Span-weighted average of the `I → O_k` branch-length sum over local
ARG segments, taken directly from the simulated tskit trees (so it
includes the actual realised coalescent depths in this replicate). The
span-weighted path lengths are `1.042e+05, 2.012e+05, 2.996e+05` generations for
(O_1, O_2, O_3), shared by every sim since all sims use the same
demography and seed.

Generations are converted to substitutions per site by `mu * rho`,
where `mu = 1e-08` is the per-site per-generation rate of
mutation events and `rho` is the expected number of substitutions per
mutation event under that sim's own mutation model. ``msprime``
normalises its transition matrix by the largest row sum, so an event
leaves the state unchanged with probability `P_ii` and
`rho = 1 - sum_i pi_i P_ii`, with `pi_i` the equilibrium frequency of
state `i`. The fitted branch rates carry the same units.

| sim | rho (subs per mutation event) | O_1 (closest) | O_2 | O_3 (farthest) |
|---|---|---|---|---|
| jc | 1.0000 | 1.042e-03 | 2.012e-03 | 2.996e-03 |
| hky2 | 1.0000 | 1.042e-03 | 2.012e-03 | 2.996e-03 |
| gtr | 0.8588 | 8.950e-04 | 1.728e-03 | 2.573e-03 |


## MAP-allele agreement (Ancestree vs fastDFE)

| sim | n_out | model | prior | shared | non-hom / hom | agreement (non-hom) | agreement (hom) |
|---|---|---|---|---|---|---|---|
| jc | 1 | JC | kingman | 11151 | 11134 / 17 | 0.9233 (92.33%) | 0.1765 (17.65%) |
| jc | 1 | JC | adaptive | 11151 | 11134 / 17 | 0.9233 (92.33%) | 0.1765 (17.65%) |
| jc | 1 | K2 | kingman | 11151 | 11134 / 17 | 0.9233 (92.33%) | 0.1765 (17.65%) |
| jc | 1 | K2 | adaptive | 11151 | 11134 / 17 | 0.9233 (92.33%) | 0.1765 (17.65%) |
| jc | 1 | R6 | kingman | — | — | — | — |
| jc | 1 | R6 | adaptive | — | — | — | — |
| jc | 2 | JC | kingman | 11151 | 11134 / 17 | 0.9235 (92.35%) | 0.3529 (35.29%) |
| jc | 2 | JC | adaptive | 11151 | 11134 / 17 | 0.9235 (92.35%) | 0.3529 (35.29%) |
| jc | 2 | K2 | kingman | 11151 | 11134 / 17 | 0.9235 (92.35%) | 0.3529 (35.29%) |
| jc | 2 | K2 | adaptive | 11151 | 11134 / 17 | 0.9235 (92.35%) | 0.3529 (35.29%) |
| jc | 2 | R6 | kingman | — | — | — | — |
| jc | 2 | R6 | adaptive | — | — | — | — |
| jc | 3 | JC | kingman | 11151 | 11134 / 17 | 1.0000 (100.00%) | 0.3529 (35.29%) |
| jc | 3 | JC | adaptive | 11151 | 11134 / 17 | 1.0000 (100.00%) | 0.3529 (35.29%) |
| jc | 3 | K2 | kingman | 11151 | 11134 / 17 | 1.0000 (100.00%) | 0.3529 (35.29%) |
| jc | 3 | K2 | adaptive | 11151 | 11134 / 17 | 1.0000 (100.00%) | 0.3529 (35.29%) |
| jc | 3 | R6 | kingman | — | — | — | — |
| jc | 3 | R6 | adaptive | — | — | — | — |
| hky2 | 1 | JC | kingman | 11151 | 11134 / 17 | 0.9232 (92.32%) | 0.1176 (11.76%) |
| hky2 | 1 | JC | adaptive | 11151 | 11134 / 17 | 0.9232 (92.32%) | 0.1176 (11.76%) |
| hky2 | 1 | K2 | kingman | 11151 | 11134 / 17 | 0.9232 (92.32%) | 0.1176 (11.76%) |
| hky2 | 1 | K2 | adaptive | 11151 | 11134 / 17 | 0.9232 (92.32%) | 0.1176 (11.76%) |
| hky2 | 1 | R6 | kingman | — | — | — | — |
| hky2 | 1 | R6 | adaptive | — | — | — | — |
| hky2 | 2 | JC | kingman | 11151 | 11134 / 17 | 0.9234 (92.34%) | 0.1176 (11.76%) |
| hky2 | 2 | JC | adaptive | 11151 | 11134 / 17 | 0.9234 (92.34%) | 0.1176 (11.76%) |
| hky2 | 2 | K2 | kingman | 11151 | 11134 / 17 | 0.9234 (92.34%) | 0.1176 (11.76%) |
| hky2 | 2 | K2 | adaptive | 11151 | 11134 / 17 | 0.9234 (92.34%) | 0.1176 (11.76%) |
| hky2 | 2 | R6 | kingman | — | — | — | — |
| hky2 | 2 | R6 | adaptive | — | — | — | — |
| hky2 | 3 | JC | kingman | 11151 | 11134 / 17 | 0.9999 (99.99%) | 0.1176 (11.76%) |
| hky2 | 3 | JC | adaptive | 11151 | 11134 / 17 | 0.9999 (99.99%) | 0.1176 (11.76%) |
| hky2 | 3 | K2 | kingman | 11151 | 11134 / 17 | 0.9999 (99.99%) | 0.1176 (11.76%) |
| hky2 | 3 | K2 | adaptive | 11151 | 11134 / 17 | 0.9999 (99.99%) | 0.1176 (11.76%) |
| hky2 | 3 | R6 | kingman | — | — | — | — |
| hky2 | 3 | R6 | adaptive | — | — | — | — |
| gtr | 1 | JC | kingman | 11151 | 11134 / 17 | 0.9344 (93.44%) | 0.4118 (41.18%) |
| gtr | 1 | JC | adaptive | 11151 | 11134 / 17 | 0.9344 (93.44%) | 0.4118 (41.18%) |
| gtr | 1 | K2 | kingman | 11151 | 11134 / 17 | 0.9344 (93.44%) | 0.4118 (41.18%) |
| gtr | 1 | K2 | adaptive | 11151 | 11134 / 17 | 0.9344 (93.44%) | 0.4118 (41.18%) |
| gtr | 1 | R6 | kingman | — | — | — | — |
| gtr | 1 | R6 | adaptive | — | — | — | — |
| gtr | 2 | JC | kingman | 11151 | 11134 / 17 | 0.9345 (93.45%) | 0.4706 (47.06%) |
| gtr | 2 | JC | adaptive | 11151 | 11134 / 17 | 0.9345 (93.45%) | 0.4706 (47.06%) |
| gtr | 2 | K2 | kingman | 11151 | 11134 / 17 | 0.9345 (93.45%) | 0.4706 (47.06%) |
| gtr | 2 | K2 | adaptive | 11151 | 11134 / 17 | 0.9345 (93.45%) | 0.4706 (47.06%) |
| gtr | 2 | R6 | kingman | — | — | — | — |
| gtr | 2 | R6 | adaptive | — | — | — | — |
| gtr | 3 | JC | kingman | 11151 | 11134 / 17 | 0.9999 (99.99%) | 0.5294 (52.94%) |
| gtr | 3 | JC | adaptive | 11151 | 11134 / 17 | 0.9999 (99.99%) | 0.5294 (52.94%) |
| gtr | 3 | K2 | kingman | 11151 | 11134 / 17 | 0.9999 (99.99%) | 0.5294 (52.94%) |
| gtr | 3 | K2 | adaptive | 11151 | 11134 / 17 | 0.9999 (99.99%) | 0.5294 (52.94%) |
| gtr | 3 | R6 | kingman | — | — | — | — |
| gtr | 3 | R6 | adaptive | — | — | — | — |

## Posterior numerical agreement

| sim | n_out | model | prior | mean diff (agree only) | max diff (agree only) | mean diff (all) | max diff (all) |
|---|---|---|---|---|---|---|---|
| jc | 1 | JC | kingman | 3.644e-05 | 1.111e-02 | 7.656e-02 | 9.950e-01 |
| jc | 1 | JC | adaptive | 5.262e-05 | 1.401e-02 | 7.674e-02 | 9.973e-01 |
| jc | 1 | K2 | kingman | 3.625e-05 | 1.141e-02 | 7.656e-02 | 9.953e-01 |
| jc | 1 | K2 | adaptive | 5.255e-05 | 1.441e-02 | 7.674e-02 | 9.974e-01 |
| jc | 1 | R6 | kingman | — | — | — | — |
| jc | 1 | R6 | adaptive | — | — | — | — |
| jc | 2 | JC | kingman | 1.388e-03 | 4.330e-02 | 7.589e-02 | 9.755e-01 |
| jc | 2 | JC | adaptive | 8.467e-03 | 2.309e-01 | 8.243e-02 | 9.756e-01 |
| jc | 2 | K2 | kingman | 1.387e-03 | 4.332e-02 | 7.589e-02 | 9.755e-01 |
| jc | 2 | K2 | adaptive | 8.463e-03 | 2.310e-01 | 8.243e-02 | 9.756e-01 |
| jc | 2 | R6 | kingman | — | — | — | — |
| jc | 2 | R6 | adaptive | — | — | — | — |
| jc | 3 | JC | kingman | 2.344e-06 | 6.854e-04 | 2.344e-06 | 6.854e-04 |
| jc | 3 | JC | adaptive | 3.028e-06 | 7.364e-04 | 3.028e-06 | 7.364e-04 |
| jc | 3 | K2 | kingman | 2.352e-06 | 6.996e-04 | 2.352e-06 | 6.996e-04 |
| jc | 3 | K2 | adaptive | 3.027e-06 | 7.535e-04 | 3.027e-06 | 7.535e-04 |
| jc | 3 | R6 | kingman | — | — | — | — |
| jc | 3 | R6 | adaptive | — | — | — | — |
| hky2 | 1 | JC | kingman | 3.643e-05 | 1.111e-02 | 7.634e-02 | 9.950e-01 |
| hky2 | 1 | JC | adaptive | 5.258e-05 | 1.400e-02 | 7.652e-02 | 9.972e-01 |
| hky2 | 1 | K2 | kingman | 4.100e-05 | 1.606e-02 | 7.631e-02 | 9.958e-01 |
| hky2 | 1 | K2 | adaptive | 5.966e-05 | 2.023e-02 | 7.651e-02 | 9.975e-01 |
| hky2 | 1 | R6 | kingman | — | — | — | — |
| hky2 | 1 | R6 | adaptive | — | — | — | — |
| hky2 | 2 | JC | kingman | 1.382e-03 | 4.328e-02 | 7.592e-02 | 9.755e-01 |
| hky2 | 2 | JC | adaptive | 8.430e-03 | 2.308e-01 | 8.243e-02 | 9.756e-01 |
| hky2 | 2 | K2 | kingman | 1.385e-03 | 4.329e-02 | 7.592e-02 | 9.755e-01 |
| hky2 | 2 | K2 | adaptive | 8.434e-03 | 2.308e-01 | 8.244e-02 | 9.756e-01 |
| hky2 | 2 | R6 | kingman | — | — | — | — |
| hky2 | 2 | R6 | adaptive | — | — | — | — |
| hky2 | 3 | JC | kingman | 2.377e-06 | 6.961e-04 | 2.377e-06 | 6.961e-04 |
| hky2 | 3 | JC | adaptive | 3.094e-06 | 7.491e-04 | 3.094e-06 | 7.491e-04 |
| hky2 | 3 | K2 | kingman | 2.697e-06 | 1.046e-03 | 2.697e-06 | 1.046e-03 |
| hky2 | 3 | K2 | adaptive | 3.499e-06 | 1.129e-03 | 3.499e-06 | 1.129e-03 |
| hky2 | 3 | R6 | kingman | — | — | — | — |
| hky2 | 3 | R6 | adaptive | — | — | — | — |
| gtr | 1 | JC | kingman | 3.093e-05 | 9.485e-03 | 7.568e-02 | 9.955e-01 |
| gtr | 1 | JC | adaptive | 4.439e-05 | 1.106e-02 | 7.584e-02 | 9.974e-01 |
| gtr | 1 | K2 | kingman | 4.564e-05 | 1.839e-02 | 7.558e-02 | 9.971e-01 |
| gtr | 1 | K2 | adaptive | 6.607e-05 | 2.155e-02 | 7.581e-02 | 9.981e-01 |
| gtr | 1 | R6 | kingman | — | — | — | — |
| gtr | 1 | R6 | adaptive | — | — | — | — |
| gtr | 2 | JC | kingman | 1.390e-03 | 9.783e-02 | 7.522e-02 | 9.755e-01 |
| gtr | 2 | JC | adaptive | 8.244e-03 | 2.298e-01 | 8.156e-02 | 9.756e-01 |
| gtr | 2 | K2 | kingman | 1.398e-03 | 9.772e-02 | 7.522e-02 | 9.755e-01 |
| gtr | 2 | K2 | adaptive | 8.254e-03 | 2.297e-01 | 8.157e-02 | 9.756e-01 |
| gtr | 2 | R6 | kingman | — | — | — | — |
| gtr | 2 | R6 | adaptive | — | — | — | — |
| gtr | 3 | JC | kingman | 2.617e-06 | 2.651e-03 | 2.617e-06 | 2.651e-03 |
| gtr | 3 | JC | adaptive | 3.512e-06 | 4.100e-03 | 3.512e-06 | 4.100e-03 |
| gtr | 3 | K2 | kingman | 3.559e-06 | 2.561e-03 | 3.559e-06 | 2.561e-03 |
| gtr | 3 | K2 | adaptive | 4.809e-06 | 4.169e-03 | 4.809e-06 | 4.169e-03 |
| gtr | 3 | R6 | kingman | — | — | — | — |
| gtr | 3 | R6 | adaptive | — | — | — | — |

## Truth recovery (msprime `Site.ancestral_state`)

| sim | n_out | model | prior | Ancestree | fastDFE |
|---|---|---|---|---|---|
| jc | 1 | JC | kingman | 0.9994 (99.94%) | 0.9964 (99.64%) |
| jc | 1 | JC | adaptive | 0.9994 (99.94%) | 0.9964 (99.64%) |
| jc | 1 | K2 | kingman | 0.9994 (99.94%) | 0.9964 (99.64%) |
| jc | 1 | K2 | adaptive | 0.9994 (99.94%) | 0.9964 (99.64%) |
| jc | 1 | R6 | kingman | 0.9994 (99.94%) | — |
| jc | 1 | R6 | adaptive | 0.9994 (99.94%) | — |
| jc | 2 | JC | kingman | 0.9994 (99.94%) | 0.9964 (99.64%) |
| jc | 2 | JC | adaptive | 0.9994 (99.94%) | 0.9964 (99.64%) |
| jc | 2 | K2 | kingman | 0.9994 (99.94%) | 0.9964 (99.64%) |
| jc | 2 | K2 | adaptive | 0.9994 (99.94%) | 0.9964 (99.64%) |
| jc | 2 | R6 | kingman | 0.9994 (99.94%) | — |
| jc | 2 | R6 | adaptive | 0.9994 (99.94%) | — |
| jc | 3 | JC | kingman | 0.9994 (99.94%) | 0.9964 (99.64%) |
| jc | 3 | JC | adaptive | 0.9994 (99.94%) | 0.9964 (99.64%) |
| jc | 3 | K2 | kingman | 0.9994 (99.94%) | 0.9964 (99.64%) |
| jc | 3 | K2 | adaptive | 0.9994 (99.94%) | 0.9964 (99.64%) |
| jc | 3 | R6 | kingman | 0.9994 (99.94%) | — |
| jc | 3 | R6 | adaptive | 0.9994 (99.94%) | — |
| hky2 | 1 | JC | kingman | 0.9994 (99.94%) | 0.9958 (99.58%) |
| hky2 | 1 | JC | adaptive | 0.9994 (99.94%) | 0.9958 (99.58%) |
| hky2 | 1 | K2 | kingman | 0.9994 (99.94%) | 0.9958 (99.58%) |
| hky2 | 1 | K2 | adaptive | 0.9994 (99.94%) | 0.9958 (99.58%) |
| hky2 | 1 | R6 | kingman | 0.9994 (99.94%) | — |
| hky2 | 1 | R6 | adaptive | 0.9994 (99.94%) | — |
| hky2 | 2 | JC | kingman | 0.9994 (99.94%) | 0.9958 (99.58%) |
| hky2 | 2 | JC | adaptive | 0.9994 (99.94%) | 0.9958 (99.58%) |
| hky2 | 2 | K2 | kingman | 0.9994 (99.94%) | 0.9958 (99.58%) |
| hky2 | 2 | K2 | adaptive | 0.9994 (99.94%) | 0.9958 (99.58%) |
| hky2 | 2 | R6 | kingman | 0.9994 (99.94%) | — |
| hky2 | 2 | R6 | adaptive | 0.9994 (99.94%) | — |
| hky2 | 3 | JC | kingman | 0.9994 (99.94%) | 0.9958 (99.58%) |
| hky2 | 3 | JC | adaptive | 0.9994 (99.94%) | 0.9958 (99.58%) |
| hky2 | 3 | K2 | kingman | 0.9994 (99.94%) | 0.9958 (99.58%) |
| hky2 | 3 | K2 | adaptive | 0.9994 (99.94%) | 0.9958 (99.58%) |
| hky2 | 3 | R6 | kingman | 0.9994 (99.94%) | — |
| hky2 | 3 | R6 | adaptive | 0.9994 (99.94%) | — |
| gtr | 1 | JC | kingman | 0.9070 (90.70%) | 0.9046 (90.46%) |
| gtr | 1 | JC | adaptive | 0.9070 (90.70%) | 0.9046 (90.46%) |
| gtr | 1 | K2 | kingman | 0.9070 (90.70%) | 0.9046 (90.46%) |
| gtr | 1 | K2 | adaptive | 0.9070 (90.70%) | 0.9046 (90.46%) |
| gtr | 1 | R6 | kingman | 0.9070 (90.70%) | — |
| gtr | 1 | R6 | adaptive | 0.9070 (90.70%) | — |
| gtr | 2 | JC | kingman | 0.9070 (90.70%) | 0.9046 (90.46%) |
| gtr | 2 | JC | adaptive | 0.9070 (90.70%) | 0.9046 (90.46%) |
| gtr | 2 | K2 | kingman | 0.9070 (90.70%) | 0.9046 (90.46%) |
| gtr | 2 | K2 | adaptive | 0.9070 (90.70%) | 0.9046 (90.46%) |
| gtr | 2 | R6 | kingman | 0.9070 (90.70%) | — |
| gtr | 2 | R6 | adaptive | 0.9070 (90.70%) | — |
| gtr | 3 | JC | kingman | 0.9082 (90.82%) | 0.9058 (90.58%) |
| gtr | 3 | JC | adaptive | 0.9082 (90.82%) | 0.9058 (90.58%) |
| gtr | 3 | K2 | kingman | 0.9082 (90.82%) | 0.9058 (90.58%) |
| gtr | 3 | K2 | adaptive | 0.9082 (90.82%) | 0.9058 (90.58%) |
| gtr | 3 | R6 | kingman | 0.9082 (90.82%) | — |
| gtr | 3 | R6 | adaptive | 0.9082 (90.82%) | — |

## Branch rates vs ground truth (ingroup MRCA → each outgroup)

| sim | n_out | model | prior | empirical (tskit, subs/site) | Ancestree fitted | fastDFE fitted |
|---|---|---|---|---|---|---|
| jc | 1 | JC | kingman | 1.042e-03 | 1.057e-03 | 5.546e-04 |
| jc | 1 | JC | adaptive | 1.042e-03 | 1.047e-03 | 5.546e-04 |
| jc | 1 | K2 | kingman | 1.042e-03 | 1.057e-03 | 5.546e-04 |
| jc | 1 | K2 | adaptive | 1.042e-03 | 1.047e-03 | 5.546e-04 |
| jc | 1 | R6 | kingman | 1.042e-03 | 1.057e-03 | — |
| jc | 1 | R6 | adaptive | 1.042e-03 | 1.047e-03 | — |
| jc | 2 | JC | kingman | 1.042e-03, 2.012e-03 | 1.057e-03, 2.054e-03 | 7.260e-04, 1.307e-03 |
| jc | 2 | JC | adaptive | 1.042e-03, 2.012e-03 | 1.047e-03, 2.044e-03 | 7.260e-04, 1.307e-03 |
| jc | 2 | K2 | kingman | 1.042e-03, 2.012e-03 | 1.057e-03, 2.054e-03 | 7.259e-04, 1.307e-03 |
| jc | 2 | K2 | adaptive | 1.042e-03, 2.012e-03 | 1.047e-03, 2.044e-03 | 7.259e-04, 1.307e-03 |
| jc | 2 | R6 | kingman | 1.042e-03, 2.012e-03 | 1.057e-03, 2.054e-03 | — |
| jc | 2 | R6 | adaptive | 1.042e-03, 2.012e-03 | 1.047e-03, 2.044e-03 | — |
| jc | 3 | JC | kingman | 1.042e-03, 2.012e-03, 2.996e-03 | 1.057e-03, 2.054e-03, 3.050e-03 | 9.401e-04, 1.843e-03, 2.725e-03 |
| jc | 3 | JC | adaptive | 1.042e-03, 2.012e-03, 2.996e-03 | 1.047e-03, 2.044e-03, 3.040e-03 | 9.401e-04, 1.843e-03, 2.725e-03 |
| jc | 3 | K2 | kingman | 1.042e-03, 2.012e-03, 2.996e-03 | 1.058e-03, 2.054e-03, 3.050e-03 | 9.399e-04, 1.843e-03, 2.725e-03 |
| jc | 3 | K2 | adaptive | 1.042e-03, 2.012e-03, 2.996e-03 | 1.047e-03, 2.044e-03, 3.040e-03 | 9.399e-04, 1.843e-03, 2.725e-03 |
| jc | 3 | R6 | kingman | 1.042e-03, 2.012e-03, 2.996e-03 | 1.057e-03, 2.054e-03, 3.050e-03 | — |
| jc | 3 | R6 | adaptive | 1.042e-03, 2.012e-03, 2.996e-03 | 1.047e-03, 2.044e-03, 3.040e-03 | — |
| hky2 | 1 | JC | kingman | 1.042e-03 | 1.057e-03 | 5.547e-04 |
| hky2 | 1 | JC | adaptive | 1.042e-03 | 1.047e-03 | 5.547e-04 |
| hky2 | 1 | K2 | kingman | 1.042e-03 | 1.057e-03 | 5.548e-04 |
| hky2 | 1 | K2 | adaptive | 1.042e-03 | 1.047e-03 | 5.548e-04 |
| hky2 | 1 | R6 | kingman | 1.042e-03 | 1.057e-03 | — |
| hky2 | 1 | R6 | adaptive | 1.042e-03 | 1.048e-03 | — |
| hky2 | 2 | JC | kingman | 1.042e-03, 2.012e-03 | 1.057e-03, 2.055e-03 | 7.260e-04, 1.306e-03 |
| hky2 | 2 | JC | adaptive | 1.042e-03, 2.012e-03 | 1.047e-03, 2.044e-03 | 7.260e-04, 1.306e-03 |
| hky2 | 2 | K2 | kingman | 1.042e-03, 2.012e-03 | 1.057e-03, 2.055e-03 | 7.261e-04, 1.306e-03 |
| hky2 | 2 | K2 | adaptive | 1.042e-03, 2.012e-03 | 1.047e-03, 2.045e-03 | 7.261e-04, 1.306e-03 |
| hky2 | 2 | R6 | kingman | 1.042e-03, 2.012e-03 | 1.057e-03, 2.055e-03 | — |
| hky2 | 2 | R6 | adaptive | 1.042e-03, 2.012e-03 | 1.046e-03, 2.045e-03 | — |
| hky2 | 3 | JC | kingman | 1.042e-03, 2.012e-03, 2.996e-03 | 1.057e-03, 2.055e-03, 3.051e-03 | 9.389e-04, 1.843e-03, 2.724e-03 |
| hky2 | 3 | JC | adaptive | 1.042e-03, 2.012e-03, 2.996e-03 | 1.047e-03, 2.044e-03, 3.040e-03 | 9.389e-04, 1.843e-03, 2.724e-03 |
| hky2 | 3 | K2 | kingman | 1.042e-03, 2.012e-03, 2.996e-03 | 1.057e-03, 2.055e-03, 3.051e-03 | 9.389e-04, 1.843e-03, 2.724e-03 |
| hky2 | 3 | K2 | adaptive | 1.042e-03, 2.012e-03, 2.996e-03 | 1.047e-03, 2.045e-03, 3.041e-03 | 9.389e-04, 1.843e-03, 2.724e-03 |
| hky2 | 3 | R6 | kingman | 1.042e-03, 2.012e-03, 2.996e-03 | 1.058e-03, 2.055e-03, 3.051e-03 | — |
| hky2 | 3 | R6 | adaptive | 1.042e-03, 2.012e-03, 2.996e-03 | 1.047e-03, 2.045e-03, 3.040e-03 | — |
| gtr | 1 | JC | kingman | 8.950e-04 | 9.022e-04 | 4.760e-04 |
| gtr | 1 | JC | adaptive | 8.950e-04 | 8.932e-04 | 4.760e-04 |
| gtr | 1 | K2 | kingman | 8.950e-04 | 9.023e-04 | 4.763e-04 |
| gtr | 1 | K2 | adaptive | 8.950e-04 | 8.934e-04 | 4.763e-04 |
| gtr | 1 | R6 | kingman | 8.950e-04 | 9.023e-04 | — |
| gtr | 1 | R6 | adaptive | 8.950e-04 | 8.932e-04 | — |
| gtr | 2 | JC | kingman | 8.950e-04, 1.728e-03 | 9.024e-04, 1.777e-03 | 6.255e-04, 1.137e-03 |
| gtr | 2 | JC | adaptive | 8.950e-04, 1.728e-03 | 8.934e-04, 1.768e-03 | 6.255e-04, 1.137e-03 |
| gtr | 2 | K2 | kingman | 8.950e-04, 1.728e-03 | 9.026e-04, 1.777e-03 | 6.256e-04, 1.138e-03 |
| gtr | 2 | K2 | adaptive | 8.950e-04, 1.728e-03 | 8.935e-04, 1.768e-03 | 6.256e-04, 1.138e-03 |
| gtr | 2 | R6 | kingman | 8.950e-04, 1.728e-03 | 9.031e-04, 1.777e-03 | — |
| gtr | 2 | R6 | adaptive | 8.950e-04, 1.728e-03 | 8.934e-04, 1.768e-03 | — |
| gtr | 3 | JC | kingman | 8.950e-04, 1.728e-03, 2.573e-03 | 9.027e-04, 1.776e-03, 2.642e-03 | 8.030e-04, 1.594e-03, 2.356e-03 |
| gtr | 3 | JC | adaptive | 8.950e-04, 1.728e-03, 2.573e-03 | 8.938e-04, 1.767e-03, 2.634e-03 | 8.030e-04, 1.594e-03, 2.356e-03 |
| gtr | 3 | K2 | kingman | 8.950e-04, 1.728e-03, 2.573e-03 | 9.029e-04, 1.777e-03, 2.643e-03 | 8.031e-04, 1.594e-03, 2.356e-03 |
| gtr | 3 | K2 | adaptive | 8.950e-04, 1.728e-03, 2.573e-03 | 8.939e-04, 1.767e-03, 2.634e-03 | 8.031e-04, 1.594e-03, 2.356e-03 |
| gtr | 3 | R6 | kingman | 8.950e-04, 1.728e-03, 2.573e-03 | 9.030e-04, 1.776e-03, 2.644e-03 | — |
| gtr | 3 | R6 | adaptive | 8.950e-04, 1.728e-03, 2.573e-03 | 8.935e-04, 1.767e-03, 2.633e-03 | — |

## Per-K branch rates (n_out=3 cells, both tools)

The optimiser variable vector `[K_0, K_1, K_2, K_3, K_4]` parameterises
the ladder branches in the est-sfs topology:
``I →(K_0) n_1 →(K_1) O_1`` and ``n_1 →(K_2) n_2 →(K_3,K_4) (O_2, O_3)``.
fastDFE uses the same naming.

| sim | model | prior | K_0 (I→n_1) | K_1 (n_1→O_1) | K_2 (n_1→n_2) | K_3 (n_2→O_2) | K_4 (n_2→O_3) | tool |
|---|---|---|---|---|---|---|---|---|
| jc | JC | kingman | 4.383e-04 | 6.191e-04 | 5.131e-04 | 1.103e-03 | 2.099e-03 | Ancestree |
| jc | JC | kingman | 3.851e-04 | 5.549e-04 | 4.655e-04 | 9.923e-04 | 1.875e-03 | fastDFE |
| jc | JC | adaptive | 4.279e-04 | 6.191e-04 | 5.131e-04 | 1.103e-03 | 2.099e-03 | Ancestree |
| jc | JC | adaptive | 3.851e-04 | 5.549e-04 | 4.655e-04 | 9.923e-04 | 1.875e-03 | fastDFE |
| jc | K2 | kingman | 4.384e-04 | 6.192e-04 | 5.131e-04 | 1.103e-03 | 2.099e-03 | Ancestree |
| jc | K2 | kingman | 3.851e-04 | 5.548e-04 | 4.654e-04 | 9.923e-04 | 1.874e-03 | fastDFE |
| jc | K2 | adaptive | 4.278e-04 | 6.191e-04 | 5.131e-04 | 1.103e-03 | 2.099e-03 | Ancestree |
| jc | K2 | adaptive | 3.851e-04 | 5.548e-04 | 4.654e-04 | 9.923e-04 | 1.874e-03 | fastDFE |
| jc | R6 | kingman | 4.382e-04 | 6.189e-04 | 5.130e-04 | 1.103e-03 | 2.099e-03 | Ancestree |
| jc | R6 | kingman | nan | nan | nan | nan | nan | fastDFE |
| jc | R6 | adaptive | 4.279e-04 | 6.191e-04 | 5.131e-04 | 1.103e-03 | 2.099e-03 | Ancestree |
| jc | R6 | adaptive | nan | nan | nan | nan | nan | fastDFE |
| hky2 | JC | kingman | 4.388e-04 | 6.187e-04 | 5.133e-04 | 1.103e-03 | 2.099e-03 | Ancestree |
| hky2 | JC | kingman | 3.847e-04 | 5.542e-04 | 4.657e-04 | 9.922e-04 | 1.873e-03 | fastDFE |
| hky2 | JC | adaptive | 4.283e-04 | 6.187e-04 | 5.133e-04 | 1.103e-03 | 2.099e-03 | Ancestree |
| hky2 | JC | adaptive | 3.847e-04 | 5.542e-04 | 4.657e-04 | 9.922e-04 | 1.873e-03 | fastDFE |
| hky2 | K2 | kingman | 4.388e-04 | 6.186e-04 | 5.133e-04 | 1.103e-03 | 2.099e-03 | Ancestree |
| hky2 | K2 | kingman | 3.847e-04 | 5.542e-04 | 4.657e-04 | 9.923e-04 | 1.873e-03 | fastDFE |
| hky2 | K2 | adaptive | 4.284e-04 | 6.187e-04 | 5.133e-04 | 1.103e-03 | 2.099e-03 | Ancestree |
| hky2 | K2 | adaptive | 3.847e-04 | 5.542e-04 | 4.657e-04 | 9.923e-04 | 1.873e-03 | fastDFE |
| hky2 | R6 | kingman | 4.388e-04 | 6.190e-04 | 5.135e-04 | 1.103e-03 | 2.099e-03 | Ancestree |
| hky2 | R6 | kingman | nan | nan | nan | nan | nan | fastDFE |
| hky2 | R6 | adaptive | 4.284e-04 | 6.187e-04 | 5.131e-04 | 1.103e-03 | 2.099e-03 | Ancestree |
| hky2 | R6 | adaptive | nan | nan | nan | nan | nan | fastDFE |
| gtr | JC | kingman | 3.744e-04 | 5.283e-04 | 4.452e-04 | 9.567e-04 | 1.823e-03 | Ancestree |
| gtr | JC | kingman | 3.268e-04 | 4.762e-04 | 4.059e-04 | 8.609e-04 | 1.624e-03 | fastDFE |
| gtr | JC | adaptive | 3.654e-04 | 5.283e-04 | 4.452e-04 | 9.566e-04 | 1.823e-03 | Ancestree |
| gtr | JC | adaptive | 3.268e-04 | 4.762e-04 | 4.059e-04 | 8.609e-04 | 1.624e-03 | fastDFE |
| gtr | K2 | kingman | 3.744e-04 | 5.285e-04 | 4.452e-04 | 9.569e-04 | 1.824e-03 | Ancestree |
| gtr | K2 | kingman | 3.268e-04 | 4.764e-04 | 4.058e-04 | 8.610e-04 | 1.624e-03 | fastDFE |
| gtr | K2 | adaptive | 3.654e-04 | 5.285e-04 | 4.452e-04 | 9.568e-04 | 1.824e-03 | Ancestree |
| gtr | K2 | adaptive | 3.268e-04 | 4.764e-04 | 4.058e-04 | 8.610e-04 | 1.624e-03 | fastDFE |
| gtr | R6 | kingman | 3.745e-04 | 5.284e-04 | 4.453e-04 | 9.565e-04 | 1.824e-03 | Ancestree |
| gtr | R6 | kingman | nan | nan | nan | nan | nan | fastDFE |
| gtr | R6 | adaptive | 3.653e-04 | 5.282e-04 | 4.450e-04 | 9.564e-04 | 1.823e-03 | Ancestree |
| gtr | R6 | adaptive | nan | nan | nan | nan | nan | fastDFE |

## Fitted κ vs simulation truth (K2 model cells)

Effective transition/transversion ratio. HKY sims display the literal κ.
The ``gtr`` sim displays the on-paper Ts/Tv ratio implied by its
exchangeability rates (transversion-symmetric construction).

| sim | n_out | prior | truth κ | Ancestree fitted κ | fastDFE fitted κ |
|---|---|---|---|---|---|
| jc | 1 | kingman | 1.0000 | 0.9097 | 0.8700 |
| jc | 1 | adaptive | 1.0000 | 0.9085 | 0.8700 |
| jc | 2 | kingman | 1.0000 | 1.0145 | 1.0185 |
| jc | 2 | adaptive | 1.0000 | 1.0144 | 1.0185 |
| jc | 3 | kingman | 1.0000 | 0.9938 | 0.9888 |
| jc | 3 | adaptive | 1.0000 | 0.9938 | 0.9888 |
| hky2 | 1 | kingman | 2.0000 | 1.8605 | 1.7419 |
| hky2 | 1 | adaptive | 2.0000 | 1.8562 | 1.7419 |
| hky2 | 2 | kingman | 2.0000 | 2.0480 | 2.0496 |
| hky2 | 2 | adaptive | 2.0000 | 2.0470 | 2.0496 |
| hky2 | 3 | kingman | 2.0000 | 2.0329 | 2.0335 |
| hky2 | 3 | adaptive | 2.0000 | 2.0320 | 2.0335 |
| gtr | 1 | kingman | 4.0000 | 3.7921 | 3.7627 |
| gtr | 1 | adaptive | 4.0000 | 3.7893 | 3.7627 |
| gtr | 2 | kingman | 4.0000 | 4.0272 | 4.0560 |
| gtr | 2 | adaptive | 4.0000 | 4.0276 | 4.0560 |
| gtr | 3 | kingman | 4.0000 | 3.8358 | 3.8733 |
| gtr | 3 | adaptive | 4.0000 | 3.8351 | 3.8733 |

## Fitted GTR exchangeability rates vs simulation truth (R6 cells, Ancestree)

Truth rates use the GTR parameterisation. For HKY sims the truth column
shows the collapsed-equivalent (transitions=κ, transversions=1). For the
``gtr`` sim it is the literal simulator rate vector. All rates are scaled
so ``rate_AG = 1`` (Ancestree's reference scale during the joint MLE).

| sim | n_out | prior | r_AC (t) | r_AG (t) | r_AT (t) | r_CG (t) | r_CT (t) | r_GT (t) | r_AC (f) | r_AG (f) | r_AT (f) | r_CG (f) | r_CT (f) | r_GT (f) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jc | 1 | kingman | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.051 | 1.000 | 1.077 | 1.101 | 1.041 | 1.131 |
| jc | 2 | kingman | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.983 | 1.000 | 0.955 | 1.098 | 0.964 | 1.057 |
| jc | 3 | kingman | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.993 | 1.000 | 1.007 | 1.015 | 1.001 | 1.010 |
| jc | 1 | adaptive | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.063 | 1.000 | 1.113 | 1.133 | 0.994 | 1.159 |
| jc | 2 | adaptive | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.984 | 1.000 | 0.957 | 1.099 | 0.965 | 1.058 |
| jc | 3 | adaptive | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.088 | 1.000 | 0.975 | 0.923 | 1.087 | 0.957 |
| hky2 | 1 | kingman | 0.500 | 1.000 | 0.500 | 0.500 | 1.000 | 0.500 | 0.493 | 1.000 | 0.502 | 0.572 | 0.966 | 0.547 |
| hky2 | 2 | kingman | 0.500 | 1.000 | 0.500 | 0.500 | 1.000 | 0.500 | 0.607 | 1.000 | 0.578 | 0.724 | 0.590 | 0.682 |
| hky2 | 3 | kingman | 0.500 | 1.000 | 0.500 | 0.500 | 1.000 | 0.500 | 0.470 | 1.000 | 0.485 | 0.516 | 1.004 | 0.479 |
| hky2 | 1 | adaptive | 0.500 | 1.000 | 0.500 | 0.500 | 1.000 | 0.500 | 0.499 | 1.000 | 0.508 | 0.580 | 0.970 | 0.545 |
| hky2 | 2 | adaptive | 0.500 | 1.000 | 0.500 | 0.500 | 1.000 | 0.500 | 0.474 | 1.000 | 0.482 | 0.520 | 0.994 | 0.471 |
| hky2 | 3 | adaptive | 0.500 | 1.000 | 0.500 | 0.500 | 1.000 | 0.500 | 0.484 | 1.000 | 0.491 | 0.526 | 1.010 | 0.478 |
| gtr | 1 | kingman | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 0.250 | 0.243 | 1.000 | 0.377 | 0.147 | 0.938 | 0.254 |
| gtr | 2 | kingman | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 0.250 | 0.196 | 1.000 | 0.359 | 0.144 | 1.003 | 0.256 |
| gtr | 3 | kingman | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 0.250 | 0.249 | 1.000 | 0.373 | 0.167 | 0.986 | 0.248 |
| gtr | 1 | adaptive | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 0.250 | 0.245 | 1.000 | 0.379 | 0.148 | 0.944 | 0.255 |
| gtr | 2 | adaptive | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 0.362 | 0.143 | 0.519 | 0.690 |
| gtr | 3 | adaptive | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 0.250 | 0.256 | 1.000 | 0.373 | 0.167 | 0.992 | 0.250 |

## Inference wall-clock runtime (seconds, inference step only, excluding I/O)

Runtime is reported per (sim, n_out, model). The est-sfs baseline has no
prior wildcard, so we list one row per Ancestree prior at the first entry
in ``priors`` (other priors run at near-identical cost).

| sim | n_out | model | Ancestree (s) | est-sfs (s) | fastDFE (s) |
|---|---|---|---|---|---|
| jc | 1 | JC | 1.225 | 2.498 | — |
| jc | 1 | K2 | 1.417 | 2.922 | — |
| jc | 1 | R6 | 2.411 | 2.819 | — |
| jc | 2 | JC | 1.756 | 4.533 | — |
| jc | 2 | K2 | 2.366 | 5.073 | — |
| jc | 2 | R6 | 3.851 | 6.066 | — |
| jc | 3 | JC | 3.815 | 12.856 | — |
| jc | 3 | K2 | 4.820 | 18.764 | — |
| jc | 3 | R6 | 11.484 | 21.463 | — |
| hky2 | 1 | JC | 1.144 | 2.606 | — |
| hky2 | 1 | K2 | 1.439 | 2.548 | — |
| hky2 | 1 | R6 | 2.440 | 2.869 | — |
| hky2 | 2 | JC | 2.111 | 4.731 | — |
| hky2 | 2 | K2 | 2.413 | 4.907 | — |
| hky2 | 2 | R6 | 4.258 | 6.297 | — |
| hky2 | 3 | JC | 5.866 | 12.978 | — |
| hky2 | 3 | K2 | 4.890 | 18.257 | — |
| hky2 | 3 | R6 | 11.769 | 16.846 | — |
| gtr | 1 | JC | 1.245 | 3.407 | — |
| gtr | 1 | K2 | 1.317 | 2.539 | — |
| gtr | 1 | R6 | 2.406 | 2.752 | — |
| gtr | 2 | JC | 1.904 | 4.494 | — |
| gtr | 2 | K2 | 2.349 | 4.842 | — |
| gtr | 2 | R6 | 4.398 | 7.802 | — |
| gtr | 3 | JC | 3.747 | 12.560 | — |
| gtr | 3 | K2 | 4.601 | 17.066 | — |
| gtr | 3 | R6 | 11.764 | 21.200 | — |
