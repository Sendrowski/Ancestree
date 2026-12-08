# Missing-data robustness sweep (B12)

Per-bin SFS accuracy as a function of outgroup-tip missingness.
Single simulated ARG (B6-style demography: ingroup of 20 +
3 outgroups at 3e5/9e5/1.5e6 gens); each cell randomly nulls out
``missing_frac`` of the outgroup tip slots per site (independent
Bernoulli per (site, outgroup)) with a per-cell RNG seed, then runs
``FixedTreeInference`` (HKY + empirical π, Kingman prior,
full). 3 seeds per ``missing_frac`` for error bars.

All statistics are over the ingroup-polymorphic sites with a
simulated ancestral state (``n_scored``). Ingroup-monomorphic sites
are excluded: their truth is the simulated root state, not the
ingroup-MRCA state the inference reports, and masking outgroups
cannot change them.

**Folded SFS bin** = ingroup minor-allele count. Each row reports
the per-bin accuracy mean ± std across the 3 seeds.

**Simulator settings**

- ``n_ingroup`` = 20
- ``n_outgroup_pops`` = 3
- ``length`` = 5000000.0
- ``mu`` = 1.25e-08
- ``rec_rate`` = 1e-08
- ``pop_size`` = 30000.0
- ``ingroup_pop_size`` = 30000.0
- ``outgroup_split_times`` = [300000.0, 900000.0, 1500000.0]
- ``seed`` = 42
- ``missing_fractions`` = [0.0, 0.05, 0.1, 0.25, 0.5]
- ``seeds`` = [100, 101, 102]

## Overall summary (averaged over 3 seeds)

| missing_frac | n_seeds | n_sites | n_scored | empirical mask rate | accuracy (mean ± std) | mean max_prob (mean ± std) | mean entropy bits |
|-------------:|--------:|--------:|---------:|--------------------:|----------------------:|---------------------------:|------------------:|
| 0.00 | 3 | 288304 | 26795 | 0.000 | 0.9968 ± 0.0000 | 0.9975 ± 0.0000 | 0.0147 |
| 0.05 | 3 | 288304 | 26795 | 0.050 | 0.9966 ± 0.0001 | 0.9973 ± 0.0002 | 0.0161 |
| 0.10 | 3 | 288304 | 26795 | 0.100 | 0.9960 ± 0.0003 | 0.9968 ± 0.0002 | 0.0184 |
| 0.25 | 3 | 288304 | 26795 | 0.250 | 0.9919 ± 0.0004 | 0.9929 ± 0.0004 | 0.0334 |
| 0.50 | 3 | 288304 | 26795 | 0.500 | 0.9692 ± 0.0006 | 0.9716 ± 0.0003 | 0.1044 |

## Per-bin SFS accuracy (mean ± std over 3 seeds)

Rows: missing_frac. Columns: folded-SFS bin (minor-allele count).

| missing_frac | mc=1 | mc=2 | mc=3 | mc=4 | mc=5 | mc=6 | mc=7 | mc=8 | mc=9 | mc=10 |
|-------------:|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|
| 0.00 | 0.998 ± 0.000 | 0.997 ± 0.000 | 0.998 ± 0.000 | 0.994 ± 0.000 | 0.994 ± 0.000 | 0.998 ± 0.000 | 0.995 ± 0.000 | 0.994 ± 0.000 | 0.994 ± 0.000 | 0.997 ± 0.000 |
| 0.05 | 0.998 ± 0.000 | 0.997 ± 0.000 | 0.997 ± 0.001 | 0.994 ± 0.001 | 0.994 ± 0.001 | 0.998 ± 0.001 | 0.994 ± 0.001 | 0.995 ± 0.001 | 0.994 ± 0.000 | 0.997 ± 0.000 |
| 0.10 | 0.998 ± 0.000 | 0.997 ± 0.000 | 0.997 ± 0.001 | 0.994 ± 0.001 | 0.994 ± 0.000 | 0.997 ± 0.002 | 0.991 ± 0.001 | 0.993 ± 0.002 | 0.993 ± 0.001 | 0.997 ± 0.001 |
| 0.25 | 0.996 ± 0.000 | 0.995 ± 0.000 | 0.992 ± 0.002 | 0.989 ± 0.002 | 0.989 ± 0.002 | 0.991 ± 0.002 | 0.984 ± 0.003 | 0.988 ± 0.002 | 0.987 ± 0.000 | 0.988 ± 0.006 |
| 0.50 | 0.989 ± 0.001 | 0.984 ± 0.004 | 0.973 ± 0.004 | 0.965 ± 0.004 | 0.957 ± 0.001 | 0.956 ± 0.004 | 0.944 ± 0.007 | 0.941 ± 0.008 | 0.935 ± 0.002 | 0.928 ± 0.007 |

## Per-bin site counts (mean over seeds)

Same layout as the accuracy table; helps spot bins with few sites where the accuracy estimate is noisy.

| missing_frac | mc=1 | mc=2 | mc=3 | mc=4 | mc=5 | mc=6 | mc=7 | mc=8 | mc=9 | mc=10 |
|-------------:|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|
| 0.00 | 7944 | 4228 | 3013 | 2310 | 1959 | 1780 | 1753 | 1579 | 1502 | 727 |
| 0.05 | 7944 | 4228 | 3013 | 2310 | 1959 | 1780 | 1753 | 1579 | 1502 | 727 |
| 0.10 | 7944 | 4228 | 3013 | 2310 | 1959 | 1780 | 1753 | 1579 | 1502 | 727 |
| 0.25 | 7944 | 4228 | 3013 | 2310 | 1959 | 1780 | 1753 | 1579 | 1502 | 727 |
| 0.50 | 7944 | 4228 | 3013 | 2310 | 1959 | 1780 | 1753 | 1579 | 1502 | 727 |

## Reading the trend

accuracy is flat up to ``missing_frac=25%`` (within ±1% of the no-masking baseline) and degrades past that — by ``missing_frac=50%`` the accuracy drop is 0.0275 absolute.

- Outgroup-tip masking removes evidence about the state at the
  ingroup MRCA, which the outgroup-ladder tree reads from the
  outgroups.
- From missing_frac=0 to 50%, the largest per-bin
  accuracy drop is 0.069 at mc=10 (0.997 -> 0.928), the smallest
  0.010 at mc=1 (0.998 -> 0.989).
- The fully-masked endpoint (``missing_frac=1.0``) would degenerate
  to the no-outgroup mode (posterior = Kingman prior over the
  ingroup) — not in this sweep, but it's the asymptote each cell
  is moving toward as more outgroups get nulled out.

