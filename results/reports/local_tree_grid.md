# Local-tree window x block grid

One ingroup-only msprime ARG (n_ingroup=20, mu=1.25e-08, rec_rate=1e-08), true rates given to the inference, perfectly phased genotypes.

Cells scored: 28 of 28 (block <= window only).
True-ARG ceiling mean Brier: 0.1646.

Requested widths label the rows and columns. An explicit block is not capped at the window and the window is rounded up to a whole number of blocks, so the effective-width tables below record what was run.

## Mean Brier score (lower is better)

| requested window | block 1snp | block 2snp | block 4snp | block 8snp | block 16snp | block 32snp | block 64snp |
|---|---|---|---|---|---|---|---|
| 1snp | 0.2118 |  |  |  |  |  |  |
| 2snp | 0.2104 | 0.2124 |  |  |  |  |  |
| 4snp | 0.2124 | 0.2130 | 0.2156 |  |  |  |  |
| 8snp | 0.2202 | 0.2202 | 0.2206 | 0.2225 |  |  |  |
| 16snp | 0.2333 | 0.2336 | 0.2331 | 0.2331 | 0.2343 |  |  |
| 32snp | 0.2523 | 0.2525 | 0.2521 | 0.2518 | 0.2519 | 0.2531 |  |
| 64snp | 0.2747 | 0.2741 | 0.2736 | 0.2727 | 0.2726 | 0.2727 | 0.2729 |

## Mean MAP accuracy (higher is better)

| requested window | block 1snp | block 2snp | block 4snp | block 8snp | block 16snp | block 32snp | block 64snp |
|---|---|---|---|---|---|---|---|
| 1snp | 0.8434 |  |  |  |  |  |  |
| 2snp | 0.8430 | 0.8424 |  |  |  |  |  |
| 4snp | 0.8430 | 0.8427 | 0.8415 |  |  |  |  |
| 8snp | 0.8422 | 0.8422 | 0.8414 | 0.8402 |  |  |  |
| 16snp | 0.8403 | 0.8402 | 0.8403 | 0.8399 | 0.8386 |  |  |
| 32snp | 0.8373 | 0.8372 | 0.8374 | 0.8368 | 0.8359 | 0.8352 |  |
| 64snp | 0.8324 | 0.8328 | 0.8325 | 0.8323 | 0.8316 | 0.8312 | 0.8306 |

## Mean posterior probability of the true allele

| requested window | block 1snp | block 2snp | block 4snp | block 8snp | block 16snp | block 32snp | block 64snp |
|---|---|---|---|---|---|---|---|
| 1snp | 0.7744 |  |  |  |  |  |  |
| 2snp | 0.7881 | 0.7816 |  |  |  |  |  |
| 4snp | 0.8004 | 0.7982 | 0.7922 |  |  |  |  |
| 8snp | 0.8107 | 0.8100 | 0.8079 | 0.8038 |  |  |  |
| 16snp | 0.8180 | 0.8175 | 0.8171 | 0.8152 | 0.8132 |  |  |
| 32snp | 0.8211 | 0.8209 | 0.8204 | 0.8194 | 0.8182 | 0.8171 |  |
| 64snp | 0.8205 | 0.8207 | 0.8204 | 0.8200 | 0.8191 | 0.8185 | 0.8182 |

## Effective window (SNP equivalents at the panel's mean density)

| requested window | block 1snp | block 2snp | block 4snp | block 8snp | block 16snp | block 32snp | block 64snp |
|---|---|---|---|---|---|---|---|
| 1snp | 1.00 |  |  |  |  |  |  |
| 2snp | 2.00 | 2.00 |  |  |  |  |  |
| 4snp | 4.00 | 4.00 | 4.00 |  |  |  |  |
| 8snp | 7.99 | 7.99 | 8.00 | 8.00 |  |  |  |
| 16snp | 15.99 | 15.99 | 16.00 | 16.00 | 16.00 |  |  |
| 32snp | 31.98 | 31.98 | 32.00 | 32.00 | 32.00 | 32.00 |  |
| 64snp | 63.96 | 63.96 | 64.00 | 64.00 | 64.00 | 64.00 | 64.00 |

## Effective block (SNP equivalents at the panel's mean density)

| requested window | block 1snp | block 2snp | block 4snp | block 8snp | block 16snp | block 32snp | block 64snp |
|---|---|---|---|---|---|---|---|
| 1snp | 1.00 |  |  |  |  |  |  |
| 2snp | 1.00 | 2.00 |  |  |  |  |  |
| 4snp | 1.00 | 2.00 | 4.00 |  |  |  |  |
| 8snp | 1.00 | 2.00 | 4.00 | 8.00 |  |  |  |
| 16snp | 1.00 | 2.00 | 4.00 | 8.00 | 16.00 |  |  |
| 32snp | 1.00 | 2.00 | 4.00 | 8.00 | 16.00 | 32.00 |  |
| 64snp | 1.00 | 2.00 | 4.00 | 8.00 | 16.00 | 32.00 | 64.00 |

## Effective window width (bp)

| requested window | block 1snp | block 2snp | block 4snp | block 8snp | block 16snp | block 32snp | block 64snp |
|---|---|---|---|---|---|---|---|
| 1snp | 377 |  |  |  |  |  |  |
| 2snp | 754 | 754 |  |  |  |  |  |
| 4snp | 1508 | 1508 | 1509 |  |  |  |  |
| 8snp | 3016 | 3016 | 3018 | 3018 |  |  |  |
| 16snp | 6032 | 6032 | 6036 | 6036 | 6036 |  |  |
| 32snp | 12064 | 12064 | 12072 | 12072 | 12072 | 12072 |  |
| 64snp | 24128 | 24128 | 24144 | 24144 | 24144 | 24144 | 24144 |

## Effective block width (bp)

| requested window | block 1snp | block 2snp | block 4snp | block 8snp | block 16snp | block 32snp | block 64snp |
|---|---|---|---|---|---|---|---|
| 1snp | 377 |  |  |  |  |  |  |
| 2snp | 377 | 754 |  |  |  |  |  |
| 4snp | 377 | 754 | 1509 |  |  |  |  |
| 8snp | 377 | 754 | 1509 | 3018 |  |  |  |
| 16snp | 377 | 754 | 1509 | 3018 | 6036 |  |  |
| 32snp | 377 | 754 | 1509 | 3018 | 6036 | 12072 |  |
| 64snp | 377 | 754 | 1509 | 3018 | 6036 | 12072 | 24144 |

## Blocks per window

| requested window | block 1snp | block 2snp | block 4snp | block 8snp | block 16snp | block 32snp | block 64snp |
|---|---|---|---|---|---|---|---|
| 1snp | 1.00 |  |  |  |  |  |  |
| 2snp | 2.00 | 1.00 |  |  |  |  |  |
| 4snp | 4.00 | 2.00 | 1.00 |  |  |  |  |
| 8snp | 8.00 | 4.00 | 2.00 | 1.00 |  |  |  |
| 16snp | 16.00 | 8.00 | 4.00 | 2.00 | 1.00 |  |  |
| 32snp | 32.00 | 16.00 | 8.00 | 4.00 | 2.00 | 1.00 |  |
| 64snp | 64.00 | 32.00 | 16.00 | 8.00 | 4.00 | 2.00 | 1.00 |

## Wall-clock runtime (s)

| requested window | block 1snp | block 2snp | block 4snp | block 8snp | block 16snp | block 32snp | block 64snp |
|---|---|---|---|---|---|---|---|
| 1snp | 80.3 |  |  |  |  |  |  |
| 2snp | 73.2 | 54.8 |  |  |  |  |  |
| 4snp | 62.9 | 43.8 | 33.5 |  |  |  |  |
| 8snp | 55.7 | 40.0 | 30.0 | 22.1 |  |  |  |
| 16snp | 73.8 | 38.3 | 32.9 | 24.7 | 20.7 |  |  |
| 32snp | 53.9 | 43.8 | 25.8 | 18.9 | 15.6 | 14.5 |  |
| 64snp | 62.8 | 31.3 | 25.8 | 16.1 | 13.9 | 15.0 | 14.3 |

Lowest mean Brier: window=2snp, block=1snp (0.2104).

