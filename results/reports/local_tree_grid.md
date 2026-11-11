# Local-tree window x block grid

One ingroup-only msprime ARG (n_ingroup=20, mu=1.25e-08, rec_rate=1e-08), true rates given to the inference, perfectly phased genotypes.

Cells scored: 28 of 28 (block <= window only).
True-ARG ceiling mean Brier: 0.1646.

Requested widths label the rows and columns. An explicit block is not capped at the window and the window is rounded up to a whole number of blocks, so the effective-width tables below record what was run.

## Mean Brier score (lower is better)

| requested window | block 1snp | block 2snp | block 4snp | block 8snp | block 16snp | block 32snp | block 64snp |
|---|---|---|---|---|---|---|---|
| 1snp | 0.2103 |  |  |  |  |  |  |
| 2snp | 0.2106 | 0.2134 |  |  |  |  |  |
| 4snp | 0.2130 | 0.2153 | 0.2197 |  |  |  |  |
| 8snp | 0.2201 | 0.2207 | 0.2230 | 0.2277 |  |  |  |
| 16snp | 0.2334 | 0.2333 | 0.2342 | 0.2365 | 0.2456 |  |  |
| 32snp | 0.2520 | 0.2519 | 0.2523 | 0.2528 | 0.2558 | 0.2662 |  |
| 64snp | 0.2741 | 0.2739 | 0.2731 | 0.2733 | 0.2746 | 0.2804 | 0.2912 |

## Mean MAP accuracy (higher is better)

| requested window | block 1snp | block 2snp | block 4snp | block 8snp | block 16snp | block 32snp | block 64snp |
|---|---|---|---|---|---|---|---|
| 1snp | 0.8432 |  |  |  |  |  |  |
| 2snp | 0.8428 | 0.8423 |  |  |  |  |  |
| 4snp | 0.8430 | 0.8425 | 0.8413 |  |  |  |  |
| 8snp | 0.8420 | 0.8418 | 0.8411 | 0.8412 |  |  |  |
| 16snp | 0.8404 | 0.8404 | 0.8400 | 0.8398 | 0.8377 |  |  |
| 32snp | 0.8376 | 0.8377 | 0.8373 | 0.8366 | 0.8357 | 0.8329 |  |
| 64snp | 0.8320 | 0.8324 | 0.8328 | 0.8324 | 0.8312 | 0.8297 | 0.8269 |

## Mean posterior probability of the true allele

| requested window | block 1snp | block 2snp | block 4snp | block 8snp | block 16snp | block 32snp | block 64snp |
|---|---|---|---|---|---|---|---|
| 1snp | 0.7882 |  |  |  |  |  |  |
| 2snp | 0.7947 | 0.7979 |  |  |  |  |  |
| 4snp | 0.8033 | 0.8050 | 0.8080 |  |  |  |  |
| 8snp | 0.8119 | 0.8127 | 0.8136 | 0.8154 |  |  |  |
| 16snp | 0.8184 | 0.8187 | 0.8189 | 0.8190 | 0.8194 |  |  |
| 32snp | 0.8213 | 0.8214 | 0.8211 | 0.8207 | 0.8203 | 0.8195 |  |
| 64snp | 0.8204 | 0.8206 | 0.8207 | 0.8201 | 0.8192 | 0.8183 | 0.8170 |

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
| 1snp | 91.4 |  |  |  |  |  |  |
| 2snp | 89.8 | 74.4 |  |  |  |  |  |
| 4snp | 84.5 | 61.1 | 48.7 |  |  |  |  |
| 8snp | 79.1 | 50.0 | 31.8 | 26.6 |  |  |  |
| 16snp | 75.7 | 45.6 | 31.0 | 23.4 | 19.4 |  |  |
| 32snp | 72.9 | 44.4 | 27.2 | 19.0 | 16.6 | 14.9 |  |
| 64snp | 80.4 | 45.1 | 30.5 | 19.9 | 16.2 | 12.5 | 13.2 |

Lowest mean Brier: window=1snp, block=1snp (0.2103).

