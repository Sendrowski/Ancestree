# Robustness heatmap — per-cell wall time (seconds)

Times are in seconds for the in-process Ancestree / parsimony / majority methods (per-cell ``time.perf_counter`` around the inference call).

| Method | n_out | baseline | cpg_hypermut | strong_ils | outgroup_clade | slim |
| --- | --- | --- | --- | --- | --- | --- |
| true ARG (oracle) | 0 | 23.1s | 17.0s | 28.7s | 31.5s | 1.5m |
| true ARG (oracle) | 1 | 23.2s | 14.1s | 36.0s | 36.5s | 2.3m |
| true ARG (oracle) | 3 | 27.3s | 15.0s | 37.7s | 40.3s | 2.4m |
| true ARG (oracle) | 10 | 44.1s | 21.9s | 50.3s | 52.2s | 2.7m |
| max-parsimony ($\mu\!\to\!0$) | 0 | 24.1s | 13.2s | 41.7s | 30.2s | 1.6m |
| max-parsimony ($\mu\!\to\!0$) | 1 | 27.7s | 14.9s | 35.9s | 38.2s | 2.3m |
| max-parsimony ($\mu\!\to\!0$) | 3 | 33.3s | 16.1s | 47.4s | 39.8s | 2.5m |
| max-parsimony ($\mu\!\to\!0$) | 10 | 39.2s | 19.6s | 52.1s | 53.9s | 2.7m |
| local-tree mode | 0 | 1.2m | 45.0s | 56.1s | 59.3s | 3.1m |
| local-tree mode | 1 | 1.2m | 46.1s | 1.0m | 1.1m | 5.1m |
| local-tree mode | 3 | 1.3m | 50.3s | 1.2m | 1.1m | 5.3m |
| local-tree mode | 10 | 2.0m | 1.3m | 1.5m | 1.8m | 7.1m |
| SINGER | 0 | 8.20h | 3.40h | 22.58h | 19.07h | 4.63h |
| SINGER | 1 | 11.13h | 4.32h | 25.62h | 29.33h | 7.84h |
| SINGER | 3 | 23.41h | 7.88h | 40.92h | 44.67h | 16.35h |
| SINGER | 10 | 2.7d | 15.25h | 3.5d | 3.5d | 2.5d |
| SINGER (fixed-tree) | 0 | 8.04h | 3.34h | 23.13h | 19.11h | 4.66h |
| SINGER (fixed-tree) | 1 | 10.67h | 3.99h | 30.04h | 26.39h | 7.79h |
| SINGER (fixed-tree) | 3 | 25.44h | 6.91h | 41.33h | 45.00h | 15.03h |
| SINGER (fixed-tree) | 10 | 2.7d | 15.17h | 3.7d | 3.5d | 2.4d |
| tsinfer + tsdate | 0 | 6.8m | 7.2m | 5.8m | 6.2m | 50.9m |
| tsinfer + tsdate | 1 | 6.8m | 7.3m | 6.1m | 6.0m | 1.49h |
| tsinfer + tsdate | 3 | 7.3m | 7.9m | 6.3m | 6.2m | 1.51h |
| tsinfer + tsdate | 10 | 8.3m | 8.9m | 6.6m | 6.8m | 1.41h |
| Relate | 0 | 1.5m | 1.7m | 42.3s | 43.3s | 1.8m |
| Relate | 1 | 1.6m | 1.8m | 49.5s | 51.8s | 2.6m |
| Relate | 3 | 1.9m | 2.3m | 58.2s | 55.0s | 2.9m |
| Relate | 10 | 2.9m | 3.7m | 1.5m | 1.4m | 3.4m |
| fixed-tree mode | 0 | 3.6s | 2.6s | 2.5s | 2.3s | 6.9s |
| fixed-tree mode | 1 | 22.5s | 16.9s | 34.1s | 45.1s | 4.5m |
| fixed-tree mode | 3 | 33.2s | 33.8s | 47.5s | 37.5s | 5.0m |
| fixed-tree mode | 10 | 10.4m | 29.1m | 27.4m | 12.1m | 32.0m |
| fixed-tree (adaptive) | 0 | 6.0s | 5.0s | 6.6s | 6.3s | 9.2s |
| fixed-tree (adaptive) | 1 | 31.6s | 23.9s | 46.4s | 49.3s | 4.9m |
| fixed-tree (adaptive) | 3 | 46.4s | 40.2s | 51.4s | 58.1s | 5.3m |
| fixed-tree (adaptive) | 10 | 10.0m | 29.3m | 28.3m | 12.3m | 32.7m |
| majority outgroup | 0 | 24.4s | 31.9s | 1.6s | 1.8s | 4.8s |
| majority outgroup | 1 | 21.6s | 28.5s | 1.5s | 1.7s | 7.5s |
| majority outgroup | 3 | 22.8s | 29.6s | 1.6s | 1.7s | 7.3s |
| majority outgroup | 10 | 25.7s | 33.9s | 1.7s | 2.0s | 6.6s |
