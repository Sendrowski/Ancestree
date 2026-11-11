# Kernel benchmark — all three modes on one shared dataset

Simulation (msprime, seed=42): 17 ingroup + 3 outgroups (splits [50000, 100000, 150000] gens), length=100,000,000 bp, mu=1.25e-08, Ne=10,000, JC69 — 778,467 sites, 249,591 trees. Every config runs in its own subprocess (one config per process), so peak RSS is that config's alone; the parent sim wall is excluded.

| configuration | runtime (s) | peak mem (GB) |
|---|---:|---:|
| ARG mode / 1w | 72.4 | 0.6 |
| ARG mode / 2w | 41.7 | 0.7 |
| ARG mode / 4w | 23.1 | 0.6 |
| ARG mode / 8w | 14.4 | 0.6 |
| fixed-tree mode / 1w | 21.8 | 0.6 |
| fixed-tree mode / 2w | 24.2 | 0.6 |
| local-tree mode / 1 thread | 349.3 | 1.2 |
| local-tree mode / 2 threads | 186.5 | 1.2 |
| local-tree mode / 4 threads | 105.6 | 1.2 |
| local-tree mode / 8 threads | 66.0 | 1.2 |
