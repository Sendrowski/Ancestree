# Kernel benchmark — all three modes on one shared dataset

Simulation (msprime, seed=42): 17 ingroup + 3 outgroups (splits [50000, 100000, 150000] gens), length=100,000,000 bp, mu=1.25e-08, Ne=10,000, JC69 — 778,467 sites, 249,591 trees. Every config runs in its own subprocess (one config per process), so peak memory is that config's alone; the parent sim wall is excluded.

| configuration | runtime (s) | peak mem (GB) |
|---|---:|---:|
| ARG mode / 1w | 67.4 | 0.6 |
| ARG mode / 2w | 41.3 | 1.1 |
| ARG mode / 4w | 22.4 | 1.2 |
| ARG mode / 8w | 13.5 | 1.4 |
| fixed-tree mode / 1w | 21.0 | 0.6 |
| fixed-tree mode / 2w | 22.7 | 0.7 |
| local-tree mode / 1 thread | 252.2 | 1.2 |
| local-tree mode / 2 threads | 138.4 | 1.2 |
| local-tree mode / 4 threads | 80.2 | 1.2 |
| local-tree mode / 8 threads | 49.9 | 1.2 |
