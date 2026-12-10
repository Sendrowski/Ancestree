"""Regenerate the msprime inputs committed in this directory.

msprime reproduces a seed only within one platform: at 1.4.2 the same seed
gives arm64 macOS and x86-64 Linux different mutation positions and
genotypes. The tests that pin values to these draws therefore read the
committed files, and the pinned values are those of the arm64 macOS draw.
Regenerating on another platform changes the inputs, so the pinned values in
``tests/test_local_tree_geometry.py`` would have to be regenerated with
them.

- ``geometry_rows.npz``: the biallelic A/C/G/T sites of a diploid panel of 4
  individuals over 80 kb, read by ``tests/test_local_tree_geometry.py``.
  ``position`` holds the simulated integer positions, ``alleles`` the
  ``(n_sites, 2)`` alleles, ancestral first, and ``genotypes`` the
  ``(n_sites, 8)`` haplotype genotypes.
- ``continuous_genome.trees``: a continuous-genome JC69 tree sequence of 5
  diploids over 10 kb, read by ``tests/test_posterior.py`` and
  ``tests/test_writers.py``.
- ``short_contigs.npz``: 40 replicate 10 kb contigs of 20 haplotypes, drawn
  on x86-64 Linux, read by ``tests/test_local_tree_geometry.py``. Replicate
  ``r`` holds the sites ``start[r]:start[r + 1]`` of ``position`` and the
  ``(n_sites, 20)`` 0/1 ``genotypes``, and ``tmrca[r]`` is its true mean
  pairwise TMRCA in generations, averaged over the contig.
- ``chunk_geometry_panel.trees``: 5 diploids over 200 kb, drawn on x86-64
  Linux, read by ``tests/test_chunk_geometry.py``.
- ``far_outgroup_pair.npz``: 4 haploids and one outgroup split 2e6
  generations back over 200 kb, read by ``tests/test_saturation.py``:
  ``position`` and the ``(n_sites, 5)`` bases ``tips`` of the polymorphic
  sites, and ``tmrca``, the
  true TMRCA of the first haplotype and the outgroup at the midpoint of each
  2 kb block.

Run from the repository root::

    python tests/fixtures/simulated/generate.py
"""
from pathlib import Path

import msprime
import numpy as np

OUT = Path(__file__).resolve().parent


def geometry_rows():
    """Write ``geometry_rows.npz``."""
    ts = msprime.sim_ancestry(
        4, ploidy=2, sequence_length=80_000, recombination_rate=1e-8,
        population_size=1e4, random_seed=11)
    ts = msprime.sim_mutations(ts, rate=3e-8, random_seed=11)
    position, alleles, genotypes = [], [], []
    for variant in ts.variants():
        if (len(variant.alleles) != 2
                or any(a not in "ACGT" for a in variant.alleles)):
            continue
        position.append(int(variant.site.position))
        alleles.append(variant.alleles)
        genotypes.append(variant.genotypes)
    np.savez_compressed(
        OUT / "geometry_rows.npz", position=np.asarray(position, np.int64),
        alleles=np.asarray(alleles, dtype="<U1"),
        genotypes=np.asarray(genotypes, np.int8))


def continuous_genome():
    """Write ``continuous_genome.trees``."""
    ts = msprime.sim_ancestry(5, sequence_length=10_000,
                              recombination_rate=1e-8, population_size=1e4,
                              random_seed=3, discrete_genome=False)
    ts = msprime.sim_mutations(ts, rate=5e-8, random_seed=4,
                               model=msprime.JC69(), discrete_genome=False)
    ts.dump(OUT / "continuous_genome.trees")


def short_contigs():
    """Write ``short_contigs.npz``."""
    n, length = 20, 10_000
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    position, genotypes, start, tmrca = [], [], [0], []
    for seed in range(1, 41):
        ts = msprime.sim_ancestry(
            n, ploidy=1, sequence_length=length, recombination_rate=1e-8,
            population_size=1e4, random_seed=seed)
        ts = msprime.sim_mutations(ts, rate=1.25e-8, random_seed=seed,
                                   model=msprime.JC69())
        for variant in ts.variants():
            if len(variant.alleles) == 2:
                position.append(int(variant.site.position))
                genotypes.append(variant.genotypes)
        start.append(len(position))
        tmrca.append(sum(np.mean([t.tmrca(a, b) for a, b in pairs]) * t.span
                         for t in ts.trees()) / length)
    np.savez_compressed(
        OUT / "short_contigs.npz", position=np.asarray(position, np.int64),
        genotypes=np.asarray(genotypes, np.int8),
        start=np.asarray(start, np.int64), tmrca=np.asarray(tmrca))


def chunk_geometry_panel():
    """Write ``chunk_geometry_panel.trees``."""
    ts = msprime.sim_ancestry(
        5, ploidy=2, sequence_length=200_000, recombination_rate=1e-8,
        population_size=1e4, random_seed=7)
    ts = msprime.sim_mutations(ts, rate=1.25e-8, random_seed=7)
    ts.dump(OUT / "chunk_geometry_panel.trees")


def far_outgroup_pair():
    """Write ``far_outgroup_pair.npz``."""
    dem = msprime.Demography()
    for name in "ABC":
        dem.add_population(name=name, initial_size=1e3)
    dem.add_population_split(time=2e6, derived=["A", "B"], ancestral="C")
    ts = msprime.sim_ancestry(samples={"A": 4, "B": 1}, ploidy=1,
                              demography=dem, sequence_length=2e5,
                              recombination_rate=1e-8, random_seed=11)
    ts = msprime.sim_mutations(ts, rate=1e-7, model=msprime.JC69(),
                               random_seed=11)
    position, tips = [], []
    for variant in ts.variants():
        if len(set(variant.genotypes)) > 1:
            position.append(int(variant.site.position))
            tips.append([variant.alleles[i] for i in variant.genotypes])
    mids = (np.arange(100) + 0.5) * 2000
    np.savez_compressed(
        OUT / "far_outgroup_pair.npz", position=np.asarray(position, np.int64),
        tips=np.asarray(tips, dtype="S1"),
        tmrca=np.array([ts.at(x).tmrca(0, 4) for x in mids]))


if __name__ == "__main__":
    geometry_rows()
    continuous_genome()
    short_contigs()
    chunk_geometry_panel()
    far_outgroup_pair()
