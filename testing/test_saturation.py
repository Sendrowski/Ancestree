"""The multiple-hit factor of the pairwise HMM's emission (``SaturationCurve``)."""
import msprime
import numpy as np
import pytest

from ancestree import GTR, HKY, JC69, LocalTreeBuilder, SaturationCurve
from ancestree.sites import Site

PI = np.array([0.3, 0.2, 0.2, 0.3])


def _map(rates, fractions, length=1000.0):
    """A rate map holding each rate over its base-pair fraction."""
    position = np.concatenate([[0.0], np.cumsum(fractions) * length])
    return msprime.RateMap(position=position, rate=rates)


@pytest.mark.parametrize("t, expected", [
    (1.0, 0.99999997207852),
    (1e5, 0.997224483796187),
    (1e6, 0.973633570111468),
    (1e7, 0.813460759517098),
    (1e9, 0.0339449408571677),
])
def test_matches_the_matrix_exponential(t, expected):
    """:math:`S(t)` of HKY on a two-rate map against an mpmath evaluation of
    ``1 - sum_i pi_i [exp(2 r t Q)]_ii`` at 50 digits."""
    curve = SaturationCurve(HKY(kappa=4.0), _map([1e-8, 1e-7], [0.99, 0.01]),
                            pi=PI)
    assert curve(np.array([t]))[0] == pytest.approx(expected, rel=1e-13)


def test_is_one_at_time_zero_and_falls_as_one_over_t():
    """:math:`S(0) = 1`, and deep times saturate at
    :math:`(1 - \\sum_i \\pi_i^2) / 2 r t` (JC69: :math:`3 / 8 r t`)."""
    curve = SaturationCurve(JC69(), 1.25e-8)
    assert curve(np.array([0.0, 1e-6]))[0] == 1.0
    assert curve(np.array([1e-6]))[0] == pytest.approx(1.0, abs=1e-13)
    assert curve(np.array([1e12]))[0] == pytest.approx(
        3.0 / (8.0 * 1.25e-8 * 1e12), rel=1e-12)


def test_a_zero_rate_adds_to_neither_sum():
    """A zero-rate stretch leaves :math:`S` at that of the remaining rates,
    and a map of rate zero alone gives :math:`S \\equiv 1`."""
    t = np.geomspace(1e2, 1e8, 7)
    mixed = SaturationCurve(GTR(), _map([0.0, 2e-8], [0.5, 0.5]), pi=PI)
    single = SaturationCurve(GTR(), 2e-8, pi=PI)
    np.testing.assert_allclose(mixed(t), single(t), rtol=1e-14)
    zero = SaturationCurve(GTR(), _map([0.0], [1.0]), pi=PI)
    assert np.all(zero(t) == 1.0)


def test_far_outgroup_pair_is_dated_at_its_truth():
    """A pair separated by a 2e6-generation split at a 1e-7 rate differs at
    about 0.4 sites per site under multiple hits. The linear emission mean
    ``2 mu t B`` dated it at 0.76 of its true TMRCA, the saturated one at
    its truth."""
    dem = msprime.Demography()
    for name in "ABC":
        dem.add_population(name=name, initial_size=1e3)
    dem.add_population_split(time=2e6, derived=["A", "B"], ancestral="C")
    ts = msprime.sim_ancestry(samples={"A": 4, "B": 1}, ploidy=1,
                              demography=dem, sequence_length=2e5,
                              recombination_rate=1e-8, random_seed=11)
    ts = msprime.sim_mutations(ts, rate=1e-7, model=msprime.JC69(),
                               random_seed=11)
    names = [f"h{i}" for i in range(4)] + ["out"]
    sites = []
    for v in ts.variants():
        g = [v.alleles[i] for i in v.genotypes]
        if len(set(g)) > 1:
            sites.append(Site(chrom="1", pos=int(v.site.position),
                              alleles=tuple(sorted(set(g))),
                              tip_alleles=dict(zip(names, g))))
    builder = LocalTreeBuilder(
        sites, mu=1e-7, rec_rate=1e-8, sample_names=names,
        sequence_length=ts.sequence_length, block_size=2000, window="10kb",
        time_grid=np.geomspace(1e2, 1e7, 101))
    estimate = builder.block_tmrcas[3]  # the (h0, out) pair
    mids = (np.arange(estimate.size) + 0.5) * 2000
    truth = np.mean([ts.at(x).tmrca(0, 4) for x in mids])
    assert truth == pytest.approx(2001761.451398918, rel=1e-9)
    assert estimate.mean() == pytest.approx(1999202.4847438864, rel=1e-6)
    assert estimate.mean() / truth == pytest.approx(1.0, abs=0.01)
