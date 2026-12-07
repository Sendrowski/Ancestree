"""The per-pair coalescent prior of the local-tree HMM.

Each pair's prior over the time bins is the exponential of its mean
coalescence time refined by a fixed number of EM steps on its blocks
(``PairwiseCoalescentHMM._em_prior``), and the ensemble draws within a bin
from its log-linearly interpolated density (``within_bin_shape``).
"""
import itertools

import numpy as np
import pytest

from ancestree import JC69, LocalTreeBuilder, PairwiseCoalescentHMM
from ancestree._ensemble import (SegmentEnsemble, paths_to_condensed,
                                 within_bin_shape)
from ancestree._smc_kernel import pair_posterior_mean_tmrcas
from ancestree.local_tree_inference import _MIN_PRIOR_BLOCKS, _PRIOR_EM_STEPS
from ancestree.sites import Site

MU, BLOCK = 1.25e-8, 2000


def _prior(counts, **kw):
    """The grid, per-pair prior and mean of ``counts``, as ``_prepare`` builds
    them.

    :return: ``(edges, t_rep, prior, t_bar)``.
    """
    hmm = PairwiseCoalescentHMM(max(counts.shape[0], 2), mu=MU, rec_rate=1e-8,
                                block_size=BLOCK)
    edges, t_rep, lam, log_lam, _r, t_bar = hmm._calibrate(counts, **kw)
    prior0 = np.stack([hmm._coalescent_prior(edges, t) for t in t_bar])
    prior = hmm._em_prior(hmm._exposure_histograms(counts, **kw), lam,
                          log_lam, prior0)
    return edges, t_rep, prior, t_bar


def _counts(rng, times):
    """Poisson block counts of a pair at the given coalescence times."""
    return rng.poisson(2.0 * MU * BLOCK * np.asarray(times))[None]


def test_an_exponential_marginal_is_recovered():
    """Exponential times give a prior of the same mean and lower tail."""
    rng = np.random.default_rng(1)
    m = 4e4
    _, t_rep, prior, _ = _prior(_counts(rng, rng.exponential(m, 20_000)))
    assert prior[0] @ t_rep == pytest.approx(m, rel=0.1)
    assert prior[0][t_rep < m / 2].sum() == pytest.approx(
        1 - np.exp(-0.5), abs=0.06)


def test_the_prior_is_a_fixed_number_of_em_steps_from_the_exponential():
    """The prior equals ``_PRIOR_EM_STEPS`` plain EM steps on the Poisson
    mixture over the pair's blocks, started from the exponential of its mean
    time, with no stopping rule: one step fewer or more gives another prior.
    """
    rng = np.random.default_rng(6)
    counts = _counts(rng, 4e5 + rng.exponential(4e4, 3_000))
    hmm = PairwiseCoalescentHMM(2, mu=MU, rec_rate=1e-8, block_size=BLOCK)
    edges, t_rep, lam, log_lam, _r, t_bar = hmm._calibrate(counts)
    pi = hmm._coalescent_prior(edges, t_bar[0])
    loglik = counts[0][:, None] * log_lam[None] - lam[None]
    f = np.exp(loglik - loglik.max(axis=1, keepdims=True))
    steps = []
    for _ in range(_PRIOR_EM_STEPS + 1):
        pi = pi * ((f / (f @ pi)[:, None]).mean(axis=0))
        steps.append(pi)
    _, _, prior, _ = _prior(counts)
    np.testing.assert_allclose(prior[0], steps[-2], rtol=1e-9, atol=1e-14)
    for other in (steps[-3], steps[-1]):
        assert np.abs(prior[0] - other).max() > 1e-10


def test_a_narrow_shifted_marginal_is_recovered():
    """Times ``4e5 + Exp(4e4)`` give a prior without shallow mass."""
    rng = np.random.default_rng(2)
    _, t_rep, prior, _ = _prior(
        _counts(rng, 4e5 + rng.exponential(4e4, 20_000)))
    assert prior[0] @ t_rep == pytest.approx(4.4e5, rel=0.05)
    assert prior[0][t_rep < 2e5].sum() < 0.01
    assert prior[0][t_rep < 3e5].sum() < 0.1


def test_a_pair_never_called_keeps_the_exponential_of_the_median_mean():
    rng = np.random.default_rng(3)
    counts = rng.poisson(2 * MU * BLOCK * 4e5, size=(3, 400))
    called = np.ones(counts.shape)
    called[0] = 0.0
    edges, _, prior, t_bar = _prior(counts, called=called,
                                    block_sites=np.ones(400))
    hmm = PairwiseCoalescentHMM(3, mu=MU, rec_rate=1e-8, block_size=BLOCK)
    assert t_bar[0] == pytest.approx(float(np.median(t_bar[1:])))
    np.testing.assert_array_equal(prior[0],
                                  hmm._coalescent_prior(edges, t_bar[0]))


def test_a_pair_called_over_few_blocks_keeps_the_exponential():
    rng = np.random.default_rng(4)
    n = 2 * _MIN_PRIOR_BLOCKS
    counts = rng.poisson(2 * MU * BLOCK * 4e5, size=(2, n))
    called = np.ones(counts.shape)
    called[0, _MIN_PRIOR_BLOCKS - 1:] = 0.0
    edges, _, prior, t_bar = _prior(counts, called=called,
                                    block_sites=np.ones(n))
    hmm = PairwiseCoalescentHMM(2, mu=MU, rec_rate=1e-8, block_size=BLOCK)
    np.testing.assert_array_equal(prior[0],
                                  hmm._coalescent_prior(edges, t_bar[0]))
    assert not np.array_equal(prior[1],
                              hmm._coalescent_prior(edges, t_bar[1]))


def test_the_reset_row_holds_the_estimated_prior_without_data():
    """With every block masked the posterior mean stays at the prior mean."""
    rng = np.random.default_rng(5)
    _, t_rep, prior, _ = _prior(
        _counts(rng, 4e5 + rng.exponential(4e4, 5000)))
    r = np.exp(-2e-8 * t_rep * BLOCK)
    lam = 2.0 * MU * t_rep * BLOCK
    pm = pair_posterior_mean_tmrcas(
        np.zeros((1, 400), np.int64), t_rep, lam, np.log(lam), r, prior,
        mask=np.zeros(400, bool))[0]
    np.testing.assert_allclose(pm, prior[0] @ t_rep, rtol=1e-10)


def _density(prior, edges, t_rep, x):
    """Pair 0's within-bin draw density at times ``x``, conditional on the
    bin, from :func:`within_bin_shape` by differencing its inverse CDF."""
    p_lo, piece = within_bin_shape(prior, edges, t_rep)

    def inverse(i, side, v):
        F, c, E, flip = piece[0, i, side]
        v = 1.0 - v if flip else v
        return F * np.exp(c * np.log1p(-v * E))

    out = []
    for xi in x:
        i = int(np.searchsorted(edges, xi, side="right") - 1)
        side = int(xi >= t_rep[i])
        mass = p_lo[0, i] if side == 0 else 1.0 - p_lo[0, i]
        v = np.linspace(0.0, 1.0, 400_001)
        t = inverse(i, side, v)
        dens = mass * np.abs(np.diff(v) / np.diff(t))
        out.append(np.interp(xi, (t[1:] + t[:-1]) / 2, dens) if t[-1] > t[0]
                   else np.interp(xi, ((t[1:] + t[:-1]) / 2)[::-1],
                                  dens[::-1]))
    return np.array(out)


def test_the_within_bin_density_is_continuous_across_bin_edges():
    """The interpolated density ``g`` the draws follow is continuous at each
    bin edge and at each representative time.

    A bin's conditional density is ``g`` over its integral, so ``g`` at a
    point is ``g_i`` times the conditional density there over its value at
    ``t_i``, with ``g_i`` the bin's mass over its width.
    """
    edges = np.geomspace(1e3, 1e6, 6)
    t_rep = np.sqrt(edges[:-1] * edges[1:])
    prior = np.array([[0.1, 0.3, 0.35, 0.2, 0.05]])
    g = prior[0] / np.diff(edges)
    eps = 1e-4
    for i in range(5):
        lo, hi = _density(prior, edges, t_rep,
                          [t_rep[i] * (1 - eps), t_rep[i] * (1 + eps)])
        assert lo == pytest.approx(hi, rel=2e-3)
    for i in range(1, 5):
        below = g[i - 1] * (
            _density(prior, edges, t_rep, [edges[i] * (1 - eps)])[0]
            / _density(prior, edges, t_rep, [t_rep[i - 1] * (1 + eps)])[0])
        above = g[i] * (
            _density(prior, edges, t_rep, [edges[i] * (1 + eps)])[0]
            / _density(prior, edges, t_rep, [t_rep[i] * (1 - eps)])[0])
        assert below == pytest.approx(above, rel=2e-3)


def test_within_bin_draws_follow_the_interpolated_density():
    """The draws in one bin stay inside it, at the interpolated mean."""
    edges = np.array([1e3, 1e4, 1e5, 1e6])
    t_rep = np.sqrt(edges[:-1] * edges[1:])
    prior = np.array([[0.2, 0.7, 0.1]])
    p_lo, piece = within_bin_shape(prior, edges, t_rep)
    K = 20_000
    path = np.ones((1, 1, K), dtype=np.int8)
    out = np.empty((1, K, 1))
    k = np.arange(K, dtype=np.int64)
    paths_to_condensed(path, p_lo, piece, k, k, k + 1, 0,
                       np.zeros(1, np.uint64), np.uint64(9), 0, 0, out)
    draws = out[0, :, 0]
    assert draws.min() >= edges[1] and draws.max() < edges[2]
    grid = np.geomspace(edges[1], edges[2], 200_001)[1:-1]
    g = _density(prior, edges, t_rep, grid[::1000])
    x = grid[::1000]
    assert draws.mean() == pytest.approx(
        np.trapezoid(g * x, x) / np.trapezoid(g, x), rel=0.02)
    # log g is linear in log t between representatives, so the density at
    # the bin's upper edge is the geometric interpolation of g_1 and g_2.
    widths = np.diff(edges)
    g1, g2 = prior[0, 1] / widths[1], prior[0, 2] / widths[2]
    want = np.exp(np.interp(np.log(edges[2]), np.log(t_rep[1:]),
                            np.log([g1, g2])))
    at_edge, at_rep = _density(prior, edges, t_rep,
                               [edges[2] * (1 - 1e-4), t_rep[1] * (1 + 1e-4)])
    assert g1 * at_edge / at_rep == pytest.approx(want, rel=2e-3)


def _deep_outgroup_sites(gap=(120_000, 180_000), L=300_000, seed=0):
    """Two close haplotypes and one deep outgroup, the outgroup uncalled over
    ``gap``.

    The outgroup differs from ``h0`` at 1% of sites, a coalescence time of
    ``0.01 / (2 MU) = 4e5`` generations, and ``h1`` at 0.04%.
    """
    rng = np.random.default_rng(seed)
    ingroup = rng.random(L) < 4e-4
    outgroup = rng.random(L) < 1e-2
    sites = []
    for pos in np.flatnonzero(ingroup | outgroup) + 1:
        tips = {"h0": "A", "h1": "C" if ingroup[pos - 1] else "A",
                "out": "C" if outgroup[pos - 1] else "A"}
        if gap[0] <= pos < gap[1]:
            tips["out"] = None
        if len({a for a in tips.values() if a is not None}) < 2:
            continue
        sites.append(Site(chrom="1", pos=int(pos), alleles=("A", "C"),
                          tip_alleles=tips))
    return sites, ["h0", "h1", "out"], L + 1


def test_a_gapped_deep_outgroup_draws_no_shallow_coalescence():
    """Where a deep outgroup is uncalled, its draws stay near its split.

    With flat emissions the posterior relaxes to the prior. An exponential
    prior of mean ``m`` then drew about a third of the outgroup's times below
    ``m / 2``, placing it next to the ingroup and the reported ingroup ancestor
    far too deep. Over 256 members the shallow fraction is about 1.3% (2.1%
    at most over eight seeds), so the bound clears the draw-to-draw spread.
    """
    sites, names, L = _deep_outgroup_sites()
    builder = LocalTreeBuilder(sites, mu=MU, rec_rate=1e-8,
                               sample_names=names, sequence_length=L)
    ens = SegmentEnsemble(builder, JC69(), 3, [0, 1])
    pair = list(itertools.combinations(range(3), 2)).index((0, 2))
    mid = ens.builder.geometry.windows[ens.needed].mean(axis=1)
    inside = (mid > 130_000) & (mid < 170_000)
    assert inside.sum() >= 5
    draws = np.concatenate([c[:, inside, pair].ravel() for c in ens.draw_chunks(
        256, member_chunk=64, seed=1)])
    shallow = float(np.mean(draws < 2e5))
    assert shallow < 0.05, (
        f"{shallow:.1%} of the gapped outgroup's draws lie below 2e5 "
        "generations, half its coalescence time with h0")
