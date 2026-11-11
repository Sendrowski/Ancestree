"""The window-mean TMRCAs ``paths_to_condensed`` reduces the sampled paths to.

A run of blocks in one bin shares one within-bin draw, keyed on the run's
first block in the window, so a window's mean is the run-length-weighted mean
of one draw per run.
"""
import time

import numpy as np

from ancestree._ensemble import (_M1, _M2, _member_key, _mix64, _split,
                                 paths_to_condensed, within_bin_shape)

EDGES = np.array([1e3, 3e3, 1e4, 3e4, 1e5, 1e6])
T_REP = np.sqrt(EDGES[:-1] * EDGES[1:])


def _shape(n_pairs, rng):
    prior = rng.dirichlet(np.ones(len(T_REP)), size=n_pairs)
    return within_bin_shape(prior, EDGES, T_REP)


def _naive(path, p_lo, piece, needed, blk_lo, blk_hi, w0, pair_key, key,
           member0, block0, n_w):
    """Per-block reference: every block draws again at its run's start."""
    M, P, _ = path.shape
    out = np.empty((M, n_w, P))
    for wi in range(n_w):
        w = needed[w0 + wi]
        lo, hi = blk_lo[w], blk_hi[w]
        for b in range(M):
            mem = np.uint64(_member_key(key, np.int64(member0 + b)))
            for pp in range(P):
                vals = []
                for k in range(lo, hi):
                    i = path[b, pp, k]
                    j = k
                    while j > lo and path[b, pp, j - 1] == i:
                        j -= 1
                    with np.errstate(over="ignore"):
                        st = np.uint64(_mix64(
                            mem ^ pair_key[pp] * _M1
                            ^ np.uint64(block0 + j + 1) * _M2))
                    _, u = _split(st)
                    pl = p_lo[pp, i]
                    side, v = (0, u / pl) if u < pl else (1, (u - pl) / (1 - pl))
                    F, c, E, flip = piece[pp, i, side]
                    v = 1.0 - v if flip else v
                    vals.append(F * np.exp(c * np.log1p(-v * E)))
                out[b, wi, pp] = np.mean(vals)
    return out


def test_window_means_match_a_per_block_reference():
    """Over random paths with runs crossing window edges, one-block windows,
    a window-block offset and nonzero member and genome-block offsets, each
    window mean is the per-block mean of the run-keyed draws."""
    rng = np.random.default_rng(3)
    M, P, K = 3, 4, 60
    p_lo, piece = _shape(P, rng)
    # Sticky paths, so most runs span several blocks.
    path = np.empty((M, P, K), np.int8)
    path[:, :, 0] = rng.integers(0, len(T_REP), (M, P))
    for k in range(1, K):
        move = rng.random((M, P)) < 0.25
        path[:, :, k] = np.where(move, rng.integers(0, len(T_REP), (M, P)),
                                 path[:, :, k - 1])
    edges_blk = np.array([0, 1, 2, 9, 10, 25, 26, 27, 44, 60])
    blk_lo, blk_hi = edges_blk[:-1], edges_blk[1:]
    needed = np.array([0, 1, 3, 4, 5, 7, 8])
    pair_key = rng.integers(0, 2**63, P).astype(np.uint64)
    key, member0, block0 = np.uint64(12345), 5, 1000
    for w0 in (0, 2):
        n_w = len(needed) - w0
        out = np.empty((M, n_w, P))
        paths_to_condensed(path, p_lo, piece, needed, blk_lo, blk_hi, w0,
                           pair_key, key, member0, block0, out)
        want = _naive(path, p_lo, piece, needed, blk_lo, blk_hi, w0,
                      pair_key, key, member0, block0, n_w)
        np.testing.assert_allclose(out, want, rtol=1e-12, atol=0)


def _best_wall(K, n_w, reps=5):
    """Fastest wall of the reduction of one constant path of ``K`` blocks
    split into ``n_w`` equal windows."""
    p_lo, piece = _shape(1, np.random.default_rng(0))
    path = np.ones((1, 1, K), np.int8)
    bl = np.linspace(0, K, n_w + 1).astype(np.int64)
    out = np.empty((1, n_w, 1))
    args = (path, p_lo, piece, np.arange(n_w), bl[:-1], bl[1:], 0,
            np.zeros(1, np.uint64), np.uint64(9), 0, 0, out)
    paths_to_condensed(*args)
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        paths_to_condensed(*args)
        best = min(best, time.perf_counter() - t0)
    return best


def test_reduction_cost_is_linear_in_the_blocks_of_a_window():
    """One window of 20,000 blocks in a single bin costs no more than 20,000
    one-block windows over the same blocks.

    A reduction that redraws per block and rescans each block's run back to its
    start is quadratic in the run length, and measured 150 times slower on the
    single window than on the one-block windows.
    """
    K = 20_000
    assert _best_wall(K, 1) < 5.0 * _best_wall(K, K)
