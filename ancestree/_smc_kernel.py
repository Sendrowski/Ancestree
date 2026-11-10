"""Numba-JIT forward-backward for the pairwise coalescent HMM of
:class:`~ancestree.local_tree_inference.PairwiseCoalescentHMM`.

The hidden state is one of ``T`` discretized coalescent-time bins. Block ``k``
emits its count ``c`` of pairwise differences as ``Poisson(s_k · λ_i)``, with
``λ_i = 2·μ·t_i·block·S(t_i)`` the expected differences over a fully exposed
block of ``block`` base pairs at bin time ``t_i`` (generations), ``μ`` the
reference mutation rate per base pair and generation, ``S`` the multiple-hit
factor of :class:`~ancestree.local_tree_inference.SaturationCurve`, and
``s_k`` the block's exposure
scale (observable base-pair fraction times local mutation rate over the
reference). The transition is

    A[i, j] = r_i · δ_ij + (1 - r_i) · ν_j,    ν_j ∝ π_j · (1 - r_j)

with ``r_i`` the per-block no-recombination probability in bin ``i``, ``δ_ij``
the Kronecker delta and ``π`` the prior over bins. This ``ν`` keeps ``π``
invariant under ``A``, and the diagonal-plus-rank-one form makes a full pass
``O(n_blocks · T)``.
"""
from __future__ import annotations


import numpy as np


from numba import njit, prange  # noqa: F401

# The helpers are inlined so the kernel holds the only compiled copy of them,
# and a cached and a freshly compiled run execute the same reductions.
@njit(cache=True, fastmath=True, inline="always")
def _emission(counts_k, lam, log_lam, s, e):
    """Fill ``e[i] ∝ Poisson(counts_k | s·λ_i)`` for all bins, ``s`` being the
    block's exposure scale. ``e`` is defined up to a positive per-block factor.
    """
    T = lam.shape[0]
    mx = -1.0e300
    for i in range(T):
        ll = -s * lam[i] + counts_k * log_lam[i]
        e[i] = ll
        if ll > mx:
            mx = ll
    for i in range(T):
        e[i] = np.exp(e[i] - mx)


@njit(cache=True, fastmath=True, inline="always")
def _step_r(r, s, rk):
    """Fill ``rk[i] = r[i] ** s``, the no-recombination probability over a
    step of ``s`` nominal blocks (genetic distance in block units).
    """
    T = r.shape[0]
    if s == 1.0:
        for i in range(T):
            rk[i] = r[i]
    else:
        for i in range(T):
            rk[i] = r[i] ** s


@njit(cache=True, fastmath=True, inline="always")
def _reset_row(pi, rk, nu):
    """Fill ``nu[j] ∝ pi[j] · (1 - rk[j])``, the post-recombination row that
    keeps ``pi`` invariant for the step whose no-recombination probability is
    ``rk``.
    """
    T = pi.shape[0]
    tot = 0.0
    for j in range(T):
        v = pi[j] * (1.0 - rk[j])
        nu[j] = v
        tot += v
    if tot > 0.0:
        inv = 1.0 / tot
        for j in range(T):
            nu[j] *= inv
    else:
        for j in range(T):
            nu[j] = pi[j]


@njit(cache=True, inline="always")
def _grid_mean(t_rep, T):
    """Mean of the time grid, the least-committal TMRCA for a dead block."""
    tot = 0.0
    for i in range(T):
        tot += t_rep[i]
    return tot / T


def _pair_posterior_mean_impl(counts, t_rep, lam, log_lam, r, pi, step, mask,
                              escale):
    """Forward-backward posterior-mean TMRCA per block for one pair, compiled
    as :data:`_pair_posterior_mean_jit`. The step from block ``k`` to ``k+1``
    uses ``r[i] ** step[k]``, and a masked block emits uniformly.

    :param counts: ``(n_blocks,)`` int, pairwise differences per block.
    :param t_rep: ``(T,)`` float64, representative time of each bin.
    :param lam: ``(T,)`` float64, Poisson mean ``2·μ·t_i·block·S(t_i)`` per bin.
    :param log_lam: ``(T,)`` float64, ``log(lam)``, precomputed.
    :param r: ``(T,)`` float64, P(no recombination over one nominal
        block | bin). Raised to ``step[k]`` per transition.
    :param pi: ``(T,)`` float64, prior over bins (sums to 1).
    :param step: ``(n_blocks-1,)`` float64, genetic distance of each
        inter-block step in nominal-block units (``1.0`` = adjacent).
    :param mask: ``(n_blocks,)`` bool, emission active per block.
    :param escale: ``(n_blocks,)`` float64, per-block exposure scale of the
        Poisson mean (``1.0`` = fully observed at the reference rate).
    :return: ``(n_blocks,)`` float64 posterior-mean TMRCA per block.
    """
    n = counts.shape[0]
    T = t_rep.shape[0]
    alpha = np.empty((n, T), dtype=np.float64)
    e = np.empty(T, dtype=np.float64)
    rk = np.empty(T, dtype=np.float64)
    nu = np.empty(T, dtype=np.float64)

    # ---- forward (scaled per block) ----
    if mask[0]:
        _emission(counts[0], lam, log_lam, escale[0], e)
    else:
        for i in range(T):
            e[i] = 1.0
    s0 = 0.0
    for i in range(T):
        a = pi[i] * e[i]
        alpha[0, i] = a
        s0 += a
    # An underflowed normaliser resets the row to the prior.
    if s0 > 0.0:
        inv = 1.0 / s0
        for i in range(T):
            alpha[0, i] *= inv
    else:
        for i in range(T):
            alpha[0, i] = pi[i]

    for k in range(1, n):
        if mask[k]:
            _emission(counts[k], lam, log_lam, escale[k], e)
        else:
            for i in range(T):
                e[i] = 1.0
        _step_r(r, step[k - 1], rk)
        _reset_row(pi, rk, nu)
        # S = sum_i alpha[k-1, i] * (1 - r_i)
        S = 0.0
        for i in range(T):
            S += alpha[k - 1, i] * (1.0 - rk[i])
        sk = 0.0
        for j in range(T):
            a = (alpha[k - 1, j] * rk[j] + nu[j] * S) * e[j]
            alpha[k, j] = a
            sk += a
        if sk > 0.0:
            inv = 1.0 / sk
            for j in range(T):
                alpha[k, j] *= inv
        else:
            for j in range(T):
                alpha[k, j] = pi[j]

    # ---- backward + posterior-mean accumulation ----
    pmean = np.empty(n, dtype=np.float64)
    beta = np.empty(T, dtype=np.float64)
    beta_next = np.empty(T, dtype=np.float64)
    for i in range(T):
        beta[i] = 1.0

    g_sum = 0.0
    pm = 0.0
    for i in range(T):
        g = alpha[n - 1, i] * beta[i]
        g_sum += g
        pm += g * t_rep[i]
    # block_tmrcas reserves 0.0 for "never written", so a dead block takes
    # the grid mean.
    pmean[n - 1] = pm / g_sum if g_sum > 0.0 else _grid_mean(t_rep, T)

    for k in range(n - 2, -1, -1):
        if mask[k + 1]:
            _emission(counts[k + 1], lam, log_lam, escale[k + 1], e)
        else:
            for i in range(T):
                e[i] = 1.0
        _step_r(r, step[k], rk)
        _reset_row(pi, rk, nu)
        # Q = sum_j nu_j * e_{k+1}(j) * beta_{k+1}(j)
        Q = 0.0
        for j in range(T):
            Q += nu[j] * e[j] * beta[j]
        bs = 0.0
        for i in range(T):
            b = rk[i] * e[i] * beta[i] + (1.0 - rk[i]) * Q
            beta_next[i] = b
            bs += b
        # An underflowed normaliser resets the row to a flat one.
        if bs > 0.0:
            inv = 1.0 / bs
            for i in range(T):
                beta[i] = beta_next[i] * inv
        else:
            for i in range(T):
                beta[i] = 1.0 / T

        g_sum = 0.0
        pm = 0.0
        for i in range(T):
            g = alpha[k, i] * beta[i]
            g_sum += g
            pm += g * t_rep[i]
        pmean[k] = pm / g_sum if g_sum > 0.0 else _grid_mean(t_rep, T)

    return pmean


_pair_posterior_mean_jit = njit(cache=True, fastmath=True, nogil=True)(
    _pair_posterior_mean_impl
)


def pair_posterior_mean_tmrcas(
    counts: np.ndarray,
    t_rep: np.ndarray,
    lam: np.ndarray,
    log_lam: np.ndarray,
    r: np.ndarray,
    pi: np.ndarray,
    step: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    called: np.ndarray | None = None,
    block_sites: np.ndarray | None = None,
    emit_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Posterior-mean TMRCA per block for every haplotype pair, the pairs run
    in parallel.

    :param counts: ``(P, n_blocks)`` pairwise differences per pair and block.
    :param t_rep: ``(T,)`` representative bin times (generations).
    :param lam: ``(T,)`` Poisson mean ``2·μ·t_i·block·S(t_i)`` per bin.
    :param log_lam: ``(T,)`` ``log(lam)``.
    :param r: ``(T,)`` P(no recombination over one nominal block | bin).
    :param pi: ``(P, T)`` prior over bins of each pair.
    :param step: Optional ``(n_blocks-1,)`` genetic distance of each
        inter-block step in nominal-block units. ``None`` is all ones.
    :param mask: Optional ``(n_blocks,)`` bool of callable blocks. ``None`` is
        all callable. Non-callable blocks emit uniformly.
    :param called: Optional ``(P, n_blocks)`` number of each block's sites at
        which the pair is called. ``None`` is fully called.
    :param block_sites: ``(n_blocks,)`` site count each ``called`` entry is
        out of. Required with ``called``.
    :param emit_scale: Optional ``(n_blocks,)`` exposure scale of each block,
        multiplying the called fraction ``called / block_sites``. ``None`` is
        all ones.
    :return: ``(P, n_blocks)`` posterior-mean TMRCA (generations).
    """
    from concurrent.futures import ThreadPoolExecutor

    import numba

    out = np.empty(np.shape(counts), dtype=np.float64)
    n = out.shape[1]
    if n == 0:
        return out
    t_rep, lam, log_lam, r = (np.ascontiguousarray(a, dtype=np.float64)
                              for a in (t_rep, lam, log_lam, r))
    step = (np.ones(n - 1, dtype=np.float64) if step is None
            else np.ascontiguousarray(step, dtype=np.float64))
    mask = (np.ones(n, dtype=np.bool_) if mask is None
            else np.ascontiguousarray(mask, dtype=np.bool_))

    def one(p):
        escale = None if called is None else called[p] / block_sites
        if emit_scale is not None:
            escale = emit_scale if escale is None else emit_scale * escale
        out[p] = _pair_posterior_mean_jit(
            np.ascontiguousarray(counts[p], dtype=np.int64), t_rep, lam,
            log_lam, r, np.ascontiguousarray(pi[p], dtype=np.float64), step,
            mask, np.ones(n, dtype=np.float64) if escale is None
            else np.ascontiguousarray(escale, dtype=np.float64))

    # The compiled kernel releases the GIL, so the pairs run in parallel on
    # numba's thread budget.
    with ThreadPoolExecutor(max(1, numba.get_num_threads())) as pool:
        list(pool.map(one, range(out.shape[0])))
    return out


@njit(cache=True, parallel=True)
def npmle_priors(cell_c, cell_x, cell_w, offsets, lam, log_lam, prior0,
                 smooth, min_blocks, max_iter, tol, out):
    """Smoothed EM (EMS) estimate of each pair's prior over the bins, as set
    out in :meth:`PairwiseCoalescentHMM._npmle_prior`.

    :param cell_c: Difference count of each cell.
    :param cell_x: Exposure of each cell.
    :param cell_w: Number of blocks in each cell.
    :param offsets: ``(P + 1,)`` cells of pair ``p`` at
        ``offsets[p]:offsets[p + 1]``.
    :param lam: ``(T,)`` full-block Poisson mean per bin.
    :param log_lam: ``(T,)`` ``log(lam)``.
    :param prior0: ``(P, T)`` starting masses, kept by a pair with fewer than
        ``min_blocks`` blocks.
    :param smooth: ``(T, T)`` smoothing matrix, columns summing to one.
    :param min_blocks: Fewest blocks a pair's estimate is made from.
    :param max_iter: Iteration cap.
    :param tol: Largest change of a bin mass at convergence.
    :param out: ``(P, T)`` float64 out.
    """
    P, T = prior0.shape
    for p in prange(P):
        lo, hi = offsets[p], offsets[p + 1]
        n = hi - lo
        W = 0.0
        for h in range(lo, hi):
            W += cell_w[h]
        if W < min_blocks:
            for j in range(T):
                out[p, j] = prior0[p, j]
            continue
        L = np.empty((n, T), np.float64)
        e = np.empty(T, np.float64)
        for h in range(n):
            _emission(cell_c[lo + h], lam, log_lam, cell_x[lo + h], e)
            for j in range(T):
                L[h, j] = e[j]
        pi = prior0[p].copy()
        acc = np.empty(T, np.float64)
        em = np.empty(T, np.float64)
        for _ in range(max_iter):
            for j in range(T):
                acc[j] = 0.0
            for h in range(n):
                den = 0.0
                for j in range(T):
                    den += pi[j] * L[h, j]
                if den > 0.0:
                    g = cell_w[lo + h] / den
                    for j in range(T):
                        acc[j] += g * L[h, j]
            for j in range(T):
                em[j] = pi[j] * acc[j] / W
            diff = 0.0
            for j in range(T):
                v = 0.0
                for i in range(T):
                    v += smooth[j, i] * em[i]
                d = abs(v - pi[j])
                if d > diff:
                    diff = d
                pi[j] = v
            if diff < tol:
                break
        for j in range(T):
            out[p, j] = pi[j]
