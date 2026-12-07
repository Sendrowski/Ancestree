"""Fit the split times of the EPO-matched simulation to the outgroup divergence of real chr1.

Target: for each split node, the mean over its fitted pairs of the real differences per aligned position,
counted on the positions and gaps the simulated replicates carry (replicate ``i`` takes the gaps of the
first ``length`` eligible positions of chunk ``i``). For a pair with mean TMRCA :math:`T` the simulation's
expected differences per position are

.. math::

    p(T) = (1 - f)\\, d(2 T \\mu) + f\\, d(2 T r \\mu), \\qquad d(t) = 1 - \\sum_a \\pi_a \\left[e^{G t}\\right]_{aa},

with :math:`\\mu` the mutation rate per site per generation, :math:`f = 1 / \\text{period}` the share of
sites mutating :math:`r` (``fast_ratio``) times faster, :math:`\\pi` the HKY equilibrium frequencies and
:math:`G` msprime's HKY jump-chain generator (events at rate :math:`\\mu`, silent self-moves included).
Solving :math:`p(T^*) = p_\\text{real}` gives the target mean TMRCA :math:`T^*` in generations, and the split
is :math:`T^*` minus the coalescent excess :math:`E[\\text{TMRCA}] - \\text{split}` measured by simulating the
ancestry of one human and one haplotype per outgroup. The excess depends weakly on the split, so the fit
starts from :math:`T^*` minus twice the ancestral size and iterates, rounding to 1,000 generations, and a
final simulation with mutations reports the simulated over real ratio of every pair. The configured split
times are not read.
"""
import json
import sys
from pathlib import Path

import msprime
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _epo_common import SPECIES  # noqa: E402

try:
    panels = list(snakemake.input.panels)  # type: ignore[name-defined]
    gap_files = list(snakemake.input.gaps)  # type: ignore[name-defined]
    cfg = dict(snakemake.params.config)  # type: ignore[name-defined]
    out_json = snakemake.output.json  # type: ignore[name-defined]
except NameError:
    import glob
    panels = sorted(glob.glob("results/data/epo_panel_*.npz"))
    gap_files = [f"results/data/epo_simulation_gaps_seed{i}.npz" for i in range(1, len(panels) + 1)]
    cfg = dict(
        length=2_000_000, mu=1.25e-8, rec_rate=1e-8, fast_ratio=10.0, period=20, kappa=25.0 / 6.0,
        pi=[0.3, 0.2, 0.2, 0.3],
        ingroup_size=20_000, ancestral_size=30_000, human_pan_ancestral_size=60_000)
    out_json = "results/reports/epo_simulation_splits.json"

#: Length and number of the ancestry replicates per iteration and of the final check.
FIT_LENGTH, FIT_REPLICATES, N_ITERATIONS = 1_000_000, 4, 4
#: Population of each outgroup, in the order of ``SPECIES``.
POPULATIONS = ["C", "B", "G", "O", "N", "M", "F", "V", "X"]
#: Tips of the fit: the human reference, then the outgroups.
NAMES = ["ref"] + SPECIES
#: Split node -> pairs of tip indices into ``NAMES`` whose real divergence it is fitted to.
NODE_PAIRS = dict(CB=[(1, 2)], HCB=[(0, 1), (0, 2)], HCBG=[(0, 3)], GA=[(0, 4)], APE=[(0, 5)],
                  MF=[(6, 7)], MFV=[(6, 8)], CAT=[(0, 6), (0, 7), (0, 8)], ROOT=[(0, 9)])
#: Ancestral population and its two derived populations of every split.
TOPOLOGY = (("CB", ["C", "B"]), ("HCB", ["H", "CB"]), ("HCBG", ["HCB", "G"]), ("GA", ["HCBG", "O"]),
            ("APE", ["GA", "N"]), ("MF", ["M", "F"]), ("MFV", ["MF", "V"]), ("CAT", ["APE", "MFV"]),
            ("ROOT", ["CAT", "X"]))
PAIRS = sorted({p for v in NODE_PAIRS.values() for p in v})


def real_divergence() -> dict:
    """Real differences and aligned positions of every fitted pair, summed over the matched chunks."""
    idx = {s: i for i, s in enumerate(SPECIES)}
    length = int(cfg["length"])
    counts = {p: [0, 0] for p in PAIRS}
    for panel, gap_file in zip(panels, gap_files):
        gaps = np.load(gap_file)["gaps"]
        z = np.load(panel)
        eligible = np.concatenate([np.arange(a, b) for a, b in z["access"]])
        keep = np.isin(z["pos"], eligible) & (z["pos"] <= eligible[length - 1])
        for a, b in PAIRS:
            x = z["reference"][keep] if a == 0 else z["species"][keep, a - 1]
            y = z["species"][keep, b - 1]
            gap_a = np.zeros(length, bool) if a == 0 else gaps[:, a - 1]
            counts[(a, b)][0] += int(np.sum((x >= 0) & (y >= 0) & (x != y)))
            counts[(a, b)][1] += int(np.sum(~gap_a & ~gaps[:, b - 1]))
    return counts


def hky_divergence(t: float) -> float:
    """Expected differences per position of a pair with mean TMRCA ``t`` generations."""
    pi = np.array(cfg["pi"])
    q = np.ones((4, 4)) * pi[None, :]
    for a, b in ((0, 2), (2, 0), (1, 3), (3, 1)):
        q[a, b] *= cfg["kappa"]
    np.fill_diagonal(q, 0)
    jump = q / q.sum(1, keepdims=True).max()
    np.fill_diagonal(jump, 1 - jump.sum(1))
    g = jump - np.eye(4)

    def d(rate):
        return 1 - float((pi * np.diag(expm(g * rate * 2 * t))).sum())

    f = 1 / cfg["period"]
    return (1 - f) * d(cfg["mu"]) + f * d(cfg["mu"] * cfg["fast_ratio"])


def demography(splits: dict) -> msprime.Demography:
    """The EPO-matched demography with the given split times."""
    dem = msprime.Demography()
    dem.add_population(name="H", initial_size=cfg["ingroup_size"])
    for name in POPULATIONS:
        dem.add_population(name=name, initial_size=cfg["ancestral_size"])
    for name in splits:
        dem.add_population(name=name, initial_size=(
            cfg["human_pan_ancestral_size"] if name == "HCB" else cfg["ancestral_size"]))
    for ancestral, derived in TOPOLOGY:
        dem.add_population_split(time=splits[ancestral], derived=derived, ancestral=ancestral)
    dem.sort_events()
    return dem


def simulate(splits: dict, mutations: bool, seed: int) -> dict:
    """Mean TMRCA (``mutations`` false) or differences per position of every fitted pair."""
    samples = [msprime.SampleSet(1, population="H", ploidy=1)] + [
        msprime.SampleSet(1, population=p, ploidy=1) for p in POPULATIONS]
    acc = {p: [] for p in PAIRS}
    period = int(cfg["period"])
    for r in range(FIT_REPLICATES):
        ts = msprime.sim_ancestry(samples=samples, demography=demography(splits), sequence_length=FIT_LENGTH,
                                  recombination_rate=cfg["rec_rate"], random_seed=seed + r)
        if mutations:
            edges = np.unique(np.concatenate([np.arange(0, FIT_LENGTH + 1, period),
                                              np.arange(1, FIT_LENGTH, period)]))
            rates = np.where(edges[:-1] % period == 0, cfg["mu"] * cfg["fast_ratio"], cfg["mu"])
            ts = msprime.sim_mutations(ts, rate=msprime.RateMap(position=edges.astype(float), rate=rates),
                                       random_seed=seed + 1000 + r,
                                       model=msprime.HKY(kappa=cfg["kappa"], equilibrium_frequencies=cfg["pi"]))
            d = ts.divergence([[i] for i in range(len(NAMES))], indexes=PAIRS, mode="site")
        else:
            d = ts.divergence([[i] for i in range(len(NAMES))], indexes=PAIRS, mode="branch") / 2
        for p, v in zip(PAIRS, d):
            acc[p].append(float(v))
    return {p: float(np.mean(v)) for p, v in acc.items()}


real = real_divergence()
real_p = {p: d / n for p, (d, n) in real.items()}
targets = {node: float(np.mean([real_p[p] for p in prs])) for node, prs in NODE_PAIRS.items()}
t_star = {node: brentq(lambda t, p=p: hky_divergence(t) - p, 1.0, 1e8) for node, p in targets.items()}

splits = {n: float(round(t - 2 * (cfg["human_pan_ancestral_size"] if n == "HCB" else cfg["ancestral_size"]),
                         -3)) for n, t in t_star.items()}
history = []
for it in range(N_ITERATIONS):
    tmrca = simulate(splits, False, 100 + 10 * it)
    excess = {n: float(np.mean([tmrca[p] for p in prs])) - splits[n] for n, prs in NODE_PAIRS.items()}
    history.append(dict(splits=dict(splits), excess=excess))
    print("iteration", it, {n: (round(splits[n]), round(excess[n])) for n in splits}, flush=True)
    splits = {n: float(round(max(t_star[n] - excess[n], 1000.0), -3)) for n in splits}
splits = {n: int(v) for n, v in splits.items()}
in_order = (splits["CB"] < splits["HCB"] < splits["HCBG"] < splits["GA"] < splits["APE"] < splits["CAT"]
            < splits["ROOT"] and splits["MF"] < splits["MFV"] < splits["CAT"])

check = simulate(splits, True, 500)
rows = [dict(pair=f"{NAMES[a]}|{NAMES[b]}", real=real_p[(a, b)], real_differences=real[(a, b)][0],
             real_positions=real[(a, b)][1], simulated=check[(a, b)], ratio=check[(a, b)] / real_p[(a, b)])
        for a, b in PAIRS]
for r in rows:
    print("%-40s real %.5f simulated %.5f ratio %.3f" % (r["pair"], r["real"], r["simulated"], r["ratio"]))
print("splits", splits, "in order", in_order, flush=True)

Path(out_json).parent.mkdir(parents=True, exist_ok=True)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(dict(splits=splits, in_order=in_order, targets=targets, t_star=t_star, history=history,
                   check=rows), f, indent=1)
