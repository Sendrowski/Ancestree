"""Chimpanzee sequence of the EPO and T2T-apes alignments on chromosome 1.

Joins the two alignments on GRCh38 position and, over positions where the
human base and both chimpanzee bases are called, reports how often the two
chimpanzee bases differ and the human--chimpanzee divergence under each
alignment, over the whole chromosome, inside the 1000 Genomes strict mask,
and per window. Windows whose chimpanzee bases differ at more than a
threshold fraction of positions are flagged, with the share of the excess
EPO divergence that falls into them.
"""
import json
from pathlib import Path

import numpy as np

try:
    in_epo = list(snakemake.input.epo)  # type: ignore[name-defined]
    in_t2t = snakemake.input.t2t  # type: ignore[name-defined]
    in_mask = snakemake.input.mask  # type: ignore[name-defined]
    out_json = snakemake.output.json  # type: ignore[name-defined]
    out_md = snakemake.output.md  # type: ignore[name-defined]
    window = int(snakemake.params.window)  # type: ignore[name-defined]
    min_called = int(snakemake.params.min_called)  # type: ignore[name-defined]
    threshold = float(snakemake.params.threshold)  # type: ignore[name-defined]
except NameError:
    in_epo = [f"results/data/epo_alignment_chr1_{p}.npz" for p in range(1, 10)]
    in_t2t = "results/data/aa_t2t_alignment_chr1.npz"
    in_mask = "external/aa_release/20160622.allChr.mask.bed"
    out_json = "results/reports/aa_chimp_alignment.json"
    out_md = "results/reports/aa_chimp_alignment.md"
    window, min_called, threshold = 10_000, 1_000, 0.01

CHIMP = "pan_troglodytes"
CHIMP_T2T = "GCA_028858775.2"


def chimp_column(path: str, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positions, human bases and chimpanzee bases of one alignment file."""
    with np.load(path, allow_pickle=False) as z:
        names = [str(s) for s in z["species_names"]]
        return z["pos"], z["human"], z["species"][:, names.index(name)]


# EPO: concatenate the parts and keep one row per position.
parts = [chimp_column(p, CHIMP) for p in in_epo]
epo_pos = np.concatenate([p[0] for p in parts])
epo_human = np.concatenate([p[1] for p in parts])
epo_chimp = np.concatenate([p[2] for p in parts])
del parts
order = np.argsort(epo_pos, kind="stable")
epo_pos, epo_human, epo_chimp = epo_pos[order], epo_human[order], epo_chimp[order]
unique = np.r_[True, epo_pos[1:] != epo_pos[:-1]]
duplicated = np.zeros(len(epo_pos), dtype=bool)
duplicated[1:] = ~unique[1:]
duplicated[:-1] |= ~unique[1:]
keep = ~duplicated
n_epo_duplicated = int(duplicated.sum())
epo_pos, epo_human, epo_chimp = epo_pos[keep], epo_human[keep], epo_chimp[keep]

t2t_pos, t2t_human, t2t_chimp = chimp_column(in_t2t, CHIMP_T2T)

# Join on position.
idx = np.searchsorted(epo_pos, t2t_pos)
idx[idx == len(epo_pos)] = 0
shared = epo_pos[idx] == t2t_pos
pos = t2t_pos[shared]
human = t2t_human[shared]
e_human = epo_human[idx[shared]]
c_epo = epo_chimp[idx[shared]]
c_t2t = t2t_chimp[shared]
del epo_pos, epo_human, epo_chimp, t2t_pos, t2t_human, t2t_chimp, idx, shared

called = (human >= 0) & (e_human == human) & (c_epo >= 0) & (c_t2t >= 0)
n_human_mismatch = int(((human >= 0) & (e_human >= 0) & (e_human != human)).sum())
pos, human, c_epo, c_t2t = pos[called], human[called], c_epo[called], c_t2t[called]

# Strict mask of chr1 (BED, 0-based half-open).
starts, ends = [], []
opener = __import__("gzip").open if str(in_mask).endswith(".gz") else open
with opener(in_mask, "rt") as f:
    for line in f:
        fields = line.split()
        if fields and fields[0] == "chr1":
            starts.append(int(fields[1]))
            ends.append(int(fields[2]))
starts_a, ends_a = np.array(starts), np.array(ends)
k = np.searchsorted(starts_a, pos - 1, side="right") - 1
in_mask_flag = (k >= 0) & (pos - 1 < ends_a[np.maximum(k, 0)])

differ = c_epo != c_t2t
div_epo = c_epo != human
div_t2t = c_t2t != human


def summary(sel: np.ndarray) -> dict:
    """Disagreement and divergence over the selected positions."""
    n = int(sel.sum())
    return dict(
        n_positions=n,
        chimp_disagreement=float(differ[sel].mean()),
        divergence_epo=float(div_epo[sel].mean()),
        divergence_t2t=float(div_t2t[sel].mean()),
    )


whole = summary(np.ones(len(pos), dtype=bool))
masked = summary(in_mask_flag)

# Windows.
w = (pos - 1) // window
n_win = int(w.max()) + 1
count = np.bincount(w, minlength=n_win)
d_count = np.bincount(w, weights=differ, minlength=n_win)
e_count = np.bincount(w, weights=div_epo, minlength=n_win)
t_count = np.bincount(w, weights=div_t2t, minlength=n_win)
usable = count >= min_called
frac = np.divide(d_count, count, out=np.zeros(n_win), where=count > 0)
flagged = usable & (frac > threshold)
excess_total = float(e_count[usable].sum() - t_count[usable].sum())
excess_flagged = float(e_count[flagged].sum() - t_count[flagged].sum())
div_e_flag = e_count[flagged] / count[flagged]
div_t_flag = t_count[flagged] / count[flagged]
div_e_rest = e_count[usable & ~flagged].sum() / count[usable & ~flagged].sum()
div_t_rest = t_count[usable & ~flagged].sum() / count[usable & ~flagged].sum()


def spread(x: np.ndarray) -> dict:
    """Median and 5th/95th percentiles."""
    if len(x) == 0:
        return dict(median=float("nan"), p05=float("nan"), p95=float("nan"))
    return dict(median=float(np.median(x)), p05=float(np.percentile(x, 5)),
                p95=float(np.percentile(x, 95)))


windows = dict(
    window_bp=window, min_called=min_called, threshold=threshold,
    n_usable=int(usable.sum()), n_flagged=int(flagged.sum()),
    positions_flagged=int(count[flagged].sum()),
    positions_usable=int(count[usable].sum()),
    divergence_epo_flagged=spread(div_e_flag),
    divergence_t2t_flagged=spread(div_t_flag),
    divergence_epo_other=float(div_e_rest),
    divergence_t2t_other=float(div_t_rest),
    excess_share_flagged=excess_flagged / excess_total if excess_total else float("nan"),
)
result = dict(
    n_epo_positions_dropped_duplicated=n_epo_duplicated,
    n_human_base_mismatch=n_human_mismatch,
    whole=whole, strict_mask=masked, windows=windows,
)
Path(out_json).parent.mkdir(parents=True, exist_ok=True)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)


def pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:.{digits}f}%"


lines = [
    "# Chimpanzee sequence of the EPO and T2T-apes alignments, chr1",
    "",
    "Positions where the GRCh38 base and the chimpanzee base of both alignments are "
    "called (EPO positions covered by more than one block dropped: "
    f"{n_epo_duplicated:,}; positions where the two alignments' human bases differ, "
    f"excluded: {n_human_mismatch:,}). Chimpanzee disagreement = fraction of positions "
    "whose two chimpanzee bases differ. Divergence = fraction of positions whose "
    "chimpanzee base differs from the human base, under each alignment.",
    "",
    "| positions | n positions | chimpanzee disagreement | human-chimpanzee divergence, EPO "
    "| human-chimpanzee divergence, T2T-apes |",
    "|---|---|---|---|---|",
]
for label, s in [("all", whole), ("inside the strict mask", masked)]:
    lines.append(f"| {label} | {s['n_positions']:,} | {pct(s['chimp_disagreement'])} | "
                 f"{pct(s['divergence_epo'])} | {pct(s['divergence_t2t'])} |")
we, wt = windows["divergence_epo_flagged"], windows["divergence_t2t_flagged"]
lines += [
    "",
    f"Windows of {window:,} bp with at least {min_called:,} such positions: "
    f"{windows['n_usable']:,} ({windows['positions_usable']:,} positions). Flagged: chimpanzee "
    f"disagreement above {pct(threshold, 0)}, {windows['n_flagged']:,} windows "
    f"({windows['positions_flagged']:,} positions).",
    "",
    "| windows | human-chimpanzee divergence, EPO | human-chimpanzee divergence, T2T-apes |",
    "|---|---|---|",
    f"| flagged, median (5th-95th percentile over windows) | {pct(we['median'])} "
    f"({pct(we['p05'])}-{pct(we['p95'])}) | {pct(wt['median'])} ({pct(wt['p05'])}-{pct(wt['p95'])}) |",
    f"| all other usable, pooled | {pct(div_e_rest)} | {pct(div_t_rest)} |",
    "",
    "Share of the excess EPO divergence (EPO minus T2T-apes divergent positions, usable "
    f"windows) that falls into flagged windows: {pct(windows['excess_share_flagged'], 1)}.",
    "",
]
with open(out_md, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
