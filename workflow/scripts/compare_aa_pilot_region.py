"""The release estimates of one chr1 segment against the manuscript's EPO
comparison, at the positions both score.

The common positions are the rows of the manuscript's EPO panel (the MSL site
set, varying among the 20 haplotypes and nine EPO outgroups) that each release
alignment annotates from the haplotypes. Every estimate is reduced, with the
haplotype counts of the manuscript's panel, to the unfolded spectrum and the
divergence counts by CpG context. The manuscript's estimate combines its
local-tree runs under the mutation map as the release does: the ingroup MRCA
where the haplotypes carry two bases, the ingroup--Pan node elsewhere.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _epo_common import summarise  # noqa: E402

try:
    in_panel = snakemake.input.panel  # type: ignore[name-defined]
    in_panel_meta = snakemake.input.panel_meta  # type: ignore[name-defined]
    in_mrca = snakemake.input.mrca  # type: ignore[name-defined]
    in_node = snakemake.input.node  # type: ignore[name-defined]
    in_release = dict(zip(snakemake.params.alignments, snakemake.input.release))  # type: ignore[name-defined]
    out_json = snakemake.output.json  # type: ignore[name-defined]
except NameError:
    region = "chr1_143750000_150M"
    in_panel = f"results/data/epo_panel_{region}.npz"
    in_panel_meta = f"results/data/epo_panel_{region}_meta.json"
    in_mrca = f"results/data/epo_local_tree_{region}_sample_mrca_roulette_rate_out9.npz"
    in_node = f"results/data/epo_local_tree_{region}_sample_node_roulette_rate_out9.npz"
    in_release = {a: f"results/data/aa_release_{a}_{region}.npz" for a in ("epo", "t2t")}
    out_json = f"results/data/aa_pilot_{region}.json"

panel = np.load(in_panel)
with open(in_panel_meta, encoding="utf-8") as f:
    start = int(json.load(f)["start"])
pos = start + panel["pos"].astype(np.int64)
sample = panel["sample"]
n = sample.shape[1]
counts = np.stack([(sample == b).sum(1) for b in range(4)], axis=1)
polymorphic = (counts > 0).sum(1) == 2
ms = np.where(polymorphic[:, None], np.load(in_mrca)["post"], np.load(in_node)["post"])

releases = {}
common = np.ones(len(pos), bool)
for name, path in in_release.items():
    rel = np.load(path)
    k = np.searchsorted(rel["pos"], pos)
    k = np.clip(k, 0, max(len(rel["pos"]) - 1, 0))
    hit = (rel["pos"][k] == pos) & (rel["ingroup"][k] == 0) if len(rel["pos"]) else np.zeros(len(pos), bool)
    post = np.full((len(pos), 4), np.nan, np.float32)
    post[hit] = rel["post"][k[hit]]
    releases[name] = post
    common &= hit

epo = panel["epo"]
epo_post = np.zeros((len(pos), 4))
called = epo < 8
epo_post[called, epo[called] % 4] = 1.0
estimates = {"manuscript": ms, **releases, "ensembl_epo": epo_post}
classes = {"non-CpG": ~panel["fast"] & common, "CpG": panel["fast"] & common}

out = dict(n_rows=int(len(pos)), n_common=int(common.sum()),
           n_annotated=dict((name, int((~np.isnan(p[:, 0])).sum())) for name, p in releases.items()),
           summary={}, agreement={})
for name, post in estimates.items():
    c = common & (called if name == "ensembl_epo" else True)
    out["summary"][name] = summarise(np.nan_to_num(post), counts, classes, n, called=c)
for name, post in releases.items():
    a, b = post[common], ms[common]
    out["agreement"][name] = dict(
        n=int(common.sum()),
        map_agreement=int((a.argmax(1) == b.argmax(1)).sum()),
        squared_difference=float(((a - b) ** 2).sum() / 2),
        map_agreement_polymorphic=int((a.argmax(1) == b.argmax(1))[polymorphic[common]].sum()),
        n_polymorphic=int(polymorphic[common].sum()),
    )
Path(out_json).parent.mkdir(parents=True, exist_ok=True)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(out, f)
print(f"compare_aa_pilot_region: {out['n_common']:,} of {out['n_rows']:,} rows in common, "
      f"agreement {json.dumps(out['agreement'])}", flush=True)
