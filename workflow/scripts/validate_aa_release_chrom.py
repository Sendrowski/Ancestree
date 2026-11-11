"""One chromosome of the ancestral-allele release against the Ensembl EPO
ancestral sequence.

Agreement counts the positions at which the release's MAP base equals EPO's
base, among the positions both annotate, by the run that set the position
(sample or reference), its CpG context, whether the sampled haplotypes carry
two bases there and EPO's confidence (upper case high, lower case low). The
posterior mass the release puts on EPO's base is summed over the same strata.

Spectra are the unfolded site frequency spectra of the sampled haplotypes over
the positions the sample run annotates with every haplotype called, bin ``k``
counting positions at which ``k`` haplotypes carry a derived base (bin ``n``
the divergence sites). Each spectrum is restricted to a position set:
``all`` every such position, ``epo`` those EPO calls, ``epo_high`` those EPO
calls in upper case, each also split by CpG context (suffix ``_noncpg`` or
``_cpg``). Under the release a position adds its posterior
probability of each base to the bin of that base (``posterior``) or adds one
to the bin of its MAP base (``map``). Under EPO it adds one to the bin of
EPO's base.

Output: a JSON with ``chrom``, ``n_haplotypes``, ``spectra`` (name to list of
``n + 1`` counts), ``agreement`` (records with the strata, ``n``, ``agree``
and ``mass``), ``n_annotated``, ``n_sample_run`` (annotated by the sample run),
``n_confident`` (MAP posterior at least 0.9), ``n_polymorphic`` (sample-run
positions at which the haplotypes carry two bases), ``n_epo_called`` (positions EPO calls on the
chromosome) and ``n_epo_only`` (EPO calls the release leaves unannotated).
"""
import json
from pathlib import Path

import numpy as np

try:
    in_release = list(snakemake.input.release)  # type: ignore[name-defined]
    in_panel = list(snakemake.input.panel)  # type: ignore[name-defined]
    in_meta = list(snakemake.input.meta)  # type: ignore[name-defined]
    in_epo = snakemake.input.epo  # type: ignore[name-defined]
    in_haplotypes = snakemake.input.haplotypes  # type: ignore[name-defined]
    out_json = snakemake.output.json  # type: ignore[name-defined]
    chrom = snakemake.params.chrom  # type: ignore[name-defined]
except NameError:
    chrom = "chr21"
    regions = ["chr21_12500000_18750000", "chr21_18750000_25M"]
    in_release = [f"results/data/aa_release_t2t_{r}.npz" for r in regions]
    in_panel = [f"results/data/aa_panel_t2t_{r}.npz" for r in regions]
    in_meta = [f"results/data/aa_panel_t2t_{r}_meta.json" for r in regions]
    in_epo = "external/ensembl_epo/homo_sapiens_ancestor_GRCh38/homo_sapiens_ancestor_21.fa"
    in_haplotypes = f"results/data/aa_1kg_haplotypes_{chrom}.npz"
    out_json = "results/data/aa_validation_t2t_chr21.json"


def read_fasta(path: str) -> np.ndarray:
    """The single sequence of a FASTA file as bytes, index ``i`` holding
    1-based position ``i + 1``."""
    with open(path, "rb") as f:
        f.readline()
        return np.frombuffer(f.read().replace(b"\n", b""), np.uint8)


#: Base index (0..3 for A/C/G/T) of each byte, -1 for anything else.
CODE = np.full(256, -1, np.int8)
for i, b in enumerate(b"ACGT"):
    CODE[b] = i
    CODE[b + 32] = i

epo_seq = read_fasta(in_epo)
epo_base = CODE[epo_seq]
epo_high = (epo_seq >= ord("A")) & (epo_seq <= ord("Z")) & (epo_base >= 0)
n_epo_called = int((epo_base >= 0).sum())
haps = np.load(in_haplotypes)
missing_pos = haps["pos"][(haps["hap"] < 0).any(1)].astype(np.int64)

n_hap = None
spectra: dict[str, np.ndarray] = {}
records: dict[tuple, list] = {}
n_annotated = 0
n_sample_run = 0
n_confident = 0
n_polymorphic = 0
n_epo_both = 0

for path_release, path_panel, path_meta in zip(in_release, in_panel, in_meta):
    rel = np.load(path_release)
    if len(rel["pos"]) == 0:
        continue
    panel = np.load(path_panel)
    with open(path_meta, encoding="utf-8") as f:
        start = int(json.load(f)["start"])
    pos = rel["pos"].astype(np.int64)
    post = rel["post"].astype(np.float64)
    ref = rel["ref"].astype(np.int64)
    sample_run = rel["ingroup"] == 0
    cpg = rel["cpg"].astype(bool)
    n_annotated += len(pos)
    n_sample_run += int(sample_run.sum())
    n_confident += int((post.max(1) >= 0.9).sum())
    if n_hap is None:
        n_hap = int(panel["sample"].shape[1])
        for name in ("posterior_all", "map_all", "posterior_epo", "map_epo", "epo_epo",
                     "posterior_epo_high", "map_epo_high", "epo_epo_high"):
            for context in ("", "_noncpg", "_cpg"):
                spectra[name + context] = np.zeros(n_hap + 1)

    # Haplotype counts of each base: n copies of the reference base off the
    # panel rows, the haplotypes' own bases on them.
    r = pos - start
    counts = np.zeros((len(pos), 4), np.int64)
    counts[np.arange(len(pos)), ref] = n_hap
    called = ~np.isin(pos, missing_pos)
    row_of = np.full(int(r.max()) + 1, -1, np.int64)
    in_range = panel["pos"] <= r.max()
    row_of[panel["pos"][in_range]] = np.flatnonzero(in_range)
    k = row_of[r]
    on_row = k >= 0
    hap = panel["sample"][k[on_row]]
    counts[on_row] = np.stack([(hap == b).sum(1) for b in range(4)], axis=1)
    called[on_row] = (hap >= 0).all(1)
    polymorphic = (counts > 0).sum(1) >= 2
    n_polymorphic += int((polymorphic & sample_run).sum())

    epo = epo_base[pos - 1]
    high = epo_high[pos - 1]
    has_epo = epo >= 0
    n_epo_both += int(has_epo.sum())
    map_base = post.argmax(1)

    # Agreement strata.
    mass_epo = np.where(has_epo, post[np.arange(len(pos)), np.maximum(epo, 0)], 0.0)
    agree = has_epo & (map_base == epo)
    key = (sample_run.astype(np.int64) * 8 + cpg * 4 + polymorphic * 2 + high)[has_epo]
    for code in np.unique(key):
        sel = np.flatnonzero(has_epo)[key == code]
        rec = records.setdefault(int(code), [0, 0, 0.0])
        rec[0] += len(sel)
        rec[1] += int(agree[sel].sum())
        rec[2] += float(mass_epo[sel].sum())

    # Spectra over the sample run's fully called positions.
    keep = sample_run & called
    derived = n_hap - counts[keep]  # (m, 4) derived count under each base
    p = post[keep]
    sets = {"all": np.ones(keep.sum(), bool), "epo": has_epo[keep], "epo_high": high[keep]}
    cpg_keep = cpg[keep]
    sets = {f"{label}{context}": mask & c for label, mask in sets.items()
            for context, c in (("", True), ("_noncpg", ~cpg_keep), ("_cpg", cpg_keep))}
    for label, mask in sets.items():
        d, pp = derived[mask], p[mask]
        spectra[f"posterior_{label}"] += np.bincount(
            d.ravel(), weights=pp.ravel(), minlength=n_hap + 1)
        m = map_base[keep][mask]
        spectra[f"map_{label}"] += np.bincount(
            d[np.arange(len(m)), m], minlength=n_hap + 1)
        if not label.startswith("all"):
            e = epo[keep][mask]
            spectra[f"epo_{label}"] += np.bincount(
                d[np.arange(len(e)), e], minlength=n_hap + 1)

agreement = [dict(run="sample" if code >= 8 else "reference", cpg=bool(code & 4),
                  polymorphic=bool(code & 2), epo_high=bool(code & 1),
                  n=v[0], agree=v[1], mass=v[2]) for code, v in sorted(records.items())]
out = dict(chrom=chrom, n_haplotypes=n_hap, n_annotated=n_annotated,
           n_sample_run=n_sample_run, n_confident=n_confident, n_polymorphic=n_polymorphic,
           n_epo_called=n_epo_called, n_epo_only=n_epo_called - n_epo_both,
           agreement=agreement, spectra={k: v.tolist() for k, v in spectra.items()})
Path(out_json).parent.mkdir(parents=True, exist_ok=True)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(out, f)
print(f"validate_aa_release_chrom: {chrom}, {n_annotated:,} annotated, "
      f"{n_epo_both:,} also called by EPO -> {out_json}", flush=True)
