"""The release README: the template filled with the release's coverage and
validation numbers, the biases of the release-matched simulation, the annotation recipe and the commit the release was built
from.

Template fields are ``{name}`` placeholders, filled by ``str.format``; the
recipe is inserted verbatim.
"""
import json
import tarfile
import tomllib
from pathlib import Path

try:
    in_template = snakemake.input.template  # type: ignore[name-defined]
    in_validation = snakemake.input.validation  # type: ignore[name-defined]
    in_check = snakemake.input.check  # type: ignore[name-defined]
    in_recipe = snakemake.input.recipe  # type: ignore[name-defined]
    in_simulation = snakemake.input.simulation  # type: ignore[name-defined]
    in_provenance = snakemake.input.provenance  # type: ignore[name-defined]
    in_chimp = snakemake.input.chimp  # type: ignore[name-defined]
    out_md = snakemake.output.md  # type: ignore[name-defined]
    params = dict(snakemake.params.fields)  # type: ignore[name-defined]
except NameError:
    in_template = "workflow/templates/aa_release_README.md"
    in_validation = "results/reports/aa_validation_t2t.json"
    in_check = "results/data/aa_recipe_check_t2t.json"
    in_recipe = "workflow/scripts/aa_annotate_vcf.sh"
    in_simulation = "results/reports/aa_simulation.json"
    in_provenance = "results/aa_release/t2t/provenance.tar.gz"
    in_chimp = "results/reports/aa_chimp_alignment.json"
    out_md = "results/aa_release/t2t/README.md"
    params = dict(min_confidence=0.9, min_sample_bp=5000, n_haplotypes=20, cpg_rate_ratio=4.15,
                  n_ensemble=64)

val = json.load(open(in_validation, encoding="utf-8"))
check = json.load(open(in_check, encoding="utf-8"))
tot = val["totals"]
n_annotated = sum(t["n_annotated"] for t in tot.values())
n_sample = sum(t["n_sample_run"] for t in tot.values())
n_confident = sum(t["n_confident"] for t in tot.values())
auto = val["agreement"]["autosomes"]
pct = lambda a, b: f"{100 * a / b:.1f}%"  # noqa: E731
with tarfile.open(in_provenance) as tar:
    commit = tar.extractfile("COMMIT").read().decode().strip()
    dirty = bool(tar.extractfile("uncommitted.diff").read().strip())
    version = tomllib.load(tar.extractfile("pyproject.toml"))["project"]["version"]
windows = json.load(open(in_chimp, encoding="utf-8"))["windows"]

fields = dict(
    params,
    n_annotated=f"{n_annotated:,}",
    pct_sample=pct(n_sample, n_annotated),
    pct_reference=pct(n_annotated - n_sample, n_annotated),
    pct_confident=pct(n_confident, n_annotated),
    n_both=f"{auto['all positions']['n']:,}",
    agree_all=f"{100 * auto['all positions']['agree']:.2f}%",
    agree_poly=f"{100 * auto['sample run, polymorphic']['agree']:.1f}%",
    agree_cpg=f"{100 * auto['CpG']['agree']:.1f}%",
    check_chrom=check["chrom"],
    check_annotated=f"{check['n_annotated']:,}",
    check_records=f"{check['n_records']:,}",
    check_snv=f"{check['n_snv']:,}",
    check_mismatch=check["n_aa_mismatch"],
    check_ref_mismatch=check["n_ref_mismatch"],
    check_diff=f"{100 * check['max_relative_difference']:.2f}%",
    commit=commit + (" (with uncommitted changes)" if dirty else ""),
    version=version,
    chimp_threshold=f"{100 * windows['threshold']:g}%",
    chimp_excess_share=f"{100 * windows['excess_share_flagged']:.1f}%",
    recipe=Path(in_recipe).read_text(encoding="utf-8").rstrip(),
)
spec = val["spectra"]["autosomes"]
for context in ("noncpg", "cpg"):
    post = spec[f"posterior_epo_high_{context}"]
    epo = spec[f"epo_epo_high_{context}"]
    fields[f"epo_highest_{context}"] = f"{100 * (epo[-2] / post[-2] - 1):.1f}%"
    fields[f"epo_div_{context}"] = f"{100 * (epo[-1] / post[-1] - 1):.1f}%"

# The release-matched simulation under the T2T outgroups, all annotated positions.
sim = json.load(open(in_simulation, encoding="utf-8"))["results"]
for cls in ("normal", "hypermutable"):
    r = sim[f"t2t|common|{cls}"]
    fields[f"sim_div_{cls}"] = f"{r['divergence_weighted']['percent_deviation']:+.1f}%"
    fields[f"sim_highest_{cls}"] = f"{r['highest_weighted']['percent_deviation']:+.1f}%"
    fields[f"sim_highest_{cls}_map"] = f"{r['highest_map']['percent_deviation']:+.1f}%"

text = Path(in_template).read_text(encoding="utf-8").format(**fields)
Path(out_md).write_text(text, encoding="utf-8")
print(f"make_aa_release_readme: -> {out_md}", flush=True)
