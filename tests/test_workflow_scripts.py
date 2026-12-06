"""Tests for the scripts under ``workflow/scripts``.

``_singer_seeds`` is the single answer to which SINGER chains a cell uses,
imported by both the Snakefile and the scoring merge, so the two cannot
diverge on a seed recorded as aborting.
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "workflow" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import _singer_seeds as seeds  # noqa: E402


class TestWorkflowScriptConstructorArity:
    """Workflow scripts call BaseComposition constructors with their
    required arguments.

    ``n_total`` is a required positional of
    ``BaseComposition.from_n_target_sites``, and nothing imports the scripts,
    so a bare call is checked statically.
    """

    def test_from_n_target_sites_is_never_called_bare(self):
        import ast

        scripts = sorted(SCRIPTS.glob("*.py"))
        assert scripts, f"no workflow scripts found under {SCRIPTS}"
        bare = []
        for path in scripts:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func
                if (isinstance(fn, ast.Attribute)
                        and fn.attr == "from_n_target_sites"
                        and not node.args and not node.keywords):
                    bare.append(f"{path.name}:{node.lineno}")
        assert not bare, f"bare from_n_target_sites() calls: {bare}"


def test_workflow_scripts_are_wired_with_script():
    """A rule that runs a workflow script through ``shell:`` hands it no
    ``snakemake`` object, so the script runs on its fallback paths and
    parameters, as ``bench_arg_kernel`` did."""
    import re

    rules = [REPO / "workflow" / "Snakefile",
             *sorted((REPO / "workflow" / "rules").glob("*.smk"))]
    shelled = sorted({name for path in rules for name in re.findall(
        r"python workflow/scripts/(\w+\.py)", path.read_text(encoding="utf-8"))})
    assert not shelled, f"workflow scripts run through shell: {shelled}"


def test_the_aborting_file_parses():
    """A malformed line must fail here, not during DAG construction."""
    entries = seeds.aborting_seeds()
    assert entries, "no aborting seeds recorded; the file or its path is wrong"
    for scenario, method, n_out, chunk, seed in entries:
        assert isinstance(scenario, str) and scenario
        assert isinstance(method, str) and method
        assert all(isinstance(v, int) for v in (n_out, chunk, seed))


def test_a_recorded_seed_is_never_chosen():
    """A chain recorded as aborting cannot yield an ARG, so it is never selected."""
    aborting = seeds.aborting_seeds()
    assert aborting
    for scenario, method, n_out, chunk, _ in sorted(aborting)[:20]:
        chosen = seeds.runnable_seeds(scenario, method, n_out, chunk)
        assert len(chosen) == seeds.N_CHAINS
        assert chosen == sorted(chosen), "seeds must be ascending"
        for s in chosen:
            assert (scenario, method, n_out, chunk, s) not in aborting, (
                f"chose recorded-aborting seed {s} for {scenario} {method} "
                f"n_out={n_out} chunk={chunk}")


def test_choosing_is_a_pure_function_of_the_record():
    """Two calls must agree, or the DAG and the merge can still diverge."""
    args = ("cpg_hypermut", "singer_arg_panel_ft", 10, 2)
    assert seeds.runnable_seeds(*args) == seeds.runnable_seeds(*args)


def test_it_refuses_rather_than_returning_short():
    """A chunk with too few runnable seeds must raise, not score short.

    A shard averaged over fewer chains carries a noisier posterior than the
    cells it is compared against, so silently returning what is available
    would put an incomparable number in the heatmap.
    """
    with pytest.raises(ValueError, match="runnable"):
        seeds.runnable_seeds("cpg_hypermut", "singer_arg_panel_ft", 10, 2,
                             n_seeds=seeds.MAX_SEED + 1)


def test_scripts_compile_without_warnings():
    """An invalid escape such as ``\\;`` in a non-raw docstring is a
    ``SyntaxWarning`` that a future Python turns into an error."""
    import warnings

    for path in sorted(SCRIPTS.glob("*.py")):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_extract_1kg_haplotypes_marks_missing_indel_genotypes(tmp_path):
    """A haplotype with a missing genotype at a deletion is missing at the
    deleted bases, as a carrier is, rather than read as the reference."""
    import runpy
    import types

    import numpy as np

    vcf = tmp_path / "in.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=1000>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n"
        "chr1\t10\t.\tACG\tA\t.\tPASS\t.\tGT\t0|1\t.|0\n"
        "chr1\t20\t.\tT\tTA\t.\tPASS\t.\tGT\t0|0\t.|0\n",
        encoding="utf-8")
    out = tmp_path / "out.npz"
    runpy.run_path(str(SCRIPTS / "extract_1kg_haplotypes.py"), init_globals=dict(
        snakemake=types.SimpleNamespace(
            input=types.SimpleNamespace(vcf=str(vcf)),
            output=types.SimpleNamespace(npz=str(out), meta=str(tmp_path / "out.json")),
            params=types.SimpleNamespace(samples=["S1", "S2"], ploidy=2))))
    data = np.load(out)
    assert data["pos"].tolist() == [11, 12]
    assert data["hap"].tolist() == [[1, -1, -1, 1], [2, -1, -1, 2]]

def test_the_deepened_grid_extends_the_builders_own():
    """The TMRCA-distribution report lowers the floor of the grid the segment
    calibrates, keeping its ceiling. It recalibrated from the raw counts of
    every block, unscaled by exposure, so its grid drifted from the one the
    builder runs on."""
    import ast

    import numpy as np

    from tests._helpers import toy_builder, toy_sites

    src = (SCRIPTS / "report_tmrca_distributions.py").read_text(encoding="utf-8")
    node = next(n for n in ast.parse(src).body
                if isinstance(n, ast.FunctionDef) and n.name == "_deepen_floor")
    namespace = {"np": np}
    exec(compile(ast.Module([node], []), "deepen", "exec"), namespace)
    sites, names = toy_sites(range(0, 2000, 20))
    builder = toy_builder(sites, names, 2010.0)
    own = builder.prepared_hmm[2].edges
    edges = namespace["_deepen_floor"](builder, 10.0)
    assert edges[-1] == own[-1]
    assert edges[0] == max(own[0] / 10.0, 10.0)


def test_the_baselines_get_an_ne_that_does_not_track_the_outgroup_count():
    """SINGER and Relate are handed the ingroup's own effective size.

    Estimated over the whole panel it rises with the outgroup count, because
    the outgroups' divergence enters the diversity, so the coalescent prior of
    the two tools that take one would move along the axis the comparison
    reads, and only for them.
    """
    import types

    import msprime

    import _robustness_common as rc

    demography = msprime.Demography()
    for name in ("I", "O", "A"):
        demography.add_population(name=name, initial_size=1e4)
    demography.add_population_split(time=2e5, derived=["I", "O"],
                                    ancestral="A")
    ts = msprime.sim_ancestry({"I": 10, "O": 3}, ploidy=1,
                              demography=demography, sequence_length=1e5,
                              recombination_rate=1e-8, random_seed=1)
    ts = msprime.sim_mutations(ts, rate=1e-8, random_seed=1)
    scenario = types.SimpleNamespace(
        ingroup_names=[f"i{k}" for k in range(10)], mu=1e-8)
    values = [rc.Scenario._ingroup_ne(
        scenario, ts.simplify(samples=list(range(10 + n_out))))
        for n_out in (0, 1, 3)]
    assert max(values) == pytest.approx(min(values), rel=1e-9), values
    panel_ne = float(ts.diversity(mode="site")) / (4 * 1e-8)
    assert panel_ne > 2 * values[0]


def _aa_release_namespace() -> dict:
    """The top-level constants and functions of ``aa_release.smk``, the
    blocks of it that are plain Python, less the constants built from the
    Snakefile's own."""
    import re

    text = (REPO / "workflow" / "rules" / "aa_release.smk").read_text(encoding="utf-8")
    namespace: dict = {}
    for block in re.split(r"\n(?=[^\s#)\]}])", text):
        if re.match(r"(def |AA_\w+ = )", block):
            try:
                exec(compile(block, "aa_release.smk", "exec"), namespace)
            except NameError:
                pass
    return namespace


def test_aa_release_pars_lie_on_their_own_chromosome():
    """Each sex chromosome excludes or keeps its own PAR coordinates: chrY
    PAR2 lies at 56.9 Mb, and the chrX PAR2 coordinates lie past the end of
    chrY and exclude nothing there."""
    ns = _aa_release_namespace()
    pars, lengths = ns["AA_PARS"], ns["AA_CHROM_LENGTHS"]
    for chrom in ("chrX", "chrY"):
        assert all(0 < lo <= hi <= lengths[chrom] for lo, hi in pars[chrom]), chrom
    assert [hi - lo for lo, hi in pars["chrX"]] == [hi - lo for lo, hi in pars["chrY"]]
