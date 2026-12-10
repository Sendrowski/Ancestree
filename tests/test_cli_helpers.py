"""Unit tests for the pure ``ancestree.cli`` helpers (model / prior factories,
logging setup, the empirical composition tally and the
entry points around :func:`ancestree.cli.main`). These exercise the
argument-plumbing branches without running any inference, so they stay fast.
"""
import argparse
import logging
import runpy
import sys

import numpy as np
import pytest

from ancestree import STATES, TRANSITION_PAIRS
from ancestree.cli import (
    _build_model,
    _build_ingroup_weight,
    _build_prior,
    _configure_logging,
    _empirical_composition,
    _warn_model_defaults,
    main,
)
from ancestree.models import JC69, K2, F81, HKY, GTR, _KAPPA_CLAMP
from ancestree.priors import (
    AdaptiveIngroupWeight,
    KingmanIngroupWeight,
    StationaryPrior,
)

from tests._helpers import ladder_panel


class TestBuildModel:
    @pytest.mark.parametrize(
        "name,cls",
        [("JC69", JC69), ("K2", K2), ("F81", F81), ("HKY", HKY), ("GTR", GTR)],
    )
    def test_each_model_name(self, name, cls):
        m = _build_model(name, fit_kappa=False, fit_rates=False)
        assert isinstance(m, cls)

    def test_name_is_case_insensitive(self):
        assert isinstance(_build_model("hky", fit_kappa=False, fit_rates=False), HKY)

    def test_fit_flags_forwarded(self):
        # K2/HKY accept fit_kappa; GTR accepts fit_rates. Building with the
        # flags set must not raise and must give a fittable parameter.
        k2 = _build_model("K2", fit_kappa=True, fit_rates=False)
        gtr = _build_model("GTR", fit_kappa=False, fit_rates=True)
        assert k2.free_params
        assert gtr.free_params

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown --model"):
            _build_model("NOTAMODEL", fit_kappa=False, fit_rates=False)


class TestBuildPrior:
    def test_stationary(self):
        p = _build_prior("uniform", model=JC69())
        assert isinstance(p, StationaryPrior)

    def test_kingman_with_ingroup(self):
        p = _build_ingroup_weight("kingman", ingroup_samples=["a", "b"])
        assert isinstance(p, KingmanIngroupWeight)

    def test_adaptive_with_ingroup(self):
        p = _build_ingroup_weight("adaptive", ingroup_samples=["a", "b"])
        assert isinstance(p, AdaptiveIngroupWeight)

    def test_adaptive_parallelize_reaches_prior(self):
        """``--parallelize`` reaches the adaptive prior's per-bin fit, and the
        default matches :class:`AdaptiveIngroupWeight`'s own ``False``."""
        default = _build_ingroup_weight(
            "adaptive", ingroup_samples=["a", "b"],
        )
        assert default.parallelize is False
        parallel = _build_ingroup_weight(
            "adaptive", ingroup_samples=["a", "b"], parallelize=True,
        )
        assert parallel.parallelize is True

    @pytest.mark.parametrize("name", ["kingman", "adaptive"])
    def test_requires_ingroup(self, name):
        with pytest.raises(ValueError, match="requires --ingroup"):
            _build_ingroup_weight(name, ingroup_samples=None)

    def test_unknown_prior_raises(self):
        with pytest.raises(ValueError, match="Unknown --prior"):
            _build_prior("nope", model=JC69())

    def test_unknown_ingroup_weight_raises(self):
        with pytest.raises(ValueError, match="Unknown --ingroup-weight"):
            _build_ingroup_weight("nope", ingroup_samples=["a", "b"])


def test_none_ingroup_weight_needs_no_ingroup():
    """``--ingroup-weight none`` builds without an ingroup, in any case."""
    from ancestree.priors import NoIngroupWeight

    assert isinstance(_build_ingroup_weight("none", ingroup_samples=None),
                      NoIngroupWeight)
    assert isinstance(_build_ingroup_weight("NONE", ingroup_samples=None),
                      NoIngroupWeight)


@pytest.mark.parametrize("model, composition, kappa", [
    ("JC69", False, False),
    ("F81", True, False),
    ("K2", False, True),
    ("HKY", True, True),
    ("gtr", True, False),
])
def test_warn_model_defaults_names_each_free_parameter(
        caplog, model, composition, kappa):
    """Each unsettable model parameter is reported once, under the mode."""
    with caplog.at_level(logging.WARNING, logger="ancestree.cli"):
        _warn_model_defaults("arg", model)
    messages = [r.getMessage() for r in caplog.records]
    assert sum("uniform base frequencies" in m for m in messages) == int(composition)
    assert sum("default kappa" in m for m in messages) == int(kappa)
    assert all(m.startswith("arg: model") for m in messages)


@pytest.mark.filterwarnings("ignore::Warning:zarr")
class TestEmpiricalComposition:
    """``_empirical_composition`` tallies the input's own variants."""

    @staticmethod
    def _expected(alleles, gt, n_sites):
        """Tip-allele tally and Ts/Tv counts over the first ``n_sites`` sites."""
        pi_counts = {b: 0 for b in STATES}
        n_ts = n_tv = 0
        for i in range(n_sites):
            present = set()
            for g in gt[i]:
                pi_counts[alleles[i][g]] += 1
                present.add(alleles[i][g])
            if len(present) == 2:
                if tuple(present) in TRANSITION_PAIRS:
                    n_ts += 1
                else:
                    n_tv += 1
        arr = np.array([pi_counts[b] for b in STATES], dtype=float)
        pi = np.maximum(arr / arr.sum(), 1e-6)
        pi /= pi.sum()
        kappa = float(np.clip(2.0 * n_ts / n_tv, *_KAPPA_CLAMP))
        return pi, kappa

    @pytest.mark.parametrize("which", ["vcf", "vcz"])
    def test_pi_and_kappa_match_a_direct_tally(self, ladder_panel, which):
        vcf, vcz, _nwk, alleles, gt = ladder_panel
        path = vcf if which == "vcf" else vcz
        bc = _empirical_composition(str(path), None)
        pi, kappa = self._expected(alleles, gt, len(alleles))
        np.testing.assert_allclose(bc.pi, pi, rtol=1e-9)
        assert bc.kappa_estimate == pytest.approx(kappa)

    @pytest.mark.parametrize("which", ["vcf", "vcz"])
    def test_the_tally_follows_the_sample_filter(self, ladder_panel, which):
        """The composition calibrates the run, so it is tallied over the
        samples the run reads and not over every column of the file."""
        vcf, vcz, _nwk, alleles, gt = ladder_panel
        path = vcf if which == "vcf" else vcz
        kept = ["i0", "i1"]
        bc = _empirical_composition(str(path), None, kept)
        pi, kappa = self._expected(alleles, gt[:, :2], len(alleles))
        np.testing.assert_allclose(bc.pi, pi, rtol=1e-9)
        assert bc.kappa_estimate == pytest.approx(kappa)
        assert not np.allclose(
            bc.pi, self._expected(alleles, gt, len(alleles))[0]), (
            "the filtered tally matches the tally over every sample")

    def test_max_sites_caps_the_tally(self, ladder_panel):
        vcf, _vcz, _nwk, alleles, gt = ladder_panel
        bc = _empirical_composition(str(vcf), 40)
        pi, kappa = self._expected(alleles, gt, 40)
        np.testing.assert_allclose(bc.pi, pi, rtol=1e-9)
        assert bc.kappa_estimate == pytest.approx(kappa)
        assert bc.n_ts + bc.n_tv <= 40


class TestConfigureLogging:
    def test_quiet_sets_warning(self):
        _configure_logging(verbosity=0, quiet=True)
        assert logging.getLogger("ancestree").level == logging.WARNING

    def test_verbose_sets_debug(self):
        _configure_logging(verbosity=1, quiet=False)
        assert logging.getLogger("ancestree").level == logging.DEBUG

    def test_default_sets_info(self):
        _configure_logging(verbosity=0, quiet=False)
        assert logging.getLogger("ancestree").level == logging.INFO


class TestLocalTreeOmitsFitToggles:
    """``local-tree`` must not expose ``--fit-kappa`` / ``--fit-rates``.

    :class:`~ancestree.local_tree_inference.LocalTreeInference` has no ``fit``
    method, so the toggles would mark model parameters free that nothing ever
    optimises. Exposing them also left the handler reading ``args.fit_kappa``,
    which raised ``AttributeError`` once the flags were dropped from only one
    of the two places.
    """

    def _sub(self, name):
        import argparse

        from ancestree.cli import build_parser

        sa = next(a for a in build_parser()._actions
                  if isinstance(a, argparse._SubParsersAction))
        return sa.choices[name]

    def test_flags_absent_from_local_tree(self):
        dests = {a.dest for a in self._sub("local-tree")._actions}
        assert "fit_kappa" not in dests
        assert "fit_rates" not in dests

    def test_flags_present_on_fixed_tree(self):
        dests = {a.dest for a in self._sub("fixed-tree")._actions}
        assert {"fit_kappa", "fit_rates"} <= dests

    def test_handler_does_not_read_the_missing_flags(self):
        """The handler must not reference attributes the parser does not set."""
        import inspect

        from ancestree import cli

        src = inspect.getsource(cli._run_local_tree)
        assert "args.fit_kappa" not in src
        assert "args.fit_rates" not in src


class TestLoggerAnnotationsResolve:
    """``_log`` return annotations must resolve under ``get_type_hints``.

    Declaring ``-> "logging.Logger"`` while importing ``logging`` inside the
    property body raises ``NameError`` for anything that introspects the
    annotation, including sphinx-autodoc-typehints.
    """

    @pytest.mark.parametrize("dotted", [
        "ancestree.sites.SiteSource",
        "ancestree.writers.Writer",
        "ancestree.priors.IngroupWeight",
    ])
    def test_log_annotation_resolves(self, dotted):
        import importlib
        import logging as _logging
        from typing import get_type_hints

        mod, _, name = dotted.rpartition(".")
        cls = getattr(importlib.import_module(mod), name)
        hints = get_type_hints(cls._log.fget)
        assert hints["return"] is _logging.Logger


class TestNewickOrdersTheLadder:
    """The ladder order comes from the Newick topology, not from the order the
    outgroups are listed in."""

    def test_topology_wins_over_argument_order(self):
        from ancestree.trees import OutgroupLadderTree

        ingroup = ["i0", "i1"]
        # o3 is the closest outgroup, o1 the most distant.
        newick = "((((i0,i1):0.05,o3:0.1):0.1,o2:0.2):0.1,o1:0.4);"
        from_newick = OutgroupLadderTree.from_newick(
            newick, ingroup_samples=ingroup, outgroup_samples=["o1", "o2", "o3"],
        )
        assert from_newick.outgroup_samples == ("o3", "o2", "o1")
        # Building from the name list alone keeps the supplied order, which is
        # why the handler must pass the parsed tree through.
        assert OutgroupLadderTree(
            ingroup, ["o1", "o2", "o3"]
        ).outgroup_samples == ("o1", "o2", "o3")


class TestTreeIsUsedAsGiven:
    """``--tree`` supplies the tree, so the ML fit is skipped.

    Without it the ladder comes from ``--outgroups`` and its rates are fitted.
    The two are distinguishable in the handler by ``fit_required``.
    """

    def test_handler_gates_the_fit_on_the_flag(self):
        import inspect

        from ancestree import cli

        src = inspect.getsource(cli._run_fixed_tree)
        assert "fit_required=args.tree is None" in src
        assert "if args.tree is None:" in src

    def test_species_tree_is_optional(self):
        import argparse

        from ancestree.cli import build_parser

        sa = next(a for a in build_parser()._actions
                  if isinstance(a, argparse._SubParsersAction))
        action = next(a for a in sa.choices["fixed-tree"]._actions
                      if a.dest == "tree")
        assert not action.required
        assert action.default is None


def test_colored_formatter_preserves_message_text():
    # The name field carries the full dotted logger name, and the logger name
    # inside the message text is left verbatim.
    import logging

    import ancestree

    fmt = ancestree._ColoredFormatter("%(levelname)s:%(name)s: %(message)s")
    rec = logging.LogRecord(
        "ancestree.inference", logging.INFO, __file__, 1,
        "ancestree.inference failed to load", None, None,
    )
    out = fmt.format(rec)
    assert "ancestree.inference failed to load" in out  # message verbatim
    assert "INFO:ancestree.inference:" in out  # full name in the name field


def test_cli_clean_error_on_missing_file(tmp_path, capsys):
    # The console entry point reports an operational error as a clean message,
    # not a raw traceback.
    from ancestree.cli import main

    with pytest.raises(SystemExit) as exc:
        main([
            "local-tree", "--vcf", str(tmp_path / "no_such.vcf"),
            "--sequence-length", "1000", "--out", str(tmp_path / "out.vcf"),
        ])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "ancestree: error:" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("flag", ["--debug", "--deb"])
def test_main_reraises_operational_errors_under_debug(tmp_path, capsys, flag):
    """With ``--debug``, abbreviated or not, the exception propagates
    uncaught."""
    argv = ["local-tree", "--vcf", str(tmp_path / "no_such.vcf"),
            "--sequence-length", "1000", "--out", str(tmp_path / "out.vcf")]
    with pytest.raises(OSError, match="no_such.vcf"):
        main([flag, *argv])
    assert "ancestree: error:" not in capsys.readouterr().err


def test_main_reads_debug_from_sys_argv(tmp_path, monkeypatch):
    """Without a vector, ``--debug`` is read from :data:`sys.argv`."""
    monkeypatch.setattr(sys, "argv", [
        "ancestree", "--debug", "local-tree", "--vcf",
        str(tmp_path / "no_such.vcf"), "--sequence-length", "1000",
        "--out", str(tmp_path / "out.vcf")])
    with pytest.raises(OSError, match="no_such.vcf"):
        main()


@pytest.mark.filterwarnings("ignore::RuntimeWarning:runpy")
def test_module_entry_point_runs_main(monkeypatch, capsys):
    """``python -m ancestree.cli`` reaches :func:`main`.

    The module is executed a second time in this process, which ``runpy``
    reports as a re-execution of an imported module.
    """
    from ancestree import __version__

    monkeypatch.setattr(sys, "argv", ["ancestree", "--version"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("ancestree.cli", run_name="__main__", alter_sys=True)
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


class TestBaseCompositionFlag:
    """``--base-composition`` supplies a whole-region π to every subcommand,
    as a FASTA or as explicit counts."""

    def test_counts_are_parsed(self):
        from ancestree.cli import _base_composition

        bc = _base_composition("A=400,C=100,G=100,T=400")
        assert bc.n_total == 1000
        np.testing.assert_allclose(bc.pi, [0.4, 0.1, 0.1, 0.4])

    def test_a_fasta_is_counted(self, tmp_path):
        from ancestree.cli import _base_composition

        fa = tmp_path / "ref.fa"
        fa.write_text(">c\n" + "AT" * 400 + "CG" * 100 + "\n", encoding="utf-8")
        bc = _base_composition(str(fa))
        assert bc.n_total == 1000
        np.testing.assert_allclose(bc.pi, [0.4, 0.1, 0.1, 0.4])

    @pytest.mark.parametrize("value", ["A=1,C=2,G=3", "A=1,C=2,G=3,X=4",
                                       "A=1,C=2,G=3,T=x"])
    def test_malformed_counts_are_refused(self, value):
        from ancestree.cli import _base_composition

        with pytest.raises(argparse.ArgumentTypeError,
                           match="--base-composition"):
            _base_composition(value)

    def test_a_fasta_under_a_key_value_directory_is_counted(self, tmp_path):
        """A path holding '=' (Hive-style or Snakemake wildcard directories)
        is a FASTA, not malformed counts."""
        from ancestree.cli import _base_composition

        fa = tmp_path / "ref=hg38" / "genome.fa"
        fa.parent.mkdir()
        fa.write_text(">c\n" + "AT" * 400 + "CG" * 100 + "\n", encoding="utf-8")
        bc = _base_composition(str(fa))
        np.testing.assert_allclose(bc.pi, [0.4, 0.1, 0.1, 0.4])

    def test_a_gzip_fasta_is_counted(self, tmp_path):
        import gzip

        from ancestree.cli import _base_composition

        fa = tmp_path / "ref.fa.gz"
        with gzip.open(fa, "wt", encoding="utf-8") as f:
            f.write(">c\n" + "AT" * 400 + "CG" * 100 + "\n")
        bc = _base_composition(str(fa))
        np.testing.assert_allclose(bc.pi, [0.4, 0.1, 0.1, 0.4])

    @pytest.mark.parametrize("value", ["A=1,C=2,G=3,T=4,N=2", "A=1;C=2;G=3;T=4"])
    def test_a_bad_counts_token_is_named(self, value):
        """A malformed counts token fell through to the FASTA branch and was
        reported as a missing file."""
        from ancestree.cli import _base_composition

        with pytest.raises(argparse.ArgumentTypeError, match="unknown token"):
            _base_composition(value)

    def test_all_zero_counts_are_refused(self):
        """All-zero counts gave a uniform pi without notice."""
        from ancestree.cli import _base_composition

        with pytest.raises(argparse.ArgumentTypeError, match="sum to zero"):
            _base_composition("A=0,C=0,G=0,T=0")

    def test_negative_counts_are_refused(self):
        from ancestree.cli import _base_composition

        with pytest.raises(argparse.ArgumentTypeError, match="non-negative"):
            _base_composition("A=-5,C=1,G=1,T=1")

    def test_an_unreadable_path_is_refused(self, tmp_path):
        from ancestree.cli import _base_composition

        with pytest.raises(argparse.ArgumentTypeError,
                           match="--base-composition"):
            _base_composition(str(tmp_path / "absent.fa"))

    @pytest.mark.parametrize("command", ["fixed-tree", "arg", "local-tree"])
    def test_every_subcommand_accepts_it(self, command):
        """The pi-models are offered in all three, so the input that
        configures them is too."""
        from ancestree.cli import build_parser

        base = {
            "fixed-tree": ["--vcf", "x.vcf", "--outgroups", "o1"],
            "arg": ["--trees", "x.trees"],
            "local-tree": ["--vcf", "x.vcf"],
        }[command]
        args = build_parser().parse_args(
            [command, *base, "--out", "y.vcf",
             "--base-composition", "A=4,C=1,G=1,T=4"])
        assert args.base_composition == "A=4,C=1,G=1,T=4"

    def test_the_two_composition_flags_are_exclusive(self, tmp_path, capsys):
        """One is a whole-region tally, the other reads the input variants."""
        from ancestree.cli import run

        with pytest.raises(SystemExit):
            run(["fixed-tree", "--vcf", str(tmp_path / "x.vcf"),
                 "--outgroups", "o1", "--out", str(tmp_path / "y.vcf"),
                 "--base-composition", "A=4,C=1,G=1,T=4",
                 "--empirical-composition"])
        assert "not allowed with argument" in capsys.readouterr().err
