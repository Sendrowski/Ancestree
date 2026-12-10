"""Command-line interface for :mod:`ancestree`.

One subcommand per inference mode:

- ``ancestree fixed-tree``: :class:`~ancestree.inference.FixedTreeInference`
  on a VCF / VCZ or FASTA alignments, fitting branch rates on the
  outgroup-ladder tree or scoring a given Newick tree.
- ``ancestree arg``: :class:`~ancestree.inference.ARGBasedInference` on a
  tskit ``.trees`` or tszip ``.tsz`` file.
- ``ancestree local-tree``:
  :class:`~ancestree.local_tree_inference.LocalTreeInference` on a VCF / VCZ
  or FASTA alignments, inferring the local trees from the genotypes.

The output format follows each ``--out`` extension: ``.vcf``, ``.vcf.gz``,
``.vcf.bgz`` and ``.bcf`` go to
:meth:`Inference.to_vcf() <ancestree.inference.Inference.to_vcf>`, ``.vcz``
to :meth:`Inference.to_zarr() <ancestree.inference.Inference.to_zarr>`,
``.trees`` and ``.tsz`` (``arg`` and ``local-tree`` only) to the mode's
``to_arg`` writer,
a FASTA suffix to :meth:`Inference.to_fasta()
<ancestree.inference.Inference.to_fasta>` and ``.tsv`` or ``.state`` to
:meth:`Inference.to_tsv() <ancestree.inference.Inference.to_tsv>`, each
optionally gzip-compressed. Several ``--out`` paths write one run to each. An
output annotates the input when the input is a VCF or a local VCF Zarr store
of its format, and is otherwise written from the sites. Every output but
FASTA carries an ``ancestree`` provenance record.
"""
from __future__ import annotations

import argparse
import functools
import inspect
import itertools
import logging
import os
import queue
import re
import sys
import threading
from typing import TYPE_CHECKING, Sequence

from ancestree import STATES, __version__
from ancestree.settings import Settings
from ancestree.focal import FocalNode
from ancestree.sites import _is_zarr_store, _path_format, _replaceable_store
from ancestree._cyvcf2 import import_cyvcf2
from ancestree._tskit_io import dump_tree_sequence

if TYPE_CHECKING:
    from ancestree.sources import AlignmentSource

__all__ = ["main", "build_parser", "run"]

#: Logger the CLI's own diagnostics are emitted on.
_log = logging.getLogger("ancestree.cli")

#: ``(Site, Posterior)`` pairs handed to each output at once, which bounds the
#: pairs held while writing several outputs.
_FAN_OUT_CHUNK = 1024

#: Destinations of the flags naming files a run reads, and of those naming
#: files it writes, which :func:`_dispatch` refuses to overlap.
_INPUT_DESTS = ("vcf", "alignment", "trees", "tree", "template_vcf",
                "base_composition", "recombination_map", "accessibility",
                "mutation_map")
_OUTPUT_DESTS = ("out", "out_trees")


# ---------------------------------------------------------------------------- helpers


def _lib_default(cls, param: str):
    """The constructor default a flag configures.

    :param cls: The class whose constructor the flag feeds.
    :param param: Constructor parameter name.
    :return: That parameter's default.
    :raises KeyError: If the constructor takes no such parameter.
    """
    parameters = inspect.signature(cls).parameters
    if param not in parameters:
        raise KeyError(f"{cls.__name__}() takes no parameter {param!r}")
    return parameters[param].default


def _chunk_size(value: str):
    """Parse ``--chunk-size``, with ``none`` opting out of chunking.

    :param value: Raw flag value.
    :return: ``None`` for ``none`` / ``off``, else the value, ``auto``
        included, for the constructor to resolve.
    :raises argparse.ArgumentTypeError: On anything that is not a width.
    """
    if value.strip().lower() in ("none", "off"):
        return None
    if value.strip().lower() == "auto":
        return "auto"
    from ancestree.local_tree_inference import _parse_bp

    try:
        _parse_bp(value, name="--chunk-size")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"{exc}. Pass 'none' to build each contig as one segment."
        ) from exc
    return value


def _split_csv(value: str) -> list[str]:
    """Split a comma-separated string into a list of non-empty tokens.

    :param value: Raw flag value from the command line.
    :return: List of trimmed, non-empty tokens.
    """
    return [tok.strip() for tok in value.split(",") if tok.strip()]


def _probability(value: str) -> float:
    """Parse a probability in ``[0, 1]``.

    :param value: Raw flag value from the command line.
    :return: The probability.
    :raises argparse.ArgumentTypeError: If the value lies outside ``[0, 1]``.
    """
    p = float(value)
    if not 0.0 <= p <= 1.0:
        raise argparse.ArgumentTypeError(f"{value} is not in [0, 1]")
    return p


def _warn_ignored(args, pairs) -> None:
    """Report flags that this combination discards.

    A flag counts as given when it appeared on the command line, whatever
    its value.

    :param args: Parsed arguments.
    :param pairs: ``(flag_attr, condition, reason)`` triples. The flag is
        reported when it was given and the condition holds.
    """
    supplied: "frozenset[str]" = getattr(args, "_supplied", frozenset())
    for attr, ignored, reason in pairs:
        if attr in supplied and ignored:
            _log.warning("--%s is ignored %s",
                         attr.replace("_", "-"), reason)


def _base_composition(value: str):
    """The whole-region base composition ``--base-composition`` names.

    :param value: Per-base counts as ``A=n,C=n,G=n,T=n``, or otherwise a
        FASTA path, plain or gzip-compressed.
    :return: The :class:`~ancestree.sites.BaseComposition`.
    :raises argparse.ArgumentTypeError: If counts miss a base, are
        negative or sum to zero, a value holding ``=`` is neither counts nor
        an existing file, or the path cannot be read.
    """
    from ancestree.sites import BaseComposition

    tokens = value.split(",")
    matches = [re.fullmatch(r"\s*([ACGT])\s*=\s*([+-]?\d+)\s*", token, re.I)
               for token in tokens]
    try:
        if all(matches):
            counts = {m[1].upper(): int(m[2]) for m in matches}
            missing = [b for b in STATES if b not in counts]
            if missing:
                raise ValueError(f"counts must name every base; missing {missing}")
            if not any(counts.values()):
                raise ValueError("counts sum to zero")
            return BaseComposition.from_counts(**counts)
        if "=" in value and not os.path.exists(value):
            bad = [t for t, m in zip(tokens, matches) if not m]
            raise ValueError(
                f"unknown token(s) {bad}, expected A=n, C=n, G=n and T=n, "
                "or a FASTA path")
        return BaseComposition.from_fasta(value)
    except (OSError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"--base-composition {value!r}: {exc}") from exc


def _build_model(name: str, *, fit_kappa: bool, fit_rates: bool, kappa: float | None = None):
    """Instantiate a :class:`~ancestree.models.SubstitutionModel` by short name.

    ``fit_kappa`` and ``kappa`` apply to ``K2`` and ``HKY``, ``fit_rates`` to
    ``GTR``, and each is ignored elsewhere.

    :param name: One of ``JC69``, ``K2``, ``F81``, ``HKY``, ``GTR``.
    :param fit_kappa: Forwarded to :class:`~ancestree.models.K2`
        / :class:`~ancestree.models.HKY` constructors.
    :param fit_rates: Forwarded to :class:`~ancestree.models.GTR`.
    :param kappa: Starting transition / transversion ratio for ``K2`` / ``HKY``,
        ``None`` for each model's own default.
    :return: An instantiated substitution model.
    :raises ValueError: On an unknown model name.
    """
    from ancestree.models import JC69, K2, F81, HKY, GTR
    key = name.upper()
    if key == "JC69":
        return JC69()
    if key == "K2":
        return K2(fit_kappa=fit_kappa) if kappa is None else K2(kappa=kappa, fit_kappa=fit_kappa)
    if key == "F81":
        return F81()
    if key == "HKY":
        return HKY(fit_kappa=fit_kappa) if kappa is None else HKY(kappa=kappa, fit_kappa=fit_kappa)
    if key == "GTR":
        return GTR(fit_rates=fit_rates)
    raise ValueError(
        f"Unknown --model {name!r}; choose one of JC69, K2, F81, HKY, GTR."
    )


def _empirical_composition(source, max_sites: int | None,
                           sample_filter: "Sequence[str] | None" = None):
    """Derive the base composition from the input sites.

    :param source: VCF / BCF / VCZ path, or a site source, to read.
    :param max_sites: Cap on the sites tallied. ``None`` reads all of them.
    :param sample_filter: Individuals the run reads, or ``None`` for all.
    :return: A :class:`~ancestree.sites.BaseComposition` carrying empirical
        ``pi`` and the Ts/Tv ratio behind
        :attr:`BaseComposition.kappa_estimate
        <ancestree.sites.BaseComposition.kappa_estimate>`.
    """
    from ancestree.sites import BaseComposition, SiteSource

    source = SiteSource.resolve(source, sample_filter=sample_filter)
    return BaseComposition.from_polymorphic_sites(source, max_sites=max_sites)


def _build_ingroup_weight(
    name: str, *, ingroup_samples: Sequence[str] | None,
    parallelize: bool = False,
):
    """Instantiate an :class:`~ancestree.priors.IngroupWeight` by short name.

    :param name: ``none`` (no weight), ``kingman``
        (:class:`~ancestree.priors.KingmanIngroupWeight`) or ``adaptive``
        (:class:`~ancestree.priors.AdaptiveIngroupWeight`).
    :param ingroup_samples: Required for ``kingman`` / ``adaptive``.
    :param parallelize: Whether ``adaptive`` dispatches its per-class fit
        across worker processes.
    :return: An :class:`~ancestree.priors.IngroupWeight`, or ``None``.
    :raises ValueError: On an unknown name or missing ingroup ids.
    """
    from ancestree.priors import AdaptiveIngroupWeight, KingmanIngroupWeight

    key = name.lower()
    if key == "none":
        from ancestree.priors import NoIngroupWeight
        return NoIngroupWeight()
    if not ingroup_samples:
        raise ValueError(
            f"--ingroup-weight {key} requires --ingroup to know which samples "
            "make up the ingroup."
        )
    if key == "kingman":
        return KingmanIngroupWeight(list(ingroup_samples))
    if key == "adaptive":
        return AdaptiveIngroupWeight(
            list(ingroup_samples), parallelize=parallelize,
        )
    raise ValueError(
        f"Unknown --ingroup-weight {name!r}; choose one of none, kingman, "
        "adaptive."
    )


def _build_prior(name: str, *, model):
    """Instantiate the prior on the state at the reporting node.

    :param name: ``composition`` defers to the base composition the inference
        carries, whose π is uniform when none was supplied. ``uniform`` is a
        flat prior over the alphabet.
    :param model: Substitution model, for the alphabet size.
    :return: A :class:`~ancestree.priors.StationaryPrior`, or ``None`` to let
        the inference use its own base composition.
    :raises ValueError: On an unknown name.
    """
    from ancestree.priors import StationaryPrior

    key = name.lower()
    if key == "composition":
        return None
    if key == "uniform":
        return StationaryPrior(model)
    raise ValueError(
        f"Unknown --prior {name!r}; choose composition or uniform."
    )


def _build_focal(args: argparse.Namespace) -> FocalNode:
    """Build the readout anchor from the parsed focal flags.

    :param args: Parsed arguments carrying ``--focal`` and the mutually
        exclusive focal-position flags.
    :return: The node the per-site posterior is reported at.
    """
    return FocalNode(
        args.focal.replace("-", "_"),
        fraction=args.focal_fraction,
        coalescences=args.focal_coalescences,
        depth=args.focal_depth,
    )


def _configure_logging(verbosity: int, quiet: bool) -> None:
    """Set the ``ancestree`` logger level from ``-v`` / ``--quiet`` flags.

    :param verbosity: Count from ``-v`` (0 = INFO, ≥1 = DEBUG).
    :param quiet: ``True`` raises the level to WARNING.
    """
    logger = logging.getLogger("ancestree")
    if quiet:
        logger.setLevel(logging.WARNING)
    elif verbosity >= 1:
        logger.setLevel(logging.DEBUG)
    else:
        logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level :class:`argparse.ArgumentParser` for ``ancestree``.

    Public so the parser can be introspected without invoking :func:`main`.

    :return: The configured top-level argparse parser.
    """
    # Verbosity flags are accepted before and after the subcommand via a shared
    # parent parser. SUPPRESS defaults keep a parse pass that does not see the
    # flag from clobbering an earlier value. Exclusivity is enforced in run.
    verbosity_parent = argparse.ArgumentParser(add_help=False)
    verbosity_parent.add_argument(
        "-v", "--verbose", action="count", default=argparse.SUPPRESS,
        help="Log at DEBUG level (the default is INFO). Excludes -q.",
    )
    verbosity_parent.add_argument(
        "-q", "--quiet", action="store_true", default=argparse.SUPPRESS,
        help="Log at WARNING level, silencing the INFO output. Excludes -v.",
    )
    verbosity_parent.add_argument(
        "--no-progress", action="store_true", default=argparse.SUPPRESS,
        help="Do not show progress bars.",
    )

    parser = argparse.ArgumentParser(
        prog="ancestree",
        parents=[verbosity_parent],
        description=(
            "Ancestral-allele annotation via Felsenstein likelihood on ARGs, "
            "fixed trees, or local trees inferred from the genotypes alone."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"ancestree {__version__}",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Re-raise unexpected errors with their traceback. Without it "
             "a single line is reported. Argument errors are unaffected.",
    )

    sub = parser.add_subparsers(
        dest="command", required=True, metavar="{fixed-tree,arg,local-tree}",
    )

    output_parent = argparse.ArgumentParser(add_help=False)
    output_parent.add_argument(
        "--no-posterior", action="store_true",
        help="Omit the per-state posterior from the output (the AA_post INFO "
             "field, the variant_AA_post array, the tree-sequence site "
             "metadata, or the A, C, G and T columns of a TSV). The MAP "
             "allele and its probability are still written.",
    )
    output_parent.add_argument(
        "--min-confidence", type=_probability, default=None, metavar="P",
        help="Leave a site unassigned when its MAP posterior probability is "
             "below P, which a FASTA output writes as the MAP base in lower "
             "case. The posterior itself is still written where it is "
             "requested. Default: assign every site.",
    )
    output_parent.add_argument(
        "--restrict-samples", action="store_true",
        help="Keep only the ingroup and outgroups in an output annotating "
             "the input.",
    )

    # Flags a subcommand reading a VCF or an alignment shares.
    panel_parent = argparse.ArgumentParser(add_help=False)
    panel_parent.add_argument(
        "--samples", type=_split_csv, default=None,
        help="Comma-separated subset of the input's samples to read "
             "(default: all).",
    )

    # Flags a subcommand scoring a genealogy shares.
    genealogy_parent = argparse.ArgumentParser(add_help=False)
    genealogy_parent.add_argument(
        "--mu", type=float, default=None,
        help="Per-site per-generation mutation rate, which scales branch "
             "lengths into expected substitutions. Default: 1e-8 (human / "
             "great ape), with a warning.",
    )
    genealogy_parent.add_argument(
        "--out", required=True, nargs="+", metavar="OUT",
        help="Output path(s), each written from the same run. The format is "
             "inferred from the extension: '.vcf', '.vcf.gz', '.vcf.bgz' and "
             "'.bcf' write an annotated VCF, '.vcz' or '.zarr' an annotated "
             "VCF Zarr store, '.trees' an annotated tskit tree sequence "
             "('.tsz' tszip-compressed), "
             "'.fa', '.fasta', '.fas' or '.fna' the ancestral sequence of "
             "each contig and '.tsv' or '.state' one row per site with its "
             "posterior, "
             "the last two optionally '.gz'-compressed.",
    )

    _add_fixed_tree_parser(
        sub, parents=[verbosity_parent, output_parent, panel_parent])
    _add_arg_parser(
        sub, parents=[verbosity_parent, output_parent, genealogy_parent])
    _add_local_tree_parser(
        sub, parents=[verbosity_parent, output_parent, panel_parent,
                      genealogy_parent])
    return parser


def _add_model_args(p: argparse.ArgumentParser, *, fit_flags: bool = True,
                    ) -> "argparse._MutuallyExclusiveGroup | argparse.ArgumentParser":
    """Add the shared ``--model`` flag (and, when ``fit_flags``, the
    ``--fit-kappa`` / ``--fit-rates`` toggles), identical across subcommands.

    :param p: Subcommand parser to extend.
    :param fit_flags: Whether to add the model-parameter fit toggles
        (fixed-tree only).
    :return: Where ``--base-composition`` was added, a group exclusive with
        any other source of the composition when ``fit_flags``.
    """
    p.add_argument(
        "--model", default="JC69",
        choices=["JC69", "K2", "F81", "HKY", "GTR"],
        help="Substitution model. Default: JC69.",
    )
    p.add_argument(
        "--prior", default="composition", choices=["composition", "uniform"],
        help="Prior on the state at the reporting node. 'composition' "
             "(default) uses the pi of --base-composition, uniform when none "
             "is given. 'uniform' is flat.",
    )
    composition = p.add_mutually_exclusive_group() if fit_flags else p
    composition.add_argument(
        "--base-composition", default=None,
        metavar="SRC",
        help="Whole-region base composition, as a FASTA path (plain or "
             "gzip-compressed) or per-base counts 'A=n,C=n,G=n,T=n'. "
             "Supplies the pi of F81, HKY and GTR and the prior at the "
             "reporting node. Default: uniform.",
    )
    if fit_flags:
        p.add_argument(
            "--fit-kappa", action="store_true",
            help="K2/HKY only: expose kappa as a free parameter for joint MLE.",
        )
        p.add_argument(
            "--fit-rates", action="store_true",
            help="GTR only: fit the six exchangeability rates jointly.",
        )
    return composition


def _add_input_args(p: argparse.ArgumentParser, *, vcf_help: str) -> None:
    """Add the input flags: ``--vcf`` or ``--alignment``, and ``--reference``.

    :param p: Subcommand parser to extend.
    :param vcf_help: Help text of ``--vcf``.
    """
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--vcf", help=vcf_help)
    g.add_argument(
        "--alignment", nargs="+", metavar="FASTA",
        help="Aligned FASTA file(s), plain or gzip-compressed, each one "
             "contig named after its file. Every sequence is one haploid "
             "sample and every column a site.",
    )
    p.add_argument(
        "--reference", default=None, metavar="SAMPLE",
        help="With --alignment: the sample whose ungapped sequence gives the "
             "positions, in place of the alignment columns.",
    )


def _add_focal_anchor(p: argparse.ArgumentParser) -> None:
    """Add the shared ``--focal`` anchor flag.

    :param p: Subcommand parser to extend.
    """
    p.add_argument(
        "--focal", default="ingroup-mrca",
        choices=["ingroup-mrca", "panel-root"],
        help=(
            "Anchor to report the posterior at. 'ingroup-mrca' (default) is "
            "the ingroup's own MRCA; 'panel-root' is the MRCA of the whole "
            "panel, deeper whenever outgroups are in the panel."
        ),
    )


def _add_focal_args(p: argparse.ArgumentParser) -> None:
    """Add the panel-membership flags and the readout-anchor group.

    :param p: Subcommand parser to extend.
    """
    p.add_argument(
        "--ingroup", type=_split_csv,
        help=(
            "Comma-separated ingroup sample ids. Defaults to every sample "
            "whose individual is not in --outgroups."
        ),
    )
    p.add_argument(
        "--outgroups", type=_split_csv,
        help=("Comma-separated outgroup sample ids. Defaults to every sample "
              "not in --ingroup. With both given, other samples are ignored."),
    )
    _add_focal_anchor(p)
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--focal-fraction", type=float, metavar="F",
        help=(
            "Move the readout point F of the way from the anchor to the root, "
            "with F in [0, 1]. Scale-free."
        ),
    )
    g.add_argument(
        "--focal-coalescences", type=int, metavar="K",
        help="Move the readout point up past K coalescences above the anchor.",
    )
    g.add_argument(
        "--focal-depth", type=float, metavar="D",
        help=(
            "Place the readout point at absolute depth D, in the tree's own "
            "branch units, bounded below by the anchor."
        ),
    )


def _warn_model_defaults(mode: str, model_name: str, *,
                         has_composition: bool = False) -> None:
    """Report the model parameters this subcommand cannot set.

    :param mode: Subcommand name, for the message.
    :param model_name: Value of ``--model``.
    :param has_composition: Whether ``--base-composition`` was given.
    """
    key = model_name.upper()
    if key in ("F81", "HKY", "GTR") and not has_composition:
        _log.warning(
            "%s: model %s runs with uniform base frequencies. Pass "
            "--base-composition to supply pi.", mode, model_name)
    if key in ("K2", "HKY"):
        _log.warning(
            "%s: model %s runs at its default kappa, as this subcommand "
            "has no --fit-kappa. Use the Python API to set it.",
            mode, model_name)



def _add_fixed_tree_parser(
    sub: argparse._SubParsersAction, *, parents: "list | None" = None,
) -> None:
    """Register the ``fixed-tree`` subcommand.

    :param sub: The top-level subparsers action.
    :param parents: Parent parsers (e.g. the shared verbosity group) to
        inherit so the flags are accepted after the subcommand too.
    """
    from ancestree.inference import FixedTreeInference

    p = sub.add_parser(
        "fixed-tree",
        parents=parents or [],
        help="EST-SFS-style: ML-fit a fixed outgroup-ladder tree, or score "
             "a Newick tree as given.",
        description=(
            "ML-fit branch rates on an OutgroupLadderTree built from "
            "--outgroups, or take a --tree as given, then write "
            "per-site posteriors at the focal node, the ingroup MRCA by "
            "default, to each --out path."
        ),
    )
    _add_focal_anchor(p)
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--focal-fraction", type=float, metavar="F",
        help=(
            "Move the readout point F of the way from the ingroup MRCA to the "
            "panel root, with F in [0, 1]. A site the ingroup has "
            "fixed reads back its own allele at F=0."
        ),
    )
    g.add_argument(
        "--focal-coalescences", type=int, metavar="K",
        help="Move the readout point up past K outgroup joins.",
    )
    g.add_argument(
        "--focal-depth", type=float, metavar="D",
        help=(
            "Read out D substitutions per site above the ingroup MRCA "
            "(sample plane with --tree)."
        ),
    )
    _add_input_args(
        p, vcf_help="Input VCF / VCF.GZ / BCF / VCZ store with the polymorphic "
                    "sites, or a .trees / .tsz file whose genotypes are "
                    "read.")
    p.add_argument(
        "--tree", default=None,
        help="Newick used as given for every site, with branch lengths "
             "in expected substitutions per site. Every leaf is a tip named "
             "as its sample, nothing is fitted, and --ingroup only names the "
             "tips whose most recent common ancestor the posterior is "
             "reported at. Without it, the ladder is built from --outgroups, "
             "closest first, and its rates are fitted.",
    )
    p.add_argument(
        "--ingroup", type=_split_csv,
        help=(
            "Comma-separated ingroup sample ids "
            "(must match the input's samples and Newick leaves). Defaults to "
            "every sample whose individual is not named in --outgroups."
        ),
    )
    p.add_argument(
        "--outgroups", type=_split_csv,
        help=(
            "Comma-separated outgroup sample ids, closest-first "
            "(must match the input's and Newick names). Required without "
            "--tree."
        ),
    )
    composition = _add_model_args(p)
    p.add_argument(
        "--baseline-check", action=argparse.BooleanOptionalAction,
        default=_lib_default(FixedTreeInference, "baseline_check"),
        help="Log MAP agreement with the majority-outgroup baseline, as a "
             "consistency check on the fit. Buffers sites; pass "
             "--no-baseline-check to skip it. Default: %(default)s.",
    )
    p.add_argument(
        "--ingroup-weight", default="kingman",
        choices=["none", "kingman", "adaptive"],
        help="How the ingroup allele frequencies enter, as a likelihood on "
             "the ingroup MRCA. Default: kingman.",
    )
    p.add_argument(
        "--n-starts", type=int, metavar="N",
        default=_lib_default(FixedTreeInference, "n_starts"),
        help="Independent optimiser starts for the branch-rate fit; more "
             "starts trade runtime against the chance of a local optimum. "
             "Recorded in the output provenance. Default: %(default)s.",
    )
    p.add_argument(
        "--seed", type=int, metavar="S",
        default=_lib_default(FixedTreeInference, "seed"),
        help="Seed for the multistart draw, so a fit is reproducible. "
             "Recorded in the output provenance. Default: %(default)s.",
    )
    p.add_argument(
        "--n-target-sites", type=int, default=None,
        help=(
            "Genome length L for monomorphic-site calibration, required for "
            "the branch-rate MLE of a VCF unless --base-composition supplies "
            "per-base counts, and refused with --alignment, whose columns "
            "calibrate the fit themselves. The monomorphic sites count as called in every outgroup, "
            "so an outgroup missing at a fraction m of the variants has its "
            "divergence fitted about (1 - m) times too small, which an "
            "all-sites input avoids."
        ),
    )
    composition.add_argument(
        "--empirical-composition", action="store_true",
        help="Derive the base composition (pi) and the transition / transversion "
             "ratio (kappa) from the input variants in place of the uniform "
             "base frequencies. Relevant to --model F81 / HKY / GTR; the kappa "
             "estimate seeds K2 and HKY unless --fit-kappa is given.",
    )
    p.add_argument(
        "--max-calibration-sites", type=int, default=None,
        help="Cap on the sites tallied for --empirical-composition. Default: all.",
    )
    p.add_argument(
        "--parallelize", action="store_true",
        help="Dispatch the branch-rate multistart and, with --ingroup-weight adaptive, "
             "the per-bin prior fit across worker processes. Off by default.",
    )
    p.add_argument(
        "--n-workers", type=int,
        default=_lib_default(FixedTreeInference, "n_workers"),
        help="Worker processes used when --parallelize is given. Defaults to "
             "min(n_starts, CPU count), as in the Python API.",
    )
    p.add_argument(
        "--out", required=True, nargs="+", metavar="OUT",
        help="Output path(s), each written from the same run: a VCF (.vcf, "
             ".vcf.gz, .vcf.bgz, .bcf), a VCF Zarr store (.vcz, .zarr), the "
             "ancestral sequence of each contig (.fa, .fasta, .fas, .fna) "
             "or one row per site with its posterior (.tsv), the last two "
             "optionally '.gz'-compressed.",
    )
    p.add_argument(
        "--template-vcf", default=None,
        help=(
            "VCF whose records the output copies. Defaults to --vcf when it "
            "is a VCF."
        ),
    )
    p.set_defaults(handler=_run_fixed_tree)


def _add_arg_parser(
    sub: argparse._SubParsersAction, *, parents: "list | None" = None,
) -> None:
    """Register the ``arg`` subcommand. Arguments as for
    :func:`_add_fixed_tree_parser`."""
    from ancestree.inference import ARGBasedInference

    p = sub.add_parser(
        "arg",
        parents=parents or [],
        help="PolarBEAR-style: per-site ARG-local-tree inference on a .trees "
             "or .tsz file.",
        description=(
            "Walk a tskit tree sequence and write per-site posteriors at the "
            "focal node, the ingroup MRCA by default. Outgroups are optional, "
            "the local ARG topology supplying the genealogical signal."
        ),
    )
    p.add_argument(
        "--trees", required=True, nargs="+", metavar="TREES",
        help="Input tskit .trees or tszip .tsz file(s). Passing several "
             "marginalises the per-site posterior over them, which is how a "
             "posterior sample of genealogies (an MCMC chain) is consumed; "
             "the draw count is recorded in the output provenance.",
    )
    p.add_argument(
        "--mu-matches-time-units", action="store_true",
        help=(
            "Treat --mu as being per unit of the tree sequence's own time "
            "axis and not per generation. Use this when the branch "
            "lengths are not in generations and --mu was fitted against that "
            "same axis, e.g. an undated tsinfer ARG scored with a rate fitted "
            "to itself. Without it an uncalibrated tree sequence is refused."
        ),
    )
    _add_model_args(p, fit_flags=False)
    p.add_argument(
        "--chrom", default=_lib_default(ARGBasedInference, "chrom"),
        help="Contig label of the annotated sites. Default: %(default)s.",
    )
    p.add_argument(
        "--n-workers", type=int,
        default=_lib_default(ARGBasedInference, "n_workers"),
        help="Worker processes for the tree walk (fork-pool). "
             "Default: %(default)s.",
    )
    _add_focal_args(p)
    p.set_defaults(handler=_run_arg)


def _add_local_tree_parser(
    sub: argparse._SubParsersAction, *, parents: "list | None" = None,
) -> None:
    """Register the ``local-tree`` subcommand. Arguments as for
    :func:`_add_fixed_tree_parser`."""
    from ancestree.local_tree_inference import LocalTreeInference

    p = sub.add_parser(
        "local-tree",
        parents=parents or [],
        help="Infer per-window local trees from genotypes, then infer ancestral alleles.",
        description=(
            "Infer a dated local tree per genomic window from genotypes alone "
            "(pairwise-coalescent HMM + per-window UPGMA) and write per-site "
            "posteriors at the focal node, the ingroup MRCA by default. No "
            "outgroups and no input ARG are required."
        ),
    )
    _add_input_args(
        p, vcf_help="Input VCF / VCF.GZ / BCF / VCZ store of the panel "
                    "genotypes, or a .trees / .tsz file whose genotypes are "
                    "read and whose genealogy is ignored (the `arg` "
                    "subcommand scores it).")
    p.add_argument(
        "--ploidy", type=int, default=None,
        help=("Haplotypes per sample. Read from the first called genotype "
              "when omitted. VCF / BCF input only."),
    )
    p.add_argument(
        "--phased", dest="phased", action=argparse.BooleanOptionalAction,
        default=None,
        help=("Whether the genotypes are phased. Read from each record's own "
              "phase flag when omitted. Forcing --phased on unphased data "
              "builds a clade out of the arbitrary allele order; "
              "--no-phased randomises that order per site."),
    )
    p.add_argument(
        "--phase-seed", type=int,
        default=_lib_default(LocalTreeInference, "phase_seed"),
        help=("Seed for the per-site haplotype-order randomisation applied to "
              "unphased heterozygotes. Default: %(default)s."),
    )
    p.add_argument(
        "--sequence-length", type=float, default=None,
        help=("Region length L in bp, one value for every contig, which the "
              "local-tree windows tile as [0, L). For VCF, VCZ and alignment "
              "input the axis covers positions 1..L, that is [0, L+1). Under "
              "--chunk-size it lays one window grid over a contig and not one "
              "per segment. "
              "Default: each contig's length in the VCF header or VCZ store, "
              "or the alignment's length, and a contig without one is tiled "
              "to its last site."),
    )
    p.add_argument(
        "--chunk-size", type=_chunk_size,
        default=_lib_default(LocalTreeInference, "chunk_size"),
        help=("Process the genome in chunks of this size (bp int or '5mb') to "
              "bound memory and enable parallelism: contigs are independent and "
              "long contigs are sliced with a halo overlap. The input is "
              "streamed and must be position-sorted. 'auto' caps a chunk at "
              "10 Mb and a million sites. Pass 'none' to build each contig as "
              "one segment. Default: %(default)s."),
    )
    p.add_argument(
        "--halo", default=_lib_default(LocalTreeInference, "halo"),
        help=("Halo overlap (bp int / '50kb', or 'auto') added when a contig is "
              "sliced across chunks, then discarded so the posteriors do not "
              "depend on the chunking. 'auto' grounds it in the recombination correlation "
              "length. Floored at the widest window and the block width. "
              "Only used with --chunk-size. Default: %(default)s."),
    )
    p.add_argument(
        "--n-workers", type=int,
        default=_lib_default(LocalTreeInference, "n_workers"),
        help=("Fork-pool workers, across which whole segments are fanned "
              "(peak memory ~ n_workers x segment span). "
              "Default: %(default)s."),
    )
    p.add_argument(
        "--rec-rate", type=float, default=None,
        help=(
            "Per-site per-generation recombination rate driving the HMM's "
            "TMRCA-reset transitions. Default: 1e-8 (human / great ape), "
            "with a warning."
        ),
    )
    p.add_argument(
        "--recombination-map", default=None,
        help=(
            "Optional HapMap-format genetic map file (Chr, Position(bp), "
            "Rate(cM/Mb), Map(cM)) driving the HMM's TMRCA-reset rate in place "
            "of the constant --rec-rate, one map per contig. Plain or "
            "gzip-compressed."
        ),
    )
    p.add_argument(
        "--accessibility", default=None,
        help=(
            "Optional 0-based BED file of callable regions, plain or "
            "gzip-compressed. Each block's Poisson emission is scaled by its "
            "accessible base-pair fraction, and a block whose fraction does "
            "not exceed 0.05 emits uniformly."
        ),
    )
    p.add_argument(
        "--mutation-map", default=None,
        help=(
            "Optional 0-based bedGraph file (chrom, start, end, rate) of the "
            "local per-site mutation rate, plain or gzip-compressed. "
            "Positions outside the map and NaN rates take --mu."
        ),
    )
    p.add_argument(
        "--ensemble-size", type=int, metavar="B",
        default=_lib_default(LocalTreeInference, "n_ensemble"),
        help=(
            "Genealogies per window to marginalise over, drawn from the "
            "pairwise HMM's posterior. Cost is linear in B. Default: %(default)s."
        ),
    )
    p.add_argument(
        "--member-chunk", type=int, metavar="M",
        default=_lib_default(LocalTreeInference, "member_chunk"),
        help="Genealogies drawn and scored at once. Peak memory is set by "
             "this and not by --ensemble-size, so lower it on wide panels. "
             "A value that does not divide --ensemble-size is lowered to its "
             "largest divisor. Default: %(default)s.",
    )
    p.add_argument(
        "--ensemble-seed", type=int, metavar="SEED",
        default=_lib_default(LocalTreeInference, "ensemble_seed"),
        help="Base seed for the genealogy draws. Default: %(default)s.",
    )
    p.add_argument(
        "--no-ensemble", action="store_true",
        help=("Skip genealogy sampling and use the plug-in estimate: the "
              "posterior-mean TMRCA, one tree per window."),
    )
    p.add_argument(
        "--window", default=_lib_default(LocalTreeInference, "window"),
        help=(
            "Local-tree window: a SNP count ('8snp') or a bp width "
            "('20kb', '5000'). Default: %(default)s."
        ),
    )
    p.add_argument(
        "--block-size", default=_lib_default(LocalTreeInference, "block_size"),
        help=(
            "HMM emission block width: a SNP count ('4snp') or a bp width. "
            "Omit for a density-adaptive default (~4 SNPs per block)."
        ),
    )
    p.add_argument(
        "--n-time-bins", type=int,
        default=_lib_default(LocalTreeInference, "n_time_bins"),
        help="Number of discretized coalescent-time bins. Default: %(default)s.",
    )
    _add_model_args(p, fit_flags=False)
    p.add_argument(
        "--chrom", default=None,
        help="Contig label of the annotated sites (default: the source's).",
    )
    p.add_argument(
        "--out-trees", default=None,
        help="Optional path to also dump the inferred (pre-annotation) "
             "local-tree sequence, tszip-compressed for a '.tsz' path.",
    )
    _add_focal_args(p)
    p.set_defaults(handler=_run_local_tree)


def _out_formats(args, command: str,
                 allowed: "tuple[str, ...]") -> "list[tuple[str, str]]":
    """The output format each ``--out`` path names, refused before the run
    when the subcommand cannot write it.

    :param args: Parsed argparse namespace, read for ``out`` and
        ``no_posterior``.
    :param command: The subcommand, named in the error.
    :param allowed: Formats the subcommand accepts, named in the error.
    :return: ``(path, format)`` per path, the format one of ``"vcf"``,
        ``"vcz"``, ``"trees"``, ``"fasta"`` and ``"tsv"``.
    :raises SystemExit: If an ``--out`` path has an unsupported extension,
        names a store path holding something other than a Zarr store, or
        names a ``.bcf`` file without ``--no-posterior``.
    """
    suffixes = {"vcf": ".vcf, .vcf.gz, .vcf.bgz, .bcf", "vcz": ".vcz, .zarr",
                "trees": ".trees, .tsz",
                "fasta": ".fa, .fasta, .fas, .fna (each optionally .gz)",
                "tsv": ".tsv, .tsv.gz"}
    outputs = []
    for out in args.out:
        out_format = _path_format(out)
        if out_format not in allowed:
            parts = [suffixes[f] for f in allowed]
            named = ", ".join(parts[:-1]) + f" or {parts[-1]}"
            hint = ("" if out_format != "trees" else
                    " The .trees and .tsz formats are only valid under the "
                    "`arg` and `local-tree` subcommands.")
            raise SystemExit(
                f"{command} --out must end with {named} (got {out!r}).{hint}")
        if out_format == "vcz" and not _replaceable_store(out):
            raise SystemExit(
                f"{command} --out {out!r} exists and is not a Zarr store, so "
                f"it is not replaced. Write to a new path.")
        if str(out).lower().endswith(".bcf") and not args.no_posterior:
            raise SystemExit(
                f"{command} --out {out!r}: BCF cannot carry the AA_post "
                f"posterior. Pass --no-posterior, or write .vcf or .vcf.gz.")
        outputs.append((out, out_format))
    return outputs


def _write_output(inference, args, outputs: "list[tuple[str, str]]",
                  **kwargs) -> int:
    """Write the annotated output to every path, from one pass over the sites.

    :param inference: The inference to write from.
    :param args: Parsed argparse namespace, read for the shared output flags.
    :param outputs: ``(path, format)`` per output, as :func:`_out_formats`
        resolved them.
    :param kwargs: Extra keyword arguments for a VCF output.
    :return: Process exit code (0 on success).
    """
    common = dict(store_posterior=not args.no_posterior,
                  min_confidence=args.min_confidence)
    annotated = dict(common, restrict_samples=args.restrict_samples)

    def write(out: str, out_format: str, posteriors) -> None:
        """Write one output from ``posteriors``."""
        if out_format == "trees":
            inference.to_arg(out, posteriors=posteriors, **annotated)
        elif out_format == "vcz":
            inference.to_zarr(out, posteriors=posteriors, **annotated)
        elif out_format == "fasta":
            inference.to_fasta(out, min_confidence=args.min_confidence,
                               posteriors=posteriors)
        elif out_format == "tsv":
            inference.to_tsv(out, posteriors=posteriors, **common)
        else:
            inference.to_vcf(out, posteriors=posteriors, **annotated, **kwargs)

    _fan_out(inference.infer, [
        functools.partial(write, out, out_format)
        for out, out_format in outputs])
    return 0


def _fan_out(make_stream, consumers) -> None:
    """Run every consumer on one pass over ``make_stream()``, each in a thread.

    The threads run one at a time: a consumer runs until it asks for its next
    chunk of pairs or returns, then the next one runs, and the stream runs
    once all of them wait. Each chunk reaches every consumer before the next is
    drawn, so the pairs held are one chunk. A failure in the stream or in a
    consumer stops every consumer and is raised here.

    :param make_stream: Callable returning the ``(Site, Posterior)`` iterator.
    :param consumers: Callables each consuming one iterable of pairs.
    """
    end, abort = object(), object()
    turn = threading.Semaphore(0)
    errors: "list[BaseException]" = []
    inboxes = [queue.Queue(maxsize=1) for _ in consumers]
    running = list(inboxes)

    def run(consumer, inbox: "queue.Queue") -> None:
        """Run ``consumer`` on the pairs ``inbox`` delivers, handing the turn
        back whenever it waits for a chunk and when it returns."""
        def pairs():
            """The pairs ``inbox`` delivers."""
            while True:
                turn.release()
                chunk = inbox.get()
                if chunk is end:
                    return
                if chunk is abort:
                    raise RuntimeError("stopped by a failure elsewhere")
                yield from chunk

        try:
            consumer(pairs())
        except BaseException as e:
            errors.append(e)
        finally:
            running.remove(inbox)
            turn.release()

    def give(chunk) -> None:
        """Hand ``chunk`` to every running consumer in turn."""
        for inbox in list(running):
            inbox.put(chunk)
            turn.acquire()

    threads = [threading.Thread(target=run, args=(consumer, inbox), daemon=True)
               for consumer, inbox in zip(consumers, inboxes)]
    last = abort
    try:
        for thread in threads:
            thread.start()
            turn.acquire()
        stream = iter(make_stream() if not errors else ())
        while not errors:
            chunk = list(itertools.islice(stream, _FAN_OUT_CHUNK))
            if not chunk:
                last = end
                break
            give(chunk)
    finally:
        give(abort if errors else last)
        for thread in threads:
            if thread.ident is not None:
                thread.join()
    if errors:
        raise errors[0]


def _input_source(
    args,
) -> "tuple[str | AlignmentSource, Sequence[str] | None]":
    """The input a subcommand reads, and the sample filter left to apply.

    :param args: Parsed argparse namespace, read for ``vcf``, ``alignment``,
        ``reference`` and ``samples``.
    :return: ``(source, sample_filter)``: the ``--vcf`` path with the
        ``--samples`` filter, or an
        :class:`~ancestree.sources.AlignmentSource` over the ``--alignment``
        files, which applies the filter itself.
    :raises SystemExit: If ``--reference`` is given without ``--alignment``,
        or a genotype flag with it.
    """
    alignment = getattr(args, "alignment", None)
    reference = getattr(args, "reference", None)
    if not alignment:
        if reference is not None:
            raise SystemExit("--reference requires --alignment")
        return args.vcf, args.samples or None
    given = [flag for flag in ("ploidy", "phased", "phase_seed")
             if getattr(args, flag, None) is not None]
    if given:
        flag = given[0].replace("_", "-")
        raise SystemExit(
            f"--{flag} does not apply to --alignment, whose every "
            f"sequence is one haploid sample")
    from ancestree.sources import AlignmentSource
    return AlignmentSource(alignment, reference=reference,
                           sample_filter=args.samples or None), None


# ---------------------------------------------------------------------------- handlers


def _run_fixed_tree(args: argparse.Namespace) -> int:
    """Execute the ``fixed-tree`` subcommand.

    :param args: Parsed argparse namespace from :func:`build_parser`.
    :return: Process exit code (0 on success).
    :raises SystemExit: If ``--out`` has an unsupported extension, or
        ``--outgroups`` is missing without ``--tree``.
    """
    st = args.tree is not None
    if not st and not args.outgroups:
        raise SystemExit("fixed-tree: --outgroups is required without --tree")
    _warn_ignored(args, [
        ("fit_kappa", st, "with --tree: nothing is fitted"),
        ("fit_rates", st, "with --tree: nothing is fitted"),
        ("n_target_sites", st,
         "with --tree: only the fit consumes the monomorphic weights"),
        ("parallelize", st, "with --tree: no fit runs to parallelise"),
        ("ingroup_weight", st, "with --tree: every sample is a tip"),
        ("max_calibration_sites", not args.empirical_composition,
         "without --empirical-composition"),
    ])
    outputs = _out_formats(args, "fixed-tree", ("vcf", "vcz", "fasta", "tsv"))
    source, sample_filter = _input_source(args)
    from ancestree.inference import FixedTreeInference
    from ancestree.trees import FixedTree, Tree

    # A given tree takes a missing ingroup from its own tips.
    ingroup = args.ingroup
    if ingroup is None and not st:
        ingroup = FixedTreeInference.default_ingroup(
            source, args.outgroups, sample_filter=sample_filter)

    # A supplied Newick is used verbatim. Otherwise --outgroups is taken as
    # closest-first and the rates are fitted.
    tree: "Tree | None" = None
    if st:
        with open(args.tree, encoding="utf-8") as fh:
            tree = FixedTree.from_newick(fh.read().strip())

    template_vcf = args.template_vcf
    if template_vcf is not None and all(f != "vcf" for _, f in outputs):
        _log.warning(
            "fixed-tree: --template-vcf is ignored without a VCF --out"
        )

    base_composition = args.base_composition
    args_kappa = None
    if args.empirical_composition:
        base_composition = _empirical_composition(
            source, args.max_calibration_sites, sample_filter)
        pi = ", ".join(f"{x:.3f}" for x in base_composition.pi)
        _log.info(
            "Empirical base composition pi = (%s), kappa = %.3f",
            pi, base_composition.kappa_estimate,
        )
        if args.model in ("K2", "HKY") and not args.fit_kappa:
            args_kappa = base_composition.kappa_estimate
    elif base_composition is None and args.model in ("F81", "HKY", "GTR"):
        _log.warning(
            "Model %s runs with uniform base frequencies. Pass "
            "--base-composition for a whole-region pi, or "
            "--empirical-composition to derive pi and kappa from the data.",
            args.model,
        )
    model = _build_model(
        args.model, fit_kappa=args.fit_kappa, fit_rates=args.fit_rates,
        kappa=args_kappa,
    )
    ingroup_weight = None if st else _build_ingroup_weight(
        args.ingroup_weight, ingroup_samples=ingroup,
        parallelize=args.parallelize,
    )
    prior = _build_prior(args.prior, model=model)

    inference = FixedTreeInference(
        source,
        model=model,
        tree=tree,
        ingroup_samples=ingroup,
        outgroup_samples=args.outgroups,
        sample_filter=sample_filter,
        baseline_check=args.baseline_check,
        focal=_build_focal(args),
        fit_required=args.tree is None,
        n_target_sites=args.n_target_sites,
        n_starts=args.n_starts,
        seed=args.seed,
        base_composition=base_composition,
        ingroup_weight=ingroup_weight,
        prior=prior,
        parallelize=args.parallelize,
        n_workers=args.n_workers,
    )
    if args.tree is None:
        inference.fit()  # ML branch rates. Skipped when a tree is given

    return _write_output(inference, args, outputs, input_vcf=template_vcf)


def _run_arg(args: argparse.Namespace) -> int:
    """Execute the ``arg`` subcommand.

    :param args: Parsed argparse namespace from :func:`build_parser`.
    :return: Process exit code (0 on success).
    :raises SystemExit: If ``--out`` has an unsupported extension.
    """
    outputs = _out_formats(
        args, "arg", ("vcf", "vcz", "trees", "fasta", "tsv"))
    from ancestree.inference import ARGBasedInference

    model = _build_model(args.model, fit_kappa=False, fit_rates=False)
    _warn_model_defaults("arg", args.model,
                         has_composition=args.base_composition is not None)
    prior = _build_prior(args.prior, model=model)
    focal = _build_focal(args)

    inference = ARGBasedInference(
        args.trees[0] if len(args.trees) == 1 else args.trees,
        model=model,
        base_composition=args.base_composition,
        mu=args.mu,
        mu_matches_time_units=args.mu_matches_time_units,
        prior=prior,
        chrom=args.chrom,
        n_workers=args.n_workers,
        focal=focal,
        ingroup_samples=args.ingroup,
        outgroup_samples=args.outgroups,
    )

    return _write_output(inference, args, outputs)


def _input_contigs(path: str) -> "list[str] | None":
    """The contigs holding records in a VCF Zarr store or an indexed VCF,
    read without a pass over the records.

    :param path: The input path.
    :return: The contigs, or ``None`` for an input that would need a full
        read, such as a VCF without a ``.tbi`` or ``.csi`` index.
    """
    fmt = _path_format(path)
    if fmt == "vcz" and _is_zarr_store(path):
        import numpy as np
        import zarr

        root = zarr.open(path, mode="r")
        names = root["contig_id"][:]
        return [str(names[i]) for i in np.unique(root["variant_contig"][:])]
    if fmt == "vcf" and any(os.path.exists(path + ext)
                            for ext in (".tbi", ".csi")):
        import warnings

        cyvcf2 = import_cyvcf2()

        vcf = cyvcf2.VCF(path)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # empty contigs
                return [c for c in vcf.seqnames
                        if next(iter(vcf(c)), None) is not None]
        finally:
            vcf.close()
    return None


def _run_local_tree(args: argparse.Namespace) -> int:
    """Execute the ``local-tree`` subcommand.

    :param args: Parsed argparse namespace from :func:`build_parser`.
    :return: Process exit code (0 on success).
    :raises SystemExit: If ``--out`` has an unsupported extension, or if a
        tree-sequence output, ``--out-trees`` or ``--chrom`` meets an input
        whose index or store lists records on several contigs.
    """
    chunked = getattr(args, "chunk_size", None) is not None
    no_ens = bool(getattr(args, "no_ensemble", False))
    _warn_ignored(args, [
        ("halo", not chunked, "without --chunk-size"),
        ("ensemble_size", no_ens, "with --no-ensemble"),
        ("ensemble_seed", no_ens, "with --no-ensemble"),
        ("member_chunk", no_ens, "with --no-ensemble"),
    ])
    outputs = _out_formats(
        args, "local-tree", ("vcf", "vcz", "trees", "fasta", "tsv"))
    source, sample_filter = _input_source(args)
    single = [flag for flag, given in (
        ("a .trees or .tsz --out", any(f == "trees" for _, f in outputs)),
        ("--out-trees", bool(getattr(args, "out_trees", None))),
        ("--chrom", getattr(args, "chrom", None) is not None)) if given]
    contigs = None
    if single:
        contigs = (_input_contigs(source) if isinstance(source, str)
                   else list(source.contig_lengths()))
    if contigs is not None and len(contigs) > 1:
        named = source if isinstance(source, str) else " ".join(args.alignment)
        raise SystemExit(
            f"local-tree: {' and '.join(single)} need a single-contig input, "
            f"but {named} holds records on {len(contigs)} contigs "
            f"({', '.join(contigs[:5])}). Split the input by contig.")
    from ancestree.local_tree_inference import LocalTreeInference

    model = _build_model(args.model, fit_kappa=False, fit_rates=False)
    _warn_model_defaults("local-tree", args.model,
                         has_composition=args.base_composition is not None)
    prior = _build_prior(args.prior, model=model)
    focal = _build_focal(args)

    inference = LocalTreeInference(
        source, model,
        base_composition=args.base_composition,
        sample_filter=sample_filter,
        ploidy=args.ploidy,
        phased=args.phased,
        phase_seed=args.phase_seed,
        mu=args.mu,
        rec_rate=args.rec_rate,
        sequence_length=args.sequence_length,
        window=args.window,
        n_ensemble=None if args.no_ensemble else args.ensemble_size,
        ensemble_seed=args.ensemble_seed,
        member_chunk=args.member_chunk,
        block_size=args.block_size,
        n_time_bins=args.n_time_bins,
        prior=prior,
        n_workers=args.n_workers,
        chunk_size=args.chunk_size,
        halo=args.halo,
        recombination_map=args.recombination_map,
        accessibility=args.accessibility,
        mutation_map=args.mutation_map,
        focal=focal,
        ingroup_samples=args.ingroup,
        outgroup_samples=args.outgroups,
        chrom=args.chrom,
    )

    # Optional side artifact: the un-annotated reconstructed local-tree
    # sequence. On the chunked path this stitches the per-segment builds into
    # one genome-wide tree sequence (single contig).
    if args.out_trees:
        # The plug-in build, which an ensemble run does not score.
        if inference.n_ensemble is not None:
            _log.warning(
                "--out-trees writes the plug-in genealogy, which an ensemble "
                "run does not score: the annotations marginalise over %d "
                "drawn trees. Pass --no-ensemble to annotate from the tree "
                "this writes.", inference.n_ensemble)
        dump_tree_sequence(inference.point_tree_sequence(), args.out_trees)
        _log.info("Wrote the reconstructed local trees to %s",
                  args.out_trees)
    return _write_output(inference, args, outputs)


# ---------------------------------------------------------------------------- entry point


def _supplied_dests(argv: "Sequence[str]") -> frozenset:
    """Destination names whose long option appears in ``argv``.

    :param argv: Argument vector, without the program name.
    :return: Destination names, as argparse derives them from the long option.
    """
    out = set()
    for token in argv:
        if not token.startswith("--"):
            continue
        name = token[2:].split("=", 1)[0]
        if name:
            out.add(name.replace("-", "_"))
    return frozenset(out)


def _parse(argv: "Sequence[str] | None") -> argparse.Namespace:
    """Parse ``argv``, recording which long options it gave.

    :param argv: Argument vector, or ``None`` for :data:`sys.argv`.
    :return: The parsed arguments.
    :raises SystemExit: On a usage error.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    args._supplied = _supplied_dests(
        sys.argv[1:] if argv is None else argv)
    if getattr(args, "verbose", 0) and getattr(args, "quiet", False):
        parser.error(
            "argument -q/--quiet: not allowed with argument -v/--verbose")
    return args


def _paths(args: argparse.Namespace, dests: "Sequence[str]") -> "list[str]":
    """The paths the flags ``dests`` name.

    :param args: Parsed argparse namespace.
    :param dests: Destination names, each holding a path, a list of paths or
        ``None``.
    :return: The paths.
    """
    paths: "list[str]" = []
    for dest in dests:
        value = getattr(args, dest, None)
        if value is not None:
            paths.extend(value if isinstance(value, list) else [value])
    return paths


def _dispatch(args: argparse.Namespace) -> int:
    """Configure logging and progress bars, refuse an output that cannot be
    written or that is an input or another output, then run the subcommand.

    :param args: Arguments from :func:`_parse`.
    :return: Process exit code (0 on success).
    :raises ValueError: If an output cannot be written, or is an input or
        another output.
    :raises argparse.ArgumentTypeError: If ``--base-composition`` cannot be
        read.
    """
    from ancestree.writers import Writer

    _configure_logging(getattr(args, "verbose", 0),
                       getattr(args, "quiet", False))
    if getattr(args, "no_progress", False):
        Settings.disable_pbar = True
    Writer._check_outputs(_paths(args, _OUTPUT_DESTS),
                             _paths(args, _INPUT_DESTS))
    if getattr(args, "base_composition", None) is not None:
        args.base_composition = _base_composition(args.base_composition)
    return int(args.handler(args) or 0)


def run(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv`` and dispatch the matching subcommand handler.

    Usage errors raise ``SystemExit``, and an error during the run propagates
    as its own exception.

    :param argv: Optional argument vector (defaults to ``sys.argv[1:]``).
    :return: Process exit code (0 on success).
    """
    return _dispatch(_parse(argv))


def main(argv: Sequence[str] | None = None) -> None:
    """Console-script entry point. Parses ``argv``, runs the subcommand and
    exits.

    Registered in ``pyproject.toml`` as ``ancestree = "ancestree.cli:main"``.

    :param argv: Optional argument vector (defaults to ``sys.argv[1:]``).
    """
    args = _parse(argv)
    try:
        code = _dispatch(args)
    except Exception as e:
        # Operational errors report one line. --debug re-raises so an
        # unexpected one carries its traceback.
        if args.debug:
            raise
        print(f"ancestree: error: {e}", file=sys.stderr)
        sys.exit(2)
    sys.exit(code)


if __name__ == "__main__":
    main()
