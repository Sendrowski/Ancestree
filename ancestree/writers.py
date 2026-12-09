"""Output writers for annotated VCF, VCF Zarr, tskit ``.trees``, FASTA and TSV files.

All five consume the ``(Site, Posterior)`` pairs that
:meth:`Inference.infer() <ancestree.inference.Inference.infer>` yields, and
record the MAP ancestral allele, all but FASTA together with its posterior
probability:

- :class:`~ancestree.writers.VCFWriter` copies an input VCF and adds ``AA``,
  ``AA_prob`` and ``AA_post`` INFO fields. Variants with no matching posterior
  pass through unannotated. Without an input VCF it writes one record per
  site.
- :class:`~ancestree.writers.TskitWriter` sets each site's
  ``ancestral_state`` to the MAP allele and stores the full posterior in the
  site metadata.
- :class:`~ancestree.writers.ZarrWriter` annotates a copy of a ``.vcz`` store
  with ``variant_AA``, ``variant_AA_prob`` and ``variant_AA_post`` arrays.
  Without an input store it writes one variant per site.
- :class:`~ancestree.writers.FastaWriter` writes the ancestral sequence of
  each contig as one FASTA record, upper case where confident.
- :class:`~ancestree.writers.TsvWriter` writes one tab-separated row per site
  with the MAP allele, its probability and the posterior.

An optional ``info`` dict naming the prior, substitution model and fitted
parameters is recorded once per run. An optional ``provenance`` dict is
written to each format's own provenance location;
:meth:`Inference.to_vcf() <ancestree.inference.Inference.to_vcf>`,
:meth:`Inference.to_zarr() <ancestree.inference.Inference.to_zarr>` and
:meth:`Inference.to_arg() <ancestree.inference.Inference.to_arg>` populate it automatically, so
command-line and Python output carry the same record.
"""
from __future__ import annotations

import contextlib
import json
from collections import defaultdict
from itertools import chain
import os
import shutil
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import tskit

from ancestree.posterior import Posterior
from ancestree import STATE_INDEX, STATES
from ancestree.sites import (Site, SiteSource, _by_individual,
                             _individual_of, _named, _replaceable_store)
from ancestree._repr import ReprMixin
from ancestree._tskit_io import dump_tree_sequence, load_tree_sequence
from ancestree._cyvcf2 import import_cyvcf2


#: ``INFO`` / array names the writers emit and :mod:`ancestree.readers` reads.
AA_PROB_FIELD = "AA_prob"
AA_POST_FIELD = "AA_post"
PROVENANCE_HEADER = "ancestree_provenance"
#: The VCF header line the provenance record is written on.
VCF_PROVENANCE_MARKER = f"##{PROVENANCE_HEADER}="
#: The comment line a TSV output carries the provenance record on.
TSV_PROVENANCE_MARKER = f"#{PROVENANCE_HEADER}="
METADATA_KEY = "ancestree"
#: The INFO fields ancestree writes, keyed by ID. The VCF writer emits them as
#: ``##INFO`` header lines, the Zarr writer as per-array ``description`` attributes.
AA_INFO_FIELDS: dict[str, dict[str, str]] = {
    "AA": {
        "Number": "1",
        "Type": "String",
        "Description": "Inferred ancestral allele (ancestree)",
    },
    "AA_prob": {
        "Number": "1",
        "Type": "Float",
        "Description": ("Posterior probability of the inferred ancestral "
                        "allele (ancestree)"),
    },
    "AA_post": {
        "Number": str(len(STATES)),
        "Type": "Float",
        "Description": "Posterior over " + ",".join(STATES) + " (ancestree)",
    },
}

#: The VCZ arrays the readers and writers use.
ZARR_POSITION_FIELD = "variant_position"
ZARR_CONTIG_FIELD = "variant_contig"
ZARR_ALLELE_FIELD = "variant_allele"

ZARR_AA_FIELD = "variant_AA"
ZARR_AA_PROB_FIELD = "variant_AA_prob"
ZARR_AA_POST_FIELD = "variant_AA_post"

#: htslib's header-record type of an ``##INFO`` line (``BCF_HL_INFO``).
_BCF_HL_INFO = 1


class Writer(ReprMixin, ABC):
    """ABC for output writers that persist annotated ancestral alleles.

    Subclasses consume the ``(Site, Posterior)`` pairs of
    :meth:`Inference.infer() <ancestree.inference.Inference.infer>` and
    implement :meth:`write` for one output format.

    :param output: Destination path.
    :param min_confidence: Calls below this are written as missing.
    :param samples: Sample columns to write, or ``None`` for all of them.
    :param contig_lengths: Length of each contig, or ``None``.
    """

    @staticmethod
    def _row_locator(pos, contig, contig_ids, name_to_cidx):
        """Build a ``(chrom, pos) -> row`` lookup into a variant axis.

        Each key maps to a single canonical row, which
        :meth:`Writer._rows_for_site` expands to every row sharing the key.

        :param pos: Per-variant position as an integer array.
        :param contig: Per-variant contig index array.
        :param contig_ids: Contig labels indexed by contig index.
        :param name_to_cidx: Map from contig label to contig index.
        :return: A ``locate(chrom, pos) -> int`` function (``-1`` if no row).
        """
        import numpy as np

        n = int(pos.shape[0])
        # Canonical iff contig is non-decreasing and, within each contig run,
        # pos is non-decreasing, the ordering searchsorted relies on.
        if n == 0:
            return lambda chrom, p: -1
        dc = np.diff(contig)
        canonical = bool(np.all(dc >= 0)) and bool(np.all((dc > 0) | (np.diff(pos) >= 0)))

        if not canonical:
            row_of = {
                (contig_ids[int(contig[i])], int(pos[i])): i for i in range(n)
            }
            return lambda chrom, p: row_of.get((chrom, p), -1)

        # Precompute each contig's [lo, hi) row block once (contig is sorted).
        uniq, starts = np.unique(contig, return_index=True)
        bounds = [int(s) for s in starts] + [n]
        ranges = {
            int(cidx): (bounds[k], bounds[k + 1]) for k, cidx in enumerate(uniq)
        }

        def locate(chrom, p):
            """Row index of ``(chrom, p)`` in the template, or -1 if absent."""
            cidx = name_to_cidx.get(chrom)
            if cidx is None:
                return -1
            span = ranges.get(cidx)
            if span is None:
                return -1
            lo, hi = span
            # pos[lo:hi] is a view (basic slicing), so no per-call copy.
            j = lo + int(np.searchsorted(pos[lo:hi], p, side="left"))
            return j if j < hi and int(pos[j]) == p else -1

        return locate

    @staticmethod
    def _called_alleles(alleles) -> frozenset:
        """The called alleles of a record or site, as a set.

        Drops the missing-data placeholder a tree sequence appends.

        :param alleles: Allele strings, possibly containing ``None``.
        :return: The non-empty allele strings.
        """
        return frozenset(a.upper() for a in alleles if a)

    @staticmethod
    def _rows_for_site(annotated, pos, contig, row: int, site, alleles=None):
        """Every row of a shared-key run that belongs to this site.

        When the template's alleles are known, the run of rows sharing the
        site's position is narrowed to the rows carrying the site's alleles.

        :param annotated: Per-row bool marking placed rows.
        :param pos: Per-row integer position.
        :param contig: Per-row contig index.
        :param row: The canonical row the locator returned.
        :param site: The site being placed.
        :param alleles: Per-row allele tuples, or None when the template does not
            expose them.
        :return: Row indices, empty when the run is exhausted.
        """
        n = int(pos.shape[0])
        lo = row
        while lo > 0 and pos[lo - 1] == pos[row] and contig[lo - 1] == contig[row]:
            lo -= 1
        hi = row
        while hi + 1 < n and pos[hi + 1] == pos[row] and contig[hi + 1] == contig[row]:
            hi += 1
        free = [j for j in range(lo, hi + 1) if not annotated[j]]
        if alleles is not None:
            # Compare as sets over the called alleles. A source may order REF and
            # ALT differently from the template, a template row may carry ALTs the
            # site does not use, and tskit appends ``None`` for missing data, none
            # of which changes which record the site describes.
            want = Writer._called_alleles(site.alleles)
            matched = [j for j in free if want <= Writer._called_alleles(alleles[j])]
            if matched:
                return matched[:1]
            # The site names an allele the record does not carry, so it describes
            # a different variant.
            return []
        # Every source emits one Site per record: a tree sequence with non-integer
        # positions puts several on one integer key, and a VCF-shaped stream yields
        # one per line of a split multiallelic. So a site claims a single row and
        # the next site at that key takes the following one.
        return free[:1]


    #: Written in place of the MAP allele when its probability is below
    #: ``min_confidence``.
    AA_UNKNOWN = "."

    def __init__(
        self, output: "str | os.PathLike", min_confidence: float | None,
        samples: "Iterable[str] | None" = None,
        contig_lengths: "Mapping[str, int] | None" = None,
    ) -> None:
        """Record the destination, the reporting threshold, the samples and
        the contig lengths."""
        self._output = str(output)
        self._contig_lengths = dict(contig_lengths or {})
        self._min_confidence: float | None = (
            float(min_confidence) if min_confidence is not None else None
        )
        self._sample_order = None if samples is None else tuple(samples)
        self._samples: "frozenset[str] | None" = (
            None if samples is None else frozenset(self._sample_order))

    @staticmethod
    @contextlib.contextmanager
    def _staged(output: str) -> "Iterator[str]":
        """A sibling path to build ``output`` at, renamed onto it once the
        block completes.

        A staged directory swaps with an existing store, which is restored if
        the rename fails. The staged file or directory is removed if the block
        or the rename raises, leaving the destination unchanged.

        :param output: Final path.
        :return: The staged path, in the same directory.
        """
        d, name = os.path.split(output)
        staged = os.path.join(d, f".partial-{os.getpid()}-{name}")
        try:
            yield staged
            if os.path.isdir(staged) and os.path.exists(output):
                backup = f"{staged}.old"
                os.rename(output, backup)
                try:
                    os.rename(staged, output)
                except BaseException:
                    os.rename(backup, output)
                    raise
                shutil.rmtree(backup, ignore_errors=True)
            else:
                os.replace(staged, output)
        except BaseException:
            if os.path.isdir(staged):
                shutil.rmtree(staged, ignore_errors=True)
            elif os.path.exists(staged):
                os.unlink(staged)
            raise

    @staticmethod
    def _informative(site: Site) -> bool:
        """Whether the site carries an allele and a tip the model can read.

        :param site: The site the posterior was scored at.
        :return: ``False`` where no MAP allele is written for the site.
        """
        return site._has_representable_allele and not (
            site.tip_alleles
            and not any(map(Site._canonical, site.tip_alleles.values())))

    def _confident(self, max_prob: float) -> bool:
        """Whether a MAP probability reaches ``min_confidence``.

        :param max_prob: The probability of the MAP allele.
        :return: ``True`` without a threshold.
        """
        return self._min_confidence is None or max_prob >= self._min_confidence

    def _call(self, site: Site, posterior: Posterior) -> tuple[str, float]:
        """The MAP allele to write, and its probability.

        :param site: The site the posterior was scored at.
        :param posterior: The site's :class:`~ancestree.posterior.Posterior`.
        :return: ``(allele, max_prob)``, the allele replaced by
            :attr:`AA_UNKNOWN` below ``min_confidence`` or where the site
            carries no allele or tip the model can read.
        """
        max_prob = float(posterior.max_prob)
        if not self._informative(site) or not self._confident(max_prob):
            return self.AA_UNKNOWN, max_prob
        return str(posterior.map_allele), max_prob


    @staticmethod
    def _posterior_vector(posterior) -> list[float]:
        """The posterior as one probability per canonical state, in order.

        States outside the model's alphabet are zero.

        :param posterior: The site's :class:`~ancestree.posterior.Posterior`.
        :return: One probability per entry of ``ancestree.STATES``.
        """
        values = [0.0] * len(STATES)
        for allele, probability in posterior.items():
            index = STATE_INDEX.get(allele)
            if index is not None:
                values[index] = float(probability)
        return values

    def _place_posteriors(
        self, posteriors, locate, pos, contig, row_alleles,
        annotated, aa, prob, post,
    ) -> tuple[int, int]:
        """Fill the pre-allocated per-row arrays from the posterior stream.

        Keys absent from the template and keys whose rows are already taken
        are counted and reported once each.

        :param posteriors: Iterable of ``(Site, Posterior)`` pairs.
        :param locate: The ``(chrom, pos) -> row`` lookup built by
            :meth:`Writer._row_locator`.
        :param pos: Per-row integer position.
        :param contig: Per-row contig index.
        :param row_alleles: Per-row allele tuples, or ``None`` when the
            template does not expose them.
        :param annotated: Per-row bool flags, set for every row filled.
        :param aa: Per-row MAP allele array.
        :param prob: Per-row MAP probability array.
        :param post: ``(n_rows, len(STATES))`` per-state posterior array, or
            ``None`` to skip the per-state posterior.
        :return: ``(n_seen, n_placed)``, the posteriors consumed and the rows
            filled.
        """
        store_post = post is not None
        n_seen = 0
        n_placed = 0
        n_absent = 0
        first_absent = None
        n_dropped = 0
        first_dropped = None
        for site, posterior in posteriors:
            n_seen += 1
            row = locate(str(site.chrom), int(site.pos))
            if row < 0:
                n_absent += 1
                if first_absent is None:
                    first_absent = (site.chrom, site.pos)
                continue
            rows = self._rows_for_site(annotated, pos, contig, row, site,
                                  row_alleles)
            if not rows:
                n_dropped += 1
                first_dropped = first_dropped or (site.chrom, site.pos)
                continue
            allele, max_prob = self._call(site, posterior)
            vector = self._posterior_vector(posterior) if store_post else None
            for r in rows:
                n_placed += 1
                annotated[r] = True
                aa[r] = allele
                prob[r] = max_prob
                if store_post:
                    post[r] = vector

        if first_absent is not None:
            chrom, position = first_absent
            self._log.warning(
                "%d posterior(s) name a record the template does not carry "
                "(first at %s:%s). A whole-run mismatch is refused, but a "
                "partial one leaves those assignments unwritten: check that the "
                "contig labels and the region covered agree.",
                n_absent, chrom, position,
            )
        if first_dropped is not None:
            chrom, position = first_dropped
            self._log.warning(
                "%d posterior(s) found no template row carrying their "
                "alleles (first at %s:%s). Either several sites share the "
                "record key (contig, integer position) and the template has "
                "fewer rows, or the row at that key carries a different "
                "allele set. Pass the source VCF / store as the template to "
                "annotate against the data the sites came from",
                n_dropped, chrom, position)

        return n_seen, n_placed

    def _warn_no_posteriors(self, n_records: int, target: str) -> None:
        """Report a non-empty template left wholly unannotated.

        :param n_records: Records the template carries.
        :param target: What the posteriors would have been matched against.
        """
        self._log.warning(
            "%s received no posteriors, so all %s record(s) of %s are written "
            "unannotated to %s.",
            type(self).__name__, f"{n_records:,}", target, self._output,
        )

    def _refuse_no_matches(
        self, n_posteriors: int, target: str,
        remedy: str = ("Check that the contig labels and positions of the "
                       "posteriors and of the template agree."),
    ) -> None:
        """Refuse an output in which nothing was annotated.

        :param n_posteriors: Posteriors offered.
        :param target: What the posteriors were matched against.
        :param remedy: Advice on what to reconcile, appended to the message.
        :raises ValueError: Always.
        """
        raise ValueError(
            f"{type(self).__name__} matched 0 of {n_posteriors:,} posteriors "
            f"against {target}, so nothing would be annotated. {remedy}"
        )

    @abstractmethod
    def write(
        self,
        posteriors: Iterable[tuple[Site, Posterior]],
        *,
        store_posterior: bool = True,
        info: Mapping[str, object] | None = None,
        provenance: Mapping[str, object] | None = None,
    ) -> int:
        """Persist the per-site posteriors. Returns the number of records annotated.

        :param posteriors: Iterable of ``(Site, Posterior)`` pairs, placed
            into the template's records, or written one record per pair
            without a template.
        :param store_posterior: Record the full per-state posterior alongside
            the MAP allele. ``False`` writes the allele and its probability only.
        :param info: Optional run-level metadata. Keys become
            destination-specific fields (``AA_<key>`` ``INFO`` in VCF;
            ``site.metadata['ancestree']['inference'][<key>]`` in tskit;
            ``attrs['ancestree_info'][<key>]`` in VCF Zarr).
        :param provenance: Optional structured run record (version, mode,
            parameters) written once to the format's canonical provenance
            location (VCF header, tskit provenance table, or VCF Zarr root
            ``attrs``), not per record.
        :return: Number of records annotated or written.
        """


    def _require_backend(self, module: str, install: str) -> None:
        """Fail at construction if the backend is missing, not mid-write.

        :param module: Import name to probe.
        :param install: Install hint quoted in the error.
        :raises ImportError: If ``module`` cannot be imported.
        """
        import importlib

        try:
            importlib.import_module(module)
        except ImportError as e:
            raise ImportError(
                f"{type(self).__name__} requires {module}. Install with {install}."
            ) from e

    @staticmethod
    def _check_outputs(outputs: "Iterable[str | os.PathLike]",
                       inputs: "Iterable[str | os.PathLike]") -> None:
        """Refuse an output whose directory is missing or not writable, and
        one that is an input or another output. Two paths match when they are
        the same file or store, or, with either absent, resolve to the same
        path.

        :param outputs: Paths of the outputs.
        :param inputs: Paths of the inputs.
        :raises ValueError: If an output cannot be written, or is an input or
            another output.
        """
        def key(path) -> object:
            """The file's device and inode, or its resolved path if absent."""
            try:
                st = os.stat(path)
            except OSError:
                return os.path.realpath(path)
            return st.st_dev, st.st_ino

        seen: "dict[object, tuple[str, str]]" = {}
        for path in inputs:
            seen.setdefault(key(path), (os.fspath(path), "its input"))
        for output in map(os.fspath, outputs):
            # An output is staged beside it and renamed onto it.
            parent = os.path.dirname(os.path.normpath(output)) or os.curdir
            if not os.path.isdir(parent):
                raise ValueError(
                    f"The output {output} cannot be written: the directory "
                    f"{parent} does not exist.")
            if not os.access(parent, os.W_OK | os.X_OK):
                raise ValueError(
                    f"The output {output} cannot be written: the directory "
                    f"{parent} is not writable.")
            k = key(output)
            if k in seen:
                path, kind = seen[k]
                raise ValueError(
                    f"The output {output} cannot write over {kind} "
                    f"({path}). Write to a different path.")
            seen[k] = output, "another output"

    def _kept_samples(self, names: "Iterable[str]") -> "list[str] | None":
        """The template's sample columns to write, in template order.

        :param names: The template's sample names.
        :return: The kept names, or ``None`` when every column is written.
        :raises ValueError: If no column is among the samples to write.
        """
        if self._samples is None:
            return None
        names = list(names)
        kept = [n for n in names if n in self._samples]
        if not kept:
            raise ValueError(
                f"none of the {len(names)} sample columns of {self._input!r} "
                f"is among the samples to write; the template holds "
                f"{names[:3]}")
        return kept

    def _columns(self, site: Site) -> "list[tuple[str, list[str | None]]]":
        """The sample columns of an output written from the sites.

        Columns follow the tips of the first site, then the remaining samples.
        An individual's haplotypes fill its slots in panel order.

        :param site: The first site written.
        :return: ``(individual, slots)`` per column, the slots holding tip ids
            or ``None``.
        :raises ValueError: If samples are given and none is among the tips.
        """
        tips = list(site.tip_alleles)
        if self._sample_order is not None:
            covered = _by_individual(tips)
            kept = [t for t in tips if _named(t, self._samples)]
            if tips and not kept:
                raise ValueError(
                    f"none of the {len(tips)} tips of the first site is among "
                    f"the samples to write; the site holds {tips[:3]}")
            tips = kept + [s for s in self._sample_order if s not in covered]
        columns: "dict[str, list[str | None]]" = {}
        for tip in tips:
            columns.setdefault(_individual_of(tip), []).append(tip)
        return list(columns.items())

    def _empty_columns(self) -> "list[tuple[str, list[str | None]]]":
        """The sample columns of an output that receives no site: the samples
        to write, or none."""
        if self._sample_order is None:
            return []
        return self._columns(Site(chrom="", pos=1, alleles=(), tip_alleles={}))

    @staticmethod
    def _record(site: Site) -> tuple[int, list[str], dict[str, int]]:
        """The position and alleles of the record written for ``site``.

        :param site: The site written.
        :return: ``(pos, alleles, index)``, the alleles REF first without the
            missing-data placeholder a tree sequence appends, or ``["."]`` for
            a site with none, and ``index`` numbering them.
        :raises ValueError: If the site lies before position 1, where no VCF
            record can, or has an empty contig name.
        """
        pos = int(site.pos)
        if not str(site.chrom).strip():
            raise ValueError(
                f"the site at position {site.pos} has an empty contig name, "
                f"which no VCF record can carry. Name the contig, for example "
                f"through the inference's chrom.")
        if pos < 1:
            raise ValueError(
                f"the site at {site.chrom}:{site.pos} lies before position 1, "
                f"where no VCF record can. Shift the positions of a 0-based "
                f"source by one.")
        alleles = [a for a in site.alleles if a] or ["."]
        return pos, alleles, {a: i for i, a in enumerate(alleles)}

    @staticmethod
    def _allele_codes(site: Site, haplotypes, index: Mapping, missing,
                      absent):
        """Each haplotype's allele at ``site``, coded through ``index``.

        :param site: The site written.
        :param haplotypes: Tip ids in column order, ``None`` for a missing
            slot.
        :param index: The code of each allele.
        :param missing: The code of a missing tip.
        :param absent: The code of a tip in :attr:`Site.padded
            <ancestree.sites.Site.padded>`.
        :return: Iterator over the codes, in the order of ``haplotypes``.
        """
        table = defaultdict(lambda: missing, index)
        codes = map(table.__getitem__, map(site.tip_alleles.get, haplotypes))
        if not site.padded:
            return codes
        return (absent if h in site.padded else c
                for h, c in zip(haplotypes, codes))


class VCFWriter(Writer):
    """Write a VCF with ``AA`` / ``AA_prob`` / ``AA_post`` ``INFO`` annotations.

    An input VCF serves as a template: its header and every variant field
    other than ``AA``, ``AA_prob`` and ``AA_post`` pass through. The header
    declares these three fields, omitting ``AA_post`` when the run stores no
    posterior. Each variant is annotated from the posterior at its
    ``(chrom, pos)``, and a variant without one is written with these fields
    cleared. Without an input VCF, each site is written as one ``PASS``
    record carrying its alleles and the genotypes of its tips, unphased for
    the individuals in :attr:`Site.unphased <ancestree.sites.Site.unphased>`.
    An individual's haplotypes fill its call in panel order, numbered from
    ``_h0`` as in
    :meth:`TskitLocalTree.sample_map_from_individuals() <ancestree.trees.TskitLocalTree.sample_map_from_individuals>`,
    so a sample with one haplotype is a haploid call.

    A ``.gz`` or ``.bgz`` extension of ``output_vcf`` writes bgzipped VCF,
    ``.bcf`` writes BCF and any other extension plain VCF, case-insensitively.

    :param input_vcf: Template VCF / VCF.GZ / BCF path, or ``None`` to write
        the records from the sites.
    :param output_vcf: Destination path.
    :param min_confidence: Optional minimum
        :attr:`Posterior.max_prob <ancestree.posterior.Posterior.max_prob>`
        required to commit to a MAP allele. When a site's MAP probability
        falls below this threshold, the writer emits ``AA=.`` (the VCF
        "ancestral allele unknown" sentinel) in place of the MAP allele.
        ``AA_prob`` still records the (sub-threshold) max probability.
        ``None`` (default) disables the check.
    :param samples: Sample columns to write, matched against the template's
        sample names, or against the tips and the individuals they belong to.
        ``None`` (default) writes every column. ``INFO`` allele counts such as
        ``AC`` and ``AN`` are copied from the template.
    :param contig_lengths: Length of each contig, declared in the header of a
        VCF written from the sites. ``None`` (default) declares none.
    :raises ImportError: If ``cyvcf2`` is not installed.
    """

    @staticmethod
    def _vcf_type_of(value: object) -> str:
        """Map a Python ``info`` value to a VCF 4.2 INFO ``Type`` token.

        Accepted: ``bool`` → ``Integer`` (0/1 for portability),
        ``int`` → ``Integer``, ``float`` → ``Float``, anything else
        stringifies as ``String``.
        """
        if isinstance(value, bool):
            return "Integer"
        if isinstance(value, int):
            return "Integer"
        if isinstance(value, float):
            return "Float"
        return "String"

    def _float_info(self, *values: float) -> "str | float | tuple[float, ...]":
        """One ``Type=Float`` ``INFO`` value, rendered for the output format.

        Text VCF receives a full-mantissa string, BCF the number itself.

        :param values: The value, or the whole vector for a multi-valued field.
        :return: The values as cyvcf2 should receive them.
        """
        if self._output.lower().endswith(".bcf"):
            return values[0] if len(values) == 1 else tuple(values)
        return ",".join(f"{v:.17g}" for v in values)

    @staticmethod
    def _coerce_info_value(value: object, vcf_type: str) -> object:
        """Coerce a Python info value to what ``cyvcf2.Variant.INFO`` accepts.

        A value that cannot be converted to the declared VCF type raises here.
        """
        if vcf_type == "Integer":
            return int(value)  # type: ignore[call-overload]
        if vcf_type == "Float":
            return float(value)  # type: ignore[arg-type]
        return str(value)

    def __init__(
        self,
        input_vcf: "str | os.PathLike | None",
        output_vcf: str | os.PathLike,
        *,
        min_confidence: float | None = None,
        samples: "Iterable[str] | None" = None,
        contig_lengths: "Mapping[str, int] | None" = None,
    ) -> None:
        """Validate that the backend is importable. Defer all I/O to :meth:`write`."""
        self._require_backend(
            "cyvcf2",
            "`pip install cyvcf2` or `conda install -c bioconda cyvcf2`")
        self._input = None if input_vcf is None else str(input_vcf)
        super().__init__(output_vcf, min_confidence, samples, contig_lengths)

    def write(
        self,
        posteriors: Iterable[tuple[Site, Posterior]],
        *,
        store_posterior: bool = True,
        info: Mapping[str, object] | None = None,
        provenance: Mapping[str, object] | None = None,
    ) -> int:
        """Write ``output_vcf`` with the ``AA`` annotations.

        :param posteriors: Iterable of ``(Site, Posterior)`` pairs, placed
            into the records of the input VCF, or written one record per pair
            without one.
        :param store_posterior: When ``True`` (default), also emit the
            ``AA_post`` ``INFO`` field holding the whole per-state posterior.
            When ``False``, the header declares no ``AA_post``.
        :param info: Optional run-level constants (e.g.
            ``{"prior": "adaptive", "model": "K2", "kappa": 2.13}``).
            Each key ``K`` is declared as an ``INFO`` field ``AA_K`` in
            the VCF header (Type derived from the value type) and
            emitted on every annotated record. Values must be str, int,
            float, or bool.
        :param provenance: Optional structured run record (version, mode,
            parameters). Written once to the VCF header as a human-readable
            ``##source=ancestree <version> (<mode>)`` line plus a
            machine-readable ``##ancestree_provenance=<json>`` line. Not
            emitted per record.
        :return: Number of records annotated.
        :raises ValueError: If ``store_posterior`` is set for a ``.bcf``
            destination, which cannot carry a multi-valued ``Type=Float``
            field.
        """
        if store_posterior and self._output.lower().endswith(".bcf"):
            raise ValueError(
                f"store_posterior=True is not supported for BCF output "
                f"({self._output!r}): a multi-valued Type=Float INFO field "
                f"cannot be written through cyvcf2. Write .vcf or .vcf.gz to "
                f"keep AA_post, or pass store_posterior=False to write AA and "
                f"AA_prob only."
            )
        if self._input is None:
            return self._write_from_sites(
                posteriors, store_posterior=store_posterior,
                info=info, provenance=provenance,
            )
        return self._write_streaming(
            posteriors, store_posterior=store_posterior,
            info=info, provenance=provenance,
        )

    @staticmethod
    def _declare(vcf, header: Mapping[str, str]) -> None:
        """Declare an ``INFO`` field, replacing the template's declaration of it.

        :param vcf: The open ``cyvcf2.VCF`` template or ``cyvcf2.Writer``.
        :param header: The ``##INFO`` line's fields, ``ID`` included.
        """
        with contextlib.suppress(KeyError):
            vcf.remove_header(header["ID"], order=[_BCF_HL_INFO])
        vcf.add_info_to_header(dict(header))

    def _add_headers(
        self,
        in_vcf,
        info: Mapping[str, object] | None,
        provenance: Mapping[str, object] | None,
        store_posterior: bool = True,
    ) -> list[tuple[str, str, object]]:
        """Add the ``AA`` / ``AA_prob`` / ``AA_post`` (and any ``info``) INFO headers
        + provenance.

        :param in_vcf: The open ``cyvcf2.VCF`` template or ``cyvcf2.Writer``
            whose header is edited.
        :param info: Optional run-level constants declared as ``AA_<key>``.
        :param provenance: Optional structured run record for the header.
        :return: ``[(field_id, vcf_type, value), ...]`` for the ``info`` fields,
            to be emitted per annotated record.
        """
        for field, spec in AA_INFO_FIELDS.items():
            if store_posterior or field != AA_POST_FIELD:
                self._declare(in_vcf, {"ID": field, **spec})
        if provenance:
            version = str(provenance.get("version", ""))
            mode = str(provenance.get("mode", ""))
            in_vcf.add_to_header(
                f"##source=ancestree {version} ({mode})".rstrip()
            )
            in_vcf.add_to_header(
                VCF_PROVENANCE_MARKER
                + json.dumps(provenance, separators=(",", ":"), default=str)
            )

        info_fields: list[tuple[str, str, object]] = []  # (field_id, vcf_type, value)
        if info:
            for key, value in info.items():
                field_id = f"AA_{key}"
                if field_id in AA_INFO_FIELDS:
                    raise ValueError(
                        f"info key {key!r} maps to the reserved INFO field "
                        f"{field_id!r} (used for the ancestral-allele assignment); "
                        f"rename it"
                    )
                vcf_type = self._vcf_type_of(value)
                self._declare(in_vcf, {
                    "ID": field_id,
                    "Number": "1",
                    "Type": vcf_type,
                    "Description": f"Ancestree {key}",
                })
                info_fields.append((field_id, vcf_type, value))
        return info_fields

    def _write_streaming(
        self,
        posteriors: Iterable[tuple[Site, Posterior]],
        *,
        store_posterior: bool = True,
        info: Mapping[str, object] | None,
        provenance: Mapping[str, object] | None,
    ) -> int:
        """Two-pass placement: build key arrays, stream posteriors, then emit.

        The output must differ from the template. Peak memory is the
        O(n_variants) key and flag arrays.
        """
        self._check_outputs([self._output], [self._input])
        cyvcf2 = import_cyvcf2()
        import numpy as np

        # Pass 1: integer key arrays in template file order.
        in_vcf = cyvcf2.VCF(self._input)
        kept = self._kept_samples(in_vcf.samples)
        positions: list[int] = []
        contigs: list[int] = []
        contig_ids: list[str] = []
        row_alleles: list[tuple[str, ...]] = []
        name_to_cidx: dict[str, int] = {}
        for variant in in_vcf:
            chrom = str(variant.CHROM)
            cidx = name_to_cidx.get(chrom)
            if cidx is None:
                cidx = len(contig_ids)
                name_to_cidx[chrom] = cidx
                contig_ids.append(chrom)
            positions.append(int(variant.POS))
            contigs.append(cidx)
            row_alleles.append(
                (str(variant.REF).upper(),
                 *(str(a).upper() for a in (variant.ALT or ()))))
        in_vcf.close()
        n = len(positions)
        pos = np.asarray(positions, dtype=np.int64)
        contig = np.asarray(contigs, dtype=np.int32)
        locate = self._row_locator(pos, contig, contig_ids, name_to_cidx)

        # Stream posteriors into their canonical rows.
        annotated = np.zeros(n, dtype=bool)
        aa = np.full(n, self.AA_UNKNOWN, dtype="U1")
        prob = np.empty(n, dtype=np.float64)
        post = (np.zeros((n, len(STATES)), dtype=np.float64)
                if store_posterior else None)
        n_posteriors, _ = self._place_posteriors(
            posteriors, locate, pos, contig, row_alleles,
            annotated, aa, prob, post,
        )
        if n_posteriors == 0 and n:
            self._warn_no_posteriors(n, f"the template {self._input}")

        # Pass 2: re-open and emit. Built at a sibling path and renamed onto
        # the destination once complete.
        in_vcf = cyvcf2.VCF(self._input, samples=kept)
        info_fields = self._add_headers(in_vcf, info, provenance, store_posterior)
        with self._staged(self._output) as staged:
            writer = cyvcf2.Writer(staged, in_vcf, mode=self._mode())
            try:
                # A run storing no posterior declares no AA_post. The
                # template's declaration stays on in_vcf, which parses the
                # records carrying it.
                if not store_posterior:
                    with contextlib.suppress(KeyError):
                        writer.remove_header(AA_POST_FIELD, order=[_BCF_HL_INFO])
                n_annotated = 0
                # Pass 2 walks the template in the same order pass 1 built
                # the arrays, so the row is the record index. Re-locating by
                # key would discard pass 1's choice among rows sharing a
                # position.
                for row, variant in enumerate(in_vcf):
                    if row < n and annotated[row]:
                        self._annotate(variant, str(aa[row]), float(prob[row]),
                                       None if post is None else post[row],
                                       info_fields)
                        n_annotated += 1
                    else:
                        for field_id in AA_INFO_FIELDS:
                            if variant.INFO.get(field_id) is not None:
                                del variant.INFO[field_id]
                    writer.write_record(variant)
            finally:
                writer.close()
                in_vcf.close()
            if n_posteriors and n_annotated == 0:
                self._refuse_no_matches(
                    n_posteriors, f"the template {self._input}")
        self._log.info("Wrote %s annotated sites to %s",
                       f"{n_annotated:,}", self._output)
        return n_annotated

    def _mode(self) -> str:
        """The cyvcf2 write mode the output suffix names."""
        lower = self._output.lower()
        return ("wz" if lower.endswith((".gz", ".bgz"))
                else "wb" if lower.endswith(".bcf") else "w")

    def _annotate(self, variant, allele: str, prob: float, post,
                  info_fields: list[tuple[str, str, object]]) -> None:
        """Set the ``AA`` fields of one record.

        :param variant: The record being emitted.
        :param allele: The MAP allele, or :attr:`AA_UNKNOWN`.
        :param prob: Its posterior probability.
        :param post: The per-state posterior, or ``None`` to omit ``AA_post``.
        :param info_fields: ``(field_id, vcf_type, value)`` run-level fields.
        """
        variant.INFO["AA"] = allele
        variant.INFO["AA_prob"] = self._float_info(prob)
        if post is not None:
            variant.INFO["AA_post"] = self._float_info(*(float(v) for v in post))
        elif variant.INFO.get("AA_post") is not None:
            del variant.INFO["AA_post"]
        for field_id, vcf_type, value in info_fields:
            variant.INFO[field_id] = self._coerce_info_value(value, vcf_type)

    @staticmethod
    def _narrowed(codes, seps) -> "tuple[list[str], list[str]]":
        """The GT codes and separators without the slots of padded tips.

        :param codes: Each slot's code, ``None`` for a padded tip.
        :param seps: What follows each slot's code.
        :return: The codes and separators of the slots kept, each call
            closed by the separator of its last slot.
        """
        kept_codes: list[str] = []
        kept_seps: list[str] = []
        for code, sep in zip(codes, seps):
            if code is not None:
                kept_codes.append(code)
                kept_seps.append(sep)
            elif sep in ("\t", "") and kept_seps:
                kept_seps[-1] = sep
        return kept_codes, kept_seps

    def _write_from_sites(
        self,
        posteriors: Iterable[tuple[Site, Posterior]],
        *,
        store_posterior: bool,
        info: Mapping[str, object] | None,
        provenance: Mapping[str, object] | None,
    ) -> int:
        """Write one annotated record per site.

        :return: Number of records written.
        """
        cyvcf2 = import_cyvcf2()

        columns: "list[tuple[str, list[str | None]]] | None" = None
        contigs: dict[str, None] = {}
        calls: list[tuple[str, float, "list[float] | None"]] = []

        def separators(unphased) -> list[str]:
            """What follows each slot's code on a record's GT columns."""
            seps: list[str] = []
            for individual, slots in columns or ():
                inner = "/" if individual in unphased else "|"
                seps += [inner] * (len(slots) - 1) + ["\t"]
            return seps[:-1] + [""]

        with tempfile.TemporaryFile("w+", encoding="utf-8") as body:
            for site, posterior in posteriors:
                if columns is None:
                    columns = self._columns(site)
                    haplotypes = [h for _, slots in columns for h in slots]
                    phased = separators(frozenset())
                pos, alleles, index = self._record(site)
                codes = self._allele_codes(
                    site, haplotypes, {a: str(i) for a, i in index.items()},
                    ".", None)
                seps = separators(site.unphased) if site.unphased else phased
                if site.padded:
                    codes, seps = self._narrowed(codes, seps)
                chrom = str(site.chrom)
                contigs[chrom] = None
                body.write("\t".join((
                    chrom, str(pos), ".", alleles[0],
                    ",".join(alleles[1:]) or ".", ".", "PASS", ".")))
                if columns:
                    body.write("\tGT\t")
                    body.write("".join(chain.from_iterable(zip(codes, seps))))
                body.write("\n")
                allele, max_prob = self._call(site, posterior)
                calls.append((allele, max_prob,
                              self._posterior_vector(posterior)
                              if store_posterior else None))
            if columns is None:
                self._log.warning("%s received no posteriors, so %s holds no "
                                  "records.", type(self).__name__, self._output)
                columns = self._empty_columns()
            header = [
                "##fileformat=VCFv4.2",
                '##FILTER=<ID=PASS,Description="All filters passed">',
                *(f"##contig=<ID={c},length={self._contig_lengths[c]}>"
                  if c in self._contig_lengths else f"##contig=<ID={c}>"
                  for c in contigs),
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
                "\t".join(("#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER",
                           "INFO", *(("FORMAT", *(c for c, _ in columns))
                                     if columns else ()))),
            ]
            with self._staged(self._output) as staged:
                writer = cyvcf2.Writer.from_string(
                    staged, "\n".join(header) + "\n", mode=self._mode())
                try:
                    info_fields = self._add_headers(writer, info, provenance,
                                                    store_posterior)
                    body.seek(0)
                    for line, (allele, max_prob, post) in zip(body, calls):
                        variant = writer.variant_from_string(line.rstrip("\n"))
                        self._annotate(variant, allele, max_prob, post,
                                       info_fields)
                        writer.write_record(variant)
                finally:
                    writer.close()
        self._log.info("Wrote %s annotated sites to %s",
                       f"{len(calls):,}", self._output)
        return len(calls)


class TskitWriter(Writer):
    """Write a :class:`tskit.TreeSequence` with sites annotated by inferred ancestral alleles.

    Each site in the source tree sequence is rewritten with
    ``ancestral_state`` set to the MAP allele from the corresponding
    posterior. Where that differs from the input state, its mutations are
    re-derived against the new state, so every sample decodes to the same
    allele as in the input. The full posterior, MAP allele and MAP probability
    are stored under an ``"ancestree"`` key in ``site.metadata`` (JSON codec,
    set on the sites table if it has no schema). Site metadata that is not a
    JSON object is left unchanged, without the block.

    Sites without a matching posterior keep their original
    ``ancestral_state``, with any ``ancestree`` metadata block removed.

    :param input_ts: Source :class:`tskit.TreeSequence` (or a path to a
        ``.trees`` or ``.tsz`` file, loaded eagerly).
    :param output_path: Where to write the annotated ``.trees`` file, or a
        tszip-compressed one for a ``.tsz`` path.
    :param min_confidence: Optional minimum
        :attr:`Posterior.max_prob <ancestree.posterior.Posterior.max_prob>`
        required to commit to a MAP allele. A site below it keeps its input
        ``ancestral_state``, and its ``site.metadata['ancestree']`` block,
        which holds the full posterior as at every site, records
        ``"confident": false``. ``None`` (default) disables the check.
    :raises ImportError: If ``tskit`` is not installed.
    :raises ValueError: If the sites metadata schema cannot take the
        ``ancestree`` block.
    """

    @staticmethod
    def _tskit_provenance_row(provenance) -> dict:
        """The run record wrapped in tskit's provenance schema.

        :param provenance: The run record, as
            :meth:`Inference.provenance() <ancestree.inference.Inference.provenance>`
            emitted it.
        :return: A ``dict`` carrying ``schema_version``, ``software`` as an
            object, ``environment`` and the record under ``parameters``.
        """
        import platform

        import tskit

        return {
            "schema_version": "1.0.0",
            "software": {
                "name": str(provenance.get("software", "ancestree")),
                "version": str(provenance.get("version", "")),
            },
            "parameters": dict(provenance),
            "environment": {
                "os": {
                    "system": platform.system(),
                    "release": platform.release(),
                },
                "python": {"version": platform.python_version()},
                "libraries": {"tskit": {"version": tskit.__version__}},
            },
        }

    def _repolarise(self, tables, repolarised: dict) -> None:
        """Rebuild the mutations of every site whose ancestral state changed,
        each sample keeping its input allele. A rebuilt mutation sits halfway
        along its branch where the input carries mutation times.

        :param tables: The table collection being written, with its sites
            rewritten.
        :param repolarised: ``{site_id: new_ancestral_state}`` for the sites
            whose state changed.
        """
        import tskit

        if not repolarised:
            return
        had_times = len(tables.mutations) > 0 and not bool(
            tskit.is_unknown_time(tables.mutations.time).all()
        )
        originals: dict[int, list] = {}
        for mutation in self._ts.mutations():
            originals.setdefault(mutation.site, []).append(mutation)

        variant = tskit.Variant(self._ts)
        tables.mutations.clear()
        for site_id in range(tables.sites.num_rows):
            if site_id not in repolarised:
                for mutation in originals.get(site_id, ()):
                    tables.mutations.add_row(
                        site=site_id, node=mutation.node,
                        derived_state=mutation.derived_state,
                        time=mutation.time, metadata=mutation.metadata,
                    )
                continue
            variant.decode(site_id)
            state = repolarised[site_id]
            alleles = tuple(variant.alleles)
            if state not in alleles:
                alleles += (state,)
            if not (variant.genotypes >= 0).any():
                # No observed genotype to place a mutation from. The site keeps
                # its new ancestral state and carries no mutations.
                continue
            position = tables.sites.position[site_id]
            tree = self._ts.at(position)
            _, mutations = tree.map_mutations(
                variant.genotypes, alleles, ancestral_state=state,
            )
            for mutation in mutations:
                tables.mutations.add_row(
                    site=site_id, node=mutation.node,
                    derived_state=mutation.derived_state,
                    time=(self._branch_midpoint(tree, mutation.node)
                          if had_times else tskit.UNKNOWN_TIME),
                )
        tables.sort()
        tables.build_index()
        tables.compute_mutation_parents()

    def _branch_midpoint(self, tree, node: int) -> float:
        """The time halfway along the branch above ``node``, or the node's own
        time above a root.

        :param tree: The tree holding the branch.
        :param node: The branch's lower node.
        :return: The time, in the tree sequence's units.
        """
        times = self._ts.nodes_time
        parent = tree.parent(node)
        return float(times[node] if parent < 0
                     else (times[node] + times[parent]) / 2)

    @staticmethod
    def _metadata_dict(meta: object) -> "dict | None":
        """Site metadata as a ``dict`` the ``ancestree`` block can merge into.

        Dicts are shallow-copied, empty bytes and JSON-object bytes parsed.

        :param meta: A site's ``metadata``.
        :return: The ``dict``, or ``None`` for anything else.
        """
        if isinstance(meta, dict):
            return dict(meta)
        if isinstance(meta, (bytes, bytearray)):
            if not meta:
                return {}
            try:
                decoded = json.loads(bytes(meta))
            except (TypeError, ValueError):
                return None
            return decoded if isinstance(decoded, dict) else None
        return None

    def __init__(
        self,
        input_ts: "tskit.TreeSequence | str | os.PathLike",
        output_path: str | os.PathLike,
        *,
        min_confidence: float | None = None,
    ) -> None:
        """Resolve ``input_ts`` to a loaded :class:`tskit.TreeSequence`. Defer
        all output I/O to :meth:`write`."""
        if isinstance(input_ts, (str, os.PathLike)):
            self._ts = load_tree_sequence(input_ts)
        else:
            self._ts = input_ts
        super().__init__(output_path, min_confidence)
        self._refuse_closed_site_schema()

    def _refuse_closed_site_schema(self) -> None:
        """Refuse a sites metadata schema that cannot take the ``ancestree``
        block, tested on the first site.

        :raises ValueError: If the schema rejects the block.
        """
        schema = self._ts.table_metadata_schemas.site
        if schema.schema is None or self._ts.num_sites == 0:
            return
        meta = self._metadata_dict(self._ts.site(0).metadata)
        block = {"map_allele": "A", "max_prob": 1.0,
                 "posterior": dict.fromkeys(STATES, 0.25), "inference": {}}
        reason = "its site metadata is not an object"
        if meta is not None:
            try:
                schema.validate_and_encode_row({**meta, METADATA_KEY: block})
                return
            except Exception as e:  # each codec raises its own error type
                reason = str(e)
        raise ValueError(
            f"TskitWriter: the sites metadata schema of the input tree "
            f"sequence cannot take an {METADATA_KEY!r} key ({reason}). Write "
            f"from a tree sequence whose sites table has a permissive JSON "
            f"schema or none.")

    def write(
        self,
        posteriors: Iterable[tuple[Site, Posterior]],
        *,
        store_posterior: bool = True,
        info: Mapping[str, object] | None = None,
        provenance: Mapping[str, object] | None = None,
    ) -> int:
        """Rewrite the sites table with annotated ancestral states and dump.

        :param posteriors: Iterable of ``(Site, Posterior)`` pairs. Sites are
            matched to the template's sites by exact float position
            (:attr:`Site.local_tree_handle <ancestree.sites.Site.local_tree_handle>`,
            set by the ARG / local-tree sources),
            falling back to :attr:`Site.pos <ancestree.sites.Site.pos>`,
            against the rounded template position, when no handle is present. Exact
            float matching avoids collapsing distinct sites that share an
            integer position on a continuous genome.
        :param store_posterior: When ``True`` (default), store the full
            posterior dict in ``site.metadata`` under ``"ancestree"``.
            When ``False``, store only
            :attr:`Posterior.map_allele <ancestree.posterior.Posterior.map_allele>`
            and
            :attr:`Posterior.max_prob <ancestree.posterior.Posterior.max_prob>`.
        :param info: Optional run-level constants (e.g.
            ``{"prior": "adaptive", "model": "K2"}``) stored once per
            annotated site under ``site.metadata["ancestree"]["inference"]``.
        :param provenance: Optional structured run record (version, mode,
            parameters). Appended once as a row to the tskit ``provenances``
            table (the canonical tskit provenance location), not per site.
        :return: Number of sites annotated.
        """
        import tskit

        info_dict = dict(info) if info else None

        index_by_fpos: dict[float, tuple[Site, Posterior]] = {}
        index_by_ipos: dict[int, tuple[Site, Posterior]] = {}
        n_offered = 0
        for site, posterior in posteriors:
            n_offered += 1
            handle = site.local_tree_handle
            if handle is not None:
                index_by_fpos[float(handle)] = (site, posterior)
            else:
                ipos = int(site.pos)
                if ipos in index_by_ipos:
                    other = index_by_ipos[ipos][0]
                    remedy = ("Restrict the run to one contig"
                              if str(other.chrom) != str(site.chrom)
                              else "Supply posteriors carrying "
                                   "local_tree_handle")
                    raise ValueError(
                        f"two posteriors without a local-tree handle share the "
                        f"integer position {ipos} ({other.chrom}:{other.pos} "
                        f"and {site.chrom}:{site.pos}); a tskit site is matched "
                        f"on that integer, so one call would be dropped. "
                        f"{remedy}.")
                index_by_ipos[ipos] = (site, posterior)

        if n_offered == 0 and self._ts.num_sites:
            self._warn_no_posteriors(
                int(self._ts.num_sites), "the input tree sequence")

        tables = self._ts.dump_tables()
        sites_table = tables.sites

        if provenance:
            timestamp = str(provenance.get("timestamp", ""))
            tables.provenances.add_row(
                timestamp=timestamp,
                record=json.dumps(
                    self._tskit_provenance_row(provenance), default=str),
            )

        # Metadata must be dict-shaped for the ancestree block to merge in.
        raw = False
        if sites_table.metadata_schema.schema is None:
            n_raw = sum(self._metadata_dict(m) is None for m in tskit.unpack_bytes(
                sites_table.metadata, sites_table.metadata_offset))
            raw = n_raw > 0
            if raw:
                self._log.warning(
                    "%s of %s sites carry metadata that is not a JSON object, "
                    "so the site metadata is left unchanged and holds no "
                    "ancestree block.", f"{n_raw:,}",
                    f"{sites_table.num_rows:,}")
            else:
                sites_table.metadata_schema = (
                    tskit.MetadataSchema.permissive_json())

        new_rows: list[tuple[float, str, object]] = []
        repolarised: dict[int, str] = {}
        n_annotated = 0
        for site_obj in self._ts.sites():
            scored = (
                index_by_fpos.get(float(site_obj.position))
                or index_by_ipos.get(Site._tskit_pos(site_obj.position)))
            base_meta = (site_obj.metadata if raw
                         else self._metadata_dict(site_obj.metadata) or {})
            if scored is None:
                # An unscored site carries no ancestree block.
                if not raw:
                    base_meta.pop("ancestree", None)
                new_rows.append((site_obj.position, site_obj.ancestral_state, base_meta))
                continue

            site, site_posterior = scored
            state_to_write, max_prob = self._call(site, site_posterior)
            confident = state_to_write != self.AA_UNKNOWN
            if not confident:
                state_to_write = site_obj.ancestral_state
            map_a = str(site_posterior.map_allele)
            extra: dict = {
                "map_allele": map_a,
                "max_prob": max_prob,
                "confident": confident,
            }
            if store_posterior:
                extra["posterior"] = site_posterior.to_dict()
            if info_dict is not None:
                extra["inference"] = info_dict
            if not raw:
                base_meta["ancestree"] = extra
            if state_to_write != site_obj.ancestral_state:
                repolarised[site_obj.id] = state_to_write
            new_rows.append((site_obj.position, state_to_write, base_meta))
            n_annotated += 1

        sites_table.clear()
        for pos, aa, meta in new_rows:
            sites_table.add_row(position=pos, ancestral_state=aa, metadata=meta)
        self._repolarise(tables, repolarised)

        new_ts = tables.tree_sequence()
        if n_annotated == 0 and n_offered:
            # An unannotated tree sequence still carries every site's original
            # ancestral_state, so it reads as a successful annotation to
            # anything that consumes that field.
            self._refuse_no_matches(
                n_offered, "the tree sequence's sites",
                "Check that the positions of the posteriors and of the tree "
                "sequence agree.")
        with self._staged(self._output) as staged:
            dump_tree_sequence(new_ts, staged)
        self._log.info("Wrote %s annotated sites to %s",
                       f"{n_annotated:,}", self._output)
        return n_annotated


class ZarrWriter(Writer):
    """Write a VCF Zarr (VCZ) store with the ``variant_AA*`` arrays.

    Follows the `VCF Zarr specification
    <https://github.com/sgkit-dev/vcf-zarr-spec>`_. A template store is
    copied to ``output_zarr``. Without one, each site is written as one
    ``PASS`` variant carrying its alleles and the genotypes of its tips,
    unphased for the individuals in
    :attr:`Site.unphased <ancestree.sites.Site.unphased>`, with the fixed
    fields and ``region_index`` of a ``bio2zarr`` store. An individual's
    haplotypes fill its call in panel order, numbered from ``_h0``, and a
    narrower call is padded with ``-2``.

    The annotation arrays at the root are ``variant_AA`` (MAP ancestral
    allele, ``"."`` where unannotated or below ``min_confidence``),
    ``variant_AA_prob`` (``float32`` MAP probability) and ``variant_AA_post``
    (``(n_variants, 4) float32`` posterior over A, C, G, T). Unannotated rows
    of the float arrays read as ``NaN``. Each array carries a ``description``
    attribute for the ``##INFO`` line. ``provenance`` and ``info`` go in the
    root ``attrs`` under ``ancestree_provenance`` and ``ancestree_info``.
    Only directory-backed stores are supported.

    :param input_zarr: Template VCZ store path, or ``None`` to write the
        variants from the sites.
    :param output_zarr: Destination store path, which must differ from
        ``input_zarr``.
    :param min_confidence: Optional minimum
        :attr:`Posterior.max_prob <ancestree.posterior.Posterior.max_prob>`
        to commit a MAP allele. Below it ``variant_AA`` gets ``"."``
        (``AA_prob`` still
        records the sub-threshold value). ``None`` (default) disables it.
    :param samples: Sample columns to write, matched against ``sample_id``,
        or against the tips and the individuals they belong to. Every array of
        a template with a ``samples`` dimension is subset, which requires
        every array to carry dimension names. ``None`` (default) writes every
        column. Allele counts such as ``variant_AC`` are copied from the
        template.
    :param contig_lengths: Length of each contig, stored as ``contig_length``
        in a store written from the sites where every contig has one. ``None``
        (default) stores none.
    :raises ImportError: If ``zarr`` is not installed.
    :raises ValueError: If ``output_zarr`` exists and is neither an empty
        directory nor a Zarr store.
    """

    @property
    def _repr_params(self) -> dict[str, object]:
        """Fields shown by :meth:`__repr__`."""
        return {"output": str(self._output)}

    _AA_HEADER_LINES = {
        field: f'##INFO=<ID={field},Number={spec["Number"]},'
               f'Type={spec["Type"]},Description="{spec["Description"]}">'
        for field, spec in AA_INFO_FIELDS.items()
    }

    #: Variants per chunk of a store written from the sites.
    _CHUNK = 10_000

    def __init__(
        self,
        input_zarr: "str | os.PathLike | None",
        output_zarr: str | os.PathLike,
        *,
        min_confidence: float | None = None,
        samples: "Iterable[str] | None" = None,
        contig_lengths: "Mapping[str, int] | None" = None,
    ) -> None:
        """Validate that the backend is importable. Defer all I/O to :meth:`write`."""
        self._require_backend(
            "zarr", "`pip install zarr` or `conda install -c conda-forge zarr`")
        self._input = None if input_zarr is None else str(input_zarr)
        super().__init__(os.path.normpath(output_zarr), min_confidence,
                         samples, contig_lengths)
        if not _replaceable_store(self._output):
            raise ValueError(
                f"ZarrWriter: {self._output} exists and is not a Zarr store, "
                f"so it is not replaced. Write to a new path.")

    @staticmethod
    @contextlib.contextmanager
    def _string_dtypes_allowed():
        """Silence zarr v3's warning on fixed-length string arrays such as
        ``variant_AA``."""
        import warnings

        with warnings.catch_warnings():
            try:
                from zarr.errors import UnstableSpecificationWarning
            except ImportError:  # zarr v2
                pass
            else:
                warnings.simplefilter("ignore", UnstableSpecificationWarning)
            yield

    @staticmethod
    def _create_array(root, name, shape, dtype, dims, chunks=None):
        """Create (overwriting) an empty root array tagged with its VCZ
        dimensions, under zarr v2 or v3.

        :param dims: Dimension names, one per axis.
        :param chunks: Chunk shape, or ``None`` for zarr's own choice.
        :return: The new array.
        """
        if name in root:
            del root[name]
        if hasattr(root, "create_array"):  # zarr v3
            extra = ({"dimension_names": list(dims)}
                     if root.metadata.zarr_format == 3 else {})
            arr = root.create_array(name, shape=shape, dtype=dtype,
                                    chunks=chunks or "auto", **extra)
        else:  # zarr v2
            import numpy as np

            extra = {}
            if np.dtype(dtype) == object:
                from numcodecs import VLenUTF8
                extra["object_codec"] = VLenUTF8()
            arr = root.create_dataset(name, shape=shape, dtype=dtype,
                                      chunks=chunks, overwrite=True, **extra)
        arr.attrs["_ARRAY_DIMENSIONS"] = list(dims)
        return arr

    @staticmethod
    def _create_variant_array(root, name, data, dims, description=None,
                              variant_chunk=None, dtype=None):
        """Create (overwriting) a root array holding ``data``.

        :param description: The array's ``description`` attribute, read back
            as the field's ``##INFO`` line on export to VCF.
        :param variant_chunk: Chunk length along the variants axis.
        :param dtype: Stored dtype, or ``None`` for that of ``data``.
        """
        chunks = (int(variant_chunk), *data.shape[1:]) if variant_chunk else None
        with ZarrWriter._string_dtypes_allowed():
            arr = ZarrWriter._create_array(
                root, name, data.shape,
                data.dtype if dtype is None else dtype, dims, chunks)
            arr[:] = data
        if description is not None:
            arr.attrs["description"] = str(description)
        return arr

    def _subset_samples(self, store: str) -> None:
        """Keep only the sample columns to write, in every array with a
        ``samples`` dimension.

        :param store: Path of the staged store.
        """
        import numpy as np
        import zarr

        if self._samples is None:
            return
        root = zarr.open(store, mode="r+")
        names = [SiteSource._decode(s) for s in root["sample_id"][:]]
        kept = self._kept_samples(names)
        if len(kept) == len(names):
            return
        keep = set(kept)
        index = np.asarray([i for i, n in enumerate(names) if n in keep])
        dims_of = {name: self._dimension_names(root[name])
                   for name in root.array_keys()}
        untagged = sorted(name for name, dims in dims_of.items() if not dims)
        if untagged:
            raise ValueError(
                f"cannot select sample columns in {self._input!r}: "
                f"{len(untagged)} array(s) carry no dimension names "
                f"(_ARRAY_DIMENSIONS or dimension_names), so their samples "
                f"axis is unknown: {untagged[:5]}")
        with self._string_dtypes_allowed():
            for name, dims in dims_of.items():
                if "samples" not in dims:
                    continue
                src = root[name]
                axis = dims.index("samples")
                shape = list(src.shape)
                shape[axis] = index.size
                chunks = list(src.chunks)
                chunks[axis] = min(chunks[axis], index.size)
                scratch = f"_subset_{name}"
                dst = self._create_array(root, scratch, tuple(shape),
                                         src.dtype, dims, tuple(chunks))
                dst.attrs.update({k: v for k, v in src.attrs.items()
                                  if k != "_ARRAY_DIMENSIONS"})
                step = max(int(src.chunks[0] if axis else src.shape[0]), 1)
                for lo in range(0, src.shape[0], step):
                    dst[lo:lo + step] = np.take(src[lo:lo + step], index,
                                                axis=axis)
                del root[name]
                os.rename(os.path.join(store, scratch),
                          os.path.join(store, name))
        header = root.attrs.get("vcf_header")
        if isinstance(header, str):
            lines = header.split("\n")
            for i, line in enumerate(lines):
                fields = line.split("\t")
                if line.startswith("#CHROM") and len(fields) > 9:
                    lines[i] = "\t".join(
                        fields[:9] + [f for f in fields[9:] if f in keep])
            root.attrs["vcf_header"] = "\n".join(lines)

    @staticmethod
    def _dimension_names(array) -> list[str]:
        """The VCZ dimension names of a zarr array, empty where it has none."""
        return list(array.attrs.get("_ARRAY_DIMENSIONS")
                    or getattr(getattr(array, "metadata", None),
                               "dimension_names", None)
                    or ())

    @staticmethod
    def _reconsolidate(store: str) -> None:
        """Rewrite consolidated metadata, where the store carries any.

        :param store: Path of the store.
        """
        import zarr

        v3_root = os.path.join(store, "zarr.json")
        consolidated = os.path.exists(os.path.join(store, ".zmetadata"))
        if not consolidated and os.path.exists(v3_root):
            with open(v3_root, encoding="utf-8") as fh:
                consolidated = bool(json.load(fh).get("consolidated_metadata"))
        if consolidated:
            zarr.consolidate_metadata(store)

    def write(
        self,
        posteriors: Iterable[tuple[Site, Posterior]],
        *,
        store_posterior: bool = True,
        info: Mapping[str, object] | None = None,
        provenance: Mapping[str, object] | None = None,
    ) -> int:
        """Write the store with the ``AA`` / ``AA_prob`` arrays.

        :param posteriors: Iterable of ``(Site, Posterior)`` pairs. With a
            template, streamed into its rows by ``(chrom, pos)`` (see
            ``_row_locator()``), in any order and for any subset. Without one,
            written one variant per pair in stream order.
        :param store_posterior: When ``True`` (default), also write the
            ``variant_AA_post`` array holding the whole per-state posterior.
        :param info: Optional run-level constants stored in the root group's
            ``attrs`` under ``ancestree_info`` (run-level, not per variant).
        :param provenance: Optional structured run record stored in the root
            group's ``attrs`` under ``ancestree_provenance``.
        :return: Number of variants annotated.
        """
        import zarr

        if self._input is not None:
            self._check_outputs([self._output], [self._input])
        with self._staged(self._output) as staged:
            if self._input is None:
                # The format bio2zarr writes, which zarr v2 writes by default.
                version = ({"zarr_format": 2} if hasattr(zarr, "create_array")
                           else {})
                n_annotated = self._write_from_sites(
                    zarr.open_group(staged, mode="w", **version), posteriors,
                    info, provenance, store_posterior)
            else:
                shutil.copytree(self._input, staged)
                self._subset_samples(staged)
                root = zarr.open(staged, mode="r+")
                n_annotated, n_seen = self._annotate_store(
                    root, posteriors, info, provenance, store_posterior,
                )
                if n_annotated == 0 and n_seen:
                    self._refuse_no_matches(
                        n_seen, f"the variants of {self._input!r}")
                self._reconsolidate(staged)

        self._log.info("Wrote %s annotated sites to %s",
                       f"{n_annotated:,}", self._output)
        return n_annotated

    def _annotate_store(
        self,
        root,
        posteriors: Iterable[tuple[Site, Posterior]],
        info: Mapping[str, object] | None,
        provenance: Mapping[str, object] | None,
        store_posterior: bool = True,
    ) -> tuple[int, int]:
        """Write the ``variant_AA*`` arrays into ``root``.

        :return: ``(n_annotated, n_seen)``, the rows filled and the posteriors
            consumed.
        """
        import numpy as np

        pos = np.asarray(root[ZARR_POSITION_FIELD][:])
        contig = np.asarray(root[ZARR_CONTIG_FIELD][:])
        # Alleles identify which of several records sharing a position a
        # posterior describes. Absent from a store written without them, in
        # which case placement falls back to position order.
        row_alleles = None
        if ZARR_ALLELE_FIELD in root:
            row_alleles = [
                tuple(SiteSource._decode(a).upper() for a in row
                      if SiteSource._decode(a) not in ("", "."))
                for row in np.asarray(root[ZARR_ALLELE_FIELD][:])
            ]
        contig_ids = [SiteSource._decode(c) for c in root["contig_id"][:]]
        n_variants = int(pos.shape[0])
        name_to_cidx = {c: i for i, c in enumerate(contig_ids)}

        aa = np.full(n_variants, self.AA_UNKNOWN, dtype="U1")
        # VCF-Zarr float32 missing sentinel (htslib bcf_float_missing), which
        # exports as a missing INFO value and is a NaN bit pattern.
        prob = np.full(n_variants, self._float_missing(), dtype="f4")
        post = (np.full((n_variants, len(STATES)), self._float_missing(),
                        dtype="f4")
                if store_posterior else None)

        # Place each posterior into its template row as the stream arrives.
        locate = self._row_locator(pos, contig, contig_ids, name_to_cidx)

        annotated = np.zeros(n_variants, dtype=bool)
        n_seen, n_annotated = self._place_posteriors(
            posteriors, locate, pos, contig, row_alleles,
            annotated, aa, prob, post,
        )
        if n_seen == 0 and n_variants:
            self._warn_no_posteriors(n_variants, f"the store {self._input!r}")

        # Follow the template's chunking along the variants axis.
        variant_chunk = getattr(
            root[ZARR_POSITION_FIELD], "chunks", (None,))[0]
        self._write_aa_arrays(root, aa, prob, post, variant_chunk)
        self._write_run_attrs(root, info, provenance, store_posterior)
        return n_annotated, n_seen

    def _write_aa_arrays(self, root, aa, prob, post, variant_chunk) -> None:
        """Write the ``variant_AA*`` arrays.

        :param root: The open store.
        :param aa: Per-variant MAP allele.
        :param prob: Per-variant MAP probability.
        :param post: ``(n_variants, len(STATES))`` posterior, or ``None`` to
            omit ``variant_AA_post``.
        :param variant_chunk: Chunk length along the variants axis.
        """
        self._create_variant_array(
            root, ZARR_AA_FIELD, aa, ["variants"],
            description=AA_INFO_FIELDS["AA"]["Description"],
            variant_chunk=variant_chunk)
        self._create_variant_array(
            root, ZARR_AA_PROB_FIELD, prob, ["variants"],
            description=AA_INFO_FIELDS["AA_prob"]["Description"],
            variant_chunk=variant_chunk)
        # vcztools reads the VCF Number off the INFO_<key>_dim dimension.
        if post is not None:
            self._create_variant_array(
                root, ZARR_AA_POST_FIELD, post, ["variants", "INFO_AA_post_dim"],
                description=AA_INFO_FIELDS["AA_post"]["Description"],
                variant_chunk=variant_chunk,
            )
        elif ZARR_AA_POST_FIELD in root:
            del root[ZARR_AA_POST_FIELD]

    def _write_run_attrs(self, root, info, provenance,
                         store_posterior: bool) -> None:
        """Record ``info`` and ``provenance`` in the root ``attrs`` and declare
        the ``AA`` fields in any stored VCF header, in place of the header's
        own ``AA``, ``AA_prob`` and ``AA_post`` lines.

        :param root: The open store.
        :param info: Run-level constants, or ``None``.
        :param provenance: Structured run record, or ``None``.
        :param store_posterior: Whether ``AA_post`` is declared.
        """
        for key, record in (("ancestree_info", info),
                            (PROVENANCE_HEADER, provenance)):
            if record:
                root.attrs[key] = json.loads(json.dumps(dict(record), default=str))
        # An exporter builds ##INFO lines from the arrays' description attributes.
        header = root.attrs.get("vcf_header")
        if isinstance(header, str):
            owned = tuple(f"##INFO=<ID={field}," for field in AA_INFO_FIELDS)
            lines = [line for line in header.split("\n")
                     if not line.startswith(owned)]
            # Declared ahead of the #CHROM line, else at the header's end.
            at = next((i for i, line in enumerate(lines)
                       if line.startswith("#CHROM")),
                      len(lines) - (lines[-1] == ""))
            lines[at:at] = [line for field, line in self._AA_HEADER_LINES.items()
                            if store_posterior or field != "AA_post"]
            root.attrs["vcf_header"] = "\n".join(lines)

    @staticmethod
    def _float_missing():
        """The VCF-Zarr float32 missing sentinel (htslib ``bcf_float_missing``),
        which exports as a missing value and is a NaN bit pattern."""
        import numpy as np

        return np.array([0x7F800001], dtype=np.uint32).view("f4")[0]

    def _write_from_sites(
        self,
        root,
        posteriors: Iterable[tuple[Site, Posterior]],
        info: Mapping[str, object] | None,
        provenance: Mapping[str, object] | None,
        store_posterior: bool,
    ) -> int:
        """Write one annotated variant per site into an empty store.

        Missing calls are ``-1`` and the slots beyond an individual's ploidy
        ``-2``.

        :param root: The empty group.
        :return: Number of variants written.
        """
        import numpy as np

        columns: "list[tuple[str, list[str | None]]] | None" = None
        ploidy = 1
        contig_index: dict[str, int] = {}
        pos: list[int] = []
        contig: list[int] = []
        alleles: list[list[str]] = []
        aa: list[str] = []
        prob: list[float] = []
        post: list[list[float]] = []
        genotypes: list[np.ndarray] = []
        phased: list[list[bool]] = []
        call_arrays = None

        def flush() -> None:
            """Append the buffered genotypes."""
            nonlocal call_arrays
            if call_arrays is None:
                n_samples = len(columns or ())
                shape = (0, n_samples, ploidy)
                chunks = (self._CHUNK, max(n_samples, 1), ploidy)
                dims = ["variants", "samples", "ploidy"]
                call_arrays = (
                    self._create_array(root, "call_genotype", shape, "i1",
                                       dims, chunks),
                    self._create_array(root, "call_genotype_mask", shape,
                                       bool, dims, chunks),
                    self._create_array(root, "call_genotype_phased",
                                       shape[:2], bool, dims[:2], chunks[:2]))
            if genotypes:
                gt, mask, ph = call_arrays
                block = np.stack(genotypes)
                gt.append(block, axis=0)
                mask.append(block < 0, axis=0)
                ph.append(np.asarray(phased, dtype=bool).reshape(block.shape[:2]),
                          axis=0)
                genotypes.clear()
                phased.clear()

        for site, posterior in posteriors:
            if columns is None:
                columns = self._columns(site)
                ploidy = max((len(s) for _, s in columns), default=1)
                haplotypes = [h for _, slots in columns for h in slots]
                cells = np.asarray([j * ploidy + k
                                    for j, (_, slots) in enumerate(columns)
                                    for k in range(len(slots))], dtype=np.intp)
                all_phased = [True] * len(columns)
            site_pos, record_alleles, index = self._record(site)
            row = np.full(len(columns) * ploidy, -2, dtype=np.int8)
            row[cells] = np.fromiter(
                self._allele_codes(site, haplotypes, index, -1, -2),
                dtype=np.int8, count=len(haplotypes))
            genotypes.append(row.reshape(len(columns), ploidy))
            phased.append([c not in site.unphased for c, _ in columns]
                          if site.unphased else all_phased)
            chrom = str(site.chrom)
            contig.append(contig_index.setdefault(chrom, len(contig_index)))
            pos.append(site_pos)
            alleles.append(record_alleles)
            allele, max_prob = self._call(site, posterior)
            aa.append(allele)
            prob.append(max_prob)
            if store_posterior:
                post.append(self._posterior_vector(posterior))
            if len(genotypes) == self._CHUNK:
                flush()
        if columns is None:
            columns = self._empty_columns()
            ploidy = max((len(s) for _, s in columns), default=1)
        flush()
        n = len(pos)
        if not n:
            self._log.warning("%s received no posteriors, so %s holds no "
                              "variants.", type(self).__name__, self._output)
        chunk = self._CHUNK
        # vcztools reads no alleles axis narrower than a REF and one ALT.
        width = max([2, *(len(a) for a in alleles)])
        text = str if hasattr(root, "create_array") else object
        positions = np.asarray(pos, dtype=np.int32)
        contigs = np.asarray(contig, dtype=np.int32)
        lengths = np.asarray([len(a[0]) for a in alleles],
                             dtype=np.int32)
        contig_ids = list(contig_index)
        variant_arrays = [
            (ZARR_POSITION_FIELD, positions, ["variants"], None),
            (ZARR_CONTIG_FIELD, contigs, ["variants"], None),
            (ZARR_ALLELE_FIELD,
             np.array([a + [""] * (width - len(a)) for a in alleles],
                      dtype=object).reshape(n, width),
             ["variants", "alleles"], text),
            ("variant_length", lengths, ["variants"], None),
            ("variant_id", np.full(n, ".", dtype=object), ["variants"], text),
            ("variant_id_mask", np.ones(n, dtype=bool), ["variants"], None),
            ("variant_quality", np.full(n, self._float_missing(), dtype="f4"),
             ["variants"], None),
            ("variant_filter", np.ones((n, 1), dtype=bool),
             ["variants", "filters"], None),
        ]
        other_arrays = [
            ("contig_id", np.asarray(contig_ids, dtype=object), ["contigs"],
             text),
            ("sample_id", np.asarray([c for c, _ in columns or ()],
                                     dtype=object), ["samples"], text),
            ("filter_id", np.asarray(["PASS"], dtype=object), ["filters"], text),
            ("filter_description",
             np.asarray(["All filters passed"], dtype=object), ["filters"],
             text),
            ("region_index", self._region_index(positions, contigs, lengths),
             ["region_index_values", "region_index_fields"], None),
        ]
        if contig_ids and all(c in self._contig_lengths for c in contig_ids):
            other_arrays.append((
                "contig_length",
                np.asarray([self._contig_lengths[c] for c in contig_ids],
                           dtype=np.int64), ["contigs"], None))
        for name, data, dims, dtype in variant_arrays + other_arrays:
            self._create_variant_array(
                root, name, data, dims,
                variant_chunk=chunk if dims[0] == "variants" else None,
                dtype=dtype)
        self._write_aa_arrays(
            root, np.asarray(aa, dtype="U1"), np.asarray(prob, dtype="f4"),
            np.asarray(post, dtype="f4").reshape(n, len(STATES))
            if store_posterior else None, chunk)
        root.attrs["vcf_zarr_version"] = "0.5"
        self._write_run_attrs(root, info, provenance, store_posterior)
        return n

    def _region_index(self, positions, contigs, lengths):
        """The ``region_index`` table ``bio2zarr`` writes, over variant chunks
        of :attr:`_CHUNK`.

        :param positions: Per-variant position.
        :param contigs: Per-variant contig index.
        :param lengths: Per-variant REF length.
        :return: ``(n_rows, 6) int32`` rows of chunk, contig, first position,
            last position, largest end and number of variants, one per run of
            a contig within a chunk.
        """
        import numpy as np

        rows = []
        for k, lo in enumerate(range(0, positions.size, self._CHUNK)):
            c = contigs[lo:lo + self._CHUNK]
            p = positions[lo:lo + self._CHUNK]
            end = p + lengths[lo:lo + self._CHUNK] - 1
            starts = np.flatnonzero(np.diff(c, prepend=-1))
            for a, b in zip(starts, [*starts[1:], c.size]):
                rows.append((k, c[a], p[a], p[b - 1], end[a:b].max(), b - a))
        return np.asarray(rows, dtype=np.int32).reshape(-1, 6)


class FastaWriter(Writer):
    """Write the MAP ancestral sequence of every contig as one FASTA record.

    A record is named after its contig and spans it, from its first base to
    its length, or to its last site where no length is known. Each site
    carries its MAP allele, in lower case where its probability falls below
    ``min_confidence``, the convention of the Ensembl ancestral-sequence
    files. ``N`` fills a position without a site and a site no tip informs.
    Several sites at one position, such as split multiallelic records, keep
    their allele where they agree, in lower case if any of them is below the
    threshold, and give ``N`` where they disagree.
    Records follow the order of the contigs' first sites, then any contig
    holding none, and wrap at :attr:`LINE_WIDTH` characters. A ``.gz``
    extension writes gzip-compressed FASTA.

    FASTA carries neither the per-state posterior nor the provenance record,
    which a :class:`~ancestree.writers.TsvWriter` output written beside it
    keeps.

    :param output_fasta: Destination path.
    :param min_confidence: Optional minimum
        :attr:`Posterior.max_prob <ancestree.posterior.Posterior.max_prob>`
        below which the MAP allele is written in lower case. ``None``
        (default) writes every allele in upper case.
    :param contig_lengths: Length of each contig, or ``None``.
    :param position_base: Coordinate of a contig's first base in
        :attr:`Site.pos <ancestree.sites.Site.pos>`: ``1`` for VCF, VCF Zarr
        and FASTA sources, ``0`` for tree sequences.
    """

    #: Characters per sequence line.
    LINE_WIDTH = 60

    def __init__(
        self,
        output_fasta: str | os.PathLike,
        *,
        min_confidence: float | None = None,
        contig_lengths: "Mapping[str, int] | None" = None,
        position_base: int = 1,
    ) -> None:
        """Record the destination, the threshold and the contig lengths."""
        super().__init__(output_fasta, min_confidence,
                         contig_lengths=contig_lengths)
        self._position_base = int(position_base)

    def write(
        self,
        posteriors: Iterable[tuple[Site, Posterior]],
        *,
        store_posterior: bool = True,
        info: Mapping[str, object] | None = None,
        provenance: Mapping[str, object] | None = None,
    ) -> int:
        """Write one record per contig.

        :param posteriors: Iterable of ``(Site, Posterior)`` pairs, the sites
            of each contig contiguous in the stream.
        :param store_posterior: Unused, as FASTA holds one base per position.
        :param info: Unused, as FASTA holds no metadata.
        :param provenance: Unused, as FASTA holds no metadata.
        :return: Number of sites written.
        :raises ValueError: If the sites of a contig are interrupted by those
            of another, a contig name is empty or holds whitespace, or a site
            lies before the contig's first base.
        """
        import gzip

        base = self._position_base
        opener = gzip.open if self._output.lower().endswith(".gz") else open
        written: dict[str, None] = {}
        n_sites = 0
        n_conflicts = 0
        chrom: "str | None" = None
        sequence = bytearray()
        filled = bytearray()
        with self._staged(self._output) as staged, opener(staged, "wb") as out:
            def flush(contig: str, seq: "bytearray") -> None:
                """Write one record and mark its contig done."""
                out.write(f">{contig}\n".encode())
                for i in range(0, len(seq), self.LINE_WIDTH):
                    out.write(bytes(seq[i:i + self.LINE_WIDTH]) + b"\n")
                written[contig] = None

            for site, posterior in posteriors:
                contig = str(site.chrom)
                if contig != chrom:
                    if chrom is not None:
                        flush(chrom, sequence)
                    if contig in written:
                        raise ValueError(
                            f"the sites of contig {contig!r} are interrupted "
                            f"by those of {chrom!r}, so its record cannot be "
                            f"written in one piece. Sort the sites by contig.")
                    if contig.split() != [contig]:
                        raise ValueError(
                            f"the contig name {contig!r} is empty or holds "
                            f"whitespace, which a FASTA header cannot carry. "
                            f"Name the contig, for example through the "
                            f"inference's chrom.")
                    chrom = contig
                    sequence = bytearray(
                        b"N" * self._contig_lengths.get(contig, 0))
                    filled = bytearray(len(sequence))
                index = int(site.pos) - base
                if index < 0:
                    raise ValueError(
                        f"the site at {contig}:{site.pos} lies before the "
                        f"contig's first base, position {base}.")
                if index >= len(sequence):
                    sequence.extend(b"N" * (index + 1 - len(sequence)))
                    filled.extend(bytes(index + 1 - len(filled)))
                n_sites += 1
                if not self._informative(site):
                    continue
                allele = str(posterior.map_allele)
                if not self._confident(float(posterior.max_prob)):
                    allele = allele.lower()
                if filled[index] == 2:
                    continue
                if filled[index]:
                    previous = chr(sequence[index])
                    if previous.upper() != allele.upper():
                        sequence[index] = ord("N")
                        filled[index] = 2
                        n_conflicts += 1
                        continue
                    if previous.islower():
                        allele = allele.lower()
                sequence[index] = ord(allele)
                filled[index] = 1
            if chrom is not None:
                flush(chrom, sequence)
            for contig, length in self._contig_lengths.items():
                if contig not in written:
                    flush(contig, bytearray(b"N" * length))
        if n_conflicts:
            self._log.warning(
                "%s position(s) carry sites with different MAP alleles and "
                "are written as N.", f"{n_conflicts:,}")
        self._log.info("Wrote the ancestral sequence of %s site(s) on %d "
                       "contig(s) to %s", f"{n_sites:,}", len(written),
                       self._output)
        return n_sites


class TsvWriter(Writer):
    """Write one tab-separated row per site.

    The columns are ``chrom``, ``pos``, ``AA`` (the MAP allele, ``.`` below
    ``min_confidence`` or where no tip informs the site), ``AA_prob`` (its
    probability) and, with ``store_posterior``, the posterior over ``A``,
    ``C``, ``G`` and ``T``, one row per site as in an IQ-TREE ``.state``
    table, which :class:`~ancestree.readers.Reader` reads alike.
    The header row is preceded by ``#``-prefixed lines carrying the
    provenance record and the ``info`` dict as JSON, so
    ``pandas.read_csv(path, sep="\\t", comment="#")`` reads the table. A
    ``.gz`` extension writes gzip-compressed text.

    :param output_tsv: Destination path.
    :param min_confidence: Optional minimum
        :attr:`Posterior.max_prob <ancestree.posterior.Posterior.max_prob>`
        required to commit to a MAP allele. ``None`` (default) disables the
        check.
    """

    #: The comment-line prefix of the run's ``info`` dict.
    INFO_MARKER = "#ancestree_info="

    def __init__(
        self,
        output_tsv: str | os.PathLike,
        *,
        min_confidence: float | None = None,
    ) -> None:
        """Record the destination and the threshold."""
        super().__init__(output_tsv, min_confidence)

    def write(
        self,
        posteriors: Iterable[tuple[Site, Posterior]],
        *,
        store_posterior: bool = True,
        info: Mapping[str, object] | None = None,
        provenance: Mapping[str, object] | None = None,
    ) -> int:
        """Write the table.

        :param posteriors: Iterable of ``(Site, Posterior)`` pairs, one row
            each.
        :param store_posterior: Add the ``A``, ``C``, ``G`` and ``T`` columns.
        :param info: Optional run-level constants, written as JSON on a
            ``#ancestree_info=`` line.
        :param provenance: Optional structured run record, written as JSON on
            a ``#ancestree_provenance=`` line once every row is known.
        :return: Number of rows written.
        """
        import gzip

        n_rows = 0
        with tempfile.TemporaryFile("w+", encoding="utf-8") as body:
            for site, posterior in posteriors:
                allele, max_prob = self._call(site, posterior)
                cells = [str(site.chrom), str(int(site.pos)), allele,
                         f"{max_prob:.17g}"]
                if store_posterior:
                    cells += [f"{v:.17g}"
                              for v in self._posterior_vector(posterior)]
                body.write("\t".join(cells) + "\n")
                n_rows += 1
            body.seek(0)
            opener = gzip.open if self._output.lower().endswith(".gz") else open
            with self._staged(self._output) as staged, opener(
                    staged, "wt", encoding="utf-8") as out:
                if provenance:
                    out.write(TSV_PROVENANCE_MARKER + json.dumps(
                        provenance, separators=(",", ":"), default=str) + "\n")
                if info:
                    out.write(self.INFO_MARKER + json.dumps(
                        info, separators=(",", ":"), default=str) + "\n")
                out.write("\t".join(["chrom", "pos", "AA", AA_PROB_FIELD,
                                      *(STATES if store_posterior else ())])
                          + "\n")
                shutil.copyfileobj(body, out)
        self._log.info("Wrote %s site(s) to %s", f"{n_rows:,}", self._output)
        return n_rows
