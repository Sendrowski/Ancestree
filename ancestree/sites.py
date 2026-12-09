"""Site records and monomorphic-site calibration.

A :class:`~ancestree.sites.Site` is the unit the likelihood engine consumes:
a position with observed alleles at named samples, and an optional handle to
the local tree the inference orchestrator resolves later.
"""
import gzip
import hashlib
import math
import operator
import os
from abc import ABC, abstractmethod
import re
from collections import Counter

#: Trailing per-haplotype suffix a VCF reader appends.
_HAP_SUFFIX = re.compile(r"_h(\d+)$")
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ancestree import MISSING_ALLELES, STATE_INDEX, STATES, TRANSITION_PAIRS
from ancestree._repr import ReprMixin
from ancestree._tskit_io import TSZ_SUFFIX, load_tree_sequence

#: The empty ``Site.unphased`` or ``Site.padded`` set.
_NONE: "frozenset[str]" = frozenset()
#: The allele index of a slot past a call's own ploidy, as ``call_genotype``
#: and htslib fill it.
_FILL = -2
#: Suffixes naming a FASTA file, each optionally followed by ``.gz``.
FASTA_SUFFIXES = (".fa", ".fasta", ".fas", ".fna")
#: Entries :func:`_tip_getter` caches before starting over.
_TIP_GETTERS_MAX = 256


@dataclass(frozen=True, slots=True)
class Site:
    """A single polymorphic (or monomorphic) site with observed tip alleles.

    :param chrom: Contig / chromosome identifier.
    :param pos: Position on the contig, in the source's own coordinates.
    :param alleles: Observed alleles, REF first.
    :param tip_alleles: Observed allele of each sample, or ``None`` where
        missing.
    :param local_tree_handle: Source-specific handle from which the
        orchestrator constructs this site's tree, or ``None`` under a fixed
        tree.
    :param info: Free-form auxiliary information attached to the site, or ``None`` for none.
    :param unphased: Individuals whose call at this site is unphased.
    :param padded: Tips filling the slots of a call narrower than the ploidy.
    """

    @staticmethod
    def _canonical(allele: "str | None") -> "str | None":
        """The allele as a model state, or ``None`` where it names none.

        One spelling of the case fold every scoring path shares: an allele is
        upper-cased and returned only when it is one of
        ``ancestree.STATES``.

        :param allele: The observed allele, in any case.
        :return: The upper-cased state, or ``None``.
        """
        if not isinstance(allele, str):
            return None
        upper = allele.upper()
        return upper if upper in STATE_INDEX else None

    @staticmethod
    def _is_unrepresentable(allele: "str | None") -> bool:
        """Whether an allele is neither a model state nor a no-call.

        :param allele: The observed allele, compared upper-cased.
        :return: ``True`` for an allele outside both ``ancestree.STATES`` and
            ``ancestree.MISSING_ALLELES``, such as an indel or ``*``.
        """
        if allele is None:
            return False
        upper = allele.upper()
        return upper not in MISSING_ALLELES and upper not in STATE_INDEX

    @staticmethod
    def _tskit_pos(position: float, length: "float | None" = None) -> int:
        """The :attr:`pos` of a tree-sequence site position: the nearest
        integer, ties to even, as :meth:`tskit.TreeSequence.write_vcf` writes
        it, at most ``ceil(length) - 1``.

        :param position: A :attr:`tskit.Site.position <tskit.Site.position>`.
        :param length: The tree sequence's length, or ``None`` for no bound.
        :return: The integer position.
        """
        pos = int(np.rint(position))
        return pos if length is None else min(pos, math.ceil(length) - 1)

    chrom: str
    """Contig / chromosome identifier."""

    pos: int
    """Position on the contig, in the source's own coordinates: 1-based from
    VCF / VCF-Zarr sources, 0-based from tskit / ARG sources, whose continuous
    positions are rounded to the nearest integer, ties to even. Writers match
    posteriors to template records on this value, so it is consistent within a
    single source but not normalised across source types. An output written
    from the sites takes it as the record position, refusing positions below
    1."""

    alleles: tuple[str, ...]
    """Observed alleles, REF first, each normally a single-character string
    drawn from :attr:`SubstitutionModel.states <ancestree.models.SubstitutionModel.states>` (default
    A/C/G/T). An allele outside them, such as an indel, ``*`` or a symbolic
    allele, may appear beside them, and the kernel marginalises the tips
    holding it."""

    tip_alleles: Mapping[str, str | None]
    """Mapping from sample identifier to the observed allele at this site
    (must appear in :attr:`alleles`), or ``None`` for missing data.
    Missing tips are marginalised out by the kernel (all-ones partial)."""

    local_tree_handle: Any | None = None
    """Source-specific opaque handle used by the inference orchestrator to
    construct the :class:`~ancestree.trees.Tree` for this site.
    :class:`~ancestree.sources.TskitSource` stores the site position here;
    ``None`` when the same fixed tree applies to every site."""

    info: Mapping[str, Any] | None = None
    """Free-form auxiliary information a caller may attach to a site, an empty
    mapping when ``None`` is passed. The bundled sources leave it empty, and
    the kernel does not consume it."""

    unphased: "frozenset[str]" = frozenset()
    """The individuals whose call at this site the source read as unphased.
    Where such a call carries two alleles, its haplotype order is drawn at
    random and not the source's own."""

    padded: "frozenset[str]" = frozenset()
    """The tips filling the slots of a call narrower than the ploidy, such as
    a haploid call in a diploid file. The kernel reads them as missing, and
    the writers leave their slots out of the call."""

    def __post_init__(self) -> None:
        """Store an empty mapping for an ``info`` passed as ``None``."""
        if self.info is None:
            object.__setattr__(self, "info", {})

    @classmethod
    def _monomorphic(
        cls,
        base: str,
        samples: Iterable[str],
        *,
        chrom: str = "",
        pos: int = 0,
        local_tree_handle: Any | None = None,
        info: Mapping[str, Any] | None = None,
    ) -> "Site":
        """Construct a monomorphic site (all tips at the same allele).

        Useful at the per-site interface (a :class:`~ancestree.sites.SiteSource`
        that yields a record per genome position, polymorphic and monomorphic
        alike). The aggregation path of EST-SFS-style ML fitting takes
        monomorphic counts through
        :meth:`BaseComposition._project_sites_to_configs` as deterministic
        boundary configurations.

        :param base: The single observed allele (must be in the substitution
            model's alphabet, e.g. one of A/C/G/T for the default).
        :param samples: Sample identifiers. Each gets ``base`` as its tip
            allele.
        :param chrom: Optional contig label.
        :param pos: Optional position, in the source's own coordinates
            (see :attr:`pos`).
        :param local_tree_handle: Optional opaque tree handle.
        :param info: Optional auxiliary info dict.
        :return: A :class:`~ancestree.sites.Site` with ``alleles=(base,)`` and every tip
            observed as ``base``.
        """
        return cls(
            chrom=chrom,
            pos=pos,
            alleles=(base,),
            tip_alleles={s: base for s in samples},
            local_tree_handle=local_tree_handle,
            info=info if info is not None else {},
        )

    @property
    def _has_representable_allele(self) -> bool:
        """Whether any allele here is one the kernel can score.

        ``False`` where every allele is a no-call or lies outside
        ``ancestree.STATES``, so every tip is marginalised and the
        posterior is the prior alone.
        """
        return any(
            a is not None and a.upper() in STATE_INDEX for a in self.alleles
        )

    @property
    def _has_unrepresentable_allele(self) -> bool:
        """Whether any allele here is neither a state nor a no-call.

        An indel, ``*``, ``<DEL>`` or any other spelling outside both
        ``ancestree.STATES`` and ``ancestree.MISSING_ALLELES``.
        """
        return any(Site._is_unrepresentable(a) for a in self.alleles)

    def _n_unrepresentable_tips(self) -> int:
        """Count tips observed at an allele outside the alphabet.

        :return: Number of :attr:`tip_alleles` entries holding an allele that
            is neither in ``ancestree.STATES`` nor a no-call. The kernel
            marginalises each of them as it marginalises a missing tip.
        """
        return sum(1 for a in self.tip_alleles.values() if Site._is_unrepresentable(a))

    def count_alleles(self, samples: Sequence[str]) -> Counter:
        """Count canonical (A/C/G/T) tip alleles among the given samples.

        Skips samples with missing tip alleles or alleles outside the
        ``ancestree.STATES`` alphabet (``N``, gaps, indels).
        Used by the ingroup weights to derive ingroup SFS counts, though it is not
        ingroup-specific: any sample subset may be passed.

        :param samples: Sample identifiers to count over.
        :return: ``Counter`` mapping allele → observed count.
        """
        tips = self.tip_alleles
        return _canonical_counts(
            _tip_getter(tuple(tips), tuple(samples))(tips))

    def _restricted_to(self, names: "Collection[str]") -> "Site":
        """This site with only the tips in ``names``.

        :param names: Tip ids to keep.
        :return: A copy, whose ``alleles`` stay the record's.
        """
        return replace(self, tip_alleles={
            n: a for n, a in self.tip_alleles.items() if n in names})


def _path_format(path: "str | os.PathLike") -> "str | None":
    """The format a path names by its suffix, a local directory being a VCF
    Zarr store whatever its name.

    A URL's query and fragment are ignored.

    :param path: A file path or URL.
    :return: ``"trees"`` (``.trees`` or ``.tsz``), ``"vcz"``, ``"vcf"``,
        ``"fasta"`` or ``"tsv"``, or ``None`` for any other suffix.
    """
    from urllib.parse import urlsplit

    text = str(path)
    if "://" in text:
        text = urlsplit(text).path
    elif os.path.isdir(text):
        return "vcz"
    text = text.rstrip("/").lower()
    if text.endswith((".trees", TSZ_SUFFIX)):
        return "trees"
    if text.endswith((".vcz", ".zarr")):
        return "vcz"
    if text.endswith((".vcf", ".vcf.gz", ".vcf.bgz", ".bcf")):
        return "vcf"
    if text.removesuffix(".gz").endswith(FASTA_SUFFIXES):
        return "fasta"
    if text.removesuffix(".gz").endswith((".tsv", ".state")):
        return "tsv"
    return None


def _replaceable_store(path: "str | os.PathLike") -> bool:
    """Whether a store may be written at ``path``: nothing is there, or an
    empty directory, or a Zarr store (a directory holding ``.zgroup`` or
    ``zarr.json``).

    :param path: The destination path.
    :return: ``False`` for an existing file or a non-empty directory that is
        not a Zarr store.
    """
    text = str(path)
    if not os.path.exists(text):
        return True
    return os.path.isdir(text) and (not os.listdir(text)
                                    or _is_zarr_store(text))


def _is_zarr_store(path: "str | os.PathLike") -> bool:
    """Whether ``path`` is a directory holding a Zarr group (``.zgroup`` or
    ``zarr.json``).

    :param path: A local path.
    :return: ``True`` for a Zarr store.
    """
    return any(os.path.exists(os.path.join(str(path), marker))
               for marker in (".zgroup", "zarr.json"))


def _individual_of(sample_id: str) -> str:
    """Strip a trailing ``_h<k>`` haplotype suffix from a tip id.

    :param sample_id: Per-haplotype tip id, e.g. ``"i0_h1"``.
    :return: The individual it belongs to, e.g. ``"i0"``, or the id unchanged
        when it carries no haplotype suffix.
    """
    return _HAP_SUFFIX.sub("", sample_id)


#: Allele getters by ``(tip layout, sample names)``, filled by :func:`_tip_getter`.
_TIP_GETTERS: dict = {}


def _tip_getter(layout: "tuple[str, ...]", names: "tuple[str, ...]"):
    """A getter for the alleles of the tips in ``layout`` that ``names`` name,
    cached per pair so a panel's tips are resolved once.

    :param layout: A site's tip ids, in order.
    :param names: Sample names, each a haplotype id or an individual.
    :return: Callable mapping a tip-allele dict to a tuple of alleles.
    """
    key = (layout, names)
    get = _TIP_GETTERS.get(key)
    if get is None:
        wanted = set(names)
        keep = [sid for sid in layout if _named(sid, wanted)]
        if len(keep) > 1:
            get = operator.itemgetter(*keep)
        else:
            get = lambda tips, keep=keep: tuple(tips[sid] for sid in keep)
        if len(_TIP_GETTERS) >= _TIP_GETTERS_MAX:
            _TIP_GETTERS.clear()
        _TIP_GETTERS[key] = get
    return get


def _canonical_counts(alleles: "Iterable[str | None]") -> Counter:
    """Count the alleles that are model states, case folded.

    :param alleles: Observed alleles.
    :return: ``Counter`` mapping state → count.
    """
    counts: Counter = Counter()
    for allele, n in Counter(alleles).items():
        allele = Site._canonical(allele)
        if allele is not None:
            counts[allele] += n
    return counts


def _named(sample_id: str, names: "Collection[str]") -> bool:
    """Whether a haplotype id, or the individual it belongs to, is in ``names``.

    :param sample_id: Per-haplotype tip id, e.g. ``"o0_h1"``.
    :param names: Sample names, each a haplotype id or an individual.
    :return: ``True`` for ``"o0_h1"`` against ``{"o0"}`` or ``{"o0_h1"}``.
    """
    return sample_id in names or _individual_of(sample_id) in names


def _as_tips(names: "Iterable[str]", tips: "Iterable[str]") -> "list[str]":
    """``names`` with an ``<x>_h0`` that is no tip standing for the haploid
    tip ``<x>``, so a haplotype id names a haploid sample in either form.

    :param names: Requested sample names.
    :param tips: The panel's tip ids.
    :return: The names, in the given order.
    """
    tips = set(tips)
    return [n[:-3] if n not in tips and n.endswith("_h0") and n[:-3] in tips
            else n for n in names]


def _by_individual(ids: "Iterable[str]") -> "frozenset[str]":
    """``ids`` together with the individuals they belong to."""
    ids = tuple(ids)
    return frozenset(ids) | {_individual_of(s) for s in ids}


#: Why :func:`_unlabelled` drops a sample, when both lists are named and when
#: only the outgroups are.
_NEITHER = ("are in neither ingroup_samples (--ingroup) nor outgroup_samples "
            "(--outgroups)")
_SIBLING = "are other haplotypes of outgroup individuals"


def _unlabelled(
    samples: "Iterable[str]", named: "Collection[str]", *,
    chosen_by: "str | None" = None, reason: str = _NEITHER,
) -> list[str]:
    """The samples ``named`` does not cover.

    :param samples: Sample ids, matched by id or by individual.
    :param named: The ids that label a sample.
    :param chosen_by: The argument that chose ``samples``, named in the error.
    :param reason: Why such a sample is dropped, quoted in the error.
    :return: The unlabelled samples, in order.
    :raises ValueError: If ``chosen_by`` is given and a sample is unlabelled.
    """
    unlabelled = [s for s in samples if not _named(s, named)]
    if unlabelled and chosen_by is not None:
        raise ValueError(
            f"{len(unlabelled)} sample(s) in {chosen_by} {reason}: "
            f"{unlabelled[:5]}. Label them, or leave them out of {chosen_by}.")
    return unlabelled


def _refuse_overlap(ingroup: "Iterable[str]", outgroup: "Iterable[str]") -> None:
    """Refuse a sample named as both ingroup and outgroup.

    :param ingroup: Named ingroup ids.
    :param outgroup: Named outgroup ids.
    :raises ValueError: If a sample, or the individual it belongs to, is in
        both lists.
    """
    ins, outs = set(ingroup), set(outgroup)
    both = sorted({s for s in ins if _named(s, outs)}
                  | {s for s in outs if _named(s, ins)})
    if both:
        raise ValueError(
            f"{len(both)} sample(s) are in both ingroup_samples and "
            f"outgroup_samples: {both[:5]}")


def _refuse_duplicates(**lists: "Iterable[str] | None") -> None:
    """Refuse a sample list naming one sample twice.

    :param lists: The lists by argument name, ``None`` for one not given.
    :raises ValueError: If a list repeats a name.
    """
    for label, names in lists.items():
        repeated = sorted(
            s for s, n in Counter(names or ()).items() if n > 1)
        if repeated:
            raise ValueError(
                f"{label} names {len(repeated)} sample(s) more than once: "
                f"{repeated[:5]}")


def _resolve_panel(
    panel: "Iterable[str]", ingroup: "Iterable[str]",
    outgroup: "Iterable[str]", *, chosen_by: "str | None" = None,
) -> "tuple[list[str], list[str], list[str], list[str]]":
    """The panel, and the ingroup and outgroups within it.

    With both lists named the panel is their union. With one named, the other
    is the rest of the panel, except that the other haplotypes of an outgroup
    individual are dropped. Names match a haplotype id or its individual.

    :param panel: Sample ids, in panel order.
    :param ingroup: Named ingroup ids, possibly none.
    :param outgroup: Named outgroup ids, possibly none.
    :param chosen_by: The argument that chose ``panel``. When given, a sample
        in neither list raises, and is otherwise dropped.
    :return: ``(panel, ingroup, outgroups, dropped)``, each in panel order.
    :raises ValueError: If a named sample is not in the panel or in both
        lists, or if ``chosen_by`` is given and a sample is in neither.
    """
    panel = list(panel)
    ins, outs = set(_as_tips(ingroup, panel)), set(_as_tips(outgroup, panel))
    present = _by_individual(panel)
    for label, named in (("ingroup", ins), ("outgroup", outs)):
        absent = sorted(s for s in named if s not in present)
        if absent:
            raise ValueError(
                f"{label} sample(s) not in the panel: {absent[:5]}; the panel "
                f"holds {len(panel)} identifiers starting {panel[:3]}")
    _refuse_overlap(ins, outs)
    dropped: list[str] = []
    if ins and outs:
        dropped = _unlabelled(panel, ins | outs, chosen_by=chosen_by)
    elif outs:
        split = {_individual_of(s) for s in panel if _named(s, outs)}
        dropped = _unlabelled(
            (s for s in panel if _individual_of(s) in split), outs,
            chosen_by=chosen_by, reason=_SIBLING)
    gone = set(dropped)
    panel = [s for s in panel if s not in gone]
    if ins:
        members = [s for s in panel if _named(s, ins)]
    else:
        members = [s for s in panel if not _named(s, outs)]
    kept = set(members)
    return panel, members, [s for s in panel if s not in kept], dropped


#: How one site's contribution is keyed while the config histogram is built:
#: its sub-sampled allele-frequency spectrum paired with the outgroup alleles
#: observed at it. The spectrum's length varies with the projection, so the
#: arity is open.
ConfigKey = tuple[tuple[int, ...], tuple["str | None", ...]]


@dataclass(frozen=True, slots=True)
class BaseComposition:
    """Per-data base composition statistics for the inference layer.

    Carries composition, Ts/Tv and per-base count information only, over the
    fixed A/C/G/T alphabet ordered as ``ancestree.STATES``. The modelling parameters
    (the mutation rate ``mu``, the target-region length ``n_target_sites``) are set on
    the :class:`~ancestree.inference.Inference` constructors, so one instance serves
    both orchestrators on the same
    dataset. The monomorphic-site counts it supplies are what identify the fixed-tree
    branch-rate MLE. Without them the optimiser inflates the rates.

    .. code-block:: python

        import ancestree as anc

        bc = anc.BaseComposition.from_polymorphic_sites(sites)
        fixed = anc.FixedTreeInference(sites, model, bc,
                                      tree=tree, n_target_sites=L)
        arg = anc.ARGBasedInference(ts, model,
                                   base_composition=bc, mu=1.25e-8)

    :param counts: Per-nucleotide counts over the whole target region,
        polymorphic sites included.
    :param n_ts: Transition count over the polymorphic sites.
    :param n_tv: Transversion count over the polymorphic sites.
    """

    counts: Mapping[str, int]
    """Per-nucleotide non-negative counts over the whole target region,
    polymorphic sites included. All four ``ancestree.STATES`` keys must
    be present (use ``0`` for unobserved bases). The weights the
    :class:`~ancestree.inference.FixedTreeInference` monomorphic-site term
    multiplies the diagonal transition probability by come from
    :meth:`monomorphic_counts`, which subtracts the polymorphic sites.

    Constructors that do not know the monomorphic counts (notably
    :meth:`from_polymorphic_sites` and :meth:`no_counts`) leave this at
    all-zeros. The inference layer then reconstructs the per-base counts as
    ``pi × (n_target_sites − n_polymorphic)`` from :attr:`pi` and its own
    ``n_target_sites`` argument."""

    n_ts: int = 0
    """Optional: polymorphic-site transition count (A↔G or C↔T) cached at
    :meth:`from_polymorphic_sites` time so :attr:`kappa_estimate` is free."""

    n_tv: int = 0
    """Optional: polymorphic-site transversion count cached at
    :meth:`from_polymorphic_sites` time so :attr:`kappa_estimate` is free."""

    _pi_cache: Any = field(default=None, init=False, repr=False, compare=False)
    """Empirical ``π`` precomputed from polymorphic site data (set by
    :meth:`from_polymorphic_sites`). When present it takes precedence over the
    :attr:`counts`-derived ``π``, so the empirical composition is available
    even when :attr:`counts` is left at all-zeros.

    :meta private:
    """

    _pi_is_ascertained: bool = field(default=False, init=False, repr=False, compare=False)
    """Whether :attr:`pi` was tallied over variant sites alone, where a base's
    share is weighted by how often it mutates.

    :meta private:
    """

    def __post_init__(self) -> None:
        """Validate ``counts`` has all four A/C/G/T keys with non-negative ints."""
        missing = set(STATES) - set(self.counts)
        if missing:
            raise ValueError(
                f"BaseComposition.counts must contain all four states "
                f"{STATES}; missing: {sorted(missing)}"
            )
        extra = set(self.counts) - set(STATES)
        if extra:
            raise ValueError(
                f"BaseComposition.counts may only contain {STATES}; "
                f"got unexpected keys: {sorted(extra)}"
            )
        for b in STATES:
            v = self.counts[b]
            if not isinstance(v, (int, np.integer)) or v < 0:
                raise ValueError(
                    f"BaseComposition.counts[{b!r}] must be a non-negative "
                    f"int; got {v!r}"
                )

    @classmethod
    def from_counts(
        cls, *, A: int = 0, C: int = 0, G: int = 0, T: int = 0,
        n_ts: int = 0, n_tv: int = 0,
    ) -> "BaseComposition":
        """Construct from explicit per-base counts.

        :param A: Count of A sites over the whole region,
            polymorphic sites included.
        :param C: Count of C sites over the whole region,
            polymorphic sites included.
        :param G: Count of G sites over the whole region,
            polymorphic sites included.
        :param T: Count of T sites over the whole region,
            polymorphic sites included.
        :param n_ts: Optional polymorphic-site transition count
            (used by :attr:`kappa_estimate`).
        :param n_tv: Optional polymorphic-site transversion count
            (used by :attr:`kappa_estimate`).
        :return: A :class:`~ancestree.sites.BaseComposition`.
        """
        return cls(counts={"A": A, "C": C, "G": G, "T": T}, n_ts=n_ts, n_tv=n_tv)

    @classmethod
    def no_counts(cls) -> "BaseComposition":
        """Placeholder composition (all zeros).

        Use when monomorphic sites are iterated as
        :class:`~ancestree.sites.Site` records, or when the inference
        is constructed with an explicit ``n_target_sites`` that supplies
        the monomorphic-site weight. The composition carries no
        monomorphic-site evidence on its own, and in fitting mode
        :class:`~ancestree.inference.FixedTreeInference` raises if
        neither ``n_target_sites=`` nor non-zero counts are supplied.

        :return: A :class:`~ancestree.sites.BaseComposition` with all
            four counts at zero.
        """
        return cls(counts={"A": 0, "C": 0, "G": 0, "T": 0})

    @classmethod
    def from_n_target_sites(
        cls,
        n_total: int,
        *,
        stationary: np.ndarray | None = None,
    ) -> "BaseComposition":
        """Synthesise from a single total + a base distribution.

        Matches fastDFE's ``n_target_sites`` convention: uniform 1/4
        default. Counts are apportioned by the largest-remainder (Hamilton)
        method, so they are always non-negative and sum to exactly
        :attr:`n_total` regardless of how skewed ``stationary`` is.

        :param n_total: Total number of sites to distribute.
        :param stationary: Optional length-4 array over A/C/G/T summing to
            1. Defaults to uniform ``[0.25, 0.25, 0.25, 0.25]``.
        :return: A :class:`~ancestree.sites.BaseComposition` whose
            :attr:`counts` sum to ``n_total``.
        :raises ValueError: If ``n_total`` is negative, or ``stationary``
            is not length-4 or does not sum to 1.
        """
        if n_total < 0:
            raise ValueError(f"n_total must be non-negative; got {n_total}")
        if stationary is None:
            arr = np.full(4, 0.25)
        else:
            arr = np.asarray(stationary, dtype=float)
            if arr.shape != (4,):
                raise ValueError(
                    f"stationary must be length-4; got shape {arr.shape}"
                )
            if not np.isclose(arr.sum(), 1.0):
                raise ValueError(
                    f"stationary must sum to 1; got {arr.sum()}"
                )
        n = cls._largest_remainder(arr, n_total)
        return cls(counts=dict(zip(STATES, [int(x) for x in n])))

    @staticmethod
    def _largest_remainder(weights: np.ndarray, n_total: int) -> np.ndarray:
        """Apportion ``n_total`` integer counts across ``weights`` (summing to
        1) by the largest-remainder (Hamilton) method.

        The counts are non-negative and sum to exactly ``n_total``.

        :param weights: Non-negative weights summing to ~1 (length-``k``).
        :param n_total: Integer total to distribute.
        :return: Integer count array of the same length as ``weights``.
        """
        w = np.asarray(weights, dtype=float)
        # Normalise so the target sums to exactly n_total.
        w = w / w.sum()
        target = w * n_total
        counts = np.floor(target).astype(int)
        remainder = int(n_total - counts.sum())
        if remainder > 0:
            # Hand the leftover units to the largest fractional parts.
            order = np.argsort(target - counts)[::-1]
            counts[order[:remainder]] += 1
        return counts

    @classmethod
    def from_fasta(
        cls,
        path: str | os.PathLike,
        *,
        contig: str | None = None,
    ) -> "BaseComposition":
        """Count A/C/G/T occurrences in a FASTA file.

        Counting is case-insensitive (lowercase soft-masked bases count as
        their base). Non-ACGT characters (``N``, gaps, IUPAC ambiguity
        codes) are silently skipped.

        :param path: Path to a FASTA file, gzip-compressed if it ends in
            ``.gz``.
        :param contig: If given, only count this single contig. Otherwise
            count across all contigs in the file.
        :return: A :class:`~ancestree.sites.BaseComposition`.
        :raises FileNotFoundError: If ``path`` does not exist.
        :raises ValueError: If ``contig`` is given but absent from the file.
        """
        counts = {"A": 0, "C": 0, "G": 0, "T": 0}
        current_contig: str | None = None
        seen_target = contig is None
        opener = gzip.open if os.fspath(path).lower().endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    parts = line[1:].split(None, 1)
                    current_contig = parts[0] if parts else ""
                    if contig is not None and current_contig == contig:
                        seen_target = True
                    continue
                if contig is not None and current_contig != contig:
                    continue
                for ch in line.upper():
                    if ch in counts:
                        counts[ch] += 1
        if not seen_target:
            raise ValueError(
                f"FASTA file {path} does not contain contig {contig!r}"
            )
        return cls(counts=counts)

    @property
    def n_total(self) -> int:
        """Sum of all four per-base counts (the region's total site count)."""
        return sum(self.counts.values())

    def monomorphic_counts(self, n_polymorphic: int) -> dict[str, int]:
        """Per-base counts of the region's monomorphic positions.

        :attr:`counts` spans the whole target region, so the monomorphic
        weight is that total less the polymorphic sites, re-apportioned across
        A/C/G/T by :attr:`pi`. A composition carrying no counts stays at zero.

        :param n_polymorphic: Number of polymorphic sites in the region.
        :return: Per-base monomorphic-site counts keyed by
            ``ancestree.STATES``.
        :raises ValueError: If the region holds fewer sites than
            ``n_polymorphic``.
        """
        if self.n_total == 0:
            return dict(self.counts)
        n_mono = self.n_total - int(n_polymorphic)
        if n_mono < 0:
            raise ValueError(
                f"the composition covers {self.n_total} sites, below the "
                f"{int(n_polymorphic)} polymorphic sites supplied, so no "
                f"monomorphic site is left to calibrate the branch rates and "
                f"they would be inflated by roughly n_total/n_polymorphic. It "
                f"is the length of the target region in bp, not the number of "
                f"variants."
            )
        arr = self._largest_remainder(self.pi, n_mono)
        return dict(zip(STATES, (int(x) for x in arr)))

    @property
    def pi(self) -> np.ndarray:
        """Empirical base frequencies as a length-4 simplex vector.

        The tally cached by :meth:`from_polymorphic_sites` takes precedence,
        then the frequencies derived from :attr:`counts`, then uniform when
        neither carries any signal. Zero entries are floored to ``1e-6`` and
        the vector renormalised so no prior evaluates ``log(0)``.

        :return: Length-4 array over A/C/G/T summing to 1.
        """
        if self._pi_cache is not None:
            return np.asarray(self._pi_cache, dtype=float)
        arr = np.array(
            [float(self.counts[b]) for b in STATES], dtype=float,
        )
        total = arr.sum()
        if total == 0:
            return np.full(4, 0.25)
        pi = arr / total
        pi = np.maximum(pi, 1e-6)
        pi /= pi.sum()
        return pi

    @property
    def kappa_estimate(self) -> float:
        """Empirical κ from :attr:`n_ts` / :attr:`n_tv` (low-divergence MLE).

        Returns :math:`2 \\cdot N_{\\text{Ts}} / N_{\\text{Tv}}`, the
        low-divergence MLE under HKY (or K2) with uniform stationary:
        each starting state has one transition target (rate :math:`\\kappa\\beta`)
        and two transversion targets (rate :math:`\\beta` each), so
        observed transitions per polymorphic site :math:`\\approx \\alpha t`
        and observed transversions :math:`\\approx 2\\beta t`.

        Cached at :meth:`from_polymorphic_sites` time (no extra pass over the data).
        Returns ``2.0`` (a neutral default) when neither :attr:`n_ts` nor
        :attr:`n_tv` were populated (e.g. constructed via :meth:`no_counts`
        or :meth:`from_counts` without the optional kwargs). Otherwise the
        estimate is clamped into ``(0.1, 50.0)``, the box the fit searches,
        so it can be handed to a model as an initial value.

        :return: Estimated transition/transversion ratio κ̂.
        """
        from ancestree.models import _KAPPA_CLAMP

        if self.n_ts == 0 and self.n_tv == 0:
            return 2.0
        if self.n_tv == 0:
            return _KAPPA_CLAMP[1]
        return float(np.clip(2.0 * self.n_ts / self.n_tv, *_KAPPA_CLAMP))

    @classmethod
    def from_polymorphic_sites(
        cls,
        sites: "Iterable[Site]",
        *,
        max_sites: "int | None" = None,
    ) -> "BaseComposition":
        """Empirical π and Ts/Tv from one pass over a site stream.

        Tallies every canonical (A/C/G/T) tip allele across every site for
        :attr:`pi`, and classifies biallelic sites as A↔G / C↔T (transition)
        or otherwise (transversion) for :attr:`n_ts` and :attr:`n_tv`.
        Multi-allelic sites contribute to π only, and sites with no canonical
        tip allele are skipped. :attr:`counts` is left at all zeros.

        A tally over variant sites alone is not the stationary distribution,
        since a base's share is weighted by how readily it mutates. Pass a
        whole-region composition (:meth:`from_fasta`, :meth:`from_counts`)
        where the stationary vector of a base-frequency model is wanted, or a
        source carrying every site, such as
        :class:`~ancestree.sources.AlignmentSource`, whose tally is one.

        :param sites: :class:`~ancestree.sites.Site` records, possibly lazy.
        :param max_sites: Optional cap on the number of sites consumed.
            ``None`` (default) consumes every site.
        :return: A :class:`~ancestree.sites.BaseComposition` carrying the
            empirical π and the Ts/Tv tallies.
        """
        pi_counts = {b: 0 for b in STATES}
        n_ts = 0
        n_tv = 0
        import itertools
        bounded = (
            sites if max_sites is None
            else itertools.islice(sites, max_sites)
        )
        for site in bounded:
            site_counts = _canonical_counts(site.tip_alleles.values())
            for allele, n in site_counts.items():
                pi_counts[allele] += n
            # Polymorphic-site Ts/Tv classification: biallelic only.
            if len(site_counts) == 2:
                a, b = tuple(site_counts)
                if (a, b) in TRANSITION_PAIRS:
                    n_ts += 1
                else:
                    n_tv += 1
        arr = np.array([float(pi_counts[b]) for b in STATES], dtype=float)
        total = arr.sum()
        if total == 0:
            pi_cache: np.ndarray | None = None
        else:
            pi = arr / total
            pi = np.maximum(pi, 1e-6)
            pi /= pi.sum()
            pi_cache = pi
        composition = cls(counts={b: 0 for b in STATES}, n_ts=n_ts, n_tv=n_tv)
        object.__setattr__(composition, "_pi_cache", pi_cache)
        object.__setattr__(composition, "_pi_is_ascertained",
                           not getattr(sites, "all_sites", False))
        return composition

    @classmethod
    def _require(
        cls,
        bc: "BaseComposition | None",
        *,
        context: str = "EST-SFS mode",
    ) -> "BaseComposition":
        """Guard at EST-SFS entry points: a composition is mandatory.

        If monomorphic sites are part of the :class:`~ancestree.sites.Site`
        stream, pass :meth:`no_counts` as a placeholder.

        :param bc: Caller-supplied composition, or ``None``.
        :param context: Inference-mode label used in the error message.
        :return: ``bc`` unchanged when non-``None``.
        :raises ValueError: When ``bc`` is ``None``.
        """
        if bc is None:
            raise ValueError(
                f"{context} requires a BaseComposition: use "
                ".from_polymorphic_sites(), .from_fasta(), "
                ".from_n_target_sites(), .from_counts(), or .no_counts() "
                "as a placeholder when monomorphic sites are iterated as "
                "Site records."
            )
        return bc

    def _project_sites_to_configs(
        self,
        sites: Iterable[Site],
        ingroup_samples: Sequence[str],
        outgroup_samples: Sequence[str],
        subsample_size: int,
    ) -> tuple[list[Site], np.ndarray]:
        """Project polymorphic + monomorphic site data onto a unified
        ``(ingroup_AFS, outgroup_pattern)`` configuration histogram.

        On an :class:`~ancestree.trees.OutgroupLadderTree` the likelihood
        factors through the ingroup MRCA partial, so two sites sharing an
        ``(ingroup_AFS, outgroup_pattern)`` tuple contribute identically to the
        ML fit: the cost is the number of unique tuples, not the number of
        sites. Polymorphic sites are soft-projected to ``subsample_size``,
        monomorphic counts enter as boundary configs, and sites with more than
        two ingroup alleles are skipped here and scored at apply time.

        :param sites: Iterable of full-n polymorphic :class:`~ancestree.sites.Site` records.
        :param ingroup_samples: Ingroup sample ids, in the canonical order
            the inference uses. Tip ids in the returned synthetic Sites are
            drawn from this list (first ``subsample_size`` entries).
        :param outgroup_samples: Outgroup sample ids in the canonical order
            the inference uses. Tip ids in the returned synthetic Sites use
            these directly.
        :param subsample_size: Target sub-sample size for the AFS projection.
            Must be at least 1. A size above the number of called haplotypes at
            a site projects that site onto the baseline, so no upper bound is
            enforced.
        :return: ``(synthetic_sites, weights)``: one :class:`~ancestree.sites.Site` per unique
            config, and a ``(n_configs,) float64`` array of multiplicities,
            summed hypergeometric weights for polymorphic-source configs and
            raw per-base counts for monomorphic-source configs.
        :raises ValueError: If ``subsample_size`` is below 1, or if the
            composition covers fewer sites than ``sites`` yields.
        """
        weights, n_polymorphic = self._project_polymorphic(
            sites, ingroup_samples, outgroup_samples, subsample_size,
        )
        return self._finalize_configs(
            weights, self.monomorphic_counts(n_polymorphic),
            ingroup_samples, outgroup_samples,
            subsample_size,
        )

    def _project_polymorphic(
        self,
        sites: Iterable[Site],
        ingroup_samples: Sequence[str],
        outgroup_samples: Sequence[str],
        subsample_size: int,
    ) -> tuple[dict, int]:
        """Accumulate the polymorphic-site half of the config histogram.

        ``_finalize_configs()`` merges the monomorphic counts into the result.

        :param sites: Iterable of full-``n`` polymorphic :class:`~ancestree.sites.Site` records.
        :param ingroup_samples: Ingroup sample ids in canonical order.
        :param outgroup_samples: Outgroup sample ids in canonical order.
        :param subsample_size: Target sub-sample size for the AFS projection.
        :return: ``(weights, n_sites_seen)`` where ``weights`` maps
            ``(sub_afs, og_pattern)`` to accumulated multiplicity (monomorphic
            counts not yet merged) and ``n_sites_seen`` counts every yielded
            site, including the multi-allelic ones that are skipped.
        :raises ValueError: If ``subsample_size`` is below 1.
        """
        # Bounded above by the caller against the ingroup HAPLOTYPE count: an
        # id may name an individual, so the id count is not that bound. Sites
        # whose called count falls below the target project onto the baseline.
        if subsample_size < 1:
            raise ValueError(
                f"subsample_size must be >= 1; got {subsample_size}"
            )

        from math import comb
        ingroup_samples = list(ingroup_samples)
        outgroup_samples = list(outgroup_samples)
        weights: dict[ConfigKey, float] = {}

        n_sites_seen = 0
        for site in sites:
            n_sites_seen += 1
            afs_full = [0, 0, 0, 0]
            for allele, count in site.count_alleles(ingroup_samples).items():
                afs_full[STATE_INDEX[allele]] = count
            n_called = sum(afs_full)
            present = [i for i, c in enumerate(afs_full) if c > 0]
            if len(present) > 2:
                continue
            og_pattern = tuple(
                (a.upper() if a is not None else None)
                for a in (site.tip_alleles.get(s) for s in outgroup_samples))
            # No called ingroup info → group on outgroup_pattern alone with
            # a zero-AFS marker (the kernel marginalises ingroup tips when
            # tip_alleles omits them).
            if n_called == 0:
                key: ConfigKey = ((0, 0, 0, 0), og_pattern)
                weights[key] = weights.get(key, 0.0) + 1.0
                continue
            # Called count below sub-sample target → group on raw full-n AFS.
            if n_called < subsample_size:
                key = (tuple(afs_full), og_pattern)
                weights[key] = weights.get(key, 0.0) + 1.0
                continue
            denom = comb(n_called, subsample_size)
            if len(present) == 1:
                # Monomorphic over called ingroup tips → single boundary config.
                i_only = present[0]
                sub_afs = [0, 0, 0, 0]
                sub_afs[i_only] = subsample_size
                key = (tuple(sub_afs), og_pattern)
                weights[key] = weights.get(key, 0.0) + 1.0
            else:
                i_a, i_b = present
                n_a, n_b = afs_full[i_a], afs_full[i_b]
                for k_a in range(max(0, subsample_size - n_b), min(subsample_size, n_a) + 1):
                    k_b = subsample_size - k_a
                    w = comb(n_a, k_a) * comb(n_b, k_b) / denom
                    sub_afs = [0, 0, 0, 0]
                    sub_afs[i_a] = k_a
                    sub_afs[i_b] = k_b
                    key = (tuple(sub_afs), og_pattern)
                    weights[key] = weights.get(key, 0.0) + w

        return weights, n_sites_seen

    def _finalize_configs(
        self,
        weights: dict,
        mono_counts: Mapping[str, int],
        ingroup_samples: Sequence[str],
        outgroup_samples: Sequence[str],
        subsample_size: int,
    ) -> tuple[list[Site], np.ndarray]:
        """Merge monomorphic counts and materialise the config Sites.

        One synthetic :class:`~ancestree.sites.Site` is built per unique
        config. ``weights`` is updated in place.

        :param weights: The dict returned by ``_project_polymorphic()``.
        :param mono_counts: Per-base monomorphic-site counts.
        :param ingroup_samples: Ingroup sample ids in canonical order.
        :param outgroup_samples: Outgroup sample ids in canonical order.
        :param subsample_size: Target sub-sample size for the AFS projection.
        :return: ``(synthetic_sites, weights)`` as documented on
            :meth:`_project_sites_to_configs`.
        """
        ingroup_samples = list(ingroup_samples)
        outgroup_samples = list(outgroup_samples)
        # One synthetic tip per sub-sampled haplotype. An id naming an
        # individual stands for its whole genotype, so the sub-sample can be
        # wider than the id list. The extra tips carry a haplotype suffix,
        # which Site.count_alleles resolves back to the same individual.
        sub_ingroup_ids = list(ingroup_samples[:subsample_size])
        n_ids = len(ingroup_samples)
        while n_ids and len(sub_ingroup_ids) < subsample_size:
            source = ingroup_samples[len(sub_ingroup_ids) % n_ids]
            sub_ingroup_ids.append(
                f"{source}_h{len(sub_ingroup_ids) // n_ids}")

        # Monomorphic counts enter as boundary configs with all-same-base
        # outgroup patterns, summed onto any polymorphic mass in the same cell.
        for i, base in enumerate(STATES):
            n_b = float(mono_counts.get(base, 0))
            if n_b <= 0:
                continue
            sub_afs = [0, 0, 0, 0]
            sub_afs[i] = subsample_size
            og_pattern = tuple([base] * len(outgroup_samples))
            key = (tuple(sub_afs), og_pattern)
            weights[key] = weights.get(key, 0.0) + n_b

        configs: list[Site] = []
        wts: list[float] = []
        for (sub_afs, og_pattern), w in weights.items():
            tip_alleles: dict[str, str | None] = {}
            cursor = 0
            for state_idx, count in enumerate(sub_afs):
                allele = STATES[state_idx]
                for _ in range(count):
                    tip_alleles[sub_ingroup_ids[cursor]] = allele
                    cursor += 1
            for og_id, og_state in zip(outgroup_samples, og_pattern):
                if og_state is not None:
                    tip_alleles[og_id] = og_state
            present_alleles = tuple(
                STATES[i] for i, c in enumerate(sub_afs) if c > 0
            ) or (STATES[0],)
            configs.append(Site(
                chrom="",
                pos=0,
                alleles=present_alleles,
                tip_alleles=tip_alleles,
            ))
            wts.append(w)

        return configs, np.asarray(wts, dtype=np.float64)


class SiteTable:
    """Columnar store of sites, list-like over :class:`~ancestree.sites.Site`.

    Holds positions, contig ids, tree handles, an index into the distinct
    unphased and padded sets, a ``(n_sites, n_hap) int8`` genotype matrix
    indexed through the global ``STATE_INDEX``, and each tip's allele as an
    index into the site's own alleles, so a site is rebuilt as it was added.

    Supports ``len``, iteration, indexing, slicing and truthiness, rebuilding
    a :class:`~ancestree.sites.Site` only when one is asked for.

    :param sample_names: Haplotype order the genotype columns follow.
    """

    __slots__ = ("sample_names", "pos", "genotypes", "codes", "alleles",
                 "tip_states", "infos", "chrom_of", "_chrom_names", "handle",
                 "unphased_index", "_unphased_sets", "padded_index",
                 "_padded_sets")

    def __init__(self, sample_names, pos, genotypes, codes, alleles,
                 tip_states, infos, chrom_of, chrom_names, handle,
                 unphased_index, unphased_sets, padded_index, padded_sets):
        self.sample_names = tuple(sample_names)
        self.pos = pos
        self.genotypes = genotypes
        #: Each tip's allele as an index into ``tip_states``, ``-1`` missing.
        self.codes = codes
        self.alleles = alleles
        #: Per site, its alleles followed by any tip allele outside them.
        self.tip_states = tip_states
        self.infos = infos
        self.chrom_of = chrom_of
        self._chrom_names = chrom_names
        self.handle = handle
        self.unphased_index = unphased_index
        self._unphased_sets = unphased_sets
        self.padded_index = padded_index
        self._padded_sets = padded_sets

    @classmethod
    def from_sites(cls, sites, sample_names=None):
        """Build streaming from any iterable of :class:`~ancestree.sites.Site`.

        The input is consumed one site at a time and the arrays grow by
        doubling, so a generator input is never materialised.

        :param sites: Iterable of :class:`~ancestree.sites.Site`.
        :param sample_names: Haplotype order. Taken from the first site's
            ``tip_alleles`` when omitted.
        :return: A :class:`~ancestree.sites.SiteTable`.
        """
        it = iter(sites)
        first = next(it, None)
        names = (sample_names if sample_names is not None
                 else () if first is None else first.tip_alleles)
        buffer = _SiteBuffer(names)
        if first is not None:
            buffer.append(first)
        for site in it:
            buffer.append(site)
        return buffer.table()

    def __len__(self):
        return len(self.pos)

    def __bool__(self):
        return len(self.pos) > 0

    def _site(self, i):
        """Rebuild site ``i`` as a :class:`~ancestree.sites.Site`."""
        states = self.tip_states[i]
        tip = {name: (states[c] if c >= 0 else None)
               for name, c in zip(self.sample_names, self.codes[i].tolist())}
        h = self.handle[i]
        return Site(chrom=self._chrom_names[self.chrom_of[i]],
                    pos=int(self.pos[i]), alleles=self.alleles[i],
                    tip_alleles=tip,
                    local_tree_handle=None if h != h else float(h),
                    info=self.infos[i],
                    unphased=self._unphased_sets[self.unphased_index[i]],
                    padded=self._padded_sets[self.padded_index[i]])

    def __getitem__(self, i):
        if isinstance(i, slice):
            return SiteTable(self.sample_names, self.pos[i], self.genotypes[i],
                             self.codes[i], self.alleles[i],
                             self.tip_states[i], self.infos[i],
                             self.chrom_of[i], self._chrom_names,
                             self.handle[i], self.unphased_index[i],
                             self._unphased_sets, self.padded_index[i],
                             self._padded_sets)
        if i < 0:
            i += len(self)
        return self._site(i)

    def __iter__(self):
        for i in range(len(self)):
            yield self._site(i)

    def shifted(self, offset: float) -> "SiteTable":
        """This table with ``offset`` added to every position, truncated to
        an integer.

        :param offset: Added to every position.
        :return: A table sharing every column but the positions.
        """
        table = self[:]
        table.pos = (self.pos + offset).astype(np.int64)
        return table

    @property
    def chroms(self):
        """The distinct contig names present, without rebuilding any site."""
        return set(self._chrom_names)

    def _n_monomorphic(self, names: "Collection[str]") -> int:
        """Number of sites whose tips in ``names`` carry exactly one model
        state, as :meth:`Site.count_alleles` counts them.

        :param names: Sample names, each a haplotype id or an individual.
        :return: The count.
        """
        columns = [i for i, name in enumerate(self.sample_names)
                   if _named(name, names)]
        g = self.genotypes[:, columns]
        present = g >= 0
        low = np.min(np.where(present, g, 127), axis=1, initial=127)
        high = np.max(np.where(present, g, -1), axis=1, initial=-1)
        return int(np.count_nonzero((high >= 0) & (low == high)))

    def _unrepresentable(self) -> "tuple[int, int]":
        """The sites and tips holding an allele outside both the model states
        and the no-calls, as :meth:`Site._n_unrepresentable_tips` and
        :attr:`Site._has_unrepresentable_allele` count them.

        :return: ``(n_sites, n_tips)``.
        """
        flags: dict = {}
        n_sites = n_tips = 0
        for i, (alleles, states) in enumerate(zip(self.alleles,
                                                  self.tip_states)):
            key = (id(alleles), id(states))
            if key not in flags:
                mask = np.array([Site._is_unrepresentable(a) for a in states])
                flags[key] = (any(map(Site._is_unrepresentable, alleles)),
                              mask if mask.any() else None)
            allele, mask = flags[key]
            n = 0
            if mask is not None:
                codes = self.codes[i]
                n = int(mask[codes[codes >= 0]].sum())
            n_tips += n
            n_sites += bool(n or allele)
        return n_sites, n_tips


class _SiteBuffer:
    """A :class:`~ancestree.sites.SiteTable` filled one site at a time, whose
    leading sites can be dropped.

    :param sample_names: Haplotype order the columns follow.
    """

    def __init__(self, sample_names) -> None:
        self.sample_names = tuple(sample_names)
        self._n = 0
        self._pos = np.empty(0, np.int64)
        self._handle = np.empty(0, np.float64)
        self._unphased_index = np.empty(0, np.int32)
        self._padded_index = np.empty(0, np.int32)
        self._chrom_of = np.empty(0, np.int32)
        self._g = np.empty((0, len(self.sample_names)), np.int8)
        self._codes = np.empty((0, len(self.sample_names)), np.int8)
        self._alleles: list = []
        self._tip_states: list = []
        self._infos: list = []
        self._unphased: dict = {}
        self._padded: dict = {}
        self._chrom_id: dict = {}
        self._tuples: dict = {}

    def __len__(self) -> int:
        return self._n

    @property
    def pos(self) -> np.ndarray:
        """The positions held, in order."""
        return self._pos[:self._n]

    def _grow(self) -> None:
        """Double the capacity, so filling is linear."""
        cap = max(1024, 2 * len(self._pos))
        for name in ("_pos", "_handle", "_unphased_index", "_padded_index",
                     "_chrom_of", "_g", "_codes"):
            old = getattr(self, name)
            new = np.empty((cap, *old.shape[1:]), old.dtype)
            new[:self._n] = old[:self._n]
            setattr(self, name, new)

    def append(self, site: Site) -> None:
        """Add one site after those held.

        :param site: The site.
        """
        from ancestree import STATE_INDEX

        if self._n == len(self._pos):
            self._grow()
        n = self._n
        chrom = str(site.chrom)
        self._chrom_of[n] = self._chrom_id.setdefault(chrom, len(self._chrom_id))
        self._pos[n] = int(site.pos)
        h = site.local_tree_handle
        self._handle[n] = np.nan if h is None else float(h)
        self._unphased_index[n] = self._unphased.setdefault(
            site.unphased, len(self._unphased))
        self._padded_index[n] = self._padded.setdefault(
            site.padded, len(self._padded))
        alleles = tuple(site.alleles)
        states = list(alleles)
        g, codes = self._g[n], self._codes[n]
        ta = site.tip_alleles
        for hi, name in enumerate(self.sample_names):
            a = ta.get(name)
            if a is None:
                g[hi] = codes[hi] = -1
                continue
            g[hi] = STATE_INDEX.get(a.upper(), -1)
            if a not in states:
                states.append(a)
            codes[hi] = states.index(a)
        self._alleles.append(self._tuples.setdefault(alleles, alleles))
        tip_states = tuple(states)
        self._tip_states.append(self._tuples.setdefault(tip_states, tip_states))
        self._infos.append(site.info or None)
        self._n += 1

    def drop_before(self, pos: int) -> None:
        """Drop the sites held before ``pos``.

        :param pos: First position kept.
        """
        k = int(np.searchsorted(self.pos, pos))
        if not k:
            return
        m = self._n - k
        for name in ("_pos", "_handle", "_unphased_index", "_padded_index",
                     "_chrom_of", "_g", "_codes"):
            column = getattr(self, name)
            column[:m] = column[k:self._n]
        for column in (self._alleles, self._tip_states, self._infos):
            del column[:k]
        self._n = m

    def table(self, lo: int = 0, hi: "int | None" = None) -> SiteTable:
        """The sites held at positions ``[lo, hi)``, as a table of their own.

        :param lo: First position.
        :param hi: End position, ``None`` for every site from ``lo``.
        :return: A :class:`~ancestree.sites.SiteTable` with its own arrays.
        """
        i = int(np.searchsorted(self.pos, lo))
        j = self._n if hi is None else int(np.searchsorted(self.pos, hi))
        return SiteTable(
            self.sample_names, self._pos[i:j].copy(), self._g[i:j].copy(),
            self._codes[i:j].copy(), self._alleles[i:j],
            self._tip_states[i:j], self._infos[i:j],
            self._chrom_of[i:j].copy(), list(self._chrom_id),
            self._handle[i:j].copy(), self._unphased_index[i:j].copy(),
            list(self._unphased), self._padded_index[i:j].copy(),
            list(self._padded))


def _interned(names: "set[str]", seen: "dict") -> "frozenset[str]":
    """``names`` as a frozenset shared with every equal one in ``seen``.

    :param names: The individuals or tips of one site's set.
    :param seen: The distinct sets built so far.
    :return: The shared frozenset.
    """
    if not names:
        return _NONE
    key = frozenset(names)
    return seen.setdefault(key, key)


class SiteSource(ReprMixin, ABC, Iterable[Site]):
    """An iterable over :class:`~ancestree.sites.Site` records.

    Backends include :class:`~ancestree.sources.TskitSource`,
    :class:`~ancestree.sources.CyVCF2Source`, and
    :class:`~ancestree.sources.VcfZarrSource`. Subclasses are responsible
    for iterating exactly once per record and yielding stable sample
    identifiers via
    :meth:`SiteSource.samples() <ancestree.sites.SiteSource.samples>`.
    """

    #: Coordinate of a contig's first base in :attr:`Site.pos <ancestree.sites.Site.pos>`:
    #: ``1`` for VCF and VCF-Zarr sources and the filters wrapping them,
    #: ``0`` for tree sequences and for a list of sites.
    position_base: int = 0
    #: Whether the genotypes are taken as phased, ``None`` to read each
    #: call's flag.
    _phased: "bool | None" = None
    #: The format of the input the source reads: ``"vcf"``, ``"vcz"``,
    #: ``"trees"`` or ``"fasta"``, ``None`` for sites held in memory and the
    #: filters wrapping a source.
    format: "str | None" = None
    #: Whether the source yields every site of its contigs, monomorphic ones
    #: included, so no monomorphic-site count needs to be supplied.
    all_sites: bool = False
    _path: "str | None" = None
    #: Whether the unphased-genotype notice has been emitted.
    _noted_unphased: bool = False
    _phase_seed: int = 0
    #: Haplotypes read per sample.
    _ploidy: int = 1
    #: Sample identifiers in source-canonical order.
    _samples_list: "list[str]"
    #: Whether a record carrying more haplotypes than the resolved ploidy has
    #: been reported.
    _warned_ploidy_truncated: bool = False

    @property
    def path(self) -> "str | None":
        """The file or store the source reads, ``None`` for an input held in
        memory."""
        return self._path

    @property
    def files(self) -> "tuple[str, ...]":
        """The files and stores the source reads."""
        return () if self._path is None else (self._path,)

    def contig_lengths(self) -> dict[str, int]:
        """The length of each contig the input declares one for.

        :return: ``{contig: length}``, empty for an input declaring none.
        """
        return {}

    @staticmethod
    def _refuse_unsupported_filters(kind, **filters):
        """Reject filter arguments a source cannot honour.

        :param kind: Description of the source, for the message.
        :param filters: The reader arguments given, by name.
        :raises ValueError: If any filter was supplied.
        """
        if filters:
            raise ValueError(
                f"{', '.join(filters)} cannot be applied to {kind}: it carries its "
                f"own panel and contigs. Subset the source before passing it, or "
                f"pass a VCF/VCZ path, which these arguments do apply to.")

    @staticmethod
    def _panel_of(sites: "Iterable[Site]") -> list[str]:
        """The tip ids of ``sites``: a source's samples, else every tip id any
        site carries, in first-seen order.

        :param sites: A source, or a re-iterable sequence of sites.
        :return: The panel's tip ids.
        """
        samples = getattr(sites, "samples", None)
        if callable(samples):
            return list(samples())
        seen: dict[str, None] = {}
        for site in sites:
            if not site.tip_alleles.keys() <= seen.keys():
                seen.update(dict.fromkeys(site.tip_alleles))
        return list(seen)

    @classmethod
    def resolve(
        cls,
        source,
        *,
        sample_filter: Sequence[str] | None = None,
        chrom_filter: str | None = None,
        ploidy: int | None = None,
        phased: bool | None = None,
        phase_seed: int | None = None,
    ) -> "SiteSource | Sequence[Site]":
        """Resolve a source to a re-iterable site source without materialising it.

        Dispatches on ``source`` type and returns a re-iterable object, so a
        caller can iterate it more than once. Each ``__iter__`` re-reads from
        the store, keeping peak memory bounded.

        - :class:`~ancestree.sites.SiteSource` or any other iterable of
          :class:`~ancestree.sites.Site` → returned as-is, a one-shot iterator
          materialised as a list.
        - ``str`` / ``os.PathLike`` ending in ``.trees`` or ``.tsz`` →
          :class:`~ancestree.sources.TskitSource`, ``.vcz`` →
          :class:`~ancestree.sources.VcfZarrSource`, a FASTA suffix
          (``.fa``, ``.fasta``, ``.fas``, ``.fna``, optionally ``.gz``) →
          :class:`~ancestree.sources.AlignmentSource`. Else
          :class:`~ancestree.sources.CyVCF2Source`. A list of FASTA paths is
          one :class:`~ancestree.sources.AlignmentSource` over all of them.
        - :class:`tskit.TreeSequence` → wrapped in
          :class:`~ancestree.sources.TskitSource`.

        :param source: A :class:`~ancestree.sites.SiteSource`, a path
            (VCF / BCF / VCZ / ``.trees`` / ``.tsz`` / FASTA), a list of FASTA
            paths, a :class:`tskit.TreeSequence`, or an iterable of
            :class:`~ancestree.sites.Site`.
        :param sample_filter: Forwarded to the VCF / VCZ / FASTA source.
        :param chrom_filter: Forwarded to the VCF / VCZ / FASTA source.
        :param ploidy: Forwarded to :class:`~ancestree.sources.CyVCF2Source`.
        :param phased: Forwarded to the VCF / VCZ source.
        :param phase_seed: Forwarded to the VCF / VCZ source.
        :return: A re-iterable site source.
        :raises TypeError: If ``source``'s type is not recognised.
        :raises ValueError: If a reader argument is given for a tree sequence
            or a pre-built source, which carry their own panel and contigs, a
            ploidy or phase argument for a FASTA alignment, whose sequences are
            haploid, or if a directory holds no Zarr store.
        """
        import tskit

        from ancestree.sources import (AlignmentSource, CyVCF2Source,
                                       TskitSource, VcfZarrSource)

        filters = {k: v for k, v in (
            ("sample_filter", sample_filter), ("chrom_filter", chrom_filter),
            ("ploidy", ploidy), ("phased", phased),
            ("phase_seed", phase_seed)) if v is not None}
        is_path = isinstance(source, (str, os.PathLike))
        fmt = _path_format(source) if is_path else None
        if fmt == "fasta" or (
                isinstance(source, (list, tuple)) and source
                and isinstance(source[0], (str, os.PathLike))
                and all(_path_format(p) == "fasta" for p in source)):
            unsupported = [k for k in filters
                           if k not in ("sample_filter", "chrom_filter")]
            if unsupported:
                raise ValueError(
                    f"{', '.join(unsupported)} cannot be applied to a FASTA "
                    f"alignment, whose every sequence is one haploid sample.")
            return AlignmentSource(source, sample_filter=sample_filter,
                                   chrom_filter=chrom_filter)
        if fmt == "trees" or isinstance(source, tskit.TreeSequence):
            cls._refuse_unsupported_filters("a tree sequence", **filters)
            return TskitSource(
                load_tree_sequence(source) if is_path else source)
        if is_path and fmt != "vcz":
            return CyVCF2Source(source, **filters)
        if is_path:
            if os.path.isdir(source) and not _is_zarr_store(source):
                raise ValueError(
                    f"{source} is a directory but not a Zarr store; a "
                    f"VCF Zarr input holds .zgroup or zarr.json.")
            if ploidy is not None:
                raise ValueError(
                    "ploidy is read from the store's call_genotype array for "
                    "a VCF Zarr source, so it cannot be overridden; drop "
                    "ploidy= or supply the data as VCF / BCF."
                )
            return VcfZarrSource(source, **filters)
        if hasattr(source, "__iter__"):
            cls._refuse_unsupported_filters("a pre-built site source", **filters)
            return list(source) if hasattr(source, "__next__") else source
        raise TypeError(
            f"unsupported source type "
            f"{type(source).__name__!r}. Expected "
            f"a path str/PathLike, a SiteSource, a tskit.TreeSequence, "
            f"or an iterable of Site."
        )

    @staticmethod
    def _phase_permutation(seed: int, pos: int, sample: str, ploidy: int) -> list[int]:
        """Draw a haplotype order for one unphased genotype.

        Deterministic in ``seed``, ``pos``, ``sample`` and ``ploidy``, and
        uniform over the ``ploidy!`` orderings to within ``1e-14`` for ploidy
        up to eight.

        :param seed: The source's ``phase_seed``.
        :param pos: The record's position.
        :param sample: Name of the sample in the panel.
        :param ploidy: Haplotypes carried by the genotype.
        :return: Source position of each haplotype, a permutation of
            ``range(ploidy)``.
        """
        digest = hashlib.blake2b(str(sample).encode(), digest_size=8)
        key = (int(seed) ^ (int(pos) * 0x9E3779B97F4A7C15)
               ^ (int(ploidy) * 0xD6E8FEB86659FD93)
               ^ (int.from_bytes(digest.digest(), "big")
                  * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
        key = ((key ^ (key >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        key = ((key ^ (key >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        rank = (key ^ (key >> 31)) % math.factorial(ploidy)
        pool = list(range(ploidy))
        order: list[int] = []
        for k in range(ploidy, 0, -1):
            rank, j = divmod(rank, k)
            order.append(pool.pop(j))
        return order

    @staticmethod
    def _snp_alleles(raw: "Iterable[str | None]"):
        """A record's alleles upper-cased, and the site alleles among them.

        A record is a SNP when its reference allele is one of
        ``ancestree.STATES`` and so is at least one alternate allele, or
        it carries none. Its other alternates, such as an indel, ``*`` or a
        symbolic allele, stay in the site, and the tips holding one are
        marginalised.

        :param raw: The record's alleles, REF first, with ``None`` in the slot
            of an allele the record does not carry.
        :return: ``(alleles, site_alleles)``, or ``None`` where the record is
            not a SNP.
        """
        alleles = tuple((a.upper() if a else None) for a in raw)
        if alleles[0] not in STATE_INDEX:
            return None
        alts = [a for a in alleles[1:] if a]
        if alts and not any(a in STATE_INDEX for a in alts):
            return None
        return alleles, tuple(a for a in alleles if a)

    def _phase_order(self, sample: str, pos: int,
                     called: "Iterable[int]",
                     width: "int | None" = None) -> "list[int] | None":
        """The haplotype order of one unphased call.

        Only a heterozygote is randomised, and only within the call's own
        slots.

        :param sample: The sample the call belongs to.
        :param pos: The record's position, which seeds the permutation.
        :param called: The called allele indices, missing ones excluded.
        :param width: Slots the call carries, ``None`` for the ploidy.
        :return: Source position of each haplotype, or ``None`` to keep the
            written order.
        """
        if len({int(a) for a in called}) <= 1:
            return None
        self._note_unphased_once()
        width = self._ploidy if width is None else min(width, self._ploidy)
        return self._phase_permutation(
            self._phase_seed, pos, sample, width) + list(
                range(width, self._ploidy))

    def _sites_from_records(self, records, names: "Sequence[str]",
                            calls) -> Iterator[Site]:
        """Decode VCF-style records into sites.

        Records that are not a SNP (:meth:`SiteSource._snp_alleles`) are
        skipped and unphased calls drawn into a haplotype order. A haploid
        source keeps the sample name, any other names haplotype ``k``
        ``<name>_h<k>``.

        :param records: ``(chrom, pos, alleles, payload)`` per record in file
            order, ``alleles`` REF first with ``None`` or ``""`` in the slot of
            an allele the record does not carry.
        :param names: The samples, in row order.
        :param calls: Maps a payload to ``(genotypes, phased)``: per sample the
            allele indices, ``-1`` where missing, the row ending or filled
            with :data:`_FILL` past the call's ploidy, and the call's phase
            flag. ``phased`` is ``None`` for a source recording no phase, read
            as unphased.
        :return: Generator of sites.
        """
        ploidy = self._ploidy
        read_phase = ploidy > 1 and self._phased is not True
        prev = None
        warned_split = False
        seen_unphased: dict = {}
        seen_padded: dict = {}
        for chrom, pos, raw, payload in records:
            # Tested before the allele filter, so a skipped indel record
            # still marks the position it shares with the record that
            # follows it.
            if (chrom, pos) == prev and not warned_split:
                self._warn_split_multiallelic(chrom, pos)
                warned_split = True
            prev = (chrom, pos)
            decoded = self._snp_alleles(raw)
            if decoded is None:
                continue
            alleles, site_alleles = decoded
            n_alleles = len(alleles)
            genotypes, flags = calls(payload)
            if flags is None or self._phased is False:
                flags = [False] * len(names)
            tip_alleles: dict[str, str | None] = {}
            unphased: set[str] = set()
            padded: set[str] = set()
            for name, row, phased in zip(names, genotypes, flags):
                width = len(row) - row.count(_FILL)
                order = None
                if read_phase and not phased and width > 1:
                    unphased.add(name)
                    order = self._phase_order(
                        name, pos, (a for a in row if a >= 0), width)
                if width > ploidy:
                    self._warn_ploidy_truncated(chrom, pos, width, ploidy)
                for h in range(ploidy):
                    src = order[h] if order is not None else h
                    j = row[src] if src < len(row) else _FILL
                    key = name if ploidy == 1 else f"{name}_h{h}"
                    tip_alleles[key] = (alleles[j] if 0 <= j < n_alleles
                                        else None)
                    if j == _FILL:
                        padded.add(key)
            yield Site(
                chrom=chrom, pos=pos, alleles=site_alleles,
                tip_alleles=tip_alleles,
                unphased=_interned(unphased, seen_unphased),
                padded=_interned(padded, seen_padded),
            )

    def _note_unphased_once(self) -> None:
        """Report, once, that haplotype assignment is being drawn."""
        if self._noted_unphased:
            return
        self._noted_unphased = True
        self._log.info(
            "Unphased heterozygous calls are present. Their alleles are "
            "assigned to haplotypes at random per site (phase_seed=%d), which "
            "keeps the file's allele order from forming a spurious clade but "
            "leaves the linkage between sites unused.",
            self._phase_seed,
        )


    def _warn_ploidy_truncated(
        self, chrom: str, pos: int, written: int, read: int,
    ) -> None:
        """Report, once, that a record carries more haplotypes than are read.

        :param chrom: Contig of the first such record.
        :param pos: Position of the first such record.
        :param written: Haplotypes that record carries.
        :param read: Haplotypes the source reads.
        """
        if self._warned_ploidy_truncated:
            return
        self._warned_ploidy_truncated = True
        self._log.warning(
            "%s:%d carries %d haplotypes but the source reads %d, so the "
            "trailing calls are dropped and that sample's allele counts are "
            "taken from the leading %d. Ploidy is resolved from the first "
            "called record; pass ploidy=%d to read them all.",
            chrom, pos, written, read, read, written,
        )

    def _warn_split_multiallelic(self, chrom: str, pos: int) -> None:
        """Report a position carrying more than one record.

        :param chrom: Contig of the repeated record.
        :param pos: Position of the repeated record.
        """
        self._log.warning(
            "%s:%s carries more than one record, so the input has its "
            "multiallelic sites split across lines. Splitting recodes the "
            "other alternates' carriers as the reference allele, inflating "
            "the reference frequency, and scores the position once per line. "
            "The kernel handles poly-allelic sites directly: rejoin with "
            "`bcftools norm -m+any` before annotating.", chrom, pos,
        )

    @abstractmethod
    def __iter__(self) -> Iterator[Site]:
        """Iterate :class:`~ancestree.sites.Site` records in source-canonical order."""
        ...

    def samples(self) -> list[str]:
        """Stable list of sample identifiers that may appear in
        :attr:`Site.tip_alleles <ancestree.sites.Site.tip_alleles>`.

        The order is the canonical order the source uses, and is the one
        consumers mapping sample ids to tree tips consult.

        :return: Sample identifiers in source-canonical order.
        """
        return list(self._samples_list)

    @staticmethod
    def _decode(x: object) -> str:
        """Coerce a zarr-stored string-or-bytes scalar to a Python ``str``.

        Bytes are decoded as UTF-8.

        :param x: The stored scalar.
        :return: Its ``str`` form.
        """
        if isinstance(x, (bytes, bytearray)):
            return bytes(x).decode("utf-8")
        return str(x)

    @staticmethod
    def _check_sample_filter(
        wanted: "Sequence[str]", available: "Sequence[str]", path: str,
    ) -> None:
        """Raise if any requested sample is absent from the source or repeated.

        :param wanted: Sample names the caller asked to keep.
        :param available: Sample names the source actually carries.
        :param path: Source path, for the error message.
        :raises KeyError: If any of ``wanted`` is missing.
        :raises ValueError: If any of ``wanted`` appears more than once.
        """
        missing = [s for s in wanted if s not in set(available)]
        if missing:
            raise KeyError(
                f"sample_filter references samples not present in "
                f"{path}: {missing}"
            )
        duplicated = sorted(s for s, n in Counter(wanted).items() if n > 1)
        if duplicated:
            raise ValueError(
                f"sample_filter names the same sample more than once for "
                f"{path}: {duplicated}. Each sample may be kept at most once."
            )

    @staticmethod
    def _haplotype_sample_names(
        sample_names: Sequence[str], ploidy: int,
    ) -> list[str]:
        """Expand sample names by ploidy: ``S`` (haploid) or ``S_h0``/``S_h1`` (diploid+)."""
        if ploidy == 1:
            return list(sample_names)
        return [f"{s}_h{h}" for s in sample_names for h in range(ploidy)]


class _WrappedSource(SiteSource):
    """A site source over another, reporting the wrapped input's coordinate
    base, files and declared contig lengths."""

    #: The wrapped sites, ``None`` while unbound.
    _source: "Iterable[Site] | None" = None

    @property
    def position_base(self) -> int:
        """The wrapped source's :attr:`SiteSource.position_base`."""
        return getattr(self._source, "position_base", 0)

    @property
    def files(self) -> "tuple[str, ...]":
        """The wrapped source's :attr:`SiteSource.files`."""
        return getattr(self._source, "files", ())

    def contig_lengths(self) -> dict[str, int]:
        """The wrapped source's :meth:`SiteSource.contig_lengths`, empty for
        sites held in memory."""
        if isinstance(self._source, SiteSource):
            return self._source.contig_lengths()
        return {}


class _PanelSites(_WrappedSource):
    """The sites of a source, each restricted to a panel.

    :param source: The sites, re-iterable.
    :param panel: Tip ids to keep, in panel order.
    """

    @property
    def _repr_params(self) -> dict[str, object]:
        """Fields shown by :meth:`__repr__`."""
        return {"n_samples": len(self._panel)}

    def __init__(self, source: "Iterable[Site]", panel: "Sequence[str]") -> None:
        """Store the source and the panel."""
        self._source = source
        self._panel = list(panel)
        self._names = frozenset(panel)

    def __iter__(self) -> Iterator[Site]:
        """Yield each site of the source restricted to the panel."""
        for site in self._source:
            yield site._restricted_to(self._names)

    def samples(self) -> list[str]:
        """The panel, in panel order."""
        return list(self._panel)


class PolymorphicSiteFilter(_WrappedSource):
    """Filter a site stream down to positions segregating within a sample set.

    Wraps any iterable of :class:`~ancestree.sites.Site` and yields the subset
    whose canonical A/C/G/T alleles, counted over ``samples``, are polymorphic
    (or monomorphic, with ``keep="monomorphic"``). The same object serves as
    an inference's ``source`` and as the ``filter`` of
    :meth:`Inference.grade() <ancestree.inference.Inference.grade>`::

        keep = PolymorphicSiteFilter(samples=ingroup)
        inf.grade(truth, filter=keep)  # score the subset
        subset = keep(source)  # the same subset, as a site source

    Filtering the input is not equivalent to filtering the score.
    :class:`~ancestree.inference.FixedTreeInference` fits its branch rates from
    the ingroup-fixed sites, so a run fitted on the ingroup-polymorphic subset
    alone drives every rate to its lower bound.

    :param source: The stream to filter. Optional: omit it to build a bare
        predicate for grading, then call the instance on a stream to bind one.
    :param samples: Sample identifiers to count over. Defaults to every sample
        the wrapped source reports.
    :param keep: ``"polymorphic"`` (default) or ``"monomorphic"``.
    :raises ValueError: If ``keep`` is neither of those.
    """

    def __init__(
        self,
        source: "Iterable[Site] | None" = None,
        samples: "Sequence[str] | None" = None,
        *,
        keep: str = "polymorphic",
    ) -> None:
        if keep not in ("polymorphic", "monomorphic"):
            raise ValueError(
                f"keep must be 'polymorphic' or 'monomorphic', got {keep!r}"
            )
        # A one-shot iterable would yield an empty second pass, and callers
        # such as FixedTreeInference walk their source more than once.
        if source is not None and iter(source) is source:
            source = list(source)
        self._source = source
        self._samples = list(samples) if samples is not None else None
        self.keep = keep

    def __call__(self, source: "Iterable[Site]") -> "PolymorphicSiteFilter":
        """Bind a stream, returning a filter over it with the same criterion.

        :param source: The stream to filter.
        :return: A new filter over ``source``.
        """
        return PolymorphicSiteFilter(source, self._samples, keep=self.keep)

    def __invert__(self) -> "PolymorphicSiteFilter":
        """The complementary filter over the same samples and source.

        :return: A filter keeping the sites this one rejects.
        """
        other = "monomorphic" if self.keep == "polymorphic" else "polymorphic"
        return PolymorphicSiteFilter(self._source, self._samples, keep=other)

    def accepts(self, site: Site) -> bool:
        """Whether ``site`` belongs to the kept subset.

        :param site: The site to test.
        :return: ``True`` if ``site`` passes the criterion.
        :raises KeyError: If a requested sample is absent from the site, so a
            mistyped identifier cannot classify every site as monomorphic.
        """
        counted = self._samples
        if counted is None:
            counted = list(site.tip_alleles)
        else:
            # An id matches a tip id or the individual a tip belongs to, the
            # same resolution Site.count_alleles applies.
            present = set(site.tip_alleles)
            present |= {_individual_of(s) for s in site.tip_alleles}
            missing = [s for s in counted if s not in present]
            if missing:
                raise KeyError(
                    f"samples absent from the site at {site.chrom}:{site.pos}: "
                    f"{missing[:5]}"
                )
        observed = sum(1 for c in site.count_alleles(counted).values() if c)
        return (observed > 1) if self.keep == "polymorphic" else (observed <= 1)

    def __iter__(self) -> "Iterator[Site]":
        """Iterate the kept subset of the wrapped stream.

        :raises ValueError: If no source was bound.
        """
        if self._source is None:
            raise ValueError(
                "no source bound; construct with one, or call this filter on a "
                "stream, to iterate"
            )
        for site in self._source:
            if self.accepts(site):
                yield site

    def samples(self) -> list[str]:
        """Sample identifiers of the wrapped source, in its canonical order.

        Reports the source's whole panel, not the subset the criterion counts
        over: consumers build their tip panel from this, so narrowing it here
        would drop the outgroups from every tree.

        :return: The wrapped source's sample identifiers.
        :raises ValueError: If no source was bound, or it reports none.
        """
        if self._source is None:
            raise ValueError("no source bound; construct with one to list samples")
        panel = SiteSource._panel_of(self._source)
        if panel:
            return panel
        raise ValueError(
            f"{type(self._source).__name__} reports no samples; pass samples="
        )
