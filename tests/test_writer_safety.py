"""Two ways VCFWriter lost or misplaced data without saying so.

Writing over the template truncated it: pass 2 opens the output while pass 1's
reader is still iterating the same path, so a file larger than htslib's first
read block was destroyed and then failed to parse. And template rows are keyed
on ``(contig, int(position))``, so two sites sharing an integer position -- a
tree sequence with ``discrete_genome=False``, or a split-multiallelic VCF --
collapse onto one row and the last call silently wins.

The staged-file discipline of every writer belongs here too: a failed
rename, swap or dump leaves neither a partial file nor a lost store, a run
that scores nothing is refused or reported, and a row the run does not
score carries nothing from an earlier run.
"""
import glob
import os
import sys
import shutil

import numpy as np
import pytest

import ancestree as anc
from ancestree.posterior import Posterior
from ancestree.writers import TskitWriter, VCFWriter, Writer, ZarrWriter
from tests._helpers import DEMO_VCF, QUICKSTART_TREES, QUICKSTART_VCF
from tests._helpers import site_pair, staged_files, write_vcf

TEMPLATE = QUICKSTART_VCF


def test_writing_over_the_template_is_refused(tmp_path):
    panel = tmp_path / "panel.vcf.gz"
    shutil.copy(TEMPLATE, panel)
    before = os.path.getsize(panel)

    with pytest.raises(ValueError, match="cannot write over its input"):
        anc.VCFWriter(panel, panel).write([])

    assert os.path.getsize(panel) == before, "the template was modified"


def test_writing_over_the_zarr_template_is_refused(tmp_path):
    """The store must survive, with any ``variant_AA`` it already carried."""
    import zarr

    from tests._helpers import write_vcz

    path = str(tmp_path / "s.vcz")
    write_vcz(
        path, positions=[100, 200], contigs_per_variant=[0, 0],
        contig_ids=["1"], alleles=[["A", "C"], ["T", "G"]],
        sample_ids=["s1"], genotypes=np.zeros((2, 1, 2), dtype=np.int8),
    )
    root = zarr.open(path, mode="r+")
    ZarrWriter._create_variant_array(
        root, "variant_AA", np.asarray(["A", "T"], dtype="U1"), ["variants"])
    pair = site_pair(pos=100)

    with pytest.raises(ValueError, match="cannot write over its input"):
        ZarrWriter(path, path).write([pair])

    assert list(zarr.open(path, mode="r")["variant_AA"][:]) == ["A", "T"]


@pytest.mark.parametrize("existing", ["file", "directory"])
def test_a_path_holding_no_store_is_not_replaced(tmp_path, existing):
    """The store would replace whatever sits at the path."""
    out = tmp_path / "out.vcz"
    if existing == "file":
        out.write_text("kept", encoding="utf-8")
    else:
        out.mkdir()
        (out / "notes.txt").write_text("kept", encoding="utf-8")
    with pytest.raises(ValueError, match="is not a Zarr store"):
        ZarrWriter(None, str(out))
    kept = out if existing == "file" else out / "notes.txt"
    assert kept.read_text(encoding="utf-8") == "kept"


def test_a_different_output_path_is_allowed(tmp_path):
    """The guard must not block ordinary use."""
    panel = tmp_path / "panel.vcf.gz"
    shutil.copy(TEMPLATE, panel)
    out = tmp_path / "annotated.vcf.gz"
    assert anc.VCFWriter(panel, out).write([]) == 0
    assert out.exists()


def test_colliding_positions_are_reported(tmp_path, caplog):
    """Two sites on one template row must not collapse silently."""
    panel = tmp_path / "panel.vcf.gz"
    shutil.copy(TEMPLATE, panel)
    out = tmp_path / "annotated.vcf.gz"

    src = anc.CyVCF2Source(str(panel))
    first = next(iter(src))
    post = anc.Posterior(alleles=tuple("ACGT"), values=np.array([1.0, 0.0, 0.0, 0.0]))
    # The same integer position twice: the second must be reported, not
    # silently overwrite the first.
    pairs = [(first, post), (first, post)]

    with caplog.at_level("WARNING"):
        anc.VCFWriter(panel, out).write(pairs)

    assert any("no template row carrying their alleles" in r.message
               for r in caplog.records), (
        f"no collision warning; got {[r.message for r in caplog.records]}")


def test_two_sites_on_one_integer_position_get_their_own_rows(tmp_path):
    """Distinct sites sharing an integer position take separate rows.

    A site carrying a local_tree_handle comes from a source that emits one
    Site per genomic position, so it claims one row. A handle-less VCF site
    broadcasts to every row at its position, which a split multiallelic needs.
    """
    vcf = tmp_path / "split.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=1,length=1000>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\n"
        "1\t10\t.\tA\tC\t.\tPASS\t.\tGT\t0\n"
        "1\t10\t.\tG\tT\t.\tPASS\t.\tGT\t0\n", encoding="utf-8")
    out = tmp_path / "out.vcf"

    def _p(a):
        v = np.zeros(4)
        v["ACGT".index(a)] = 1.0
        return anc.Posterior(alleles=tuple("ACGT"), values=v)

    pairs = [
        (anc.Site(chrom="1", pos=10, alleles=("A", "C"),
                 tip_alleles={"s1": "A"}, local_tree_handle=10.2), _p("A")),
        (anc.Site(chrom="1", pos=10, alleles=("G", "T"),
                 tip_alleles={"s1": "G"}, local_tree_handle=10.7), _p("G")),
    ]
    assert anc.VCFWriter(vcf, out).write(pairs) == 2

    calls = [line.split("\t")[7] for line in out.read_text(encoding="utf-8").splitlines()
             if not line.startswith("#")]
    assert "AA=A" in calls[0], f"row 1 got {calls[0]}"
    assert "AA=G" in calls[1], f"row 2 got {calls[1]}"


class TestRowLocator:
    """Keys that fall outside the template's variant axis resolve to no row."""

    def test_an_empty_axis_locates_nothing(self):
        locate = Writer._row_locator(
            np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int32), [], {})
        assert locate("1", 100) == -1

    def test_a_contig_without_rows_locates_nothing(self):
        """A contig declared in the header but absent from the records."""
        pos = np.array([100, 200], dtype=np.int64)
        contig = np.array([0, 0], dtype=np.int32)
        locate = Writer._row_locator(pos, contig, ["1", "2"], {"1": 0, "2": 1})
        assert locate("1", 200) == 1
        assert locate("2", 200) == -1

    def test_a_run_is_walked_back_to_its_first_row(self):
        """A canonical row inside a shared-position run still claims the run's first free row."""
        annotated = np.zeros(2, dtype=bool)
        rows = Writer._rows_for_site(
            annotated, np.array([100, 100]), np.array([0, 0]), 1,
            site_pair(100)[0])
        assert rows == [0]


class TestAlleleTupleTolerance:
    """A record is identified by which alleles it carries, not their order.

    Narrowing a shared-position run to rows whose allele tuple matched
    exactly dropped the posterior whenever the source and the template
    disagreed on bookkeeping: a swapped REF and ALT, a template ALT the site
    does not use, or the missing-data placeholder a tree sequence appends.
    """

    @staticmethod
    def _site(alleles):
        from ancestree.sites import Site

        return Site(chrom="1", pos=100, alleles=tuple(alleles),
                    tip_alleles={"a": alleles[0]})

    @pytest.mark.parametrize("template,site_alleles", [
        (("A", "G"), ("A", "G")),                 # identical
        (("G", "A"), ("A", "G")),                 # REF and ALT swapped
        (("A", "G", "C"), ("A", "G")),            # template carries a spare ALT
        (("A", "G"), ("A", "G", None)),           # tskit's missing-data allele
    ])
    def test_a_record_carrying_the_site_alleles_is_matched(self, template,
                                                           site_alleles):
        from ancestree.writers import Writer

        annotated = np.zeros(1, dtype=bool)
        rows = Writer._rows_for_site(annotated, np.array([100]), np.array([0]), 0,
                              self._site(site_alleles), alleles=[template])
        assert rows == [0], (
            f"template {template} did not match site {site_alleles}")

    def test_a_record_missing_an_allele_is_not_matched(self):
        """A site naming an allele the record lacks describes another variant."""
        from ancestree.writers import Writer

        annotated = np.zeros(1, dtype=bool)
        rows = Writer._rows_for_site(annotated, np.array([100]), np.array([0]), 0,
                              self._site(("A", "T")), alleles=[("A", "G")])
        assert rows == []


def test_re_annotation_does_not_keep_a_stale_posterior(tmp_path):
    """A second run must not leave the first run's posterior beside its call.

    ``store_posterior=False`` writes no ``AA_post``, so a template already
    carrying one from an earlier run would keep a distribution that disagrees
    with the ``AA`` written next to it.
    """
    import cyvcf2
    from ancestree.posterior import Posterior
    from ancestree.sites import Site

    sites = [
        Site(chrom=v.CHROM, pos=int(v.POS), alleles=(v.REF, v.ALT[0]),
             tip_alleles={})
        for v in cyvcf2.VCF(TEMPLATE) if v.ALT
    ][:40]
    assert sites, "template yielded no biallelic records"

    def posteriors(top):
        for site in sites:
            yield site, Posterior(
                alleles=("A", "C", "G", "T"),
                values=np.array([top, 1.0 - top, 0.0, 0.0]))

    first = str(tmp_path / "first.vcf.gz")
    second = str(tmp_path / "second.vcf.gz")
    anc.VCFWriter(TEMPLATE, first).write(posteriors(0.9))
    anc.VCFWriter(first, second).write(posteriors(0.6), store_posterior=False)

    carried = sum(1 for v in cyvcf2.VCF(second)
                  if v.INFO.get("AA_post") is not None)
    assert carried == 0, (
        f"{carried} record(s) kept a posterior from the earlier run")


def test_a_tree_sequence_with_no_matches_is_refused():
    """A .trees in which nothing matched reads as successfully annotated.

    Every site keeps its original ``ancestral_state``, so unlike an empty VCF
    the output is indistinguishable from a real annotation downstream.
    """
    import msprime

    from ancestree.posterior import Posterior
    from ancestree.sites import Site
    from ancestree.writers import TskitWriter

    ts = msprime.sim_ancestry(3, ploidy=1, sequence_length=10_000,
                              random_seed=4)
    ts = msprime.sim_mutations(ts, rate=1e-5, random_seed=4)
    offered = [
        (Site(chrom="nope", pos=10 ** 9 + i, alleles=("A", "C"),
              tip_alleles={}),
         Posterior(alleles=("A", "C", "G", "T"),
                   values=np.array([0.9, 0.1, 0.0, 0.0])))
        for i in range(10)
    ]
    with pytest.raises(ValueError, match="matched 0 of"):
        TskitWriter(ts, "unused.trees").write(iter(offered))


def test_local_tree_annotates_its_source_vcf(tmp_path):
    """A VCF source is annotated, so every posterior finds its record."""
    import ancestree as anc

    vcf = DEMO_VCF
    common = dict(mu=1.25e-8, rec_rate=1e-8, sequence_length=200_000.0,
                  n_ensemble=None, progress=False)
    scored = sum(1 for _ in anc.LocalTreeInference(vcf, **common).infer())
    written = anc.LocalTreeInference(vcf, **common).to_vcf(
        str(tmp_path / "annotated.vcf.gz"))
    assert written == scored, (
        f"{scored - written} of {scored} posteriors found no record of the "
        f"source VCF")


class TestTheConfidenceIsWrittenAtFullPrecision:
    """``AA_prob`` and ``AA_post`` agree within one record.

    The confidence was handed to cyvcf2 as a float, which renders at six
    significant digits, while the posterior beside it was written at
    seventeen, so the two disagreed within one record and a near-certain call
    read back as exactly 1.
    """

    @staticmethod
    def _template(tmp_path, n=6):
        path = tmp_path / "t.vcf"
        rows = "\n".join(f"1\t{100 * (i + 1)}\t.\tA\tC\t.\t.\t.\tGT\t0/1"
                         for i in range(n))
        path.write_text(
            "##fileformat=VCFv4.2\n"
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
            "##contig=<ID=1,length=100000>\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\n"
            + rows + "\n", encoding="utf-8")
        return str(path)

    @staticmethod
    def _pairs(n=6, top=0.9):
        rest = (1.0 - top) / 3.0
        return [
            (anc.Site(chrom="1", pos=100 * (i + 1), alleles=("A", "C"),
                     tip_alleles={"s1_h0": "A"}),
             Posterior(alleles=("A", "C", "G", "T"),
                       values=np.array([top, rest, rest, rest])))
            for i in range(n)
        ]

    def test_the_confidence_and_the_posterior_agree_in_one_record(self, tmp_path):
        out = str(tmp_path / "a.vcf")
        # A mid-range value whose seventh significant digit survives the
        # single-precision round trip, so the two fields differ measurably
        # when only one of them is written at full precision.
        anc.VCFWriter(self._template(tmp_path), out).write(
            self._pairs(top=0.7123456789))

        import cyvcf2

        for record in cyvcf2.VCF(out):
            prob = float(record.INFO.get("AA_prob"))
            raw = record.INFO.get("AA_post")
            post = ([float(v) for v in raw] if isinstance(raw, (tuple, list))
                    else [float(v) for v in str(raw).split(",")])
            # A VCF Float INFO field is single precision, so a near-certain
            # call still reads back as 1.0 whatever precision is written. What
            # the writer controls, and what was wrong, is the two fields
            # disagreeing within one record.
            assert prob == pytest.approx(max(post), abs=1e-12)


class TestThePosteriorMatrixIsOnlyAllocatedWhenItIsStored:
    """The ``(n_records, 4)`` posterior matrix was built either way.

    Both ``VCFWriter._write_streaming`` and ``ZarrWriter._annotate_store``
    allocated and filled it before consulting ``store_posterior``, so a caller
    asking only for ``AA`` and ``AA_prob`` paid four floats per template
    record for a posterior that was then dropped.
    """

    @staticmethod
    def _watch(monkeypatch):
        """Collect the ``post`` argument of every ``_place_posteriors`` call."""
        from ancestree.writers import Writer

        seen: list = []
        original = Writer._place_posteriors

        def spy(self, *args, **kwargs):
            seen.append(args[-1])
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Writer, "_place_posteriors", spy)
        return seen

    @staticmethod
    def site_pair(pos):
        return (
            anc.Site(chrom="1", pos=pos, alleles=("A", "C"),
                     tip_alleles={"s1_h0": "A"}),
            Posterior(alleles=("A", "C", "G", "T"),
                      values=np.array([0.9, 0.1, 0.0, 0.0])),
        )

    @pytest.mark.parametrize("store_posterior", [True, False])
    def test_the_vcf_writer_allocates_it_only_when_asked(
            self, tmp_path, monkeypatch, store_posterior):
        template = tmp_path / "t.vcf"
        template.write_text(
            "##fileformat=VCFv4.2\n##contig=<ID=1,length=1000>\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
            "1\t100\t.\tA\tC\t.\t.\t.\n"
            "1\t200\t.\tA\tC\t.\t.\t.\n", encoding="utf-8"
        )
        out = str(tmp_path / "out.vcf")
        seen = self._watch(monkeypatch)

        n = anc.VCFWriter(template, out).write(
            [self.site_pair(100), self.site_pair(200)],
            store_posterior=store_posterior)

        assert n == 2
        assert [p is not None for p in seen] == [store_posterior]

        import cyvcf2

        for record in cyvcf2.VCF(out):
            assert record.INFO.get("AA") == "A"
            assert float(record.INFO.get("AA_prob")) == pytest.approx(0.9)
            assert (record.INFO.get("AA_post") is not None) is store_posterior

    @pytest.mark.parametrize("store_posterior", [True, False])
    def test_the_zarr_writer_allocates_it_only_when_asked(
            self, tmp_path, monkeypatch, store_posterior):
        import zarr

        from tests._helpers import write_vcz

        path = str(tmp_path / "in.vcz")
        write_vcz(
            path, positions=[100, 200], contigs_per_variant=[0, 0],
            contig_ids=["1"], alleles=[["A", "C"], ["A", "C"]],
            sample_ids=["s1"], genotypes=np.zeros((2, 1, 2), dtype=np.int8),
        )
        out = str(tmp_path / "out.vcz")
        seen = self._watch(monkeypatch)

        n = anc.ZarrWriter(path, out).write(
            [self.site_pair(100), self.site_pair(200)],
            store_posterior=store_posterior)

        assert n == 2
        assert [p is not None for p in seen] == [store_posterior]

        root = zarr.open(out, mode="r")
        assert [str(a) for a in root["variant_AA"][:]] == ["A", "A"]
        assert ("variant_AA_post" in root) is store_posterior


class TestReAnnotatingAStoreClearsTheEarlierPosterior:
    """A second run without a posterior must not leave the first run's behind.

    ``Reader.grade`` prefers a stored posterior to the MAP call, so a stale
    ``variant_AA_post`` makes the second run's Brier score a score of the
    first run's probabilities.
    """

    def test_the_posterior_array_is_gone_after_a_no_posterior_rerun(
            self, small_ts, tmp_path):
        import zarr

        import ancestree as anc
        from ancestree.writers import ZARR_AA_POST_FIELD

        out = tmp_path / "a.vcz"
        inference = anc.Inference.from_arg(
            small_ts, anc.JC69(), mu=5e-8, progress=False)
        inference.to_zarr(out, store_posterior=True)
        assert ZARR_AA_POST_FIELD in zarr.open_group(str(out), mode="r")

        rerun = tmp_path / "b.vcz"
        anc.Inference.from_arg(
            small_ts, anc.JC69(), mu=5e-8, progress=False,
        ).to_zarr(rerun, input_zarr=out, store_posterior=False)
        root = zarr.open_group(str(rerun), mode="r")
        assert ZARR_AA_POST_FIELD not in root, (
            "the earlier run's posterior survived, so grade() would score "
            "this run's calls against it")
        assert anc.Reader(rerun).head(1)[0].posterior is None


class TestStagedFiles:
    """A failed rename or swap leaves neither a partial file nor a lost store."""

    def test_a_failed_rename_removes_the_staged_file(self, tmp_path):
        output = tmp_path / "out"
        output.mkdir()
        (output / "keep").write_text("keep", encoding="utf-8")
        with pytest.raises(OSError):
            with Writer._staged(str(output)) as staged:
                with open(staged, "w", encoding="utf-8") as fh:
                    fh.write("partial")
        assert staged_files(tmp_path) == []
        assert (output / "keep").read_text(encoding="utf-8") == "keep"

    def test_a_failed_block_keeps_the_destination(self, tmp_path):
        output = tmp_path / "out.vcf"
        output.write_text("keep", encoding="utf-8")
        with pytest.raises(RuntimeError):
            with Writer._staged(str(output)) as staged:
                with open(staged, "w", encoding="utf-8") as fh:
                    fh.write("partial")
                raise RuntimeError("mid-write")
        assert staged_files(tmp_path) == []
        assert output.read_text(encoding="utf-8") == "keep"

    def test_a_failed_swap_restores_the_original_store(self, tmp_path,
                                                       monkeypatch):
        dst = tmp_path / "store.vcz"
        dst.mkdir()
        (dst / "marker").write_text("original", encoding="utf-8")
        rename = os.rename

        def _rename(src, target):
            """Fail the rename of the staged store onto ``dst``."""
            if str(target) == str(dst) and not str(src).endswith(".old"):
                raise OSError("rename failed")
            rename(src, target)

        monkeypatch.setattr(os, "rename", _rename)
        with pytest.raises(OSError, match="rename failed"):
            with Writer._staged(str(dst)) as staged:
                os.mkdir(staged)
        assert (dst / "marker").read_text(encoding="utf-8") == "original"
        assert staged_files(tmp_path) == []

    def test_a_failed_zarr_write_keeps_the_old_store(self, tmp_path):
        """A write raising mid-stream leaves the store it would replace as it
        was, with nothing staged beside it."""
        import zarr

        template = tmp_path / "in.vcz"
        ZarrWriter(None, template).write([site_pair(100), site_pair(200)])
        out = tmp_path / "out.vcz"
        ZarrWriter(template, out).write([site_pair(100)])
        before = list(zarr.open(str(out), mode="r")["variant_AA"][:])

        def pairs():
            yield site_pair(200)
            raise RuntimeError("mid-stream")

        with pytest.raises(RuntimeError, match="mid-stream"):
            ZarrWriter(template, out).write(pairs())
        assert list(zarr.open(str(out), mode="r")["variant_AA"][:]) == before
        assert sorted(p.name for p in tmp_path.iterdir()) == ["in.vcz",
                                                               "out.vcz"]


class TestVCFWriter:
    """Rows the run does not score and failures during the second pass."""

    AA_HEADER = (
        '##INFO=<ID=AA,Number=1,Type=String,Description="x">',
        '##INFO=<ID=AA_prob,Number=1,Type=Float,Description="x">',
        '##INFO=<ID=AA_post,Number=4,Type=Float,Description="x">',
    )

    def test_an_unscored_row_loses_the_earlier_runs_fields(self, tmp_path, caplog):
        """A row that received no posterior carries no ``AA`` field from before."""
        import cyvcf2

        template = write_vcf(
            tmp_path / "t.vcf",
            [("1", 100, "A", "C", "AA=A;AA_prob=0.5;AA_post=1,0,0,0", ["0/1"]),
             ("1", 200, "A", "C", "AA=C;AA_prob=0.5;AA_post=0,1,0,0", ["0/1"])],
            extra_header=self.AA_HEADER)
        out = str(tmp_path / "out.vcf")
        with caplog.at_level("WARNING"):
            assert VCFWriter(template, out).write([]) == 0
        assert any("received no posteriors" in r.message for r in caplog.records)
        for record in cyvcf2.VCF(out):
            assert record.INFO.get("AA") is None
            assert record.INFO.get("AA_prob") is None
            assert record.INFO.get("AA_post") is None

    def test_a_failure_in_the_second_pass_leaves_no_partial_file(
            self, tmp_path, monkeypatch):
        template = write_vcf(tmp_path / "t.vcf",
                        [("1", 100, "A", "C", ".", ["0/1"])])
        out = tmp_path / "out.vcf"

        def _boom(value, vcf_type):
            raise RuntimeError("cannot coerce")

        monkeypatch.setattr(VCFWriter, "_coerce_info_value", staticmethod(_boom))
        with pytest.raises(RuntimeError, match="cannot coerce"):
            VCFWriter(template, out).write([site_pair(100)], info={"kappa": 2.0})
        assert not out.exists()
        assert staged_files(tmp_path) == []


class TestTskitWriter:
    """Handle-less collisions, an empty offer and a failed dump."""

    @pytest.mark.parametrize("chroms,remedy", [
        (("1", "2"), "Restrict the run to one contig"),
        (("1", "1"), "Supply posteriors carrying local_tree_handle"),
    ])
    def test_two_handle_less_posteriors_on_one_integer_are_refused(
            self, small_ts, tmp_path, chroms, remedy):
        pairs = [site_pair(100, chrom=chroms[0]), site_pair(100, chrom=chroms[1])]
        with pytest.raises(ValueError, match=remedy):
            TskitWriter(small_ts, tmp_path / "o.trees").write(pairs)

    def test_an_empty_offer_is_reported_and_written_unannotated(
            self, small_ts, tmp_path, caplog):
        import tskit

        out = tmp_path / "o.trees"
        with caplog.at_level("WARNING"):
            assert TskitWriter(small_ts, out).write([]) == 0
        assert any("received no posteriors" in r.message
                   and "input tree sequence" in r.message
                   for r in caplog.records)
        written = tskit.load(str(out))
        assert ([s.ancestral_state for s in written.sites()]
                == [s.ancestral_state for s in small_ts.sites()])

    def test_a_failed_dump_leaves_no_partial_file(
            self, small_ts, tmp_path, monkeypatch):
        import tskit

        def _dump(self, path, **kwargs):
            open(path, "wb").close()
            raise OSError("no space left on device")

        monkeypatch.setattr(tskit.TreeSequence, "dump", _dump)
        out = tmp_path / "o.trees"
        with pytest.raises(OSError, match="no space"):
            TskitWriter(small_ts, out).write([])
        assert not out.exists()
        assert staged_files(tmp_path) == []


class TestAnOutputOverAnInputIsRefused:
    """An output naming a file the run reads replaced it: the FASTA, TSV and
    tree-sequence writers wrote over the alignment, recombination map or ARG
    they were given, as ``--alignment x.fa --out x.fa`` did. The Newick,
    ``--base-composition`` FASTA, accessibility and mutation maps went
    unchecked, ``--out-trees`` was dumped over an input or another output, and
    the refusal came only after the fit or the tree building."""

    TREE = "((a:0.1,b:0.1):0.05,c:0.1,o:0.3);"
    HAPMAP = ("Chromosome\tPosition(bp)\tRate(cM/Mb)\tMap(cM)\n"
              "1\t0\t1.0\t0.0\n1\t50000\t0.0\t0.05\n")

    @pytest.fixture
    def files(self, tmp_path):
        """Copies of every input kind, by name."""
        paths = {"fa": tmp_path / "chr1.fa", "fa2": tmp_path / "chr2.fa",
                 "nwk": tmp_path / "tree.nwk", "map": tmp_path / "map.tsv",
                 "trees": tmp_path / "panel.trees",
                 "vcf": tmp_path / "panel.vcf.gz",
                 "tree_tsv": tmp_path / "tree.tsv", "ref": tmp_path / "ref.fa",
                 "bed": tmp_path / "acc.bed", "mut": tmp_path / "mu.bedgraph"}
        for path, contig in ((paths["fa"], "GACGTTAG"),
                             (paths["fa2"], "TTGCAGCA")):
            path.write_text("".join(f">{s}\n{contig}\n" for s in "abco"))
        paths["nwk"].write_text(self.TREE)
        paths["map"].write_text(self.HAPMAP)
        paths["tree_tsv"].write_text(self.TREE)
        paths["ref"].write_text(">1\n" + "ACGT" * 100 + "\n")
        paths["bed"].write_text("1\t0\t50000\n")
        paths["mut"].write_text("1\t0\t50000\t1e-8\n")
        shutil.copy(QUICKSTART_TREES, paths["trees"])
        shutil.copy(TEMPLATE, paths["vcf"])
        return {k: str(v) for k, v in paths.items()}

    @staticmethod
    def _refused(write, path, match="cannot write over its input"):
        """``write()`` raises and leaves ``path`` as it was."""
        with open(path, "rb") as f:
            before = f.read()
        with pytest.raises(ValueError, match=match):
            write()
        with open(path, "rb") as f:
            assert f.read() == before, f"{path} was modified"

    @pytest.mark.parametrize("argv, target", [
        (["fixed-tree", "--alignment", "{fa}", "--tree", "{nwk}",
          "--ingroup", "a,b", "--out", "{fa}"], "fa"),
        (["fixed-tree", "--alignment", "{fa}", "{fa2}", "--tree", "{nwk}",
          "--ingroup", "a,b", "--out", "x.tsv", "{fa2}"], "fa2"),
        (["arg", "--trees", "{trees}", "--mu", "1e-8", "--out", "{trees}"],
         "trees"),
        (["local-tree", "--vcf", "{vcf}", "--mu", "1e-8", "--no-ensemble",
          "--recombination-map", "{map}", "--out", "{map}"], "map"),
        (["local-tree", "--vcf", "{vcf}", "--mu", "1e-8", "--no-ensemble",
          "--out", "{vcf}"], "vcf"),
        (["fixed-tree", "--alignment", "{fa}", "--tree", "{tree_tsv}",
          "--ingroup", "a,b", "--out", "{tree_tsv}"], "tree_tsv"),
        (["arg", "--trees", "{trees}", "--mu", "1e-8",
          "--base-composition", "{ref}", "--out", "{ref}"], "ref"),
        (["local-tree", "--vcf", "{vcf}", "--mu", "1e-8", "--no-ensemble",
          "--accessibility", "{bed}", "--out", "x.tsv", "--out-trees",
          "{bed}"], "bed"),
        (["local-tree", "--vcf", "{vcf}", "--mu", "1e-8", "--no-ensemble",
          "--mutation-map", "{mut}", "--out", "x.tsv", "--out-trees",
          "{mut}"], "mut"),
        (["local-tree", "--vcf", "{vcf}", "--mu", "1e-8", "--no-ensemble",
          "--out", "x.tsv", "--out-trees", "{vcf}"], "vcf"),
    ], ids=["alignment", "second-alignment", "tree-sequence",
            "recombination-map", "vcf", "newick", "base-composition",
            "out-trees-over-accessibility", "out-trees-over-mutation-map",
            "out-trees-over-vcf"])
    def test_cli(self, files, argv, target, tmp_path, monkeypatch):
        from ancestree.cli import main

        monkeypatch.chdir(tmp_path)
        argv = [a.format(**files) for a in argv]
        self._refused(lambda: main(["--debug", *argv]), files[target])

    def test_api(self, files, tmp_path):
        tree = anc.FixedTree.from_newick(self.TREE)
        alignment = anc.FixedTreeInference(
            [files["fa"], files["fa2"]], tree=tree, ingroup_samples=["a", "b"],
            progress=False)
        self._refused(lambda: alignment.to_fasta(files["fa2"]), files["fa2"])
        arg = anc.ARGBasedInference(files["trees"], mu=1e-8, progress=False)
        self._refused(lambda: arg.to_arg(files["trees"]), files["trees"])
        local = anc.LocalTreeInference(
            files["vcf"], mu=1e-8, n_ensemble=None, progress=False,
            recombination_map=files["map"])
        self._refused(lambda: local.to_tsv(files["map"]), files["map"])
        self._refused(lambda: local.to_vcf(files["vcf"]), files["vcf"])

    @pytest.mark.parametrize("outs", [
        ["--out", "x.trees", "--out-trees", "x.trees"],
        ["--out", "x.tsv", "x.tsv"],
        ["--out", "x.tsv", "./x.tsv"],
        ["--out", "x.tsv", "link.tsv"],
    ], ids=["out-trees-and-out", "out-twice", "out-twice-spelled-apart",
            "out-through-a-symlink"])
    def test_two_outputs_on_one_path(self, files, outs, tmp_path,
                                     monkeypatch):
        """``x.tsv`` exists, and ``link.tsv`` is a symlink to it."""
        from ancestree.cli import main

        monkeypatch.chdir(tmp_path)
        (tmp_path / "x.tsv").write_text("kept\n")
        os.symlink("x.tsv", tmp_path / "link.tsv")
        argv = ["local-tree", "--vcf", files["vcf"], "--mu", "1e-8",
                "--no-ensemble", *outs]
        self._refused(lambda: main(["--debug", *argv]), "x.tsv",
                      match="cannot write over another output")
        assert not os.path.exists("x.trees")

    @pytest.fixture
    def unfittable(self, monkeypatch):
        """Make fitting the branch rates and building the local trees raise."""
        def refuse(*args, **kwargs):
            raise AssertionError("ran before the refusal")

        monkeypatch.setattr(anc.FixedTreeInference, "fit", refuse)
        monkeypatch.setattr(anc.LocalTreeInference, "point_tree_sequence",
                            refuse)

    @pytest.mark.parametrize("argv, target", [
        (["fixed-tree", "--vcf", "{vcf}", "--outgroups", "o0",
          "--n-target-sites", "50000",
          "--out", "{vcf}"], "vcf"),
        (["fixed-tree", "--alignment", "{fa}", "--outgroups", "o",
          "--template-vcf", "{vcf}", "--out", "{vcf}"], "vcf"),
        (["local-tree", "--vcf", "{vcf}", "--mu", "1e-8", "--no-ensemble",
          "--recombination-map", "{map}", "--out", "x.trees", "{map}"],
         "map"),
    ], ids=["fixed-tree-fit", "template-vcf", "local-tree-build"])
    def test_cli_refuses_before_the_fit(self, files, unfittable, argv,
                                        target, tmp_path, monkeypatch):
        from ancestree.cli import main

        monkeypatch.chdir(tmp_path)
        argv = [a.format(**files) for a in argv]
        self._refused(lambda: main(["--debug", *argv]), files[target])

    def test_api_refuses_before_the_fit(self, files, unfittable):
        fixed = anc.FixedTreeInference(
            files["vcf"], outgroup_samples=["o0"], n_target_sites=50000,
            progress=False)
        self._refused(lambda: fixed.to_vcf(files["vcf"]), files["vcf"])
        template = shutil.copy(files["vcf"], files["vcf"] + ".copy.vcf.gz")
        self._refused(lambda: fixed.to_vcf(template, input_vcf=template),
                      template)
        local = anc.LocalTreeInference(
            files["vcf"], mu=1e-8, n_ensemble=None, progress=False)
        self._refused(lambda: local.to_arg(files["vcf"]), files["vcf"])

    @pytest.mark.parametrize("suffix", [".trees", ".tsz"])
    def test_api_tree_sequence_inputs(self, files, unfittable, suffix):
        """A tree-sequence path given to the local-tree or fixed-tree mode,
        and a list of ARG draw paths, went unchecked, so ``to_arg`` or
        ``to_tsv`` replaced the input."""
        from ancestree._tskit_io import dump_tree_sequence, load_tree_sequence

        ts = load_tree_sequence(files["trees"])
        draws = [files["trees"].replace(".trees", f"_{i}{suffix}")
                 for i in range(2)]
        for draw in draws:
            dump_tree_sequence(ts, draw)
        local = anc.LocalTreeInference(
            draws[0], mu=1e-8, n_ensemble=None, progress=False)
        self._refused(lambda: local.to_arg(draws[0]), draws[0])
        fixed = anc.FixedTreeInference(
            draws[0], outgroup_samples=["o0"], n_target_sites=50000,
            progress=False)
        self._refused(lambda: fixed.to_tsv(draws[0]), draws[0])
        arg = anc.ARGBasedInference(draws, mu=1e-8, progress=False)
        self._refused(lambda: arg.to_arg(draws[1]), draws[1])


class TestAnUnwritableOutputIsRefusedBeforeTheFit:
    """An output in a missing or read-only directory failed only once the fit
    and the inference had run, after the earlier outputs were written."""

    @pytest.fixture
    def vcf(self, tmp_path, monkeypatch):
        """A panel VCF whose fit and local-tree building raise."""
        def refuse(*args, **kwargs):
            raise AssertionError("ran before the refusal")

        monkeypatch.setattr(anc.FixedTreeInference, "fit", refuse)
        monkeypatch.setattr(anc.LocalTreeInference, "point_tree_sequence",
                            refuse)
        return shutil.copy(TEMPLATE, tmp_path / "panel.vcf.gz")

    @pytest.fixture(params=["missing", "read-only"])
    def bad_dir(self, request, tmp_path):
        """A directory an output cannot be written into, and the error."""
        d = tmp_path / request.param
        if request.param == "missing":
            yield d, "does not exist"
            return
        if sys.platform == "win32":
            pytest.skip("Windows does not enforce directory permission bits")
        if os.geteuid() == 0:
            pytest.skip("root writes into a read-only directory")
        d.mkdir()
        d.chmod(0o500)
        yield d, "is not writable"
        d.chmod(0o700)

    def test_cli(self, vcf, bad_dir, tmp_path, monkeypatch):
        from ancestree.cli import main

        monkeypatch.chdir(tmp_path)
        d, match = bad_dir
        with pytest.raises(ValueError, match=match):
            main(["--debug", "local-tree", "--vcf", str(vcf), "--mu", "1e-8",
                  "--no-ensemble", "--out", "ok.tsv", str(d / "x.vcf")])
        assert not os.path.exists("ok.tsv")

    def test_api(self, vcf, bad_dir):
        d, match = bad_dir
        fixed = anc.FixedTreeInference(
            str(vcf), outgroup_samples=["o0"], n_target_sites=50000,
            progress=False)
        with pytest.raises(ValueError, match=match):
            fixed.to_tsv(str(d / "x.tsv"))
