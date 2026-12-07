"""Tests for :class:`VCFWriter`, :class:`ZarrWriter` and :class:`TskitWriter`,
and for the samples and files the inferences annotate or write from the sites.

Round-trip pattern: build a small site stream, manufacture matching
posteriors, write, and re-read the output (cyvcf2 / zarr / tskit) to confirm
``AA`` / ``AA_prob`` and ``site.ancestral_state`` / metadata land
where expected.
"""
from __future__ import annotations

from pathlib import Path

import msprime
import numpy as np
import pytest
import tskit

import ancestree as anc
from ancestree.local_tree_inference import LocalTreeInference
from ancestree.posterior import Posterior
from ancestree.readers import Reader
from ancestree.sites import Site
from ancestree.sources import TskitSource
from ancestree.trees import TskitLocalTree
from ancestree.writers import TskitWriter, VCFWriter
from tests._helpers import (CONTINUOUS_TREES, DEMO_TREES, QUICKSTART_TREES,
                              post, toy_sites)

#: The quickstart panel's ingroup and outgroup, leaving i4, i5 and o1 in neither.
ING = ["i0", "i1", "i2", "i3"]
OUT = ["o0"]


@pytest.fixture(scope="module")
def hap_ts():
    """Small haploid ARG used as the round-trip substrate."""
    ts = msprime.sim_ancestry(
        samples=6, ploidy=1,
        sequence_length=2e4, recombination_rate=1e-8,
        population_size=1e4, random_seed=7,
    )
    return msprime.sim_mutations(ts, rate=5e-8, random_seed=7)


def _fake_posteriors(sites: list[Site]) -> list[tuple[Site, Posterior]]:
    """Manufacture per-site posteriors over the site's own allele tuple.

    Sets a strong bias for the first allele of each site (0.85) so
    ``map_allele`` is unambiguous and easy to check.
    """
    pairs: list[tuple[Site, Posterior]] = []
    for site in sites:
        n = len(site.alleles)
        values = np.full(n, (1 - 0.85) / max(1, n - 1))
        values[0] = 0.85
        pairs.append((site, Posterior(alleles=tuple(site.alleles), values=values)))
    return pairs


class TestVCFWriter:
    """:class:`VCFWriter` should add AA + AA_prob to every matching record."""

    @pytest.fixture
    def in_vcf(self, hap_ts, tmp_path_factory):
        p = tmp_path_factory.mktemp("inv") / "in.vcf"
        with open(p, "w", encoding="utf-8") as f:
            hap_ts.write_vcf(f, contig_id="1")
        return p

    def test_writes_aa_and_aa_prob(self, in_vcf, hap_ts, tmp_path):
        import cyvcf2
        out_vcf = tmp_path / "out.vcf"
        sites = list(TskitSource(hap_ts))
        pairs = _fake_posteriors(sites)
        n = VCFWriter(in_vcf, out_vcf).write(pairs)
        assert n == len(sites)

        recovered = list(cyvcf2.VCF(str(out_vcf)))
        assert len(recovered) == len(sites)
        # The fixture puts 0.85 on each site's FIRST allele, so both the call
        # and its probability are known: a writer emitting REF everywhere, or
        # any allele in the alphabet, must fail here.
        for variant, site in zip(recovered, sites):
            assert variant.INFO.get("AA") == site.alleles[0], (
                variant.POS, variant.INFO.get("AA"), site.alleles)
            assert float(variant.INFO.get("AA_prob")) == pytest.approx(0.85)

    def test_unannotated_records_pass_through(self, in_vcf, hap_ts, tmp_path):
        """Sites missing from the posterior stream emit a record but no AA."""
        import cyvcf2

        out_vcf = tmp_path / "partial.vcf"
        sites = list(TskitSource(hap_ts))
        partial = _fake_posteriors(sites[:1])  # only first site
        n = VCFWriter(in_vcf, out_vcf).write(partial)
        assert n == 1

        recovered = list(cyvcf2.VCF(str(out_vcf)))
        assert len(recovered) == len(sites)
        first_aa = recovered[0].INFO.get("AA")
        assert first_aa is not None
        rest_aa = [v.INFO.get("AA") for v in recovered[1:]]
        assert all(a is None for a in rest_aa)

    def test_header_declares_aa_info_fields(self, in_vcf, tmp_path):
        out_vcf = tmp_path / "hdr.vcf"
        VCFWriter(in_vcf, out_vcf).write([])
        header_text = Path(out_vcf).read_text(encoding="utf-8")
        assert "ID=AA," in header_text
        assert "ID=AA_prob," in header_text

    def test_info_kwarg_adds_per_record_and_header(self, in_vcf, hap_ts, tmp_path):
        """info={'prior':'adaptive', 'model':'K2', 'kappa': 2.1} should land in header + each record."""
        import cyvcf2

        out_vcf = tmp_path / "with_info.vcf"
        sites = list(TskitSource(hap_ts))
        pairs = _fake_posteriors(sites)
        VCFWriter(in_vcf, out_vcf).write(
            pairs,
            info={"prior": "adaptive", "model": "K2", "kappa": 2.13},
        )

        header_text = Path(out_vcf).read_text(encoding="utf-8")
        assert "ID=AA_prior," in header_text
        assert "ID=AA_model," in header_text
        assert "ID=AA_kappa," in header_text
        # Float gets Type=Float. String gets Type=String.
        assert 'ID=AA_kappa,Number=1,Type=Float' in header_text
        assert 'ID=AA_prior,Number=1,Type=String' in header_text

        recovered = list(cyvcf2.VCF(str(out_vcf)))
        for v in recovered:
            assert v.INFO.get("AA_prior") == "adaptive"
            assert v.INFO.get("AA_model") == "K2"
            assert pytest.approx(v.INFO.get("AA_kappa"), rel=1e-4) == 2.13

    @pytest.mark.parametrize("value,expected", [
        (True, "Integer"),  # bool before int
        (5, "Integer"),
        (1.5, "Float"),
        ("x", "String"),
        ([1, 2], "String"),  # anything else stringifies
    ])
    def test_vcf_type_token(self, value, expected):
        assert VCFWriter._vcf_type_of(value) == expected

    def test_coerce_info_integer(self):
        assert VCFWriter._coerce_info_value("5", "Integer") == 5

    def test_coerce_info_float(self):
        assert VCFWriter._coerce_info_value("1.5", "Float") == 1.5

    def test_coerce_info_string(self):
        assert VCFWriter._coerce_info_value(5, "String") == "5"


class TestReservedInfoKeys:
    """``info`` keys must not collide with the writer's own INFO fields."""

    @pytest.mark.parametrize("key", ["prob", "post"])
    def test_reserved_key_raises(self, tmp_path, key):
        template = tmp_path / "in.vcf"
        template.write_text(
            "##fileformat=VCFv4.2\n"
            "##contig=<ID=1,length=1000>\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
            "1\t5\t.\tA\tT\t.\t.\t.\n", encoding="utf-8"
        )
        out = str(tmp_path / "out.vcf")
        site = Site(chrom="1", pos=5, alleles=("A", "T"), tip_alleles={})
        with pytest.raises(ValueError, match="reserved INFO field"):
            VCFWriter(str(template), out).write(
                iter([(site, post("A", 0.9))]), info={key: 3.5},
            )


class TestTheTemplateHeaderDefersToTheRun:
    """A template's ``AA`` declaration describes another source."""

    _HEADER = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=1,length=1000>\n"
        '##INFO=<ID=AA,Number=A,Type=Integer,Description="old AA">\n'
        '##INFO=<ID=DP,Number=1,Type=Integer,Description="Depth">\n'
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\n"
        "1\t5\t.\tA\tT\t.\tPASS\tAA=3;DP=10\tGT\t0|1\n"
        "1\t9\t.\tC\tG\t.\tPASS\tAA=2;DP=4\tGT\t1|1\n"
    )

    def _write(self, tmp_path, suffix, provenance):
        """Annotate site 5 of the template, leaving site 9 unscored."""
        template = tmp_path / "in.vcf"
        template.write_text(self._HEADER, encoding="utf-8")
        out = str(tmp_path / f"out{suffix}")
        site = Site(chrom="1", pos=5, alleles=("A", "T"), tip_alleles={})
        VCFWriter(str(template), out).write(
            iter([(site, post("A", 0.9))]), provenance=provenance,
            store_posterior=suffix != ".bcf")
        return out

    @pytest.mark.parametrize("suffix", [".vcf", ".vcf.gz", ".bcf"])
    def test_aa_is_declared_as_ancestree_s(self, tmp_path, suffix):
        """Regression: the template's ``AA`` line won over ancestree's, so the
        header kept its description and type, and an ``Integer`` declaration
        left the written call unreadable."""
        import cyvcf2

        out = self._write(tmp_path, suffix, {"version": "NEW"})
        vcf = cyvcf2.VCF(out)
        assert vcf.get_header_type("AA")["Description"] == (
            '"Inferred ancestral allele (ancestree)"')
        records = list(vcf)
        assert [r.INFO.get("AA") for r in records] == ["A", None]
        assert [r.INFO.get("DP") for r in records] == [10, 4]

    @pytest.mark.parametrize("suffix", [".vcf", ".vcf.gz", ".bcf"])
    @pytest.mark.parametrize("provenance", [None, {"version": "NEW"}])
    def test_a_run_storing_no_posterior_declares_no_aa_post(
            self, tmp_path, suffix, provenance):
        """Regression: a template's ``AA_post`` declaration survived a run with
        ``store_posterior=False``, which clears the values, so the header
        declared a field no record carried."""
        import cyvcf2

        template = tmp_path / "in.vcf"
        template.write_text(self._HEADER.replace(
            "##INFO=<ID=DP,",
            '##INFO=<ID=AA_post,Number=4,Type=Float,Description="old">\n'
            "##INFO=<ID=DP,").replace(
            ";DP=", ";AA_post=0.1,0.2,0.3,0.4;DP="), encoding="utf-8")
        out = str(tmp_path / f"out{suffix}")
        site = Site(chrom="1", pos=5, alleles=("A", "T"), tip_alleles={})
        VCFWriter(str(template), out).write(
            iter([(site, post("A", 0.9))]), provenance=provenance,
            store_posterior=False)
        vcf = cyvcf2.VCF(out)
        assert "ID=AA_post" not in vcf.raw_header
        assert [(r.INFO.get("AA"), r.INFO.get("AA_post"), r.INFO.get("DP"))
                for r in vcf] == [("A", None, 10), (None, None, 4)]


class TestForeignAAFieldsArePassedThrough:
    """A template's own ``AA_*`` ``INFO`` fields reach the output unchanged."""

    _HEADER = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=1,length=1000>\n"
        '##INFO=<ID=AA,Number=1,Type=String,Description="EPO ancestral allele">\n'
        '##INFO=<ID=AA_ENSEMBL,Number=1,Type=String,Description="Ensembl AA">\n'
        '##INFO=<ID=AA_CONF,Number=1,Type=Integer,Description="AA confidence">\n'
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\n"
        "1\t5\t.\tA\tT\t.\tPASS\tAA=a;AA_ENSEMBL=a;AA_CONF=1\tGT\t0|1\n"
        "1\t9\t.\tC\tG\t.\tPASS\tAA=g;AA_ENSEMBL=g;AA_CONF=0\tGT\t1|1\n"
    )

    @pytest.mark.parametrize("suffix", [".vcf", ".vcf.gz", ".bcf"])
    def test_foreign_aa_fields_survive_on_every_record(self, tmp_path, suffix):
        """Regression: every ``INFO`` key starting with ``AA_`` was deleted,
        annotated or not, so a 1000 Genomes-style template lost its
        ``AA_ENSEMBL`` and ``AA_CONF`` fields."""
        import cyvcf2

        template = tmp_path / "in.vcf"
        template.write_text(self._HEADER, encoding="utf-8")
        out = str(tmp_path / f"out{suffix}")
        site = Site(chrom="1", pos=5, alleles=("A", "T"), tip_alleles={})
        VCFWriter(str(template), out).write(
            iter([(site, post("A", 0.9))]), info={"model": "K2"},
            store_posterior=suffix != ".bcf")
        records = [(r.INFO.get("AA"), r.INFO.get("AA_ENSEMBL"),
                    r.INFO.get("AA_CONF"), r.INFO.get("AA_model"))
                   for r in cyvcf2.VCF(out)]
        assert records == [("A", "a", 1, "K2"), (None, "g", 0, None)]


class TestTheStoredVcfHeaderDeclaresTheRunsAA:
    """A template store's ``vcf_header`` declares ``AA`` as ancestree's."""

    @pytest.mark.parametrize("store_posterior", [True, False])
    def test_template_aa_lines_are_replaced(self, tmp_path, store_posterior):
        """Regression: a template header already declaring ``AA`` (here a
        third-party ``Integer`` field and a stale ``AA_post``) kept those
        lines and gained no ``AA_prob``, while the arrays held ancestree's
        values."""
        import zarr

        from ancestree.writers import AA_INFO_FIELDS, ZarrWriter
        from tests._helpers import write_vcz

        template = str(tmp_path / "in.vcz")
        write_vcz(template, positions=[5, 9], contigs_per_variant=[0, 0],
                  contig_ids=["1"], alleles=[["A", "T"], ["C", "G"]],
                  sample_ids=["s1"],
                  genotypes=np.zeros((2, 1, 2), dtype=np.int8))
        kept = ["##fileformat=VCFv4.2",
                '##INFO=<ID=DP,Number=1,Type=Integer,Description="Depth">',
                '##INFO=<ID=AA_prior,Number=1,Type=String,Description="x">']
        zarr.open(template, mode="r+").attrs["vcf_header"] = "\n".join(
            kept[:2]
            + ['##INFO=<ID=AA,Number=A,Type=Integer,Description="old AA">',
               '##INFO=<ID=AA_post,Number=4,Type=Float,Description="old">']
            + kept[2:] + ["#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO", ""])
        out = str(tmp_path / "out.vcz")
        site = Site(chrom="1", pos=5, alleles=("A", "T"), tip_alleles={})
        ZarrWriter(template, out).write(iter([(site, post("A", 0.9))]),
                                        store_posterior=store_posterior)

        declared = [
            f'##INFO=<ID={f},Number={s["Number"]},Type={s["Type"]},'
            f'Description="{s["Description"]}">'
            for f, s in AA_INFO_FIELDS.items()
            if store_posterior or f != "AA_post"]
        lines = zarr.open(out, mode="r").attrs["vcf_header"].split("\n")
        assert lines == kept + declared + [
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO", ""]


def test_a_missing_backend_names_the_writer_and_the_module(tmp_path):
    writer = VCFWriter(tmp_path / "in.vcf", tmp_path / "out.vcf")
    with pytest.raises(ImportError, match="VCFWriter requires ancestree_no_such"):
        writer._require_backend("ancestree_no_such_backend", "pip install x")


class TestTskitWriter:
    """:class:`TskitWriter` should set ``site.ancestral_state`` from MAP."""

    def test_ancestral_state_is_map_allele(self, hap_ts, tmp_path):
        out_ts = tmp_path / "annot.trees"
        sites = list(TskitSource(hap_ts))
        pairs = _fake_posteriors(sites)
        n = TskitWriter(hap_ts, out_ts).write(pairs)
        assert n == len(sites)

        import tskit
        new_ts = tskit.load(str(out_ts))
        expected_map = {int(site.pos): post.map_allele for site, post in pairs}
        for site in new_ts.sites():
            assert site.ancestral_state == expected_map[int(site.position)]

    def test_posterior_stored_in_metadata(self, hap_ts, tmp_path):
        out_ts = tmp_path / "with_meta.trees"
        sites = list(TskitSource(hap_ts))
        pairs = _fake_posteriors(sites)
        TskitWriter(hap_ts, out_ts).write(pairs, store_posterior=True)

        import tskit
        new_ts = tskit.load(str(out_ts))
        first = next(iter(new_ts.sites()))
        assert "ancestree" in first.metadata
        block = first.metadata["ancestree"]
        assert "map_allele" in block
        assert "max_prob" in block
        assert "posterior" in block
        assert pytest.approx(sum(block["posterior"].values()), rel=1e-6) == 1.0

    def test_store_posterior_false_omits_full_posterior(self, hap_ts, tmp_path):
        out_ts = tmp_path / "no_post.trees"
        sites = list(TskitSource(hap_ts))
        pairs = _fake_posteriors(sites)
        TskitWriter(hap_ts, out_ts).write(pairs, store_posterior=False)

        import tskit
        new_ts = tskit.load(str(out_ts))
        first = next(iter(new_ts.sites()))
        block = first.metadata["ancestree"]
        assert "posterior" not in block
        assert "map_allele" in block

    def test_unannotated_sites_keep_original(self, hap_ts, tmp_path):
        """Sites with no matching posterior keep their original ancestral_state."""
        out_ts = tmp_path / "partial.trees"
        sites = list(TskitSource(hap_ts))
        partial = _fake_posteriors(sites[:1])
        TskitWriter(hap_ts, out_ts).write(partial)

        import tskit
        new_ts = tskit.load(str(out_ts))
        original_states = {int(s.position): s.ancestral_state for s in hap_ts.sites()}
        first_pos = sites[0].pos
        for site in new_ts.sites():
            if int(site.position) == first_pos:
                # annotated → MAP allele (first allele in our fake construction)
                assert site.ancestral_state == sites[0].alleles[0]
            else:
                assert site.ancestral_state == original_states[int(site.position)]

    def test_accepts_path_input(self, hap_ts, tmp_path):
        """``input_ts`` may also be a path to a ``.trees`` file."""
        src_path = tmp_path / "src.trees"
        hap_ts.dump(str(src_path))
        out_path = tmp_path / "from_path.trees"
        pairs = _fake_posteriors(list(TskitSource(hap_ts)))
        n = TskitWriter(src_path, out_path).write(pairs)
        assert n == len(pairs)

    def test_info_kwarg_lands_in_metadata(self, hap_ts, tmp_path):
        """``info={...}`` should appear under ``metadata['ancestree']['inference']``."""
        out_ts = tmp_path / "with_info.trees"
        sites = list(TskitSource(hap_ts))
        pairs = _fake_posteriors(sites)
        TskitWriter(hap_ts, out_ts).write(
            pairs, info={"prior": "kingman", "model": "JC"},
        )

        import tskit
        new_ts = tskit.load(str(out_ts))
        first = next(iter(new_ts.sites()))
        assert first.metadata["ancestree"]["inference"] == {
            "prior": "kingman", "model": "JC",
        }


def _with_site_metadata(ts, metadata, schema=None):
    """``ts`` with every site carrying ``metadata`` under ``schema``."""
    tables = ts.dump_tables()
    if schema is not None:
        tables.sites.metadata_schema = tskit.MetadataSchema(schema)
    rows = [(s.position, s.ancestral_state) for s in ts.sites()]
    tables.sites.clear()
    for position, state in rows:
        tables.sites.add_row(position=position, ancestral_state=state,
                             metadata=metadata)
    return tables.tree_sequence()


class TestTskitWriterMetadata:
    """Site metadata of any shape is merged with the block or left intact."""

    def test_a_dict_is_copied(self):
        meta = {"k": 1}
        out = TskitWriter._metadata_dict(meta)
        assert out == meta and out is not meta

    @pytest.mark.parametrize("raw, parsed", [(b'{"k": 1}', {"k": 1}), (b"", {})])
    def test_json_object_bytes_are_parsed(self, raw, parsed):
        assert TskitWriter._metadata_dict(raw) == parsed

    @pytest.mark.parametrize("raw", [b"not json", b"[1, 2]", "text", None])
    def test_anything_else_is_not_a_dict(self, raw):
        assert TskitWriter._metadata_dict(raw) is None

    def test_non_json_metadata_is_kept_and_unannotated(
            self, hap_ts, tmp_path, caplog):
        """Raw bytes survive the write, with one warning. Coercing them to
        ``{}`` under a JSON schema erased every site's metadata."""
        ts = _with_site_metadata(hap_ts, b"\x01\x02raw")
        pairs = _fake_posteriors(list(TskitSource(ts)))[:1]
        out = tmp_path / "raw.trees"
        with caplog.at_level("WARNING"):
            assert TskitWriter(ts, out).write(pairs) == 1
        assert sum("not a JSON object" in r.message
                   for r in caplog.records) == 1
        new = tskit.load(str(out))
        assert new.table_metadata_schemas.site.schema is None
        assert {bytes(s.metadata) for s in new.sites()} == {b"\x01\x02raw"}
        assert new.site(0).ancestral_state == pairs[0][1].map_allele

    @pytest.mark.parametrize("schema", [
        {"codec": "struct", "type": "object",
         "properties": {"q": {"type": "number", "binaryFormat": "d"}},
         "required": ["q"], "additionalProperties": False},
        {"codec": "json", "type": "object",
         "properties": {"q": {"type": "number"}}, "required": ["q"],
         "additionalProperties": False},
    ], ids=["struct", "closed-json"])
    def test_a_schema_without_room_for_the_block_refuses_up_front(
            self, hap_ts, tmp_path, schema):
        """Refused at construction, before any posterior is drawn. The
        schema used to fail at the first ``add_row``, after inference."""
        ts = _with_site_metadata(hap_ts, {"q": 1.0}, schema)
        with pytest.raises(ValueError, match="cannot take an 'ancestree' key"):
            TskitWriter(ts, tmp_path / "o.trees")

    def test_an_open_schema_takes_the_block(self, hap_ts, tmp_path):
        schema = {"codec": "json", "type": "object",
                  "properties": {"q": {"type": "number"}}, "required": ["q"]}
        ts = _with_site_metadata(hap_ts, {"q": 1.0}, schema)
        pairs = _fake_posteriors(list(TskitSource(ts)))
        TskitWriter(ts, tmp_path / "o.trees").write(pairs)
        meta = tskit.load(str(tmp_path / "o.trees")).site(0).metadata
        assert meta["q"] == 1.0 and "ancestree" in meta


# -------------------------------------------------- min_confidence threshold


def _uniform_posteriors(sites: list[Site]) -> list[tuple[Site, Posterior]]:
    """Manufacture per-site posteriors that are exactly uniform.

    For any site with ``n`` alleles, every entry is ``1/n`` so
    ``max_prob = 1/n``, easy to position above or below an arbitrary
    confidence threshold.
    """
    pairs: list[tuple[Site, Posterior]] = []
    for site in sites:
        n = len(site.alleles)
        values = np.full(n, 1.0 / n)
        pairs.append((site, Posterior(alleles=tuple(site.alleles), values=values)))
    return pairs


def _two_site_continuous_ts():
    """Tiny 2-sample tree sequence with two sites whose float positions
    (``99.8``, ``100.2``) round to the same integer (``100``)."""
    import tskit

    tables = tskit.TableCollection(sequence_length=200.0)
    tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    root = tables.nodes.add_row(flags=0, time=1.0)
    tables.edges.add_row(left=0, right=200.0, parent=root, child=0)
    tables.edges.add_row(left=0, right=200.0, parent=root, child=1)
    s0 = tables.sites.add_row(position=99.8, ancestral_state="A")
    s1 = tables.sites.add_row(position=100.2, ancestral_state="A")
    tables.mutations.add_row(site=s0, node=0, derived_state="T")
    tables.mutations.add_row(site=s1, node=1, derived_state="G")
    tables.sort()
    return tables.tree_sequence()


def _one_site_tree_sequence(*, with_edges: bool) -> tskit.TreeSequence:
    """A two-sample tree sequence carrying one site at position 5."""
    tables = tskit.TableCollection(sequence_length=10.0)
    a = tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    b = tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    if with_edges:
        root = tables.nodes.add_row(flags=0, time=1.0)
        for child in (a, b):
            tables.edges.add_row(left=0, right=10.0, parent=root, child=child)
    site = tables.sites.add_row(position=5.0, ancestral_state="A")
    if with_edges:
        tables.mutations.add_row(site=site, node=a, derived_state="T")
    tables.sort()
    return tables.tree_sequence()


class TestTskitWriterAllMissingSite:
    """An isolated site has no non-missing genotype for ``map_mutations``."""

    def test_all_missing_site_does_not_abort_the_write(self, tmp_path):
        out = str(tmp_path / "out.trees")
        # No edges, so every sample is isolated and decodes to missing.
        input_ts = _one_site_tree_sequence(with_edges=False)
        site = Site(chrom="1", pos=5, alleles=("A", "T"), tip_alleles={})
        TskitWriter(input_ts, out).write(iter([(site, post("T", 0.95))]))
        written = tskit.load(out)
        assert written.site(0).ancestral_state == "T"
        assert written.num_mutations == 0


class TestBlankedTreesSiteReadsBackUncalled:
    """A sub-threshold ``.trees`` call must read back as uncalled, like VCF."""

    def test_sub_threshold_site_reads_back_as_none(self, tmp_path):
        out = str(tmp_path / "out.trees")
        input_ts = _one_site_tree_sequence(with_edges=True)
        site = Site(chrom="1", pos=5, alleles=("A", "T"), tip_alleles={})
        TskitWriter(input_ts, out, min_confidence=0.9).write(
            iter([(site, post("A", 0.4))])
        )
        annotation = Reader(out).head(1)[0]
        assert annotation.aa is None
        assert annotation.aa_prob == pytest.approx(0.4)

    def test_confident_site_still_reads_back_called(self, tmp_path):
        out = str(tmp_path / "out.trees")
        input_ts = _one_site_tree_sequence(with_edges=True)
        site = Site(chrom="1", pos=5, alleles=("A", "T"), tip_alleles={})
        TskitWriter(input_ts, out, min_confidence=0.5).write(
            iter([(site, post("A", 0.95))])
        )
        assert Reader(out).head(1)[0].aa == "A"


class TestTskitWriterPositionCollision:
    """Two sites sharing an integer position must not collapse to a
    single posterior (the writer keys on the exact float position)."""

    def test_distinct_float_positions_get_distinct_posteriors(self, tmp_path):
        import tskit

        ts = _two_site_continuous_ts()
        sites = list(TskitSource(ts))
        assert sites[0].pos == sites[1].pos == 100  # both round to 100
        assert sites[0].local_tree_handle != sites[1].local_tree_handle

        # Distinct MAP calls per site: 99.8 → T, 100.2 → G.
        p0 = Posterior(alleles=("A", "T"), values=np.array([0.1, 0.9]))
        p1 = Posterior(alleles=("A", "G"), values=np.array([0.1, 0.9]))
        out_ts = tmp_path / "collision.trees"
        n = TskitWriter(ts, out_ts).write([(sites[0], p0), (sites[1], p1)])
        assert n == 2

        new_ts = tskit.load(str(out_ts))
        by_pos = {s.position: s.ancestral_state for s in new_ts.sites()}
        assert by_pos[99.8] == "T"
        assert by_pos[100.2] == "G"


class TestVCFWriterStreamingParity:
    """The two-pass writer streams posteriors into template rows, keeping
    each multiallelic-split record that shares ``(CHROM, POS)`` on its own
    call."""

    def _write_multiallelic_vcf(self, path):
        # Two records at the same CHROM/POS (a multiallelic site split across
        # lines), plus two ordinary biallelic sites.
        lines = [
            "##fileformat=VCFv4.2",
            "##contig=<ID=1>",
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\ts1",
            "1\t10\t.\tA\tC\t.\tPASS\t.\tGT\t0\t1",
            "1\t20\t.\tG\tT\t.\tPASS\t.\tGT\t0\t1",
            "1\t20\t.\tG\tC\t.\tPASS\t.\tGT\t1\t0",
            "1\t30\t.\tT\tA\t.\tPASS\t.\tGT\t0\t1",
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _posteriors(self):
        return [
            (Site(chrom="1", pos=10, alleles=("A", "C"),
                  tip_alleles={"s0": "A", "s1": "C"}),
             Posterior(alleles=("A", "C"), values=np.array([0.9, 0.1]))),
            (Site(chrom="1", pos=20, alleles=("G", "T"),
                  tip_alleles={"s0": "G", "s1": "T"}),
             Posterior(alleles=("G", "T"), values=np.array([0.2, 0.8]))),
            (Site(chrom="1", pos=30, alleles=("T", "A"),
                  tip_alleles={"s0": "T", "s1": "A"}),
             Posterior(alleles=("T", "A"), values=np.array([0.7, 0.3]))),
        ]

    def test_a_split_record_takes_one_call_per_row(self, tmp_path):
        """One posterior claims one row of a split-multiallelic run.

        Broadcasting it across the run made the first site at a position stamp
        its allele onto every row there and discarded the sites behind it,
        which is what a VCF source yields for a split multiallelic: one Site
        per line. Downstream that flipped the derived count from k to n-k.
        """
        import cyvcf2

        in_vcf = tmp_path / "in.vcf"
        self._write_multiallelic_vcf(in_vcf)
        out_vcf = tmp_path / "out.vcf"
        # write() picks the streaming path for a file template.
        n = VCFWriter(in_vcf, out_vcf).write(self._posteriors())

        recovered = list(cyvcf2.VCF(str(out_vcf)))
        at_20 = [v for v in recovered if v.POS == 20]
        assert len(at_20) == 2, "expected both split records at POS 20"
        called = [v for v in at_20 if v.INFO.get("AA") is not None]
        assert len(called) == 1
        assert called[0].INFO.get("AA") == "T"
        # VCF stores AA_prob as a 4-byte Float, so compare at float32 tolerance.
        assert abs(float(called[0].INFO.get("AA_prob")) - 0.8) < 1e-6
        assert n == len(recovered) - 1

    def test_two_sites_at_one_position_keep_their_own_calls(self, tmp_path):
        import cyvcf2
        in_vcf = tmp_path / "in.vcf"
        self._write_multiallelic_vcf(in_vcf)
        out_vcf = tmp_path / "out.vcf"
        pairs = list(self._posteriors())
        pairs.insert(2, (
            Site(chrom="1", pos=20, alleles=("G", "C"),
                 tip_alleles={"s0": "C", "s1": "G"}),
            Posterior(alleles=("G", "C"), values=np.array([0.35, 0.65])),
        ))
        n = VCFWriter(in_vcf, out_vcf).write(pairs)

        recovered = list(cyvcf2.VCF(str(out_vcf)))
        at_20 = [v for v in recovered if v.POS == 20]
        assert [v.INFO.get("AA") for v in at_20] == ["T", "C"]
        assert n == len(recovered)


class TestVCFWriterContigAndWarning:
    """``ARGBasedInference.to_vcf`` writes the inference's own ``chrom``, and
    the writer refuses a run in which nothing matched."""

    def test_to_vcf_uses_inference_chrom(self, hap_ts, tmp_path):
        import cyvcf2
        from ancestree import ARGBasedInference, JC69

        inf = ARGBasedInference(hap_ts, JC69(), mu=5e-8, chrom="chr20", progress=False)
        out_vcf = tmp_path / "auto.vcf"
        n = inf.to_vcf(out_vcf)
        assert n > 0
        recovered = list(cyvcf2.VCF(str(out_vcf)))
        assert recovered, "expected records in the auto-written VCF"
        assert all(v.CHROM == "chr20" for v in recovered)
        annotated = [v for v in recovered if v.INFO.get("AA") is not None]
        assert len(annotated) == n

    def test_writer_refuses_when_nothing_matches(self, hap_ts, tmp_path):
        """A wholly unannotated output must fail, not exit 0.

        A contig-label mismatch otherwise yields a complete, correctly-headed
        VCF carrying no AA at all, which is indistinguishable from success to
        a Snakemake DAG or any ``set -e`` pipeline.
        """
        # Template on contig "1". Posteriors carry a non-matching chrom.
        template = tmp_path / "tmpl.vcf"
        with open(template, "w", encoding="utf-8") as f:
            hap_ts.write_vcf(f, contig_id="1")
        sites = [
            Site(chrom="nomatch", pos=s.pos, alleles=s.alleles,
                 tip_alleles=s.tip_alleles)
            for s in TskitSource(hap_ts)
        ]
        pairs = _fake_posteriors(sites)
        out_vcf = tmp_path / "out.vcf"
        with pytest.raises(ValueError, match="matched 0 of"):
            VCFWriter(template, out_vcf).write(pairs)
        # The destination must not be left holding the unannotated output.
        assert not out_vcf.exists()


class TestMinConfidence:
    """``min_confidence=`` blanks the MAP call when ``max_prob`` is below the threshold."""

    @pytest.fixture
    def in_vcf(self, hap_ts, tmp_path_factory):
        p = tmp_path_factory.mktemp("inv_thresh") / "in.vcf"
        with open(p, "w", encoding="utf-8") as f:
            hap_ts.write_vcf(f, contig_id="1")
        return p

    def test_vcf_writes_dot_when_below_threshold(self, in_vcf, hap_ts, tmp_path):
        """Uniform posterior over ≥2 alleles → ``max_prob ≤ 0.5`` → ``AA=.``."""
        import cyvcf2

        out_vcf = tmp_path / "low_conf.vcf"
        sites = list(TskitSource(hap_ts))
        pairs = _uniform_posteriors(sites)
        n = VCFWriter(in_vcf, out_vcf, min_confidence=0.95).write(pairs)
        assert n == len(sites)

        recovered = list(cyvcf2.VCF(str(out_vcf)))
        # Every annotated record should carry the unknown sentinel.
        for variant in recovered:
            assert variant.INFO.get("AA") == "."
            # AA_prob still reflects the (sub-threshold) max probability.
            assert 0.0 <= float(variant.INFO.get("AA_prob")) <= 1.0

    def test_vcf_writes_map_when_above_threshold(self, in_vcf, hap_ts, tmp_path):
        """Strongly biased posterior (0.85) → above threshold → MAP allele emitted."""
        import cyvcf2

        out_vcf = tmp_path / "high_conf.vcf"
        sites = list(TskitSource(hap_ts))
        pairs = _fake_posteriors(sites)  # 0.85 mass on first allele
        VCFWriter(in_vcf, out_vcf, min_confidence=0.5).write(pairs)

        recovered = list(cyvcf2.VCF(str(out_vcf)))
        for variant in recovered:
            aa = variant.INFO.get("AA")
            assert aa in {"A", "C", "G", "T"}
            assert aa != "."

    def test_tskit_keeps_the_input_state_below_threshold(self, hap_ts, tmp_path):
        """A uniform posterior keeps the input ancestral state, a base every
        haplotype decodes against, and flags the site as not confident."""
        out_ts = tmp_path / "low_conf.trees"
        sites = list(TskitSource(hap_ts))
        pairs = _uniform_posteriors(sites)
        n = TskitWriter(hap_ts, out_ts, min_confidence=0.95).write(pairs)
        assert n == len(sites)

        import tskit
        new_ts = tskit.load(str(out_ts))
        for site, before in zip(new_ts.sites(), hap_ts.sites()):
            assert site.ancestral_state == before.ancestral_state
            assert site.metadata["ancestree"]["confident"] is False
            assert "posterior" in site.metadata["ancestree"]
        assert all(a.aa is None for a in anc.Reader(out_ts).annotations())

    def test_tskit_writes_map_when_above_threshold(self, hap_ts, tmp_path):
        """Strongly biased posterior → MAP allele lands in ``ancestral_state``."""
        out_ts = tmp_path / "high_conf.trees"
        sites = list(TskitSource(hap_ts))
        pairs = _fake_posteriors(sites)
        TskitWriter(hap_ts, out_ts, min_confidence=0.5).write(pairs)

        import tskit
        new_ts = tskit.load(str(out_ts))
        expected_map = {int(site.pos): post.map_allele for site, post in pairs}
        for site in new_ts.sites():
            assert site.ancestral_state == expected_map[int(site.position)]
            assert site.ancestral_state != ""


class TestTskitRepolarisation:
    """Re-polarising a site must not change what its samples carry."""

    @staticmethod
    def _alleles(ts):
        """Per-site tuples of the allele each sample carries."""
        return [tuple(v.alleles[g] for g in v.genotypes) for v in ts.variants()]

    def test_genotypes_survive(self, hap_ts, tmp_path):
        """Every sample decodes to the same allele after annotation."""
        import tskit
        from ancestree.posterior import Posterior

        sites = list(TskitSource(hap_ts))
        # Call the allele no sample carries at the root, forcing every site to flip.
        pairs = [
            (site, Posterior(alleles=("A", "C", "G", "T"),
                             values=_flipped_values(site)))
            for site in sites
        ]
        out = tmp_path / "flipped.trees"
        TskitWriter(hap_ts, out).write(pairs)
        annotated = tskit.load(str(out))
        assert self._alleles(annotated) == self._alleles(hap_ts)

    def test_polymorphism_is_not_lost(self, hap_ts, tmp_path):
        """A flip must not collapse a segregating site to a single allele."""
        import tskit
        from ancestree.posterior import Posterior

        sites = list(TskitSource(hap_ts))
        pairs = [
            (site, Posterior(alleles=("A", "C", "G", "T"),
                             values=_flipped_values(site)))
            for site in sites
        ]
        out = tmp_path / "flipped.trees"
        TskitWriter(hap_ts, out).write(pairs)
        annotated = tskit.load(str(out))
        for before, after in zip(self._alleles(hap_ts), self._alleles(annotated)):
            assert len(set(after)) == len(set(before))

    def test_ancestral_state_is_the_map_allele(self, hap_ts, tmp_path):
        """The flip still lands in ``ancestral_state``."""
        import tskit
        from ancestree.posterior import Posterior

        sites = list(TskitSource(hap_ts))
        pairs = [
            (site, Posterior(alleles=("A", "C", "G", "T"),
                             values=_flipped_values(site)))
            for site in sites
        ]
        out = tmp_path / "flipped.trees"
        TskitWriter(hap_ts, out).write(pairs)
        annotated = tskit.load(str(out))
        for site in annotated.sites():
            assert site.ancestral_state == site.metadata["ancestree"]["map_allele"]


def _flipped_values(site):
    """A posterior peaked on an allele other than the site's first."""
    import numpy as np

    observed = [a for a in site.alleles if a in ("A", "C", "G", "T")]
    target = next(a for a in ("A", "C", "G", "T") if a in observed[1:]) \
        if len(observed) > 1 else observed[0]
    values = np.full(4, 0.01)
    values["ACGT".index(target)] = 0.97
    return values / values.sum()


class TestFullPosteriorInEveryFormat:
    """Every output format carries the whole posterior, not just the MAP."""

    @staticmethod
    def _written(inference, path):
        """Annotate ``path`` in the format its suffix implies."""
        {".gz": inference.to_vcf, ".vcz": inference.to_zarr,
         ".trees": inference.to_arg}[path.suffix](path)
        return path

    def test_formats_agree_on_the_posterior(self, small_ts, tmp_path):
        """The per-state probabilities round-trip identically from all three."""
        import ancestree as anc

        inference = anc.Inference.from_arg(small_ts, anc.JC69(), mu=5e-8, progress=False)
        heads = [
            anc.Reader(self._written(inference, tmp_path / f"a{suffix}")).head(3)
            for suffix in (".vcf.gz", ".vcz", ".trees")
        ]
        for records in zip(*heads):
            assert all(r.posterior is not None for r in records)
            for state in anc.STATES:
                probs = [r.posterior[state] for r in records]
                assert max(probs) - min(probs) < 1e-6

    def test_vcf_declares_the_field(self, small_ts, tmp_path):
        """``AA_post`` is declared in the header with one value per state."""
        import cyvcf2

        import ancestree as anc

        inference = anc.Inference.from_arg(small_ts, anc.JC69(), mu=5e-8, progress=False)
        out = self._written(inference, tmp_path / "a.vcf.gz")
        field = cyvcf2.VCF(str(out)).get_header_type("AA_post")
        assert field["Number"] == str(len(anc.STATES))
        assert field["Type"] == "Float"

    def test_posterior_sums_to_one(self, small_ts, tmp_path):
        """What a VCF stores is a distribution, not just the MAP mass."""
        import ancestree as anc

        inference = anc.Inference.from_arg(small_ts, anc.JC69(), mu=5e-8, progress=False)
        out = self._written(inference, tmp_path / "a.vcf.gz")
        for record in anc.Reader(out).head(5):
            assert abs(sum(record.posterior.values()) - 1.0) < 1e-4
            assert record.posterior[record.aa] == max(record.posterior.values())


class TestStorePosteriorSymmetry:
    """``store_posterior`` behaves the same across all three output formats."""

    @staticmethod
    def _write(inference, path, store_posterior):
        """Annotate ``path`` in the format its suffix implies."""
        {".gz": inference.to_vcf, ".vcz": inference.to_zarr,
         ".trees": inference.to_arg}[path.suffix](
            path, store_posterior=store_posterior)
        return path

    @pytest.mark.parametrize("suffix", [".vcf.gz", ".vcz", ".trees"])
    @pytest.mark.parametrize("store", [True, False])
    def test_flag_is_honoured(self, small_ts, tmp_path, suffix, store):
        """The posterior is present exactly when the flag asks for it."""
        import ancestree as anc

        inference = anc.Inference.from_arg(small_ts, anc.JC69(), mu=5e-8, progress=False)
        out = self._write(inference, tmp_path / f"a{suffix}", store)
        first = anc.Reader(out).head(1)[0]
        assert (first.posterior is not None) is store
        # The call itself survives either way.
        assert first.aa is not None and first.aa_prob is not None

    @pytest.mark.parametrize("suffix", [".vcf.gz", ".vcz", ".trees"])
    def test_the_call_does_not_depend_on_the_flag(self, small_ts, tmp_path,
                                                  suffix):
        """Every call and its probability match across the two flag settings.

        Protects against a writer that fabricates ``AA_prob`` when the
        posterior matrix is absent: presence assertions alone pass while the
        stored value is a constant.
        """
        import ancestree as anc

        def calls(store):
            inference = anc.Inference.from_arg(
                small_ts, anc.JC69(), mu=5e-8, progress=False)
            out = self._write(
                inference, tmp_path / f"{'on' if store else 'off'}{suffix}",
                store)
            return [(a.pos, a.aa, a.aa_prob)
                    for a in anc.Reader(out).annotations()]

        on, off = calls(True), calls(False)
        assert len(on) == len(off) and on
        assert [(p, a) for p, a, _ in on] == [(p, a) for p, a, _ in off]
        for (_, _, p_on), (_, _, p_off) in zip(on, off):
            assert p_on == pytest.approx(p_off, rel=1e-6)

    def test_vcf_header_follows_the_flag(self, small_ts, tmp_path):
        """``AA_post`` is declared only when it is written."""
        import gzip

        import ancestree as anc

        inference = anc.Inference.from_arg(small_ts, anc.JC69(), mu=5e-8, progress=False)
        for store in (True, False):
            out = self._write(inference, tmp_path / f"h{store}.vcf.gz", store)
            declared = any(
                line.startswith("##INFO=<ID=AA_post")
                for line in gzip.open(out, "rt", encoding="utf-8")
            )
            assert declared is store


class TestSubThresholdSitesKeepTheirGenotypes:
    """Blanking a site's ancestral state must not change what its samples carry."""

    @staticmethod
    def _alleles(ts):
        """Per-site tuples of the allele each sample carries."""
        return [tuple(v.alleles[g] for g in v.genotypes) for v in ts.variants()]

    def test_genotypes_survive_blanking(self, hap_ts, tmp_path):
        """Every sample decodes as before, though the site is marked uncalled.

        ``ancestral_state`` is allele 0, so blanking it without re-deriving the
        mutations left every sample that carried the ancestral allele decoding
        as the empty allele instead.
        """
        import tskit
        import ancestree as anc

        out = tmp_path / "blank.trees"
        anc.Inference.from_arg(hap_ts, anc.JC69(), mu=5e-8, progress=False).to_arg(
            out, min_confidence=1.1,  # above 1, so every site falls short
        )
        annotated = tskit.load(str(out))
        assert self._alleles(annotated) == self._alleles(hap_ts)

    def test_a_site_below_threshold_keeps_a_base(self, hap_ts, tmp_path):
        """No site is left with an empty ancestral state, which a downstream
        reader such as sfsutils takes as no allele and drops."""
        import tskit
        import ancestree as anc

        out = tmp_path / "blank.trees"
        anc.Inference.from_arg(hap_ts, anc.JC69(), mu=5e-8, progress=False).to_arg(
            out, min_confidence=1.1,
        )
        annotated = tskit.load(str(out))
        assert all(site.ancestral_state in "ACGT" and site.ancestral_state
                   for site in annotated.sites())
        assert not any(site.metadata["ancestree"]["confident"]
                       for site in annotated.sites())


def _unrepresentable_site_ts() -> tskit.TreeSequence:
    """Three-sample tree sequence ``((a, c), b)`` with a readable site and an all-indel one.

    Position 2 carries ``T`` in ``a`` and ``c``, which coalesce first, and
    ``A`` in ``b``, so ``T`` is the MAP root state without a tie. Position 6
    carries ``AT`` / ``ATT``, so no allele there maps to a model state.
    """
    tables = tskit.TableCollection(sequence_length=10.0)
    a = tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    b = tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    c = tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    ac = tables.nodes.add_row(flags=0, time=0.5)
    root = tables.nodes.add_row(flags=0, time=1.0)
    for child in (a, c):
        tables.edges.add_row(left=0, right=10.0, parent=ac, child=child)
    for child in (ac, b):
        tables.edges.add_row(left=0, right=10.0, parent=root, child=child)
    readable = tables.sites.add_row(position=2.0, ancestral_state="A")
    tables.mutations.add_row(site=readable, node=ac, derived_state="T")
    opaque = tables.sites.add_row(position=6.0, ancestral_state="AT")
    tables.mutations.add_row(site=opaque, node=a, derived_state="ATT")
    tables.sort()
    return tables.tree_sequence()


class TestSiteWithNoReadableAlleleIsNotCalled:
    """A site whose every allele is outside A/C/G/T must read back uncalled.

    Every tip there is marginalised, so the posterior is the prior, the
    four-way tie broke to ``"A"`` on ``argmax``, and each writer committed
    that ``"A"`` at 0.25 confidence at a site no sample carried ``A`` at.
    """

    @pytest.fixture
    def annotations(self, tmp_path, request):
        import ancestree as anc

        inference = anc.Inference.from_arg(
            _unrepresentable_site_ts(), anc.JC69(), mu=1e-8, progress=False)
        out = tmp_path / f"a{request.param}"
        {".gz": inference.to_vcf, ".vcz": inference.to_zarr,
         ".trees": inference.to_arg}[out.suffix](out)
        return {r.pos: r for r in Reader(out).head(5)}

    @pytest.mark.parametrize(
        "annotations", [".vcf.gz", ".vcz", ".trees"], indirect=True)
    def test_the_opaque_site_carries_no_allele_call(self, annotations):
        assert annotations[6].aa is None

    @pytest.mark.parametrize(
        "annotations", [".vcf.gz", ".vcz", ".trees"], indirect=True)
    def test_the_readable_site_is_still_called(self, annotations):
        assert annotations[2].aa == "T"

    def test_the_trees_output_keeps_no_fabricated_ancestral_state(self, tmp_path):
        """tskit's own ``ancestral_state`` field, not just what the reader shows."""
        import ancestree as anc

        out = tmp_path / "a.trees"
        anc.Inference.from_arg(
            _unrepresentable_site_ts(), anc.JC69(), mu=1e-8, progress=False,
        ).to_arg(out)
        sites = list(tskit.load(str(out)).sites())
        assert [s.ancestral_state for s in sites] == ["T", "AT"]
        assert sites[1].metadata["ancestree"]["confident"] is False


class TestRestrictSamples:
    """An annotated file keeps every sample unless ``restrict_samples`` is set.
    An output written from the sites holds the samples the inference used."""

    @staticmethod
    def _inference(**kw):
        return anc.Inference.from_arg(
            tskit.load(QUICKSTART_TREES), mu=5e-8, progress=False,
            **{"ingroup_samples": ING, "outgroup_samples": OUT, **kw})

    @pytest.mark.parametrize("restrict", [False, True])
    def test_vcf_from_the_sites_holds_the_panel(self, tmp_path, restrict):
        import cyvcf2
        out = str(tmp_path / "out.vcf")
        self._inference().to_vcf(out, restrict_samples=restrict)
        assert cyvcf2.VCF(out).samples == ING + OUT

    @pytest.mark.parametrize("restrict, n", [(False, 8), (True, 5)])
    def test_arg(self, tmp_path, restrict, n):
        out = tmp_path / "out.trees"
        self._inference().to_arg(out, restrict_samples=restrict)
        assert tskit.load(out).num_samples == n

    def test_zarr_keeps_the_genotypes_of_the_kept_columns(self, tmp_path):
        import zarr

        full, sub = str(tmp_path / "full.vcz"), str(tmp_path / "sub.vcz")
        self._inference(ingroup_samples=None, outgroup_samples=None).to_zarr(full)
        self._inference().to_zarr(sub, input_zarr=full, restrict_samples=True)
        a, b = zarr.open(full, mode="r"), zarr.open(sub, mode="r")
        names = [str(s) for s in a["sample_id"][:]]
        keep = [names.index(s) for s in ING + OUT]
        assert [str(s) for s in b["sample_id"][:]] == ING + OUT
        np.testing.assert_array_equal(
            b["call_genotype"][:], a["call_genotype"][:][:, keep])
        assert len(a["sample_id"][:]) == 8


def test_an_explicit_partial_sample_map_names_the_columns(tmp_path):
    import cyvcf2
    ts = tskit.load(QUICKSTART_TREES)
    smap = {s: n for s, n in TskitLocalTree.default_sample_map(ts).items()
            if s in ING + OUT}
    inf = anc.Inference.from_arg(ts, mu=5e-8, sample_map=smap,
                                 ingroup_samples=ING,
                                 outgroup_samples=OUT, progress=False)
    out = str(tmp_path / "out.vcf")
    inf.to_vcf(out)
    assert cyvcf2.VCF(out).samples == ING + OUT


def test_a_relabelled_local_tree_run_refuses_to_annotate_its_input(tmp_path):
    """The renamed sites would match no record of the input, while the
    input's own contig name renames nothing."""
    from tests._helpers import DEMO_VCF

    inference = LocalTreeInference(DEMO_VCF, mu=5e-8, rec_rate=1e-8,
                                   chrom="chrX", progress=False)
    with pytest.raises(ValueError, match="renames the sites of contig"):
        inference.to_vcf(str(tmp_path / "out.vcf"))
    same = LocalTreeInference(DEMO_VCF, mu=5e-8, rec_rate=1e-8, chrom="chr1",
                              sequence_length=2e5, chunk_size=None,
                              n_ensemble=None, progress=False)
    res = list(same.infer())
    assert same.to_vcf(str(tmp_path / "same.vcf"), posteriors=res) == len(res)


def test_a_relabel_keeps_the_contig_length_of_a_single_contig(tmp_path):
    import bio2zarr.vcf as bio2zarr_vcf

    ts = tskit.load(QUICKSTART_TREES)
    vcf, store = str(tmp_path / "in.vcf"), str(tmp_path / "in.vcz")
    with open(vcf, "w", encoding="utf-8") as fh:
        ts.write_vcf(fh, position_transform="legacy",
                     individual_names=ING + ["i4", "i5"] + OUT + ["o1"])
    bio2zarr_vcf.convert([vcf], store, show_progress=False)
    inference = LocalTreeInference(store, mu=5e-8, rec_rate=1e-8, chrom="X",
                                   sequence_length=ts.sequence_length,
                                   chunk_size=None, n_ensemble=None,
                                   progress=False)
    out = str(tmp_path / "out.vcf")
    inference.to_vcf(out)
    assert "##contig=<ID=X,length=50000>" in open(out, encoding="utf-8").read()


def _fasta_lengths(path) -> dict[str, int]:
    """Each FASTA record's sequence length, by record name."""
    records = open(path, encoding="utf-8").read().split(">")[1:]
    return {r.split("\n")[0]: len("".join(r.split("\n")[1:])) for r in records}


def _quickstart_vcf(path, contigs: str) -> str:
    """The quickstart panel as a VCF whose header declares ``contigs``."""
    ts = tskit.load(QUICKSTART_TREES)
    with open(path, "w", encoding="utf-8") as fh:
        ts.write_vcf(fh, position_transform="legacy",
                     individual_names=ING + ["i4", "i5"] + OUT + ["o1"])
    text = open(path, encoding="utf-8").read()
    open(path, "w", encoding="utf-8").write(
        text.replace("##contig=<ID=1,length=50000>", contigs))
    return str(path)


def test_a_filtered_source_writes_its_contigs_over_their_declared_lengths(
        tmp_path):
    """A PolymorphicSiteFilter reports the lengths of the source it wraps, so
    the FASTA record runs past the last site to the declared end."""
    vcf = _quickstart_vcf(tmp_path / "in.vcf", "##contig=<ID=1,length=60000>")
    source = anc.PolymorphicSiteFilter(samples=ING)(anc.CyVCF2Source(vcf))
    inference = anc.FixedTreeInference(
        source, anc.JC69(), ingroup_samples=ING, outgroup_samples=OUT,
        fit_required=False, progress=False)
    out = str(tmp_path / "out.fa")
    inference.to_fasta(out)
    assert _fasta_lengths(out) == {"1": 60000}
    local = LocalTreeInference(source, mu=5e-8, rec_rate=1e-8,
                               ingroup_samples=ING, outgroup_samples=OUT,
                               chunk_size=None, n_ensemble=None,
                               progress=False)
    local.to_fasta(out)
    assert _fasta_lengths(out) == {"1": 60000}


def test_a_relabel_keeps_the_length_of_the_contig_of_its_sites(tmp_path):
    """With further contigs declared, the relabelled record takes the length
    of the contig holding the sites."""
    vcf = _quickstart_vcf(
        tmp_path / "in.vcf",
        "##contig=<ID=1,length=60000>\n##contig=<ID=2,length=70000>")
    inference = LocalTreeInference(vcf, mu=5e-8, rec_rate=1e-8, chrom="X",
                                   chunk_size=None, n_ensemble=None,
                                   progress=False)
    out = str(tmp_path / "out.fa")
    inference.to_fasta(out)
    assert _fasta_lengths(out) == {"X": 60000}


def test_a_relabel_refuses_a_source_spanning_several_contigs():
    """Every site would land on one contig, positions repeating."""
    from tests._helpers import toy_chunked_inference, toy_sites

    first, names = toy_sites(range(0, 1000, 20), chrom="1")
    second, _ = toy_sites(range(0, 1000, 20), chrom="2")
    inference = toy_chunked_inference(first + second, names,
                                      n_ensemble=None, chrom="X")
    with pytest.raises(ValueError, match="on one contig"):
        list(inference.infer())


class TestALocalTreeRunOnATreeSequence:
    """Local trees inferred from a tree sequence's genotypes hold the panel."""

    @staticmethod
    def _inference():
        return LocalTreeInference(tskit.load(QUICKSTART_TREES), mu=5e-8,
                                  ingroup_samples=ING, outgroup_samples=OUT,
                                  progress=False)

    def test_arg(self, tmp_path):
        out = tmp_path / "out.trees"
        self._inference().to_arg(out)
        assert tskit.load(out).num_samples == 5

    def test_vcf(self, tmp_path):
        import cyvcf2
        out = str(tmp_path / "out.vcf")
        self._inference().to_vcf(out)
        assert cyvcf2.VCF(out).samples == ING + OUT


def test_unnamed_samples_are_written_under_their_node_ids(tmp_path):
    """Samples of unnamed individuals are named by node id, so each is its own
    column under the name the sample lists use."""
    import cyvcf2

    ts = msprime.sim_ancestry(4, sequence_length=1e4, population_size=1e4,
                              random_seed=1)
    ts = msprime.sim_mutations(ts, rate=1e-7, model=msprime.JC69(),
                               random_seed=2)
    inf = anc.Inference.from_arg(ts, mu=5e-8, progress=False,
                                 ingroup_samples=["0", "1", "2", "3"],
                                 outgroup_samples=["6", "7"])
    out = str(tmp_path / "out.vcf")
    inf.to_vcf(out)
    assert cyvcf2.VCF(out).samples == ["0", "1", "2", "3", "6", "7"]


@pytest.mark.parametrize("suffix, magic", [
    (".vcf.bgz", b"\x1f\x8b"), (".BCF", b"BCF"), (".vcf", b"##fileformat"),
])
def test_the_output_format_follows_the_suffix(tmp_path, suffix, magic):
    import gzip

    out = tmp_path / f"out{suffix}"
    TestRestrictSamples._inference().to_vcf(str(out), store_posterior=False)
    head = out.read_bytes()
    if suffix == ".BCF":
        head = gzip.decompress(head)
    assert head.startswith(magic)


def _remote_inference(path):
    """A local-tree inference over toy sites read from a remote ``path``."""
    from ancestree.sites import SiteSource, _path_format

    sites, names = toy_sites(range(20, 1000, 20))

    class Remote(SiteSource):
        format = _path_format(path)
        _path = path

        def samples(self):
            return names

        def __iter__(self):
            return iter(sites)

    return LocalTreeInference(Remote(), mu=5e-8, rec_rate=1e-8, window=200,
                              block_size=50, sequence_length=1000.0,
                              chunk_size=None, n_ensemble=None, progress=False)


def test_a_restricted_arg_keeps_its_sample_names(tmp_path):
    """Samples named after their node ids keep those names in a restricted
    ``.trees`` output, matching the provenance and the VCF columns."""
    ts = msprime.sim_ancestry(8, ploidy=1, sequence_length=1e4,
                              population_size=1e4, random_seed=1)
    ts = msprime.sim_mutations(ts, rate=1e-7, model=msprime.JC69(),
                               random_seed=2)
    inf = anc.Inference.from_arg(ts, mu=5e-8, progress=False,
                                 ingroup_samples=["0", "1", "2", "3"],
                                 outgroup_samples=["6", "7"])
    out = tmp_path / "out.trees"
    inf.to_arg(out, restrict_samples=True)
    names = TskitLocalTree.default_sample_map(tskit.load(out))
    assert list(names) == ["0", "1", "2", "3", "6", "7"]


def test_a_restricted_arg_keeps_the_haplotype_names_of_a_split_individual(
        tmp_path):
    """A diploid of which one haplotype is kept read back under the bare
    individual name, which the run's own sample lists do not match."""
    inf = anc.Inference.from_arg(DEMO_TREES, mu=5e-8, progress=False,
                                 ingroup_samples=["i0", "i1_h0"],
                                 outgroup_samples=["o1_h1"])
    out = tmp_path / "out.trees"
    inf.to_arg(out, restrict_samples=True)
    names = TskitLocalTree.default_sample_map(tskit.load(out))
    assert list(names) == ["i0_h0", "i0_h1", "i1_h0", "o1_h1"]
    anc.Inference.from_arg(str(out), mu=5e-8, ingroup_samples=["i0", "i1_h0"],
                           outgroup_samples=["o1_h1"])


def test_a_store_without_a_suffix_is_a_store(tmp_path):
    import bio2zarr.vcf as bio2zarr_vcf

    from ancestree.sources import VcfZarrSource
    from tests._helpers import DEMO_VCF

    store = str(tmp_path / "panel_store")
    bio2zarr_vcf.convert([DEMO_VCF], store, show_progress=False)
    inf = LocalTreeInference(VcfZarrSource(store), mu=5e-8, rec_rate=1e-8,
                             sequence_length=2e5, chunk_size=None,
                             n_ensemble=None, progress=False)
    assert (inf._input_source.path, inf._input_source.format) == (store, "vcz")


@pytest.mark.parametrize("chunk_size", [None, 25_000])
def test_a_store_to_a_vcf_is_written_from_the_sites(tmp_path, chunk_size):
    """Every site is a record, under the relabelled contig. A template
    exported from the panel's trees lost the records of sites monomorphic
    within the panel, whose alleles the trees no longer carry."""
    import cyvcf2

    from tests._helpers import ts_to_vcz

    ts = msprime.sim_ancestry(6, ploidy=1, sequence_length=5e4,
                              population_size=1e4, recombination_rate=1e-8,
                              random_seed=2)
    ts = msprime.sim_mutations(ts, rate=1e-7, model=msprime.JC69(),
                               random_seed=2)
    store = str(tmp_path / "snps.vcz")
    ts_to_vcz(ts, store)
    inf = LocalTreeInference(store, mu=1.25e-8, rec_rate=1e-8,
                             sequence_length=ts.sequence_length,
                             ingroup_samples=["n0", "n1", "n2"],
                             outgroup_samples=["n3"], chrom="chrX",
                             chunk_size=chunk_size, n_ensemble=None,
                             progress=False)
    res = list(inf.infer())
    panel = {"n0", "n1", "n2", "n3"}
    assert any(len({s.tip_alleles[n] for n in panel}) == 1 for s, _ in res)
    out = str(tmp_path / "out.vcf")
    assert inf.to_vcf(out, posteriors=res) == len(res) == ts.num_sites
    records = list(cyvcf2.VCF(out))
    assert cyvcf2.VCF(out).samples == ["n0", "n1", "n2", "n3"]
    assert {r.CHROM for r in records} == {"chrX"}
    assert all(r.INFO.get("AA") is not None for r in records)


def test_a_remote_store_is_written_from_the_sites(tmp_path):
    """A store named by URL cannot be copied, so the store is written from
    the sites."""
    inf = _remote_inference("https://host/demo.vcz?raw=true")
    assert inf._output_template(None, "vcz", "out.vcz", False)[0] is None


@pytest.mark.parametrize("out, annotated", [("out.vcf", True),
                                            ("out.vcz", False)])
def test_a_remote_vcf_is_annotated_only_as_a_vcf(tmp_path, out, annotated):
    """cyvcf2 reads a remote VCF, so a VCF output annotates it. Any other
    output is written from the sites, as for a local VCF."""
    url = "https://host/demo.vcf.gz?raw=true"
    inf = _remote_inference(url)
    template, _ = inf._output_template(None, out[-3:], out, False)
    assert (template == url) is annotated
    if not annotated:
        assert inf.to_zarr(str(tmp_path / out)) == len(list(inf.infer()))


def test_a_restricted_site_is_written_to_its_own_record(tmp_path):
    """Restriction keeps the record's alleles, so a SNP whose ALT only a
    dropped sample carries is not mistaken for an indel at its position."""
    import cyvcf2

    template = tmp_path / "t.vcf"
    template.write_text(
        "##fileformat=VCFv4.2\n##contig=<ID=chr1>\n"
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb\n"
        "chr1\t5\tindel\tC\tCT\t.\tPASS\t.\tGT\t0\t0\n"
        "chr1\t5\tsnp\tC\tA\t.\tPASS\t.\tGT\t0\t1\n", encoding="utf-8")
    site = Site(chrom="chr1", pos=5, alleles=("C", "A"),
                tip_alleles={"a": "C", "b": "A"})._restricted_to({"a"})
    out = str(tmp_path / "out.vcf")
    assert VCFWriter(str(template), out).write([(site, post("C", 0.9))]) == 1
    calls = {r.ID: r.INFO.get("AA") for r in cyvcf2.VCF(out)}
    assert calls == {"indel": None, "snp": "C"}


class TestWritingFromTheSites:
    """An output without a file to annotate is written from the sites."""

    PANEL = frozenset({"i0", "i1", "o1"})

    @staticmethod
    def _sites():
        from ancestree.sources import CyVCF2Source
        from tests._helpers import DEMO_VCF

        return list(CyVCF2Source(DEMO_VCF))[:300]

    @staticmethod
    def _writer(suffix):
        from ancestree.writers import ZarrWriter

        return ZarrWriter if suffix == ".vcz" else VCFWriter

    @pytest.mark.parametrize("suffix", [".vcf.gz", ".bcf", ".vcz"])
    def test_reading_the_output_gives_back_the_sites(self, tmp_path, suffix,
                                                     monkeypatch):
        """Over two contigs, several store chunks, missing tips and unphased
        calls."""
        from dataclasses import replace

        from ancestree.sites import _named
        from ancestree.sources import CyVCF2Source, VcfZarrSource
        from ancestree.writers import ZarrWriter

        monkeypatch.setattr(ZarrWriter, "_CHUNK", 7)
        sites = []
        for k, site in enumerate(self._sites()):
            tips = {n: a for n, a in site.tip_alleles.items()
                    if _named(n, self.PANEL)}
            unphased = frozenset()
            if k % 5 == 0:
                tips["i0_h1"] = None
            if k % 3 == 0 and tips["i1_h0"] == tips["i1_h1"]:
                unphased = frozenset({"i1"})
            sites.append(replace(site, chrom="chr1" if k < 150 else "chr2",
                                 tip_alleles=tips, unphased=unphased))
        out = str(tmp_path / f"out{suffix}")
        self._writer(suffix)(None, out).write(
            _fake_posteriors(sites), store_posterior=suffix != ".bcf")
        source = (VcfZarrSource if suffix == ".vcz" else CyVCF2Source)(out)
        assert list(source) == sites
        assert source.samples() == list(sites[0].tip_alleles)

    def test_the_annotations_match_those_of_an_annotated_file(self, tmp_path):
        """Both strategies write the same record for a site."""
        import cyvcf2

        from tests._helpers import DEMO_VCF

        pairs = _fake_posteriors(self._sites())
        annotated, written = str(tmp_path / "a.vcf"), str(tmp_path / "w.vcf")
        VCFWriter(DEMO_VCF, annotated, samples=self.PANEL).write(pairs)
        VCFWriter(None, written, samples=self.PANEL).write(pairs)

        def records(path):
            import cyvcf2
            return [(r.CHROM, r.POS, r.REF, r.ALT, r.genotypes,
                     r.INFO.get("AA"), r.INFO.get("AA_prob"),
                     r.INFO.get("AA_post"))
                    for r in cyvcf2.VCF(path) if r.INFO.get("AA") is not None]

        assert cyvcf2.VCF(annotated).samples == cyvcf2.VCF(written).samples
        assert records(annotated) == records(written)

    def test_the_phase_of_each_call_survives_a_conversion(self, tmp_path):
        """A phased call keeps its phase beside an unphased one at the same
        site. One flag per site wrote every call there unphased."""
        import bio2zarr.vcf as bio2zarr_vcf
        import zarr

        from ancestree.sites import SiteTable
        from ancestree.sources import CyVCF2Source, VcfZarrSource
        from ancestree.writers import ZarrWriter

        vcf = tmp_path / "in.vcf"
        vcf.write_text(
            "##fileformat=VCFv4.2\n##contig=<ID=1>\n"
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb\n"
            "1\t5\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\t1/1\n"
            "1\t9\t.\tA\tG\t.\tPASS\t.\tGT\t1|0\t./.\n", encoding="utf-8")
        store = str(tmp_path / "in.vcz")
        bio2zarr_vcf.convert([str(vcf)], store, show_progress=False)
        for sites in (list(CyVCF2Source(str(vcf))), list(VcfZarrSource(store))):
            assert [s.unphased for s in sites] == [frozenset({"b"})] * 2
            assert sites[0].unphased is sites[1].unphased
            table = SiteTable.from_sites(sites)
            assert list(table[0:2]) == sites
            assert len(table._unphased_sets) == 1
        written = str(tmp_path / "out.vcf")
        VCFWriter(None, written).write(
            _fake_posteriors(list(VcfZarrSource(store))))
        records = [line.split("\t")[9:] for line in open(written, encoding="utf-8")
                   if not line.startswith("#")]
        assert records == [["0|1", "1/1\n"], ["1|0", "./.\n"]]
        converted = str(tmp_path / "out.vcz")
        ZarrWriter(None, converted).write(
            _fake_posteriors(list(CyVCF2Source(str(vcf)))))
        phased = zarr.open(converted, mode="r")["call_genotype_phased"][:]
        assert phased.tolist() == [[True, False], [True, False]]

    @pytest.mark.parametrize("suffix", [".vcf", ".vcz"])
    def test_the_missing_allele_of_a_tree_sequence_is_dropped(self, tmp_path,
                                                             suffix):
        """tskit appends None for missing data. Keeping it in the record's
        alleles crashed the write."""
        from ancestree.sources import CyVCF2Source, VcfZarrSource

        site = Site(chrom="1", pos=3, alleles=("A", "G", None),
                    tip_alleles={"a": "G", "b": None})
        pair = (site, Posterior(tuple(anc.STATES), np.array([.7, .1, .1, .1])))
        out = str(tmp_path / f"out{suffix}")
        self._writer(suffix)(None, out).write([pair])
        source = (VcfZarrSource if suffix == ".vcz" else CyVCF2Source)(out)
        back = next(iter(source))
        assert back.alleles == ("A", "G")
        assert back.tip_alleles == {"a": "G", "b": None}

    @pytest.mark.parametrize("suffix", [".vcf", ".vcz"])
    def test_an_empty_stream_keeps_its_sample_columns(self, tmp_path, suffix):
        import cyvcf2
        import zarr

        out = str(tmp_path / f"out{suffix}")
        self._writer(suffix)(None, out, samples=["a_h0", "a_h1", "b"]).write([])
        if suffix == ".vcf":
            assert cyvcf2.VCF(out).samples == ["a", "b"]
        else:
            assert list(zarr.open(out, mode="r")["sample_id"][:]) == ["a", "b"]

    def test_a_contig_length_is_stored_only_when_every_contig_has_one(
            self, tmp_path):
        import zarr

        from ancestree.writers import ZarrWriter

        sites = [Site(chrom=c, pos=5, alleles=("A",), tip_alleles={"a": "A"})
                 for c in ("chr1", "chr2")]
        lengths = {"chr1": 2000}
        vcf, vcz = str(tmp_path / "out.vcf"), str(tmp_path / "out.vcz")
        VCFWriter(None, vcf, contig_lengths=lengths).write(
            _fake_posteriors(sites))
        ZarrWriter(None, vcz, contig_lengths=lengths).write(
            _fake_posteriors(sites))
        header = open(vcf, encoding="utf-8").read()
        assert "##contig=<ID=chr1,length=2000>" in header
        assert "##contig=<ID=chr2>" in header
        assert "contig_length" not in zarr.open(vcz, mode="r")

    @pytest.mark.parametrize("suffix", [".vcf", ".vcz"])
    def test_a_haploid_beside_a_diploid_is_padded(self, tmp_path, suffix):
        import zarr

        site = Site(chrom="1", pos=3, alleles=("A", "G"),
                    tip_alleles={"a_h0": "G", "a_h1": None, "b": "A"})
        out = str(tmp_path / f"out{suffix}")
        self._writer(suffix)(None, out).write(_fake_posteriors([site]))
        if suffix == ".vcf":
            record = [line for line in open(out, encoding="utf-8") if not line.startswith("#")]
            assert record[0].rstrip("\n").split("\t")[9:] == ["1|.", "0"]
        else:
            root = zarr.open(out, mode="r")
            assert root["call_genotype"][:].tolist() == [[[1, -1], [0, -2]]]
            assert root["call_genotype_mask"][:].tolist() == [
                [[False, True], [False, True]]]

    @pytest.mark.parametrize("suffix", [".vcf", ".vcz"])
    def test_a_site_before_position_one_is_refused(self, tmp_path, suffix):
        site = Site(chrom="1", pos=0, alleles=("A",), tip_alleles={"a": "A"})
        with pytest.raises(ValueError, match="before position 1"):
            self._writer(suffix)(None, str(tmp_path / f"out{suffix}")).write(
                _fake_posteriors([site]))

    @pytest.mark.parametrize("suffix", [".vcf", ".vcz"])
    def test_a_site_with_an_empty_contig_name_is_refused(self, tmp_path, suffix):
        """An empty contig name was written as is, as a CHROM the VCF format
        does not allow and a store contig with no name."""
        site = Site(chrom="", pos=3, alleles=("A", "G"), tip_alleles={"a": "A"})
        with pytest.raises(ValueError, match="empty contig name"):
            self._writer(suffix)(None, str(tmp_path / f"out{suffix}")).write(
                _fake_posteriors([site]))

    @pytest.mark.parametrize("suffix", [".vcf", ".vcz"])
    def test_a_site_without_alleles_has_reference_dot(self, tmp_path, suffix):
        """Both writers agree, and vcztools reads the store."""
        import subprocess

        site = Site(chrom="1", pos=3, alleles=("",), tip_alleles={"a": None})
        pair = (site, Posterior(tuple(anc.STATES), np.full(4, 0.25)))
        out = str(tmp_path / f"out{suffix}")
        self._writer(suffix)(None, out).write([pair])
        if suffix == ".vcz":
            result = subprocess.run(["vcztools", "view", "-H", out],
                                    capture_output=True, text=True, encoding="utf-8")
            assert result.returncode == 0, result.stderr
            out = str(tmp_path / "exported.vcf")
            with open(out, "w", encoding="utf-8") as fh:
                fh.write(result.stdout)
        record = [line for line in open(out, encoding="utf-8") if not line.startswith("#")]
        assert record[0].split("\t")[3] == "."

    @pytest.mark.parametrize("mode", ["arg", "local_tree", "fixed_tree"])
    def test_a_tree_sequence_declares_its_contig_length(self, tmp_path, mode):
        import zarr

        if mode == "arg":
            inference = TestRestrictSamples._inference()
        elif mode == "local_tree":
            inference = TestALocalTreeRunOnATreeSequence._inference()
        else:
            inference = anc.FixedTreeInference(
                QUICKSTART_TREES, anc.JC69(), ingroup_samples=ING,
                outgroup_samples=OUT, fit_required=False, progress=False)
        vcf, vcz = str(tmp_path / "out.vcf"), str(tmp_path / "out.vcz")
        inference.to_vcf(vcf)
        inference.to_zarr(vcz)
        assert "##contig=<ID=1,length=50000>" in open(vcf, encoding="utf-8").read()
        assert zarr.open(vcz, mode="r")["contig_length"][:].tolist() == [50000]

    @pytest.mark.parametrize("fmt", ["vcf", "vcz"])
    def test_an_input_declares_its_contig_lengths(self, tmp_path, fmt):
        """A store written from a VCF, or a VCF from a store, keeps the lengths
        the input declares."""
        import bio2zarr.vcf as bio2zarr_vcf
        import zarr

        ts = tskit.load(QUICKSTART_TREES)
        vcf = str(tmp_path / "in.vcf")
        with open(vcf, "w", encoding="utf-8") as fh:
            ts.write_vcf(fh, position_transform="legacy",
                         individual_names=ING + ["i4", "i5"] + OUT + ["o1"])
        source = vcf
        if fmt == "vcz":
            source = str(tmp_path / "in.vcz")
            bio2zarr_vcf.convert([vcf], source, show_progress=False)
        inference = anc.FixedTreeInference(
            source, anc.JC69(), ingroup_samples=ING, outgroup_samples=OUT,
            fit_required=False, progress=False)
        if fmt == "vcf":
            out = str(tmp_path / "out.vcz")
            inference.to_zarr(out)
            assert zarr.open(out, mode="r")["contig_length"][:].tolist() == [50000]
        else:
            out = str(tmp_path / "out.vcf")
            inference.to_vcf(out)
            assert "##contig=<ID=1,length=50000>" in open(out, encoding="utf-8").read()

    def test_the_store_fields_match_bio2zarr(self, tmp_path, monkeypatch):
        """Over several chunks, the fixed fields and the region index equal
        those bio2zarr writes for the VCF of the same sites."""
        import bio2zarr.vcf as bio2zarr_vcf
        import zarr

        from ancestree.writers import ZarrWriter

        monkeypatch.setattr(ZarrWriter, "_CHUNK", 7)
        pairs = _fake_posteriors(self._sites()[:60])
        vcf, ours = str(tmp_path / "w.vcf"), str(tmp_path / "w.vcz")
        VCFWriter(None, vcf).write(pairs)
        ZarrWriter(None, ours).write(pairs)
        theirs = str(tmp_path / "b.vcz")
        bio2zarr_vcf.convert([vcf], theirs, variants_chunk_size=7,
                             show_progress=False)
        a, b = zarr.open(ours, mode="r"), zarr.open(theirs, mode="r")
        for name in ("region_index", "variant_filter", "filter_id",
                     "variant_id", "variant_id_mask", "variant_length",
                     "variant_position", "variant_contig", "contig_id"):
            np.testing.assert_array_equal(a[name][:], b[name][:], err_msg=name)
        assert a["variant_quality"][:].tobytes() == b["variant_quality"][:].tobytes()
        assert a.attrs["vcf_zarr_version"] == b.attrs["vcf_zarr_version"]
        assert a.metadata.zarr_format == b.metadata.zarr_format
        fields = [line.split("\t") for line in open(vcf, encoding="utf-8")
                  if not line.startswith("#")]
        assert {(f[2], f[5], f[6]) for f in fields} == {(".", ".", "PASS")}

    def test_a_region_query_returns_its_sites(self, tmp_path, monkeypatch):
        import subprocess
        from dataclasses import replace

        from ancestree.writers import ZarrWriter

        monkeypatch.setattr(ZarrWriter, "_CHUNK", 7)
        sites = [replace(s, chrom="chr1" if k < 40 else "chr2")
                 for k, s in enumerate(self._sites()[:60])]
        out = str(tmp_path / "w.vcz")
        ZarrWriter(None, out).write(_fake_posteriors(sites))
        # Chunk 35..41 holds the switch from chr1 to chr2 at site 40.
        lo, hi = sites[40].pos, sites[52].pos
        result = subprocess.run(
            ["vcztools", "view", "-H", "-r", f"chr2:{lo}-{hi}", out],
            capture_output=True, text=True, encoding="utf-8")
        assert result.returncode == 0, result.stderr
        assert [int(line.split("\t")[1])
                for line in result.stdout.splitlines()] == [
            s.pos for s in sites[40:53]]

    def test_the_genotypes_are_appended_a_chunk_at_a_time(self, tmp_path,
                                                          monkeypatch):
        from ancestree.writers import ZarrWriter

        monkeypatch.setattr(ZarrWriter, "_CHUNK", 7)
        blocks = []
        stack = np.stack

        def spy(arrays, *args, **kwargs):
            blocks.append(len(arrays))
            return stack(arrays, *args, **kwargs)

        monkeypatch.setattr(np, "stack", spy)
        ZarrWriter(None, str(tmp_path / "w.vcz")).write(
            _fake_posteriors(self._sites()[:30]))
        assert blocks == [7, 7, 7, 7, 2]

    @pytest.mark.parametrize("suffix", [".vcf", ".vcz"])
    def test_a_panel_numbered_from_one_invents_no_haplotype(self, tmp_path,
                                                            suffix):
        """An individual's haplotypes fill its slots in panel order and are
        renumbered from ``_h0``, as
        :meth:`TskitLocalTree.sample_map_from_individuals` numbers them.
        Reading the suffix as the slot instead left slot 0 of a 1-based panel
        unfilled, so every individual gained a missing haplotype, and a lone
        ``B_h7`` widened the row to eight slots, seven of them invented."""
        from ancestree.sources import CyVCF2Source, VcfZarrSource

        site = Site(chrom="1", pos=3, alleles=("A", "G"),
                    tip_alleles={"A_h1": "A", "A_h2": "G",
                                 "B_h1": "A", "B_h2": "A"})
        out = str(tmp_path / f"out{suffix}")
        self._writer(suffix)(None, out).write(_fake_posteriors([site]))
        source = (VcfZarrSource if suffix == ".vcz" else CyVCF2Source)(out)
        assert next(iter(source)).tip_alleles == {
            "A_h0": "A", "A_h1": "G", "B_h0": "A", "B_h1": "A"}

    @pytest.mark.parametrize("suffix", [".vcf", ".vcz"])
    def test_a_sparse_suffix_does_not_widen_the_row(self, tmp_path, suffix):
        """One haplotype per individual is a haploid call, whatever it is
        named. Reading the suffix as the slot made ``B_h7`` an eight-slot
        call and every other sample eight haplotypes wide."""
        from ancestree.sources import CyVCF2Source, VcfZarrSource

        site = Site(chrom="1", pos=3, alleles=("A", "G"),
                    tip_alleles={"B_h7": "G", "C_h0": "A"})
        out = str(tmp_path / f"out{suffix}")
        self._writer(suffix)(None, out).write(_fake_posteriors([site]))
        source = (VcfZarrSource if suffix == ".vcz" else CyVCF2Source)(out)
        assert next(iter(source)).tip_alleles == {"B": "G", "C": "A"}

    def test_samples_matching_no_tip_are_refused(self, tmp_path):
        site = Site(chrom="1", pos=3, alleles=("A",), tip_alleles={"a": "A"})
        with pytest.raises(ValueError, match="none of the 1 tips"):
            VCFWriter(None, str(tmp_path / "out.vcf"), samples={"zz"}).write(
                _fake_posteriors([site]))

    def test_a_failed_vcf_write_removes_its_partial_file(self, tmp_path):
        """A header that cannot be written fails after the partial file
        exists."""
        with pytest.raises(ValueError, match="reserved"):
            VCFWriter(None, str(tmp_path / "out.vcf")).write(
                _fake_posteriors(self._sites()[:3]), info={"prob": 1})
        assert list(tmp_path.iterdir()) == []

    def test_a_failed_store_write_leaves_nothing_behind(self, tmp_path):
        from ancestree.writers import ZarrWriter

        pairs = _fake_posteriors(self._sites())

        def stream():
            yield pairs[0]
            raise RuntimeError("stream failed")

        with pytest.raises(RuntimeError, match="stream failed"):
            ZarrWriter(None, str(tmp_path / "out.vcz")).write(stream())
        assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("suffix", [".vcf", ".vcz"])
def test_a_fixed_tree_on_a_tree_sequence_path_writes_every_site(tmp_path, suffix):
    """A ``.trees`` path is no file to annotate, so the output is written
    from the sites."""
    ts = tskit.load(QUICKSTART_TREES)
    inference = anc.FixedTreeInference(
        QUICKSTART_TREES, anc.JC69(), ingroup_samples=ING,
        outgroup_samples=OUT, fit_required=False, progress=False)
    out = str(tmp_path / f"out{suffix}")
    method = inference.to_vcf if suffix == ".vcf" else inference.to_zarr
    assert method(out) == ts.num_sites


class TestAHaploidCallInADiploidFileStaysHaploid:
    """A haploid call beside diploid ones (a male's chrX in a diploid file) is
    written back haploid, not as a diploid call with a missing second allele
    (``1|.``, or ``[1, -1]`` in a store), whichever format it is read from."""

    @staticmethod
    def _input(tmp_path, suffix):
        from tests._helpers import write_vcf

        vcf = write_vcf(tmp_path / "in.vcf", [
            ("1", 10, "A", "G", ".", ("0|1", "1", "0|0")),
            ("1", 20, "C", "T", ".", ("1|1", ".", "0|0")),
        ], samples=("A", "M", "o1"))
        if suffix == ".vcz":
            from ancestree.writers import ZarrWriter
            from ancestree.sources import CyVCF2Source

            store = str(tmp_path / "in.vcz")
            ZarrWriter(None, store).write(_fake_posteriors(list(CyVCF2Source(vcf))))
            return store
        return vcf

    @pytest.mark.parametrize("read_from", [".vcf", ".vcz"])
    def test_the_padded_slot_is_marked(self, tmp_path, read_from):
        source = anc.SiteSource.resolve(self._input(tmp_path, read_from))
        assert [site.padded for site in source] == [frozenset({"M_h1"})] * 2

    @pytest.mark.parametrize("read_from", [".vcf", ".vcz"])
    def test_vcf_output(self, tmp_path, read_from):
        sites = list(anc.SiteSource.resolve(self._input(tmp_path, read_from)))
        out = str(tmp_path / "out.vcf")
        VCFWriter(None, out).write(_fake_posteriors(sites))
        calls = [line.split("\t")[9:] for line in open(out, encoding="utf-8")
                 if not line.startswith("#")]
        assert calls == [["0|1", "1", "0|0\n"], ["1|1", ".", "0|0\n"]]

    @pytest.mark.parametrize("read_from", [".vcf", ".vcz"])
    def test_store_output(self, tmp_path, read_from):
        import zarr
        from ancestree.writers import ZarrWriter

        sites = list(anc.SiteSource.resolve(self._input(tmp_path, read_from)))
        out = str(tmp_path / "out.vcz")
        ZarrWriter(None, out).write(_fake_posteriors(sites))
        gt = zarr.open(out, mode="r")["call_genotype"][:]
        assert gt[:, 1].tolist() == [[1, -2], [-1, -2]]


class TestAnUnphasedCallNarrowerThanThePloidyKeepsItsAlleles:
    """The haplotype order of an unphased heterozygote is drawn over the call's
    own slots only, so the padding stays trailing and no allele lands in a
    padded slot, which the writers leave out."""

    def test_vcf_output(self, tmp_path):
        from ancestree.sources import CyVCF2Source
        from tests._helpers import write_vcf

        vcf = write_vcf(tmp_path / "in.vcf", [
            ("1", 10 * k, "A", "G", ".", ("0/1",)) for k in range(1, 9)],
            samples=("S",))
        sites = list(CyVCF2Source(vcf, ploidy=4))
        assert all(site.padded == {"S_h2", "S_h3"} for site in sites)
        out = str(tmp_path / "out.vcf")
        VCFWriter(None, out).write(_fake_posteriors(sites))
        calls = [line.split("\t")[9].strip() for line in open(out, encoding="utf-8")
                 if not line.startswith("#")]
        assert sorted(set(calls)) <= ["0/1", "1/0"]

    def test_store_input(self, tmp_path):
        import zarr
        from ancestree.sources import VcfZarrSource
        from ancestree.writers import ZarrWriter
        from tests._helpers import write_vcz

        store = str(tmp_path / "in.vcz")
        write_vcz(store, positions=[10 * k for k in range(1, 9)],
                  contigs_per_variant=[0] * 8, contig_ids=["1"],
                  alleles=[["A", "G"]] * 8, sample_ids=["S"],
                  genotypes=np.tile(np.array([[[0, 1, -2, -2]]], np.int8),
                                    (8, 1, 1)),
                  phased=False)
        out = str(tmp_path / "out.vcz")
        ZarrWriter(None, out).write(_fake_posteriors(list(VcfZarrSource(store))))
        gt = zarr.open(out, mode="r")["call_genotype"][:, 0]
        assert (gt[:, 2:] == -2).all()
        assert sorted(map(sorted, gt[:, :2].tolist())) == [[0, 1]] * 8


class TestASiteWhoseTipsAreAllMissingIsBlanked:
    """A site with no readable tip leaves every tip marginalised, so its
    posterior is the prior and its MAP allele is an artefact of the tie-break.
    The writers report it as unknown rather than as an assignment."""

    @staticmethod
    def _sites():
        return [
            Site(chrom="1", pos=10, alleles=("A", "C"),
                 tip_alleles={"s0": "A", "s1": "C"}),
            Site(chrom="1", pos=20, alleles=("A", "C"),
                 tip_alleles={"s0": None, "s1": None}),
        ]

    def test_the_vcf_writer_blanks_it(self, tmp_path):
        import cyvcf2
        out = tmp_path / "blank.vcf"
        sites = self._sites()
        VCFWriter(None, str(out)).write(
            (s, post("A", 0.9)) for s in sites)
        aa = {v.POS: v.INFO.get("AA") for v in cyvcf2.VCF(str(out))}
        assert aa[10] == "A"
        assert aa[20] == VCFWriter.AA_UNKNOWN

    def test_a_site_carrying_one_read_tip_is_kept(self, tmp_path):
        """One readable tip is enough for the posterior to carry data."""
        import cyvcf2

        out = tmp_path / "one.vcf"
        site = Site(chrom="1", pos=30, alleles=("A", "C"),
                    tip_alleles={"s0": "A", "s1": None})
        VCFWriter(None, str(out)).write([(site, post("A", 0.9))])
        aa = {v.POS: v.INFO.get("AA") for v in cyvcf2.VCF(str(out))}
        assert aa[30] == "A"


def test_vcf_positioned_posteriors_annotate_a_continuous_genome(tmp_path):
    """Posteriors carrying the ``POS`` of tskit's write_vcf and no local-tree
    handle annotate every site of a continuous-genome template, and reading
    the output back gives those positions. The template was matched on the
    truncated position, which missed every site rounded up."""
    import dataclasses
    import io

    ts = tskit.load(CONTINUOUS_TREES)
    buf = io.StringIO()
    ts.write_vcf(buf)
    vcf_pos = [int(line.split("\t")[1]) for line in buf.getvalue().splitlines()
               if not line.startswith("#")]
    inf = anc.Inference.from_arg(ts, anc.JC69(), mu=5e-8, progress=False)
    pairs = [(dataclasses.replace(s, pos=p, local_tree_handle=None), q)
             for (s, q), p in zip(inf.infer(), vcf_pos)]
    out = tmp_path / "out.trees"
    assert TskitWriter(ts, out).write(pairs) == ts.num_sites
    assert [a.pos for a in Reader(out).annotations()] == vcf_pos
