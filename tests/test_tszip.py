"""tszip-compressed ``.tsz`` tree sequences, read and written wherever a plain
``.trees`` file is, give the same results as the ``.trees`` file."""
from __future__ import annotations

import sys
import zipfile

import numpy as np
import pytest
import tskit
import tszip

import ancestree as anc
from ancestree._tskit_io import dump_tree_sequence, load_tree_sequence
from ancestree.cli import run
from ancestree.readers import Reader

from tests._helpers import QUICKSTART_TREES


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    """The quickstart tree sequence as ``.trees`` and as ``.tsz``."""
    d = tmp_path_factory.mktemp("tsz_inputs")
    ts = tskit.load(QUICKSTART_TREES)
    trees, tsz = d / "in.trees", d / "in.tsz"
    ts.dump(str(trees))
    tszip.compress(ts, str(tsz))
    return trees, tsz


def _annotated_tables(path) -> "tuple[tskit.SiteTable, tskit.MutationTable]":
    """The site and mutation tables of an output, which hold the annotation."""
    tables = tskit.load(str(path)).tables if not zipfile.is_zipfile(path) \
        else tszip.decompress(str(path)).tables
    return tables.sites, tables.mutations


@pytest.mark.parametrize("command", [
    ["arg", "--mu", "2e-8"],
    ["local-tree", "--mu", "2e-8", "--rec-rate", "1e-8",
     "--chunk-size", "none", "--no-ensemble"]
], ids=lambda c: c[0])
def test_cli_tsz_round_trip_matches_trees(inputs, tmp_path, command):
    """A ``.tsz`` input with a ``.tsz`` output writes a tszip archive whose
    annotation equals the ``.trees`` run's."""
    trees, tsz = inputs
    flag = "--trees" if command[0] == "arg" else "--vcf"
    out = {}
    for suffix, src in ((".trees", trees), (".tsz", tsz)):
        out[suffix] = tmp_path / f"annot{suffix}"
        extra = ([] if command[0] == "arg"
                 else ["--out-trees", str(tmp_path / f"recon{suffix}")])
        assert run([command[0], flag, str(src), *command[1:],
                    "--out", str(out[suffix]), *extra]) == 0
    assert zipfile.is_zipfile(out[".tsz"])
    assert not zipfile.is_zipfile(out[".trees"])
    sites_t, muts_t = _annotated_tables(out[".trees"])
    sites_z, muts_z = _annotated_tables(out[".tsz"])
    assert sites_t.num_rows > 0
    assert sites_z == sites_t
    assert muts_z == muts_t
    if command[0] == "local-tree":
        recon = tszip.decompress(str(tmp_path / "recon.tsz"))
        assert recon.tables.edges == tskit.load(
            str(tmp_path / "recon.trees")).tables.edges
    read = {k: [(r.pos, r.aa, r.aa_prob) for r in Reader(str(p)).annotations()]
            for k, p in out.items()}
    assert read[".tsz"] == read[".trees"]


def test_library_tsz_input_matches_trees_bitwise(inputs):
    """``ARGBasedInference`` and ``LocalTreeInference`` given a ``.tsz`` path
    return the posteriors of the ``.trees`` path bit for bit."""
    trees, tsz = inputs

    def posteriors(cls, path, **kw):
        return np.array([p.values for _, p in cls(str(path), **kw).infer()])

    for cls, kw in (
            (anc.ARGBasedInference, dict(mu=2e-8)),
            (anc.LocalTreeInference, dict(mu=2e-8, rec_rate=1e-8,
                                          chunk_size=None, n_ensemble=None))):
        a, b = posteriors(cls, trees, **kw), posteriors(cls, tsz, **kw)
        assert a.size > 0
        assert a.tobytes() == b.tobytes(), cls.__name__


def test_tszip_needed_only_for_tsz_paths(inputs, tmp_path, monkeypatch):
    """Without tszip, ``.trees`` paths load and dump through tskit, and a
    ``.tsz`` path raises an ImportError naming the ``zarr`` extra."""
    trees, tsz = inputs
    monkeypatch.setitem(sys.modules, "tszip", None)
    ts = load_tree_sequence(trees)
    dump_tree_sequence(ts, tmp_path / "out.trees")
    assert tskit.load(str(tmp_path / "out.trees")).tables == ts.tables
    with pytest.raises(ImportError, match=r"ancestree-popgen\[zarr\]"):
        load_tree_sequence(tsz)
    with pytest.raises(ImportError, match=r"ancestree-popgen\[zarr\]"):
        dump_tree_sequence(ts, tmp_path / "out.tsz")
