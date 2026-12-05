"""Several ``--out`` paths are written from one pass over the sites.

The CLI held the whole run as a list before writing several outputs, so a
genome-wide run kept every ``(Site, Posterior)`` pair in memory, unlike a run
with one output. Each output now reads the stream as it is produced.
"""
import os

import pytest

from ancestree.cli import run
from ancestree.inference import ARGBasedInference
from ancestree.settings import Settings
from ancestree.writers import FastaWriter, TsvWriter, VCFWriter
from tests._helpers import QUICKSTART_TREES

ARGS = ["arg", "--trees", QUICKSTART_TREES, "--mu", "1e-8", "--no-progress"]
WRITERS = (FastaWriter, TsvWriter, VCFWriter)


@pytest.fixture(autouse=True)
def restore_progress(monkeypatch):
    """Restore the switch ``--no-progress`` sets."""
    monkeypatch.setattr(Settings, "disable_pbar", Settings.disable_pbar)


@pytest.fixture
def counted(monkeypatch):
    """Counts of the inference passes, the pairs they produced, and the pairs
    produced when each writer received its first pair."""
    seen = {"passes": 0, "produced": 0, "first": {}}
    infer = ARGBasedInference.infer

    def counting_infer(self):
        seen["passes"] += 1
        for pair in infer(self):
            seen["produced"] += 1
            yield pair

    monkeypatch.setattr(ARGBasedInference, "infer", counting_infer)
    for cls in WRITERS:
        def write(self, posteriors, *a, _write=cls.write, _cls=cls, **kw):
            def first_noted():
                for pair in posteriors:
                    seen["first"].setdefault(_cls.__name__, seen["produced"])
                    yield pair
            return _write(self, first_noted(), *a, **kw)
        monkeypatch.setattr(cls, "write", write)
    monkeypatch.setattr("ancestree.cli._FAN_OUT_CHUNK", 16, raising=False)
    return seen


def test_outputs_read_one_pass_as_it_is_produced(counted, tmp_path):
    outs = [str(tmp_path / f"all.{ext}") for ext in ("fa", "tsv", "vcf")]
    run([*ARGS, "--out", *outs])
    n_sites = counted["produced"]
    assert counted["passes"] == 1
    assert n_sites > 100
    # Every writer receives the first chunk before the stream draws more.
    assert counted["first"] == {cls.__name__: 16 for cls in WRITERS}

    for out in outs:
        single = str(tmp_path / f"one{os.path.splitext(out)[1]}")
        run([*ARGS, "--out", single])
        with open(out, "rb") as f, open(single, "rb") as g:
            got, want = f.read(), g.read()
        if out.endswith(".fa"):
            assert got == want
        else:
            def body(b):
                return [line for line in b.splitlines()
                        if b"timestamp" not in line]
            assert body(got) == body(want), out


def test_a_failing_stream_writes_no_output(monkeypatch, tmp_path):
    infer = ARGBasedInference.infer

    def failing_infer(self):
        for i, pair in enumerate(infer(self)):
            if i == 40:
                raise RuntimeError("inference failed")
            yield pair

    monkeypatch.setattr(ARGBasedInference, "infer", failing_infer)
    monkeypatch.setattr("ancestree.cli._FAN_OUT_CHUNK", 16, raising=False)
    outs = [str(tmp_path / f"all.{ext}") for ext in ("fa", "tsv", "vcz")]
    with pytest.raises(RuntimeError, match="inference failed"):
        run([*ARGS, "--out", *outs])
    assert os.listdir(tmp_path) == []


def test_a_failing_output_stops_the_run(monkeypatch, tmp_path):
    def failing_write(self, posteriors, *a, **kw):
        for i, _ in enumerate(posteriors):
            if i == 20:
                raise ValueError("writer failed")
        return 0

    monkeypatch.setattr(TsvWriter, "write", failing_write)
    monkeypatch.setattr("ancestree.cli._FAN_OUT_CHUNK", 16, raising=False)
    with pytest.raises(ValueError, match="writer failed"):
        run([*ARGS, "--out", str(tmp_path / "a.fa"), str(tmp_path / "a.tsv")])
