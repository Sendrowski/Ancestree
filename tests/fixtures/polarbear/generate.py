"""Regenerate ``panel.trees.xz``, the simulated panel of ``baseline.json.gz``.

The panel is ``POLARBEAR_CONFIG`` in the Snakefile: 20 diploids over 2 Mb with
mutation and recombination rates of 1e-8 per base pair per generation,
``Ne = 1e4`` and seed 42. msprime reproduces a seed only within one platform,
and the PolarBEAR baseline was produced from the arm64 macOS draw (3348
sites), so ``tests/test_polarbear_agreement.py`` reads this file instead of
simulating. Regenerating on another platform changes the panel, and the
baseline would have to be regenerated with it.

Run from the repository root::

    python tests/fixtures/polarbear/generate.py
"""
import lzma
import tempfile
from pathlib import Path

import msprime

OUT = Path(__file__).resolve().parent / "panel.trees.xz"


def panel():
    """Write ``panel.trees.xz``."""
    ts = msprime.sim_ancestry(
        samples=20, sequence_length=2_000_000, recombination_rate=1e-8,
        population_size=1e4, random_seed=42)
    ts = msprime.sim_mutations(ts, rate=1e-8, random_seed=42)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "panel.trees"
        ts.dump(raw)
        OUT.write_bytes(lzma.compress(raw.read_bytes(), preset=9))


if __name__ == "__main__":
    panel()
