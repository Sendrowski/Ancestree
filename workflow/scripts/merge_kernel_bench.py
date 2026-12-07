"""Join the per-mode kernel benchmarks into one report.

Reads the ``arg_kernel_bench_{mode}.json`` files written by ``bench_kernel.py``,
which share one simulated dataset, and writes the combined JSON (its
``configs`` in input order) plus the Markdown summary table.
"""
import json
from pathlib import Path

try:
    in_jsons = [str(p) for p in snakemake.input.modes]  # type: ignore[name-defined]
    out_json = str(snakemake.output.json)  # type: ignore[name-defined]
    out_md = str(snakemake.output.md)  # type: ignore[name-defined]
except NameError:
    in_jsons = [f"results/reports/arg_kernel_bench_{m}.json"
                for m in ("arg", "vcf", "local_tree")]
    out_json = "results/reports/arg_kernel_bench.json"
    out_md = "results/reports/arg_kernel_bench.md"

reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in in_jsons]
sim = reports[0]["simulation"]
for path, rep in zip(in_jsons, reports):
    if rep["simulation"] != sim:
        raise ValueError(f"{path} was run on a different simulation: "
                         f"{rep['simulation']} vs {sim}")

merged = {**{k: v for k, v in reports[0].items() if k != "configs"},
          "configs": [c for rep in reports for c in rep["configs"]]}
Path(out_json).parent.mkdir(parents=True, exist_ok=True)
Path(out_json).write_text(json.dumps(merged, indent=2), encoding="utf-8")


def _label(c: dict) -> str:
    """Row label of one configuration."""
    if c["mode"] == "local_tree":
        t = c.get("n_threads", "max")
        return f"local-tree mode / {t} thread" + ("" if str(t) == "1" else "s")
    name = {"arg": "ARG mode", "vcf": "fixed-tree mode"}[c["mode"]]
    return f"{name} / {c['n_workers']}w"


def _wall(c: dict) -> str:
    """Wall seconds, or the timeout marker of a skipped configuration."""
    if c.get("skipped"):
        return c["skipped"]
    return f"{c['total_wall_seconds']:.1f}"


def _mem(c: dict) -> str:
    """Peak proportional set size in GB."""
    return f"{c['peak_mem_mb'] / 1024:.1f}" if "peak_mem_mb" in c else "—"


lines = [
    "# Kernel benchmark — all three modes on one shared dataset",
    "",
    f"Simulation (msprime, seed={sim['seed']}): {sim['samples']} ingroup + "
    f"{len(sim['outgroup_split_times'])} outgroups (splits "
    f"{sim['outgroup_split_times']} gens), length={sim['length']:,} bp, "
    f"mu={sim['mu']:g}, Ne={sim['pop_size']:,}, JC69 — {sim['n_sites']:,} "
    f"sites, {sim['n_trees']:,} trees. Every config runs in its own "
    f"subprocess (one config per process), so peak memory is that config's "
    f"alone; the parent sim wall is excluded.",
    "",
    "| configuration | runtime (s) | peak mem (GB) |",
    "|---|---:|---:|",
]
lines += [f"| {_label(c)} | {_wall(c)} | {_mem(c)} |"
          for c in merged["configs"] if c.get("use_numba", True)]
lines.append("")
Path(out_md).write_text("\n".join(lines), encoding="utf-8")
print(f"wrote {out_md} + {out_json}", flush=True)
