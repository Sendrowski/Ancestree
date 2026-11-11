"""Join the per-mode sample-scaling timings into one row per ingroup size.

Reads the ``sample_scaling_{mode}.json`` files written by
``bench_sample_scaling.py`` and writes rows carrying ``n_ingroup``,
``n_outgroup``, ``n_sites`` and one ``{mode}_s`` runtime per mode.
"""
import json
from pathlib import Path

try:
    in_jsons = [str(p) for p in snakemake.input.modes]  # type: ignore[name-defined]
    out_json = str(snakemake.output.json)  # type: ignore[name-defined]
except NameError:
    in_jsons = [f"results/reports/sample_scaling_{m}.json"
                for m in ("arg", "fixed_tree", "local_tree")]
    out_json = "results/reports/sample_scaling.json"

#: Fields that describe the panel and must agree across modes.
PANEL_KEYS = ("n_ingroup", "n_outgroup", "n_sites")

merged: dict[int, dict] = {}
for path in in_jsons:
    for row in json.loads(Path(path).read_text(encoding="utf-8")):
        out = merged.setdefault(row["n_ingroup"],
                                {k: row[k] for k in PANEL_KEYS})
        if any(out[k] != row[k] for k in PANEL_KEYS):
            raise ValueError(f"{path} disagrees on the panel at "
                             f"n_ingroup={row['n_ingroup']}: {row} vs {out}")
        out.update({k: v for k, v in row.items() if k not in PANEL_KEYS})

Path(out_json).parent.mkdir(parents=True, exist_ok=True)
Path(out_json).write_text(json.dumps([merged[n] for n in sorted(merged)],
                                     indent=2), encoding="utf-8")
print(f"wrote {out_json}", flush=True)
