"""Compare the battery-era M5-M7 results with their AC re-run.

The first M5-M7 runs (2026-11-26) were made on battery power; their JSONs are kept in
results/battery-2026-11-26/. The files in results/ are the AC re-run (quiet machine,
see bench.harness.wait_for_quiet) and are the ones the book cites. Every timed row is
matched by its identifying fields; speed_ratio = battery median / AC median (> 1: the
AC run was faster).

Writes results/battery-2026-11-26/comparison.json and prints a per-file summary.
Run:  uv run python -m bench.compare_battery
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NEW = ROOT / "results"
OLD = NEW / "battery-2026-11-26"
# (file, list key, identifying fields, time field)
TABLES = [
    ("decode_quant", "speed", ("shape", "L", "format"), "median_s"),
    ("decode_mla", "rows", ("model", "H", "L", "impl"), "median_s"),
    ("e2e", "rows", ("L", "kind"), "median_step_s"),
]


def _rows(d: dict, key: str) -> list[dict]:
    return d[key]


def main() -> None:
    out = {"benchmark": "compare_battery",
           "definition": "speed_ratio = battery median / AC median per matched row (>1: AC run faster)",
           "files": {}}
    for name, key, ids, tf in TABLES:
        old = json.loads((OLD / f"{name}.json").read_text())
        new = json.loads((NEW / f"{name}.json").read_text())
        new_by = {tuple(r.get(i) for i in ids): r for r in _rows(new, key)}
        pairs = []
        for r in _rows(old, key):
            n = new_by.get(tuple(r.get(i) for i in ids))
            if n is None:
                continue
            pairs.append({"id": {i: r.get(i) for i in ids}, "battery_s": r[tf], "ac_s": n[tf],
                          "speed_ratio": r[tf] / n[tf]})
        ratios = [p["speed_ratio"] for p in pairs]
        meta = {k: (old["metadata"].get(k), new["metadata"].get(k))
                for k in ("timestamp_utc", "power_source", "battery_percent", "load_avg_1m", "user_idle_s")}
        out["files"][name] = {
            "metadata_battery_vs_ac": meta, "n_rows": len(pairs),
            "median_speed_ratio": statistics.median(ratios), "min_speed_ratio": min(ratios),
            "max_speed_ratio": max(ratios),
            "frac_within_10pct": sum(abs(r - 1) <= 0.10 for r in ratios) / len(ratios),
            "pairs": pairs}
        print(f"{name:13s} n={len(pairs):3d} median={statistics.median(ratios):.3f} "
              f"range={min(ratios):.2f}..{max(ratios):.2f} "
              f"within10%={out['files'][name]['frac_within_10pct']:.2f}")
    (OLD / "comparison.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
