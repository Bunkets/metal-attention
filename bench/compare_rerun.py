"""Compare the original M0/M1 results with a later re-run (run-to-run variation).

Reads results/{bandwidth,compute,vector_add,reduction,softmax}.json (the original
runs, cited throughout the book) and the same files in results/rerun-2026-11-27-ac/
(a re-run on AC power with the hot-GPU protocol of bench/harness.py: heat_s=1.0,
rewarm_s=0.01). Every row is matched by its identifying fields; the speed ratio of
a row is old_median_s / new_median_s (> 1: the re-run was faster).

Writes results/rerun-2026-11-27-ac/comparison.json and
results/plots/m01_rerun_variation.{svg,png}.
Run:  uv run python -m bench.compare_rerun
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bench.plotting import INK_2, SERIES, plt, save, style

ROOT = Path(__file__).resolve().parent.parent
OLD = ROOT / "results"
NEW = ROOT / "results" / "rerun-2026-11-27-ac"
TIMING = {"median_s", "p10_s", "p90_s", "min_s", "n_samples", "gbps_median", "gbps_at_p10_time",
          "gbps_at_p90_time", "pct_of_peak_read", "tflops_median", "gbps_compulsory"}
SMALL_BYTES = 1 << 20  # rows touching < 1 MiB are dispatch/latency-bound on this machine


def _load(d: Path, name: str) -> dict:
    return json.loads((d / f"{name}.json").read_text())


def _key(row: dict) -> tuple:
    return tuple(sorted((k, v) for k, v in row.items() if k not in TIMING))


def _bytes(name: str, row: dict) -> int | None:
    if "bytes_moved" in row:
        return int(row["bytes_moved"])
    if "compulsory_bytes" in row:
        return int(row["compulsory_bytes"])
    if "bytes" in row:
        return int(row["bytes"])
    if name == "reduction":
        return int(row["n"]) * 4  # fp32 input, bench/reduction.py
    return None


def _pairs(name: str, old_rows: list[dict], new_rows: list[dict]) -> list[dict]:
    new_by_key = {_key(r): r for r in new_rows}
    out = []
    for r in old_rows:
        n = new_by_key.get(_key(r))
        if n is None:
            continue
        out.append({"file": name, "id": {k: v for k, v in r.items() if k not in TIMING},
                    "mode": r.get("mode", "single" if r.get("calls_per_eval", 1) == 1 else "batched"),
                    "bytes": _bytes(name, r), "old_median_s": r["median_s"], "new_median_s": n["median_s"],
                    "speed_ratio": r["median_s"] / n["median_s"]})
    return out


def _stats(pairs: list[dict]) -> dict:
    r = np.array([p["speed_ratio"] for p in pairs])
    if r.size == 0:
        return {"n_rows": 0}
    return {"n_rows": int(r.size), "median_speed_ratio": float(np.median(r)),
            "p10_speed_ratio": float(np.percentile(r, 10)), "p90_speed_ratio": float(np.percentile(r, 90)),
            "min_speed_ratio": float(r.min()), "max_speed_ratio": float(r.max()),
            "frac_within_10pct": float(np.mean(np.abs(r - 1) <= 0.10)),
            "frac_rerun_slower_gt_10pct": float(np.mean(r < 1 / 1.10)),
            "frac_rerun_faster_gt_10pct": float(np.mean(r > 1.10))}


def main() -> None:
    names = ["bandwidth", "vector_add", "reduction", "softmax", "compute"]
    old = {n: _load(OLD, n) for n in names}
    new = {n: _load(NEW, n) for n in names}
    pairs: list[dict] = []
    for n in names:
        if n == "bandwidth":
            for sec in ("dispatch_overhead", "sweep", "thread_sweep"):
                pairs += [dict(p, file=f"bandwidth.{sec}") for p in _pairs(n, old[n][sec], new[n][sec])]
        elif n == "compute":
            for sec in ("fma", "matmul"):
                pairs += [dict(p, file=f"compute.{sec}", mode="single") for p in _pairs(n, old[n][sec], new[n][sec])]
        else:
            pairs += _pairs(n, old[n]["rows"], new[n]["rows"])

    mem = [p for p in pairs if not p["file"].startswith("compute") and p["bytes"] is not None]
    groups = {
        "all_memory_rows": mem,
        "small_lt_1MiB": [p for p in mem if p["bytes"] < SMALL_BYTES],
        "large_ge_64MiB": [p for p in mem if p["bytes"] >= 64 * SMALL_BYTES],
        "single_dispatch": [p for p in mem if p["mode"] == "single"],
        "batched": [p for p in mem if p["mode"] == "batched"],
    }
    for f in ["bandwidth.dispatch_overhead", "bandwidth.sweep", "vector_add", "reduction", "softmax",
              "compute.matmul", "compute.fma"]:
        groups[f"file:{f}"] = [p for p in pairs if p["file"] == f]

    so, sn = old["bandwidth"]["summary"], new["bandwidth"]["summary"]
    co, cn = old["compute"]["summary"], new["compute"]["summary"]
    headline = {
        k: {"original": so[k], "rerun": sn[k]}
        for k in ("peak_read_gbps", "peak_read_range_gbps", "peak_copy_gbps", "peak_copy_range_gbps",
                  "mlx_sum_read_gbps", "dispatch_overhead_us_single", "sustained_min_gbps")
    }
    headline.update({k: {"original": co[k], "rerun": cn[k]}
                     for k in ("matmul_best_tflops_fp16", "matmul_best_tflops_fp32")})
    extremes = sorted(mem, key=lambda p: p["speed_ratio"])
    result = {
        "benchmark": "compare_rerun",
        "definition": "speed_ratio = original median_s / re-run median_s per matched row (>1: re-run faster)",
        "original": {n: {k: old[n]["metadata"][k] for k in ("timestamp_utc", "git_commit", "power_source",
                                                             "battery_percent")} for n in names},
        "rerun": {n: {k: new[n]["metadata"][k] for k in ("timestamp_utc", "git_commit", "power_source",
                                                          "battery_percent")} for n in names},
        "protocol": {"original": "no GPU heat-up before timing (bench/harness.py at commits c8df901/9cea1a5)",
                     "rerun": "time_fn heat_s=1.0, rewarm_s=0.01 (hot-GPU protocol, added at 7abc061)"},
        "headline": headline,
        "groups": {g: _stats(v) for g, v in groups.items()},
        "most_slower_rows": extremes[:5],
        "most_faster_rows": extremes[-5:][::-1],
        "pairs": pairs,
    }
    (NEW / "comparison.json").write_text(json.dumps(result, indent=1))

    # ---- figure: speed ratio vs bytes touched
    style()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    files = ["bandwidth.sweep", "vector_add", "reduction", "softmax"]
    for i, f in enumerate(files):
        for mode, marker in (("single", "o"), ("batched", "^")):
            ps = [p for p in mem if p["file"] == f and p["mode"] == mode]
            if ps:
                ax.scatter([p["bytes"] for p in ps], [p["speed_ratio"] for p in ps], s=13, marker=marker,
                           color=SERIES[i], alpha=0.75, lw=0,
                           label=f"{f.replace('bandwidth.sweep', 'bandwidth sweep')} ({mode})")
    ax.axhline(1.0, color=INK_2, lw=0.9)
    ax.axhspan(1 / 1.1, 1.1, color=INK_2, alpha=0.08, lw=0)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("Bytes touched per call")
    ax.set_ylabel("Speed ratio, original / re-run time\n(>1: re-run faster)")
    ax.set_title("Same code, same machine, two days apart: per-row speed ratio (band: ±10 %)", loc="left")
    ax.legend(fontsize=6.3, ncol=2, frameon=False, loc="lower right")
    save(fig, "m01_rerun_variation")
    g = result["groups"]
    for k in ("all_memory_rows", "small_lt_1MiB", "large_ge_64MiB", "single_dispatch", "batched"):
        s = g[k]
        print(f"{k:18s} n={s['n_rows']:4d} median={s['median_speed_ratio']:.3f} "
              f"p10..p90={s['p10_speed_ratio']:.2f}..{s['p90_speed_ratio']:.2f} within10%={s['frac_within_10pct']:.2f}")
    print(json.dumps(headline, indent=1))


if __name__ == "__main__":
    main()
