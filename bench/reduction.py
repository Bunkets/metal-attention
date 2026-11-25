"""Benchmark the four reduction versions vs mx.sum / mx.max.  Writes results/reduction.json.

Effective bandwidth = n * itemsize / time (the compulsory bytes: each input
element must be read once; partials are negligible). All passes included.
Run:  uv run python -m bench.reduction
"""

from __future__ import annotations

import mlx.core as mx

from bench.harness import cool_down, peak_read_gbps, require_ac_power, save_results, time_fn, timing_dict
from metal_attention.ops import basics

SIZES = [2 ** p for p in range(14, 27, 2)]  # 16K .. 64M elements
HEADLINE_N = 2 ** 24                         # 64 MiB of fp32
BATCH = 16


def impls(op: str) -> dict:
    d = {f"metal_{v}": (lambda x, v=v: basics.reduce(x, op, v)) for v in basics.REDUCE_VARIANTS}
    d["mlx_" + op] = mx.sum if op == "sum" else mx.max
    return d


def main() -> None:
    require_ac_power()
    cool_down(5)
    peak = peak_read_gbps()
    rows = []
    for op in ("sum", "max"):
        for n in SIZES:
            x = mx.random.normal((n,))
            mx.eval(x)
            for impl, f in impls(op).items():
                for mode, inner in (("single", 1), ("batched", BATCH)):
                    t = time_fn(lambda: f(x), warmup=3, iters=30 if n >= 2**22 else 100, inner=inner)
                    gbps = n * 4 / t.median_s / 1e9
                    rows.append({"op": op, "impl": impl, "n": n, "mode": mode, "calls_per_eval": inner,
                                 **timing_dict(t), "gbps_median": gbps, "pct_of_peak_read": 100 * gbps / peak})
            line = "  ".join(f"{r['impl']}={r['gbps_median']:.1f}" for r in rows[-10:] if r["mode"] == "batched")
            print(f"{op} n={n:9d}: {line}")
            del x
        cool_down(5)
    head = {r["impl"]: r["gbps_median"] for r in rows
            if r["op"] == "sum" and r["n"] == HEADLINE_N and r["mode"] == "batched"}
    base = head["metal_serial"]
    summary = {"n": HEADLINE_N, "op": "sum", "mode": "batched", "gbps": head,
               "speedup_vs_serial": {k: v / base for k, v in head.items()}}
    print(summary)
    save_results("reduction", {"peak_read_gbps_used": peak, "summary": summary, "rows": rows})


if __name__ == "__main__":
    main()
