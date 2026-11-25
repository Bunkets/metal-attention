"""Milestone 3: benchmark every decode-attention variant vs mx.fast SDPA.

Writes results/decode_flash.json. For each model shape and context length,
times all variants in ops.attention.DECODE_VARIANTS (the optimization log
v0..v6), "auto", and MLX's fused SDPA, fp16, B = 1, hot-GPU protocol,
ROUNDS interleaved rounds (median of round medians; p10/p90 = extremes over
rounds). Run with nothing else using the GPU.
Effective bandwidth = compulsory KV bytes / time.
Run:  uv run python -m bench.decode_flash
"""

from __future__ import annotations

import math
import statistics

import mlx.core as mx

from bench.attention_shapes import CONTEXT_LENGTHS, SHAPES, kv_bytes
from bench.harness import cool_down, gpu_heat, peak_read_gbps, require_ac_power, save_results, time_fn
from metal_attention.ops import attention as att

BATCH = 8
ROUNDS = 3  # interleaved rounds per (shape, L); report the median of round medians
VERSION = {v: i for i, v in enumerate(att.DECODE_VARIANTS)}  # v0 naive ... v6


def main() -> None:
    require_ac_power()
    cool_down(5)
    peak = peak_read_gbps()
    rows = []
    for name, (Hq, Hkv, D) in SHAPES.items():
        for L in CONTEXT_LENGTHS:
            q = mx.random.normal((1, Hq, 1, D)).astype(mx.float16)
            k = mx.random.normal((1, Hkv, L, D)).astype(mx.float16)
            v = mx.random.normal((1, Hkv, L, D)).astype(mx.float16)
            mx.eval(q, k, v)
            nbytes = kv_bytes(Hkv, L, D, 2)
            impls = {f"v{VERSION[vn]}_{vn}": (lambda vn=vn: att.decode_attention(q, k, v, variant=vn))
                     for vn in att.DECODE_VARIANTS}
            impls["auto"] = lambda: att.decode_attention(q, k, v, variant="auto")
            impls["mlx_sdpa"] = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / math.sqrt(D))
            gpu_heat(1.0)
            # Interleave implementations across ROUNDS so a transient slowdown
            # (another process on the GPU, a clock dip) hits one round of every
            # implementation rather than all rounds of one implementation.
            per = {(impl, mode): [] for impl in impls for mode in ("single", "batched")}
            for _ in range(ROUNDS):
                for impl, f in impls.items():
                    for mode, inner in (("single", 1), ("batched", BATCH)):
                        per[(impl, mode)].append(time_fn(f, warmup=2, iters=10, inner=inner, heat_s=0.0))
            for (impl, mode), ts in per.items():
                med = statistics.median(t.median_s for t in ts)
                gbps = nbytes / med / 1e9
                rows.append({"shape": name, "Hq": Hq, "Hkv": Hkv, "D": D, "L": L, "dtype": "float16",
                             "impl": impl, "mode": mode, "calls_per_eval": BATCH if mode == "batched" else 1,
                             "kv_bytes": nbytes, "median_s": med,
                             "round_medians_s": [t.median_s for t in ts],
                             "p10_s": min(t.p10_s for t in ts), "p90_s": max(t.p90_s for t in ts),
                             "gbps_median": gbps, "pct_of_peak_read": 100 * gbps / peak})
            b = {r["impl"]: r for r in rows if r["shape"] == name and r["L"] == L and r["mode"] == "batched"}
            print(f"{name:13s} L={L:6d}: " + " ".join(f"{i.split('_')[0]}={r['gbps_median']:4.0f}" for i, r in b.items()))
            del q, k, v
        cool_down(5)

    # Summary: per shape at the longest L, and geometric mean over L >= 4096.
    summary = {}
    impls = sorted({r["impl"] for r in rows})
    for name in SHAPES:
        def g(impl, L):
            return next(r for r in rows if r["shape"] == name and r["impl"] == impl and r["L"] == L
                        and r["mode"] == "batched")["gbps_median"]
        Lmax = max(CONTEXT_LENGTHS)
        long = [L for L in CONTEXT_LENGTHS if L >= 4096]
        summary[name] = {
            "gbps_at_Lmax": {i: g(i, Lmax) for i in impls},
            "pct_peak_at_Lmax": {i: 100 * g(i, Lmax) / peak for i in impls},
            "geomean_gbps_L_ge_4096": {i: statistics.geometric_mean([g(i, L) for L in long]) for i in impls},
            "ratio_best_vs_sdpa_at_Lmax": g("v6_split_gqa_tg_vec", Lmax) / g("mlx_sdpa", Lmax),
            "ratio_auto_vs_sdpa_by_L": {L: g("auto", L) / g("mlx_sdpa", L) for L in CONTEXT_LENGTHS},
        }
    print(summary)
    save_results("decode_flash", {"peak_read_gbps_used": peak, "variants": list(att.DECODE_VARIANTS),
                                  "summary": summary, "rows": rows})


if __name__ == "__main__":
    main()
