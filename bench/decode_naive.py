"""Benchmark the naive decode kernel vs mx.fast.scaled_dot_product_attention.

Writes results/decode_naive.json. Effective bandwidth = compulsory KV bytes /
time (q and out are negligible). Batched mode re-reads the same KV cache, so
for small caches (a few MiB) batched numbers can be cache-inflated.
Run:  uv run python -m bench.decode_naive
"""

from __future__ import annotations

import math

import mlx.core as mx

from bench.attention_shapes import CONTEXT_LENGTHS, SHAPES, kv_bytes
from bench.harness import cool_down, peak_read_gbps, require_ac_power, save_results, time_fn, timing_dict
from metal_attention.ops import attention as att

DTYPE = mx.float16
BATCH = 8


def main() -> None:
    require_ac_power()
    cool_down(5)
    peak = peak_read_gbps()
    rows = []
    for name, (Hq, Hkv, D) in SHAPES.items():
        for L in CONTEXT_LENGTHS:
            q = mx.random.normal((1, Hq, 1, D)).astype(DTYPE)
            k = mx.random.normal((1, Hkv, L, D)).astype(DTYPE)
            v = mx.random.normal((1, Hkv, L, D)).astype(DTYPE)
            mx.eval(q, k, v)
            nbytes = kv_bytes(Hkv, L, D, 2)
            impls = {
                "metal_naive": lambda: att.decode_attention_naive(q, k, v),
                "mlx_sdpa": lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / math.sqrt(D)),
            }
            for impl, f in impls.items():
                for mode, inner in (("single", 1), ("batched", BATCH)):
                    t = time_fn(f, warmup=3, iters=30, inner=inner)
                    gbps = nbytes / t.median_s / 1e9
                    rows.append({"shape": name, "Hq": Hq, "Hkv": Hkv, "D": D, "L": L, "dtype": "float16",
                                 "impl": impl, "mode": mode, "calls_per_eval": inner, "kv_bytes": nbytes,
                                 **timing_dict(t), "gbps_median": gbps, "pct_of_peak_read": 100 * gbps / peak})
            b = [r for r in rows[-4:] if r["mode"] == "batched"]
            print(f"{name:13s} L={L:6d}: naive {b[0]['median_s']*1e6:8.1f} us ({b[0]['gbps_median']:5.1f} GB/s)   "
                  f"sdpa {b[1]['median_s']*1e6:8.1f} us ({b[1]['gbps_median']:5.1f} GB/s)")
            del q, k, v
        cool_down(5)
    save_results("decode_naive", {"peak_read_gbps_used": peak, "rows": rows})


if __name__ == "__main__":
    main()
