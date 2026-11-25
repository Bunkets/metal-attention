"""Hot vs cold GPU: the same kernel, timed after idling vs after sustained load.

Writes results/gpu_clock.json (bug #9 in PROGRESS.md, Chapter 2). For each
case: idle 2 s ("cold"), time it; then run a 1 s memory-bound load with
gpu_heat() ("hot"), time it again. 5 alternating repetitions; medians.
Cases: mx.fast SDPA decode (Llama-3-8B shape, L = 128 and 512), our naive
decode kernel at the same shapes, a 4 KiB copy (dispatch overhead), and a
256 MiB read (long enough to heat the GPU by itself: expect no difference).
Run:  uv run python -m bench.gpu_clock
"""

from __future__ import annotations

import math
import statistics

import mlx.core as mx

from bench.harness import cool_down, gpu_heat, require_ac_power, save_results, time_fn
from metal_attention.ops import attention as att
from metal_attention.ops import probes

REPS = 5


def main() -> None:
    require_ac_power()
    cases = {}
    for L in (128, 512):
        q = mx.random.normal((1, 32, 1, 128)).astype(mx.float16)
        k = mx.random.normal((1, 8, L, 128)).astype(mx.float16)
        v = mx.random.normal((1, 8, L, 128)).astype(mx.float16)
        mx.eval(q, k, v)
        cases[f"mlx_sdpa_llama3-8b_L{L}"] = (lambda q=q, k=k, v=v: mx.fast.scaled_dot_product_attention(
            q, k, v, scale=1 / math.sqrt(128)), 8)
        cases[f"naive_llama3-8b_L{L}"] = (lambda q=q, k=k, v=v: att.decode_attention_naive(q, k, v), 8)
    tiny = mx.random.normal((1024,))
    mx.eval(tiny)
    cases["copy_4KiB_single_dispatch"] = (lambda: probes.copy(tiny), 1)
    big = mx.random.uniform(shape=(64 * 2**20,))  # 256 MiB: long enough to heat the GPU itself
    mx.eval(big)
    cases["read_sum_256MiB"] = (lambda: probes.read_sum(big), 4)

    rows = []
    for name, (f, inner) in cases.items():
        cold, hot = [], []
        for _ in range(REPS):
            cool_down(2.0)
            cold.append(time_fn(f, warmup=3, iters=30, inner=inner, heat_s=0, rewarm_s=0).median_s)
            gpu_heat(1.0)
            hot.append(time_fn(f, warmup=3, iters=30, inner=inner, heat_s=0, rewarm_s=0.01).median_s)
        rows.append({"case": name, "calls_per_eval": inner, "cold_median_s": statistics.median(cold),
                     "hot_median_s": statistics.median(hot), "cold_reps_s": cold, "hot_reps_s": hot,
                     "cold_over_hot": statistics.median(cold) / statistics.median(hot)})
        print(f"{name:28s} cold {rows[-1]['cold_median_s'] * 1e6:7.1f} us  hot {rows[-1]['hot_median_s'] * 1e6:7.1f} us"
              f"  x{rows[-1]['cold_over_hot']:.2f}")
    save_results("gpu_clock", {"protocol": "cold = after 2 s idle; hot = after 1 s gpu_heat + 10 ms re-warm per sample",
                               "rows": rows})


if __name__ == "__main__":
    main()
