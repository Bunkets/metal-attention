"""Measure the M2 GPU's achievable arithmetic throughput.  Writes results/compute.json.

Two probes:

1. ``fma_peak`` (our Metal kernel): 8 independent FMA chains of 4-wide vectors
   per thread, almost no memory traffic. Approaches the ALU ceiling.
2. ``mx.matmul`` on n×n matrices (fp32, fp16, bf16): a *useful* compute-bound
   workload; FLOPs = 2n³ (n³ multiply-adds).

Run:  uv run python -m bench.compute
"""

from __future__ import annotations

import mlx.core as mx

from bench.harness import cool_down, require_ac_power, save_results, time_fn, timing_dict
from metal_attention.ops import probes

FMA_THREADS = 1 << 20
FMA_ITERS = [64, 256, 1024]
MATMUL_N = [256, 512, 1024, 2048, 4096]
DTYPES = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}


COOL_S = 10


def main() -> None:
    require_ac_power()
    cool_down(COOL_S)
    fma_rows = []
    for name in ("float32", "float16"):
        cool_down(COOL_S / 2)
        seed = mx.random.uniform(shape=(FMA_THREADS,)).astype(DTYPES[name])
        mx.eval(seed)
        for iters in FMA_ITERS:
            flops = probes.fma_flops(FMA_THREADS, iters)
            t = time_fn(lambda: probes.fma_peak(seed, iters), warmup=3, iters=30, inner=8)
            fma_rows.append({"dtype": name, "threads": FMA_THREADS, "iters": iters, "flops": flops,
                             **timing_dict(t), "tflops_median": flops / t.median_s / 1e12})
            print(f"fma {name:8s} iters={iters:5d}: {fma_rows[-1]['tflops_median']:.2f} TFLOP/s")

    mm_rows = []
    for name, dt in DTYPES.items():
        cool_down(COOL_S)
        for n in MATMUL_N:
            a = mx.random.normal((n, n)).astype(dt)
            b = mx.random.normal((n, n)).astype(dt)
            mx.eval(a, b)
            flops = 2 * n ** 3
            inner = 16 if n <= 1024 else 4
            t = time_fn(lambda: a @ b, warmup=3, iters=20, inner=inner)
            mm_rows.append({"dtype": name, "n": n, "flops": flops, **timing_dict(t),
                            "tflops_median": flops / t.median_s / 1e12,
                            "bytes_min": 3 * n * n * a.itemsize})
            print(f"matmul {name:8s} n={n:5d}: {mm_rows[-1]['tflops_median']:.2f} TFLOP/s")
            del a, b

    def best(rows, dtype):
        return max((r for r in rows if r["dtype"] == dtype), key=lambda r: r["tflops_median"])["tflops_median"]

    summary = {
        "fma_peak_tflops_fp32": best(fma_rows, "float32"),
        "fma_peak_tflops_fp16": best(fma_rows, "float16"),
        "matmul_best_tflops_fp32": best(mm_rows, "float32"),
        "matmul_best_tflops_fp16": best(mm_rows, "float16"),
        "matmul_best_tflops_bf16": best(mm_rows, "bfloat16"),
        "definition": "best median over the sweep; FMA counts as 2 FLOPs",
    }
    print(summary)
    save_results("compute", {"summary": summary, "fma": fma_rows, "matmul": mm_rows})


if __name__ == "__main__":
    main()
