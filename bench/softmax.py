"""Benchmark row softmax (our two stable kernels) vs mx.softmax.  Writes results/softmax.json.

Shapes: rows x cols with rows * cols = 2^22 elements (16 MiB of fp32), so
every shape moves the same compulsory bytes (read x once + write once =
2 * n * itemsize); only the row length changes. Our threadgroup kernel reads
the row three times (max, sum, write); the SIMD-group kernel (rows <= 1024)
reads it once, holding it in registers.
Run:  uv run python -m bench.softmax
"""

from __future__ import annotations

import mlx.core as mx

from bench.harness import batch_size, cool_down, peak_read_gbps, require_ac_power, save_results, time_fn, timing_dict
from metal_attention.ops import basics

TOTAL = 2 ** 22
COLS = [32, 128, 512, 1024, 4096, 16384, 65536]
DTYPES = {"float32": mx.float32, "float16": mx.float16}


def main() -> None:
    require_ac_power()
    cool_down(5)
    peak = peak_read_gbps()
    rows = []
    for name, dt in DTYPES.items():
        for cols in COLS:
            r = TOTAL // cols
            x = mx.random.normal((r, cols)).astype(dt)
            mx.eval(x)
            s = x.itemsize
            compulsory = 2 * TOTAL * s
            k = batch_size(TOTAL * s)
            impls = {"metal_softmax_threadgroup": lambda: basics.softmax(x, variant="threadgroup")}
            if cols <= 32 * basics.SIMD_MAX_PER_LANE:
                impls["metal_softmax_simd"] = lambda: basics.softmax(x, variant="simd")
            impls["mlx_softmax"] = lambda: mx.softmax(x, axis=-1)
            for impl, f in impls.items():
                for mode, inner in (("single", 1), ("batched", k)):
                    t = time_fn(f, warmup=3, iters=50, inner=inner)
                    gbps = compulsory / t.median_s / 1e9
                    row = {"impl": impl, "dtype": name, "rows": r, "cols": cols, "mode": mode,
                           "calls_per_eval": inner, "compulsory_bytes": compulsory, **timing_dict(t),
                           "gbps_compulsory": gbps, "pct_of_peak_read": 100 * gbps / peak}
                    if impl == "metal_softmax_threadgroup":
                        row["actual_bytes_upper_bound"] = 4 * TOTAL * s  # 3 reads + 1 write, ignoring caches
                    rows.append(row)
            b = [q for q in rows[-2 * len(impls):] if q["mode"] == "batched"]
            print(f"{name} {r:7d}x{cols:<6d}: " + "  ".join(f"{q['impl']}={q['gbps_compulsory']:5.1f}" for q in b))
            del x
    save_results("softmax", {"peak_read_gbps_used": peak, "total_elements": TOTAL, "rows": rows})


if __name__ == "__main__":
    main()
