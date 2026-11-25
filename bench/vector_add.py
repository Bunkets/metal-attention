"""Benchmark vector add (ours vs mx.add).  Writes results/vector_add.json.

Bytes moved = read a + read b + write out = 3 n * itemsize.
Run:  uv run python -m bench.vector_add
"""

from __future__ import annotations

import mlx.core as mx

from bench.harness import batch_size, cool_down, peak_read_gbps, require_ac_power, save_results, time_fn, timing_dict
from metal_attention.ops import basics

SIZES = [2 ** p for p in range(12, 27, 2)]  # 4K .. 64M elements
DTYPES = {"float32": mx.float32, "float16": mx.float16}


def main() -> None:
    require_ac_power()
    cool_down(5)
    peak = peak_read_gbps()
    rows = []
    for name, dt in DTYPES.items():
        for n in SIZES:
            a = mx.random.normal((n,)).astype(dt)
            b = mx.random.normal((n,)).astype(dt)
            mx.eval(a, b)
            nbytes = 3 * n * a.itemsize
            k = batch_size(n * a.itemsize)
            for impl, f in (("metal_vector_add", lambda: basics.vector_add(a, b)), ("mlx_add", lambda: a + b)):
                for mode, inner in (("single", 1), ("batched", k)):
                    t = time_fn(f, warmup=3, iters=30 if n >= 2**22 else 100, inner=inner)
                    gbps = nbytes / t.median_s / 1e9
                    rows.append({"impl": impl, "dtype": name, "n": n, "mode": mode, "calls_per_eval": inner,
                                 "bytes_moved": nbytes, **timing_dict(t), "gbps_median": gbps,
                                 "pct_of_peak_read": 100 * gbps / peak})
            r = [x for x in rows[-4:] if x["mode"] == "batched"]
            print(f"{name} n={n:9d}: ours {r[0]['gbps_median']:5.1f} GB/s   mx.add {r[1]['gbps_median']:5.1f} GB/s")
            del a, b
    save_results("vector_add", {"peak_read_gbps_used": peak, "rows": rows})


if __name__ == "__main__":
    main()
