"""Measure the M2's achievable memory bandwidth.  Writes results/bandwidth.json.

Experiments:

1. **Dispatch overhead.** Time a kernel that touches 4 KiB: the GPU work is
   ~nothing, so the time is the fixed cost of one ``mx.eval`` round trip.
   Repeat with k calls per eval to show how batching amortizes it.
2. **Size sweeps** for ``copy`` and ``read`` (1 MiB → 512 MiB / 1 GiB), each in
   two timing modes (see bench/harness.py):
     - ``single``:  one kernel per eval (includes dispatch overhead),
     - ``batched``: ``BATCH`` kernels per eval (throughput).
   Our Metal kernels and MLX built-ins (``x * 1.0`` and ``mx.sum``) side by side.
3. **Parallelism sweep:** read 256 MiB with 1K → 1M threads. Too few threads in
   flight cannot hide DRAM latency, and bandwidth collapses.
4. **Headline:** best *batched* median read bandwidth over sizes ≥ 128 MiB
   (far larger than any on-chip cache, so every byte really comes from DRAM).

Bytes moved: copy = read N + write N = 2N; read = N (+ negligible partial sums).
Run:  uv run python -m bench.bandwidth
"""

from __future__ import annotations

import mlx.core as mx

from bench.harness import save_results, time_fn, timing_dict
from metal_attention.ops import probes

MiB = 1 << 20
COPY_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]          # MiB of input
READ_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]     # MiB of input
THREAD_SWEEP = [256, 1024, 4096, 16384, 65536, 262144, 1048576]
THREAD_SWEEP_MIB = 256
HEADLINE_MIN_MIB = 128
BATCH = 16
# Batched mode keeps every output of the batch alive until the eval finishes,
# so cap the live outputs: k * output_bytes <= MAX_LIVE_OUT (spec: working set
# <= ~1.5 GB). A 512 MiB copy therefore runs with k = 1. (We learned this the
# hard way: 16 x 512 MiB copies = 8 GiB of outputs sent the M2 into swap.)
MAX_LIVE_OUT = 512 * MiB
OVERHEAD_BATCHES = [1, 2, 4, 8, 16, 32, 64]


def gbps(nbytes: int, seconds: float) -> float:
    return nbytes / seconds / 1e9


def make(mib: int) -> mx.array:
    x = mx.random.uniform(shape=(mib * MiB // 4,), dtype=mx.float32)
    mx.eval(x)
    return x


def iters_for(mib: int) -> int:
    return 100 if mib <= 16 else 40 if mib <= 128 else 15


def row(kind: str, impl: str, mode: str, mib: int, nbytes: int, t) -> dict:
    return {
        "kind": kind, "impl": impl, "mode": mode, "size_mib": mib, "bytes_moved": nbytes,
        **timing_dict(t),
        "gbps_median": gbps(nbytes, t.median_s),
        "gbps_at_p10_time": gbps(nbytes, t.p10_s),  # fast end of the distribution
        "gbps_at_p90_time": gbps(nbytes, t.p90_s),  # slow end
    }


def sweep(kind: str, sizes: list[int], impls: dict) -> list[dict]:
    rows = []
    for mib in sizes:
        x = make(mib)
        nbytes = (2 if kind == "copy" else 1) * mib * MiB
        out_bytes = mib * MiB if kind == "copy" else 0
        k = BATCH if out_bytes == 0 else max(1, min(BATCH, MAX_LIVE_OUT // out_bytes))
        for impl, f in impls.items():
            for mode, inner in (("single", 1), ("batched", k)):
                t = time_fn(lambda: f(x), warmup=3, iters=iters_for(mib), inner=inner)
                rows.append(row(kind, impl, mode, mib, nbytes, t) | {"calls_per_eval": inner})
        line = "  ".join(f"{r['impl']}/{r['mode']}={r['gbps_median']:5.1f}" for r in rows[-2 * len(impls):])
        print(f"{kind} {mib:5d} MiB  {line}")
        del x
    return rows


def main() -> None:
    # 1. dispatch overhead
    tiny = make(1)[:1024]
    mx.eval(tiny)
    overhead = []
    for k in OVERHEAD_BATCHES:
        t = time_fn(lambda: probes.copy(tiny), warmup=5, iters=200, inner=k)
        overhead.append({"calls_per_eval": k, "bytes": 2 * 4096, **timing_dict(t)})
        print(f"overhead: {k:3d} calls/eval -> {t.median_s * 1e6:7.1f} us per call")

    # 2. size sweeps
    rows = sweep("copy", COPY_SIZES, {"metal_copy_float4": probes.copy, "mlx_multiply_by_one": lambda x: x * 1.0})
    rows += sweep("read", READ_SIZES, {"metal_read_sum_float4": probes.read_sum, "mlx_sum": mx.sum})

    # 3. parallelism sweep
    threads_rows = []
    x = make(THREAD_SWEEP_MIB)
    for nt in THREAD_SWEEP:
        t = time_fn(lambda: probes.read_sum(x, n_threads=nt), warmup=3, iters=15, inner=BATCH)
        r = row("read", "metal_read_sum_float4", "batched", THREAD_SWEEP_MIB, THREAD_SWEEP_MIB * MiB, t)
        r["n_threads"] = nt
        threads_rows.append(r)
        print(f"read 256 MiB with {nt:8d} threads: {r['gbps_median']:6.1f} GB/s")
    del x

    # 4. headline
    def best(kind: str, impl: str) -> dict:
        c = [r for r in rows if r["kind"] == kind and r["impl"] == impl
             and r["mode"] == "batched" and r["size_mib"] >= HEADLINE_MIN_MIB]
        return max(c, key=lambda r: r["gbps_median"])

    br, bc = best("read", "metal_read_sum_float4"), best("copy", "metal_copy_float4")
    bm = best("read", "mlx_sum")
    summary = {
        "peak_read_gbps": br["gbps_median"],
        "peak_read_at_mib": br["size_mib"],
        "peak_copy_gbps": bc["gbps_median"],
        "peak_copy_at_mib": bc["size_mib"],
        "mlx_sum_best_read_gbps": bm["gbps_median"],
        "dispatch_overhead_us_single": overhead[0]["median_s"] * 1e6,
        "definition": (f"best batched (<= {BATCH} calls/eval) median over sizes >= "
                       f"{HEADLINE_MIN_MIB} MiB, our Metal kernels"),
        "apple_spec_gbps": 100.0,
        "apple_spec_note": "Apple's published M2 unified-memory bandwidth (spec sheet, not measured here).",
    }
    print(summary)
    save_results("bandwidth", {"summary": summary, "dispatch_overhead": overhead,
                               "sweep": rows, "thread_sweep": threads_rows})


if __name__ == "__main__":
    main()
