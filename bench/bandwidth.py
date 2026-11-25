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
4. **Headline (robust):** ``HEADLINE_ROUNDS`` interleaved rounds of batched
   read / copy of 256 MiB (far larger than any on-chip cache, so every byte
   really comes from DRAM) with a cool-down between rounds. The headline is
   the median over rounds of each round's median; min/max show the spread.
5. **Sustained load:** read 256 MiB back to back for ``SUSTAIN_S`` seconds and
   log bandwidth over time. Our M2 is a *fanless* MacBook Air: does it throttle?

Bytes moved: copy = read N + write N = 2N; read = N (+ negligible partial sums).
Run:  uv run python -m bench.bandwidth
"""

from __future__ import annotations

import mlx.core as mx

import statistics
import time

from bench.harness import cool_down, require_ac_power, save_results, time_fn, timing_dict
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
HEADLINE_MIB = 256
HEADLINE_ROUNDS = 5
SUSTAIN_S = 60
COOL_S = 10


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


def headline(rounds: int) -> dict:
    x = make(HEADLINE_MIB)
    n = HEADLINE_MIB * MiB
    k_copy = max(1, min(BATCH, MAX_LIVE_OUT // n))
    per_round = {"read": [], "copy": [], "mlx_sum": []}
    for r in range(rounds):
        cool_down(COOL_S / 2)
        t = time_fn(lambda: probes.read_sum(x), warmup=2, iters=15, inner=BATCH)
        per_round["read"].append(gbps(n, t.median_s))
        t = time_fn(lambda: probes.copy(x), warmup=2, iters=15, inner=k_copy)
        per_round["copy"].append(gbps(2 * n, t.median_s))
        t = time_fn(lambda: mx.sum(x), warmup=2, iters=15, inner=BATCH)
        per_round["mlx_sum"].append(gbps(n, t.median_s))
        print(f"headline round {r}: " + "  ".join(f"{k}={v[-1]:.1f}" for k, v in per_round.items()))
    del x
    return {k: {"rounds_gbps": v, "median_gbps": statistics.median(v), "min_gbps": min(v), "max_gbps": max(v)}
            for k, v in per_round.items()}


def sustained(seconds: float) -> list[dict]:
    x = make(HEADLINE_MIB)
    out, t0 = [], time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        t = time_fn(lambda: probes.read_sum(x), warmup=0, iters=3, inner=BATCH)
        out.append({"t_s": time.perf_counter() - t0, "gbps": gbps(HEADLINE_MIB * MiB, t.median_s)})
    del x
    print(f"sustained: first {out[0]['gbps']:.1f}  last {out[-1]['gbps']:.1f}  "
          f"min {min(o['gbps'] for o in out):.1f} GB/s over {len(out)} samples")
    return out


def main() -> None:
    require_ac_power()
    cool_down(COOL_S)

    # 1. dispatch overhead
    tiny = make(1)[:1024]
    mx.eval(tiny)
    overhead = []
    for k in OVERHEAD_BATCHES:
        t = time_fn(lambda: probes.copy(tiny), warmup=5, iters=200, inner=k)
        overhead.append({"calls_per_eval": k, "bytes": 2 * 4096, **timing_dict(t)})
        print(f"overhead: {k:3d} calls/eval -> {t.median_s * 1e6:7.1f} us per call")

    # 2. size sweeps
    cool_down(COOL_S)
    rows = sweep("copy", COPY_SIZES, {"metal_copy_float4": probes.copy, "mlx_multiply_by_one": lambda x: x * 1.0})
    cool_down(COOL_S)
    rows += sweep("read", READ_SIZES, {"metal_read_sum_float4": probes.read_sum, "mlx_sum": mx.sum})

    # 3. parallelism sweep
    cool_down(COOL_S)
    threads_rows = []
    x = make(THREAD_SWEEP_MIB)
    for nt in THREAD_SWEEP:
        t = time_fn(lambda: probes.read_sum(x, n_threads=nt), warmup=3, iters=15, inner=BATCH)
        r = row("read", "metal_read_sum_float4", "batched", THREAD_SWEEP_MIB, THREAD_SWEEP_MIB * MiB, t)
        r["n_threads"] = nt
        threads_rows.append(r)
        print(f"read 256 MiB with {nt:8d} threads: {r['gbps_median']:6.1f} GB/s")
    del x

    # 4. headline (robust, interleaved rounds)
    head = headline(HEADLINE_ROUNDS)

    # 5. sustained
    cool_down(COOL_S)
    sus = sustained(SUSTAIN_S)

    summary = {
        "peak_read_gbps": head["read"]["median_gbps"],
        "peak_read_range_gbps": [head["read"]["min_gbps"], head["read"]["max_gbps"]],
        "peak_copy_gbps": head["copy"]["median_gbps"],
        "peak_copy_range_gbps": [head["copy"]["min_gbps"], head["copy"]["max_gbps"]],
        "mlx_sum_read_gbps": head["mlx_sum"]["median_gbps"],
        "dispatch_overhead_us_single": overhead[0]["median_s"] * 1e6,
        "sustained_min_gbps": min(o["gbps"] for o in sus),
        "definition": (f"median over {HEADLINE_ROUNDS} interleaved rounds (cool-down between) of the "
                       f"batched median, {HEADLINE_MIB} MiB, our Metal kernels"),
        "apple_spec_gbps": 100.0,
        "apple_spec_note": "Apple's published M2 unified-memory bandwidth (spec sheet, not measured here).",
    }
    print(summary)
    save_results("bandwidth", {"summary": summary, "headline": head, "dispatch_overhead": overhead,
                               "sweep": rows, "thread_sweep": threads_rows, "sustained": sus})


if __name__ == "__main__":
    main()
