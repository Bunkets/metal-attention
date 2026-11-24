# PROGRESS

## Current milestone
**Milestone 0 — Setup & hardware characterization** (in progress)

## Status by milestone
| # | Milestone | Code | Tests | Bench | Chapter PDF | Commit |
|---|-----------|------|-------|-------|-------------|--------|
| 0 | Setup & hardware characterization | … | … | … | … | … |
| 1 | Metal kernel fundamentals | | | | | |
| 2 | Attention: math + naive kernel | | | | | |
| 3 | Flash-decoding | | | | | |
| 4 | Paged KV cache | | | | | |
| 5 | Quantized KV cache | | | | | |
| 6 | MLA decode | | | | | |
| 7 | E2E integration & release | | | | | |

## Log
- 2026-11-24 (later): brew-installed uv 0.13.9 + typst 0.15.1 (owner approved). `.venv` (Python 3.12) with
  mlx==0.32.4, numpy==2.4.6, matplotlib==3.11.2, pytest==9.2.0. Wrote kernel loader, probe kernels
  (copy / read_sum / fma_peak), `bench/harness.py` (single + batched timing), `bench/bandwidth.py`,
  `bench/compute.py`, `bench/plot_roofline.py`, tests, `book/template.typ`.
  **Benchmark runs so far are INVALID** — taken on battery at ≤ 9% charge on a fanless MacBook Air
  (Mac14,15); results noisy and inconsistent (see bugs #3–#4). Must rerun on AC power.
- 2026-11-24: Session start. Machine: Apple M2, 8 GB, macOS 15.6 (Darwin 24.6), Xcode Metal toolchain present.
  `uv` and `typst` not installed; system Python 3.13 (miniforge), MLX not installed. git repo initialized.

## Next
- On AC power: run tests, rerun `bench.bandwidth` and `bench.compute` (with cooldowns / repeat rounds),
  plot, commit M0 code; then write Chapter 0 (workflow: draft → independent reviews → fix), compile, verify.

## Open problems
- fp32 FMA probe (1.47 TFLOP/s) < fp32 matmul (2.82) and fp16 matmul (1.43) < fp32 matmul in the battery
  run — re-check on AC before interpreting (register pressure of 8×float4 chains is a hypothesis).
- `mx.sum` batched at 128 MiB reads at ~15 GB/s, reproduced twice. Investigate (not our kernel).

## Bugs & lessons
<!-- Format: **symptom** → diagnosis → fix → lesson -->
1. **`ValueError: Invalid template argument` when passing `("T4", "half4")` to a metal_kernel** →
   MLX 0.32.4 template args must be `Dtype`, `int` or `bool` (checked the `__call__` signature) →
   pass only `("T", dtype)` and write `using T4 = vec<T, 4>;` in the kernel body →
   *Lesson:* verify the API of the installed version; derive types inside Metal instead of passing strings.
2. **1 MiB copy "ran at 9 GB/s", 10× below large copies** → timing a 4 KiB kernel gave ~188 µs per
   eval regardless of size: the time was the fixed CPU→GPU→CPU round trip of `mx.eval` + `mx.synchronize`,
   not data movement → added `inner=k` to `time_fn` (k independent calls per eval); per-call cost drops to
   ~11 µs at k=32 → *Lesson:* small kernels are latency-bound; always state whether a number is
   single-dispatch or throughput (batched). Batched numbers on small inputs can be cache-inflated.
3. **Bandwidth bench drove the M2 into 9 GB of swap** → batched mode keeps all k outputs alive until the
   eval completes; 16 × 512 MiB copy outputs = 8 GiB → cap k so k·output_bytes ≤ 512 MiB
   (`MAX_LIVE_OUT`) → *Lesson:* batching for throughput multiplies the working set; budget memory first.
4. **Same benchmark gave 85 GB/s one run and 42 GB/s the next; 4096² matmul fell to 1.09 TFLOP/s late in
   the run** → machine is a fanless MacBook Air running on battery at 9%, and it entered system sleep
   during a run (`pmset -g log`) → rerun on AC power with cooldowns → *Lesson:* record power source and
   check thermal/power state; a laptop's benchmark numbers are only as good as its power and cooling.
5. **Metal compile error `reinterpret_cast from 'const constant float *' to 'const device float4 *'` only for
   4-element inputs** → printed generated signatures with `verbose=True`: MLX 0.32.4 binds inputs with
   < 8 elements as `const constant T*`, ≥ 8 as `const device T*` → overloaded `load_float4` helper for both
   address spaces → *Lesson:* Metal pointers carry an address space; test tiny shapes, they take other code paths.
