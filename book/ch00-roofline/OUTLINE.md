# Chapter 0 outline (shared contract for all three part files)

Code commit for every listing and number: **c8df901** (`git show c8df901:<path>` gives the exact file).
Numbers: ONLY from `results/bandwidth.json` and `results/compute.json` (at c8df901). Round sensibly
(e.g. 83.6 GB/s). Figures: `#figure(image("../../results/plots/<name>.svg", width: ..), caption: ...)`
with labels `<fig:...>`. Available plots: roofline, bandwidth_vs_size, thread_sweep, dispatch_overhead,
sustained_read, matmul_throughput.

Template helpers (book/template.typ): key-idea[..], pitfall[..], check[..], aside("Title")[..],
code-listing("path", lines: "a–b")[```metal ... ```], objectives(..), exercise("easy"|"medium"|"hard")[..],
solution[..], glossary(("term", [def]), ...), appendix[..]. Diagrams: `#import "@preview/cetz:0.4.2"`.
Headings: level-1 `=` are sections 0.1, 0.2, ... (numbered automatically). Do NOT emit a chapter title.

Terminology (use consistently, define at first use in part 1 unless noted):
thread, SIMD-group (32 threads; = NVIDIA "warp", mention once), threadgroup, grid, kernel,
device memory, threadgroup memory, registers, unified memory, DRAM, bandwidth (GB/s, 1 GB = 1e9 B),
latency, throughput, occupancy (informal), coalescing, arithmetic intensity (FLOP/byte),
roofline, ridge point, memory-bound / compute-bound, dispatch overhead, lazy evaluation,
warmup, synchronization, median / p10 / p90.

## part1.typ  (spec items 1–4, first half of concepts)
= Learning objectives   (objectives(...) box, 5–7 bullets)
= Prerequisites and where this fits  (project map: M0..M7, one paragraph; what reader needs)
= Motivation  (decode attention will be memory-bound; we need the ceiling; headline: our read
  kernel 83.6 GB/s median vs Apple's 100 GB/s spec; dispatch overhead ~0.25 ms; the
  question "how fast can this machine possibly go?")
= CPUs and GPUs  (latency-optimized vs throughput-optimized; many simple cores; worked analogy;
  Apple M2: 10-core GPU (system_profiler), 8 GB unified memory; unified memory: CPU+GPU share
  one DRAM pool, no PCIe copies — and what it does NOT mean)
= Metal's execution model  (kernel; grid of threads; threadgroups; SIMD-groups of 32 executing in
  lockstep; thread_position_in_grid etc.; memory spaces: registers, threadgroup, device, constant;
  cetz diagram of grid → threadgroups → SIMD-groups → threads; cetz diagram of memory hierarchy)
= Latency, bandwidth, and parallelism  (Little's law: bytes in flight = bandwidth × latency, worked
  example with an ASSUMED illustrative latency clearly labelled as illustrative; why we need many
  threads; coalescing: 32 threads × 16 B = 512 B contiguous; link to thread_sweep figure in part 3)

## part2.typ  (concepts second half, math, code walkthrough)
= Arithmetic intensity and the roofline model  (definition; derivation P = min(π, β·I);
  ridge point I* = π/β; worked examples by hand: vector add fp32 (I = 1/12), copy (0), matmul
  n×n (2n³ / 3n²·s), decode attention preview (I ≈ 1 FLOP/byte for fp16 — derive roughly, state it is
  previewed and done properly in Ch. 2); using our measured β = 83.6 GB/s and π = matmul best)
= Measuring a GPU correctly  (async execution; MLX lazy evaluation — graph built, nothing runs until
  mx.eval; mx.synchronize; JIT compile on first call → warmup; median vs mean; p10/p90; single
  dispatch vs batched (inner=k) and the cache caveat; memory budget of batching (bug); power/thermal)
= Code walkthrough  (listings verbatim from c8df901: ops/_loader.py (the @@header/@@body split),
  kernels/copy.metal, kernels/read_sum.metal (grid-stride loop, simd_sum), kernels/fma_peak.metal,
  ops/probes.py (metal_kernel call: inputs, grid = total threads NOT threadgroups, threadgroup,
  output_shapes/dtypes, template), bench/harness.py time_fn. Explain block by block. Mention
  MLX generates the kernel signature; the `constant` address-space behaviour for inputs < 8 elems.)

## part3.typ  (spec items 7–11)
= Results  (figures: bandwidth_vs_size, dispatch_overhead, thread_sweep, sustained_read,
  matmul_throughput, roofline. Interpret each: cache effects at small sizes for batched; overhead
  dominates single dispatch; parallelism needed (16K threads to saturate); sustained: dips but no
  thermal decline; matmul; FMA probe fp32 gap honestly as an open question; % of spec)
= Bugs and lessons  (from PROGRESS.md, symptom → diagnosis → fix → lesson; pick the 5–7 best)
= Summary  (one page)
= Exercises  (8–10; mix: by-hand roofline calcs, conceptual, coding against repo; graded)
= Glossary
= Further reading  (ONLY sources you are certain exist; e.g. Williams, Waterman, Patterson,
  "Roofline: An Insightful Visual Performance Model for Multicore Architectures", CACM 2009;
  Apple Metal Shading Language Specification; MLX docs "Custom Metal Kernels". Verify URLs with
  web-fetch if you cite a URL; otherwise give title/author/venue only.)
#appendix[ = Solutions to exercises  (full worked solutions) ]
