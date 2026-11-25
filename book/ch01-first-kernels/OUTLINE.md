# Chapter 1 outline (shared contract for all three part files)

Code commit for every listing and number: **9cea1a5** (`git show 9cea1a5:<path>`).
Numbers ONLY from results/vector_add.json, results/reduction.json, results/softmax.json (and, for the
roof, results/bandwidth.json summary.peak_read_gbps = 83.6 GB/s). Figures (results/plots/*.svg):
m1_reduction_progression, m1_reduction_vs_n, m1_vector_add, m1_softmax. Use
`#figure(image("../../results/plots/<name>.svg", width: ..), caption: ..) <fig:..>`.
Listings: use the `numbered(start)[```metal ...```]` helper from book/template.typ inside `code-listing`
exactly as Chapter 0 does (see book/ch00-roofline/part2.typ for the idiom). Verbatim code only.
Chapter 0 (book/ch00-roofline/*.typ, PDF book/pdf/ch00-roofline.pdf) already taught: GPU vs CPU, the Metal
execution model (thread/SIMD-group/threadgroup/grid, position variables, memory address spaces incl. MLX's
`constant` binding for inputs < 8 elements), Little's law, coalescing, arithmetic intensity, roofline,
benchmarking (lazy eval, mx.eval/synchronize, warmup, median/p10/p90, single vs batched, cache caveat,
memory cap on batching), and the probe kernels (copy/read_sum/fma_peak) + loader (@@header/@@body).
Refer back ("Section 0.5") instead of re-teaching; a one-sentence reminder is fine.

New in this chapter (define at first use): data race, barrier (`threadgroup_barrier`, mem_flags),
threadgroup memory as a scratchpad, reduction & associativity (and why float sum order changes results),
identity element, tree reduction / log2 depth, work vs span (informal), SIMD-group functions (simd_sum,
simd_max; lanes exchange registers), multi-pass reduction (partials), grid-stride loop (recall), template
parameters in metal_kernel (`template=[("T", dtype), ("OP", 0)]`), the `// @@include` mechanism, softmax,
overflow/underflow, float32/float16 ranges (max ≈ 3.4e38, 65504), log-sum-exp / max subtraction, shift
invariance, register arrays, latency-bound vs bandwidth-bound diagnosis (time-per-item test).

## part1.typ
= Learning objectives (objectives box, 5–8 bullets)
= Prerequisites and where this fits (what Ch. 0 gave us; map of M0–M7; this chapter = the toolbox
  attention needs: elementwise ops, reductions, softmax — attention IS a softmax over dot products)
= Motivation (concrete number: v1 serial reduction 7.2 GB/s vs 87.2 GB/s for v3 on the same 16M sum —
  same arithmetic, 12× apart; and short-row fp16 softmax 36 → 77/101 GB/s)
= From Python call to running kernel (how mx.fast.metal_kernel works: name, input_names, output_names,
  source=body, header; the generated signature — show the real generated text by running a tiny kernel
  with verbose=True on an 8-element input and quoting its output VERBATIM; template args become C++
  template params & get baked into the kernel name; JIT + cache per (dtype, template, shape-class);
  grid = total threads; output allocation; ensure_row_contiguous; init_value)
= Vector add, line by line (vector_add.metal + basics.vector_add; bounds check; why threadgroup 256;
  coalescing recap; intensity 1/12 (fp32) → bandwidth-bound; result: our vs mx.add figure)

## part2.typ
= Reductions (the problem; associativity; identity; float non-associativity with a tiny worked
  example by hand in fp32 or a toy 3-digit decimal format; multi-pass structure: partials per threadgroup)
= Version 1: serial (reduce_serial.metal walkthrough; barrier semantics and what goes wrong without
  it — data race; cost model: 256 dependent steps; one thread working)
= Version 2: tree in threadgroup memory (reduce_tree.metal; diagram (cetz) of the 8 rounds for 16
  elements; barrier per round; why power-of-two; work O(n) span O(log n))
= Version 3: SIMD-group intrinsics (reduce_common.metal threadgroup_reduce + reduce_simd.metal;
  diagram: 8 SIMD-groups → buf[8] → final simd_reduce; why the leading barrier matters for reuse)
= Version 4: more work per thread (reduce_simd_vec.metal; grid-stride + float4 + tail; MAX_GROUPS;
  load4 overloads for both address spaces; honest result: wins at mid sizes, not at 16M+)
= The Python driver (ops/basics.py reduce/_reduce_pass loop; template OP; passes count worked example
  for n = 2^24 with each variant)

## part3.typ
= Softmax (definition; why max subtraction; overflow thresholds with numbers: exp(88.7) ≈ fp32 max;
  exp(11.1) ≈ 65504; shift invariance proof (1 line); worked example by hand with x = [100, 99, 98] —
  naive overflows, stable gives [0.665, 0.245, 0.090] — VERIFY these by computation)
= softmax.metal: one threadgroup per row, three passes (walkthrough; strided columns = coalesced)
= softmax_simd.metal: one SIMD-group per row, row in registers (walkthrough; N template; padding with
  -inf; early return of whole SIMD-group; why no barriers; single read)
= Results (figures + interpretation: reduction progression 7.2→47.5→87.2 (12.1×) and v4 82.5;
  reduction vs n; vector add vs mx.add; softmax both dtypes; the latency-bound diagnosis: fp16 threadgroup
  kernel ~36 GB/s flat = half of fp32 → constant time per row; cache-inflated points ≥ ~96 GB/s exceed
  DRAM spec (8–16 MiB reused across batch) — say so honestly; where we beat / lose to MLX and why)
= Bugs and lessons (from PROGRESS.md: #5 constant address space (recall), #6 grid sizing, #8 short-row
  softmax latency-bound; plus any genuine M1 bug visible in PROGRESS.md; keep PROGRESS numbering)
= Summary
= Exercises (8–12: by-hand reduction trees, float associativity, barrier race spotting, passes count,
  softmax by hand, a coding task e.g. implement argmax or a mean reduction, modify softmax_simd for
  rows up to 2048, predict-then-measure; graded)
= Glossary
= Further reading (only certain sources: e.g. Mark Harris, "Optimizing Parallel Reduction in CUDA",
  NVIDIA presentation (2007); Apple, Metal Shading Language Specification; MLX documentation
  "Custom Metal Kernels"; Goldberg, "What Every Computer Scientist Should Know About Floating-Point
  Arithmetic", ACM Computing Surveys 1991. Verify each; omit any doubt.)
#appendix[ = Solutions to exercises ]
