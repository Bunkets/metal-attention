# metal-attention — Project Spec

> **Audience of this file:** the AI agent (Claude Fable) building this project in Claude Code.
> **Owner:** a CS undergraduate who wants to (1) ship a high-quality open-source repo and (2) deeply learn
> everything in it. Both goals are equally important. A working repo with no teaching material is a failure;
> beautiful textbooks about code that doesn't work is also a failure.

---

## 1. Goal

Build **`metal-attention`**: a library of hand-written, benchmarked **attention kernels for Apple Silicon**,
written in **Metal** and exposed to Python through **MLX** (`mx.fast.metal_kernel`). Focus on the
**decode** phase of LLM inference (memory-bound, KV-cache-heavy), culminating in:

- an optimized decode-attention kernel (FlashDecoding-style split-K + online softmax),
- a **paged KV cache** decode kernel,
- a **quantized KV cache** (int8 / int4) decode kernel with dequantization fused in,
- an **MLA (Multi-head Latent Attention, DeepSeek-style)** decode kernel,
- end-to-end integration into a small model running via `mlx-lm`,
- honest benchmarks vs MLX's built-in attention (`mx.fast.scaled_dot_product_attention`).

Alongside the code, produce **one textbook-style PDF chapter per milestone** (see §6) that teaches the owner
everything that was done, from first principles.

---

## 2. Hardware & environment constraints (hard limits)

- **Machine:** Apple **M2**, **8 GB unified memory**, macOS (Darwin 24.x), arm64. No NVIDIA GPU. No cloud.
- Keep any single benchmark's working set **≤ ~1.5 GB**. Never load a model larger than ~3B params at 4-bit.
  If a test would exceed memory, shrink it — do not swap-thrash the machine.
- Python env: use **`uv`** (install via `brew install uv` if missing) with a project-local `.venv`.
  Pin versions in `pyproject.toml`. Record the exact MLX version in every benchmark result.
- MLX APIs evolve. **Before using any MLX API, verify its signature against the installed version**
  (`help(mx.fast.metal_kernel)`, the installed source, or the official docs). Never guess an API.
- PDF toolchain: **Typst** (`brew install typst`). Tell the owner before installing anything with brew.
  Fallback only if Typst is impossible: LaTeX via `tectonic`.
- Initialize a **git** repo at the start. Commit at least once per milestone with a descriptive message.
  Do **not** push anywhere or create a GitHub remote unless the owner asks.

---

## 3. Working agreements

1. **Correctness before speed.** Every kernel has a pure-MLX (or NumPy, fp32) reference implementation and a
   test suite before any optimization begins.
2. **Never fabricate numbers.** Every number in the README or a PDF chapter must come from a script in this
   repo that was actually run, saved as JSON under `results/`, and plotted by a script. If a result is
   disappointing, report it honestly and explain why.
3. **Never fabricate citations.** Cite only papers/docs you are confident exist (title, authors, year, arXiv
   id). If unsure, omit it.
4. **Keep a log.** Maintain `PROGRESS.md`: current milestone, what's done, what's next, open problems, and a
   short **"bugs & lessons"** list (real bugs hit, how they were diagnosed, how they were fixed). These feed
   directly into the textbook chapters — they are some of the most valuable teaching material.
5. **Finish each milestone fully** (code → tests → benchmarks → chapter PDF → commit) before starting the next.
   Work through all milestones without waiting for approval, unless blocked on a decision only the owner can
   make. After a context reset, re-read this file and `PROGRESS.md` before doing anything.
6. **Readable code over clever code.** This repo is also a teaching artifact. Comment the *why*, not the *what*.
   Metal source lives in `.metal` files (loaded as strings), not inline Python strings, so it is readable and
   syntax-highlighted.

---

## 4. Repository layout

```
metal-attention/
├── PROJECT_SPEC.md          # this file
├── CLAUDE.md                # pointer for agent sessions
├── PROGRESS.md              # running log (agent-maintained)
├── README.md                # public-facing: what, why, results, how to run
├── pyproject.toml
├── src/metal_attention/
│   ├── __init__.py
│   ├── kernels/             # *.metal source files
│   ├── ops/                 # Python wrappers around mx.fast.metal_kernel
│   ├── reference.py         # fp32 reference implementations of every op
│   ├── kv_cache/            # paged + quantized cache managers
│   └── integration/         # mlx-lm model patching
├── tests/                   # pytest; correctness vs reference, shape sweeps, edge cases
├── bench/                   # benchmark harness + one script per kernel
├── results/                 # JSON benchmark outputs (committed) + generated plots
├── book/
│   ├── template.typ         # shared Typst style for all chapters
│   ├── chNN-<slug>/         # chapter source (.typ), figures, listings
│   └── pdf/                 # compiled chapter PDFs (committed)
└── examples/                # small runnable demos
```

---

## 5. Milestones

Each milestone lists **build** work, **acceptance criteria**, and the **chapter** it produces.

### Milestone 0 — Setup & hardware characterization
**Build**
- Project skeleton, `uv` env, MLX installed, pytest running, Typst installed, `book/template.typ` created.
- `bench/harness.py`: warmup iterations, `mx.eval` / synchronization so GPU work is actually timed, median
  and p10/p90 over N runs, JSON output with machine/OS/MLX version metadata.
- Measure the M2's **achievable memory bandwidth** with a simple copy/read kernel (written in Metal via
  `mx.fast.metal_kernel`), and peak-ish compute with a matmul. This measured bandwidth is the ceiling every
  later kernel is graded against.

**Acceptance:** `pytest` passes; `bench/bandwidth.py` writes `results/bandwidth.json`; a roofline plot exists.

**Chapter 0 — "GPUs, Apple Silicon, and the Roofline":** what a GPU is vs a CPU; Apple's unified memory;
Metal's execution model (threads, SIMD-groups of 32, threadgroups, threadgroup memory, device memory);
latency vs bandwidth; arithmetic intensity; the roofline model, using the M2 numbers *we measured*; how to
benchmark a GPU correctly (async execution, warmup, sync); how MLX's lazy evaluation works.

### Milestone 1 — Metal kernel fundamentals
**Build:** via `mx.fast.metal_kernel`: vector add, a parallel reduction (sum/max) using threadgroup memory
and then SIMD-group intrinsics (`simd_sum`, `simd_max`), and a row-wise softmax. Test and benchmark each.

**Acceptance:** all match reference within tolerance; reduction shows measured speedup from naive →
threadgroup → SIMD-group versions.

**Chapter 1 — "Writing Your First Metal Kernels":** how `mx.fast.metal_kernel` turns source into a kernel;
grids and threadgroups; indexing; memory coalescing; reductions as trees; SIMD-group intrinsics; numerically
stable softmax (max-subtraction) and why it matters; dissecting each kernel line by line.

### Milestone 2 — Attention: the math and a naive kernel
**Build:** fp32 reference attention in `reference.py` supporting multi-head and **GQA** (grouped-query
attention); prefill vs decode shapes; a straightforward (unoptimized) Metal decode-attention kernel
(one query token, KV cache of length L).

**Acceptance:** tests across head dims {64, 128}, GQA ratios {1, 4, 8}, L ∈ {1, 7, 128, 1000, 4096},
fp16 and bf16 where supported. Benchmark vs `mx.fast.scaled_dot_product_attention`.

**Chapter 2 — "Attention from Scratch":** Q/K/V intuition; scaled dot-product attention derivation;
multi-head and GQA; what the KV cache is and why decode is memory-bound (compute its arithmetic intensity
and place it on the roofline from Ch.0); walkthrough of the naive kernel and why it's slow.

### Milestone 3 — Optimized decode attention (FlashDecoding-style)
**Build:** online softmax (single pass over KV); split the KV sequence across threadgroups (split-K) with a
second reduction kernel that merges partial (max, sum, output) triples; vectorized loads (`half4` etc.);
SIMD-group reductions; tune tile sizes. Record each optimization step as a separate, benchmarked variant so
the chapter can show the progression.

**Acceptance:** correct across the full M2 test sweep; report achieved GB/s as % of measured peak; plot of
each optimization step's speedup. Target: competitive with MLX's built-in SDPA for decode at long L — if it
doesn't get there, explain why with profiling evidence (Xcode Metal capture / GPU counters if feasible).

**Chapter 3 — "Online Softmax and Flash Decoding":** full derivation of the online softmax recurrence and
the merge rule for partial results (with a proof that it's exact); why split-K is needed when batch × heads
is small; occupancy; vectorized memory access; the optimization log with real numbers at each step.

### Milestone 4 — Paged KV cache
**Build:** a Python `PagedKVCache` (fixed-size blocks, free list, per-sequence block tables, append, fork /
copy-on-write for shared prefixes); a Metal decode kernel that reads KV through a block table.

**Acceptance:** results identical to contiguous-cache kernel; tests for non-multiple-of-block lengths, fork
semantics, many sequences; benchmark overhead of indirection vs contiguous, across block sizes.

**Chapter 4 — "Paging the KV Cache":** memory fragmentation in LLM serving; the virtual-memory analogy
(pages, page tables); the vLLM PagedAttention idea; prefix sharing and copy-on-write; how the indirection
changes memory access patterns and what it costs.

### Milestone 5 — Quantized KV cache
**Build:** int8 and int4 KV cache with per-group scales (and zero-points if used); quantize-on-append;
dequantize **inside** the attention kernel (fused). Support both contiguous and paged layouts if feasible.

**Acceptance:** report memory saved, speedup at long L, and accuracy impact (max/mean error vs fp16 output,
plus logit / perplexity delta on a small model in M7 if time allows).

**Chapter 5 — "Quantizing the Cache":** number formats (fp32/fp16/bf16/int8/int4); symmetric vs asymmetric
quantization; group-wise scales; why keys and values tolerate quantization differently; bit-packing int4;
why fusing dequant into the kernel is a win for memory-bound ops (back to the roofline).

### Milestone 6 — MLA decode
**Build:** reference MLA (latent KV compression, decoupled RoPE key part, and the "weight absorption" trick
used at decode time); a Metal decode kernel operating on the compressed latent cache.

**Acceptance:** matches reference; benchmark vs standard MHA/GQA decode at equivalent model shapes;
report KV-cache bytes per token for each.

**Chapter 6 — "Multi-head Latent Attention":** motivation (KV cache size); low-rank projection; why RoPE
complicates it and the decoupled-RoPE solution; the matrix-associativity derivation behind weight absorption;
how that changes the kernel's shape and arithmetic intensity.

### Milestone 7 — End-to-end integration & release polish
**Build:** patch a small `mlx-lm` model (≤ ~1.5B params, 4-bit; pick one that fits 8 GB comfortably) to use
our decode kernel (and quantized cache as an option). Verify generated logits match the stock implementation
within tolerance; measure tokens/sec and peak memory across context lengths. Finalize `README.md` with
results tables/plots, install & usage instructions, limitations, and "what I'd do next".

**Acceptance:** `examples/generate.py` runs end-to-end; README numbers all trace to `results/` files.

**Chapter 7 — "From Kernel to Model":** how an LLM decode loop works; where attention sits in a transformer
block; integrating a custom op; end-to-end vs kernel-level speedups (Amdahl's law with our measured numbers);
a retrospective of the whole project.

**Optional stretch (only if everything above is done):** a FlashAttention-style **prefill** kernel; sliding-window
attention; a short **Appendix: "From Metal to CUDA/Triton"** chapter mapping every concept to NVIDIA terms
(SIMD-group ↔ warp, threadgroup memory ↔ shared memory, etc.).

---

## 6. Textbook chapters (PDF) — specification

The owner is a CS undergraduate: comfortable programming (Java/OCaml/Python), knows basic data structures and
some linear algebra; has **never** written GPU code and does not know ML-systems vocabulary. Write for that
reader. The tone is a great textbook (think *Computer Systems: A Programmer's Perspective*): rigorous, clear,
concrete, encouraging — never hand-wavy, never padded.

**Every chapter must contain, in order:**
1. **Learning objectives** — 4–8 bullets, "After this chapter you can…".
2. **Prerequisites & where this fits** — what to know first, and a one-paragraph map of the project so far.
3. **Motivation** — the concrete problem this milestone solves, with a number from our measurements.
4. **Concepts from first principles** — build each idea up step by step. Define every term at first use.
   Include worked numeric examples (small enough to do by hand) and diagrams.
5. **Math** — full derivations where relevant (e.g., online softmax, weight absorption), each step justified.
6. **Code walkthrough** — the actual code from this repo, as listings, explained block by block. Listings must
   be taken from the files at the commit the chapter describes (state the commit hash) — never paraphrased code.
7. **Results** — figures generated by matplotlib from `results/*.json`, with interpretation: what the number
   means, why it is what it is, how close to the hardware limit.
8. **Bugs & lessons** — real bugs from `PROGRESS.md`: symptom → diagnosis → fix → general lesson.
9. **Summary** — key takeaways in one page.
10. **Exercises** — 6–12, mixing conceptual questions, by-hand calculations, and small coding tasks against the
    repo; graded easy/medium/hard. **Full solutions** in a chapter appendix.
11. **Glossary** for the chapter, and **Further reading** (real, verified sources only).

**Format & quality bar**
- Typst, shared `book/template.typ` (consistent typography, numbered sections/figures/equations, callout boxes
  for "Key idea", "Common pitfall", "Check your understanding").
- Diagrams: draw with Typst (e.g., the `cetz` package) or matplotlib — threadgroup layouts, memory hierarchy,
  tiling, block tables, etc. Every diagram must be correct to the actual implementation.
- Typical length 15–35 pages; length follows content, not a quota.
- Output: `book/pdf/chNN-<slug>.pdf`. After the final milestone also produce `book/pdf/metal-attention-book.pdf`
  combining all chapters with a title page, table of contents, and index of terms.
- **Verify every PDF before committing:** compile without warnings, render several pages to PNG and look at
  them (check figures, listings, math, no overflowing text), and re-read for technical accuracy against the code.

---

## 7. Definition of done

- [ ] All milestones 0–7 complete; `pytest` green; all benchmark scripts reproducible with one command each.
- [ ] `README.md` polished, with real results and plots.
- [ ] 8 chapter PDFs + the combined book PDF in `book/pdf/`.
- [ ] `PROGRESS.md` final entry summarizing the project, known limitations, and next steps.
- [ ] Clean git history, one or more commits per milestone. Nothing pushed.
