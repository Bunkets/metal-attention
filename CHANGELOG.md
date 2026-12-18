# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-01

First public release: custom decode-attention kernels for Apple Silicon (Metal, called from Python through
MLX's `mx.fast.metal_kernel`), the benchmarks and raw results behind them, and an 8-chapter, 418-page technical
write-up.

**Attached to this release:** the combined book `metal-attention-book.pdf` (title page, contents, index of terms)
and the eight chapter PDFs (`ch00-roofline.pdf` … `ch07-kernel-to-model.pdf`). The book is licensed CC BY 4.0;
the code is Apache-2.0.

### Added

- **Package `metal-attention` 0.1.0** for macOS 14+ on Apple Silicon, Python ≥ 3.11 (tested only with 3.12). It depends only on `mlx`
  and `numpy`; the optional `[lm]` extra adds `mlx-lm` for the model integration. The 23 `.metal` kernel sources
  ship inside the package and are compiled at runtime by MLX. Tested with mlx 0.32.4, mlx-lm 0.32.2 and
  numpy 2.4.6 (exact pins in `uv.lock`).
- **Basics and probes:** vector add, reductions, softmax variants, and bandwidth / FMA-throughput probes used to
  measure the machine's memory and compute roofs (Chapters 0–1).
- **Decode attention** (`metal_attention.ops.attention.decode_attention`): every version from a naive kernel (v0)
  through a one-pass online-softmax kernel (v1) to the final split-K, GQA-aware flash-decoding kernel (v6),
  with an `auto` dispatch, support for decoding from a preallocated cache buffer, and float64 NumPy references in
  `metal_attention.reference` (Chapters 2–3).
- **Paged KV cache** (`metal_attention.kv_cache.PagedKVCache`): block tables, refcounted blocks, fork and
  copy-on-write, and a block-table decode kernel (Chapter 4).
- **Quantized KV cache** (`QuantKVCache`, `QuantPagedKVCache`): group-wise asymmetric int8 / int4 quantization
  with separate key and value bit widths (for example 8-bit keys, 4-bit values), quantize-on-append, and a decode
  kernel with dequantization fused in (Chapter 5).
- **Multi-head Latent Attention** (`metal_attention.ops.mla.mla_decode`): DeepSeek-V2-style decode on the
  compressed latent cache with query absorption, a staged kernel and a `simdgroup_matrix` (8×8 matrix-unit)
  kernel (Chapter 6).
- **mlx-lm integration** (`metal_attention.integration`): `patch_mlx_lm` / `unpatch_mlx_lm` route the Qwen2 and
  Llama attention of `mlx-lm` through these kernels, and `make_cache` builds fp16, int8, int4 or 8-bit-key /
  4-bit-value caches; `examples/generate.py` runs a real model (Chapter 7). With the fp16 cache,
  Qwen2.5-1.5B-Instruct-4bit produces the same 12-token greedy continuation as stock in the integration test,
  99.6 % teacher-forced top-1 agreement, and a perplexity of 22.596 vs 22.593.
- **Tests:** a pytest suite that checks every kernel against a float64 NumPy reference. Tests that need a Metal
  GPU are marked and skipped on machines without one (`METAL_ATTENTION_REQUIRE_GPU=1` turns that into an error).
  GitHub Actions CI runs the tests on macOS runners and builds the book on Linux.
- **Benchmarks and results:** one script per experiment in `bench/`, with every result committed as JSON (plus
  plots) in `results/`. Each JSON records the device, MLX version, git commit and power state; those written from
  2026-12-01 on also record load average and user idle time.
- **Measurement protocol:** a harness that heats the GPU before timing (short attention kernels ran 1.9–2.4× slower
  on a cold GPU), refuses to run on battery and waits for a quiet machine, and times compared implementations in
  interleaved rounds. Headline claims are additionally measured as **interleaved A/B ratios repeated in 5
  separate sessions** (`bench/ab_sessions.py`, `results/ab_summary.json`). Re-runs that check reproducibility
  are published beside the cited results (`results/rerun-2026-11-27-ac/`, `results/battery-2026-11-26/`).
- **The technical write-up** (Typst sources in `book/`, PDFs in `book/pdf/`): 0 GPUs, Apple Silicon, and the Roofline;
  1 Writing Your First Metal Kernels; 2 Attention from Scratch; 3 Online Softmax and Flash Decoding; 4 Paging the
  KV Cache; 5 Quantizing the Cache; 6 Multi-head Latent Attention; 7 From Kernel to Model. Each chapter covers
  derivations, code walkthroughs, results with figures and the bugs hit during development.
- **Lab notebook** (`PROGRESS.md`): the development log and 25 bugs and lessons.

### Results in brief

All timings measured on one Apple M2 (8 GB, macOS 15.6, MLX 0.32.4) on AC power (the perplexity numbers are
deterministic and come from a battery-powered run); see the README and the book for the full tables.

- At L = 32768 the final flash-decoding kernel takes 2–6 % less time than `mx.fast.scaled_dot_product_attention` on
  the Llama-3.2-1B, Qwen2.5-1.5B and Llama-3-8B attention shapes, in every one of 5 A/B sessions (median ratios
  0.936 / 0.978 / 0.968), with 8 independent calls per evaluation. With one call per evaluation the ratios are
  1.022 / 1.067 / 0.936 (one session): slower on two of the three shapes.
- An 8-bit-key / 4-bit-value cache costs +0.8 % perplexity on Qwen2.5-1.5B (22.77 vs 22.59) at 44 % of the fp16
  bytes; int4 keys break the model (perplexity 3280).
- MLA reduces the KV cache to 1,152 B per token per layer vs 10,240 B without it (DeepSeek-V2-Lite shape).

### Known limitations

- **Not faster end to end:** in mlx-lm the fp16 path is 2.6 % slower per decode step than stock at 2048
  tokens (A/B ratio 1.026, slower in every session), on par at 512 tokens and 2.7–10 % slower at 2048–16384
  tokens in single-session runs. This is not a drop-in speed-up for mlx-lm.
- **Short contexts are slower:** the `auto` dispatch is 1.099× SDPA's time on the Qwen2.5-1.5B shape at
  L = 1024 (overhead-bound; at this length `auto` runs the single-kernel one-pass v1).
- **Quantized cache is faster only on some shapes:** 0.801× / 0.805× of fp16 time (int8 / K8-V4) on Llama-3-8B
  at L = 32768, but 1.072× / 1.129× on Qwen2.5-1.5B; end to end the quantized caches cost 9–17 % of the fp16
  path's tokens per second. int4 keys are unusable with per-token groups on Qwen2.5.
- **Paging costs a few percent** (A/B at L = 32768: 1.066× on Qwen2.5-1.5B, 1.008× on Llama-3-8B).
- **MLA matrix-unit kernel** reaches at most 0.85 TFLOP/s, well below the 3.16 TFLOP/s fp16 matmul roof.
- **Scope:** decode only (no prefill kernel), batch size 1 end to end, Qwen2 and Llama model families only.
  The integration patches mlx-lm internals and is tested only with mlx-lm 0.32.2.
- **Platform:** macOS on Apple Silicon only; tested only on one M2 (MacBook Air, fanless). Whether GitHub's
  macOS runners provide a usable Metal device is not yet known; without one, CI runs only the CPU-safe tests.
- **Measurement variation:** single-session numbers typically move by up to ~10 % between sessions (an AC re-run
  measured the read roof at 90.4 vs 83.6 GB/s); small or short measurements moved by up to 2.6×. The end-to-end benchmark's peak memory
  reached 2.1 GiB at 16K tokens.

[0.1.0]: https://github.com/Bunkets/metal-attention/releases/tag/v0.1.0
