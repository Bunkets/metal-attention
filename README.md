# metal-attention

[![CI](https://github.com/YOUR-GITHUB-USER/metal-attention/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR-GITHUB-USER/metal-attention/actions/workflows/ci.yml)
![version 0.1.0](https://img.shields.io/badge/version-0.1.0-blue)
![platform: macOS on Apple Silicon](https://img.shields.io/badge/platform-macOS%20%7C%20Apple%20Silicon-lightgrey)
[![code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-green)](LICENSE)
[![book: CC BY 4.0](https://img.shields.io/badge/book-CC%20BY%204.0-green)](book/LICENSE.md)

**Hand-written decode-attention kernels for Apple Silicon, in Metal, called from Python through MLX, plus a
418-page textbook that builds them from first principles.**

The kernels cover the attention step of LLM token generation (one new query token against a long KV cache):
flash-decoding, a paged KV cache, an int8/int4 quantized KV cache, and DeepSeek-style Multi-head Latent
Attention. They plug into [`mlx-lm`](https://github.com/ml-explore/mlx-lm) and run a real model.
Every kernel is checked against a float64 NumPy reference; the attention kernels are benchmarked against MLX's
own `mx.fast.scaled_dot_product_attention` (SDPA) or against our fp16 kernel. The book, [**_metal-attention_**](book/pdf/metal-attention-book.pdf),
walks through the code line by line: GPU and roofline basics, first Metal kernels, attention, online softmax,
paging, quantization, MLA, and model integration. It includes the 25 real bugs hit along the way and exercises
with solutions. **The book is probably the most useful part of this repository.**

**Who it is for:** ML-systems engineers and students with an Apple Silicon Mac who want to understand how
decode-attention kernels work and how to measure them honestly. It is a **learning and reference
implementation**, not a drop-in speed-up:

* At long context (L = 32768) the flash-decoding kernel **takes 2–6 % less time than `mx.fast` SDPA** (A/B time
  ratios 0.94–0.98) on three model shapes, in every one of 5 separate measurement sessions.
* At short context our `auto` dispatch is **slower** than SDPA (A/B at L = 1024: 1.099× SDPA's time on the
  Qwen2.5-1.5B shape).
* **End to end in mlx-lm it is slower than stock**: 2.6 % per decode step at 2048 tokens (A/B), and
  2.7–10 % fewer tokens/s at 2048–16384 tokens (single session).
* The quantized KV cache saves memory (8-bit keys with 4-bit values use 44 % of the fp16 bytes at +0.8 % perplexity) but is
  faster than fp16 only on some shapes (Llama-3-8B); elsewhere it is slower.

All numbers come from one machine (Apple M2, 8 GB) and are read from JSON files in [`results/`](results/);
see [Results](#results) and [How the numbers were measured](#how-the-numbers-were-measured).

**Try it in a minute** (macOS on Apple Silicon): `pip install "metal-attention @ git+https://github.com/YOUR-GITHUB-USER/metal-attention"`,
then run the snippet in [Quick start](#quick-start). Or just [read the book (PDF)](book/pdf/metal-attention-book.pdf).

## Contents

- [What you get](#what-you-get)
- [Read the book](#read-the-book)
- [Install](#install)
- [Quick start](#quick-start)
- [Results](#results)
- [Is this for me? Limitations](#is-this-for-me-limitations)
- [How the numbers were measured](#how-the-numbers-were-measured)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [Citing](#citing)
- [License](#license)

## What you get

* **Flash-decoding kernel** (online softmax, split-K, GQA-aware head chunking), with every intermediate version
  kept (naive v0 to final v6) so you can see what each optimization bought. At long context it matches or beats
  `mx.fast.scaled_dot_product_attention` on three model shapes.
* **Paged KV cache** (block tables, refcounted blocks, fork and copy-on-write) with a block-table decode kernel.
* **Quantized KV cache** (int8 / int4, group-wise, separate key and value bit widths) with dequantization fused
  into the kernel, and a real-model study of why keys and values tolerate quantization differently.
* **Multi-head Latent Attention** (DeepSeek-V2 style) decode on the compressed latent cache, including a
  `simdgroup_matrix` (8×8 matrix-unit) kernel.
* **End-to-end integration** into `mlx-lm` (tested with Qwen2.5-1.5B-Instruct-4bit): near-identical logits to stock
  (teacher-forced top-1 agreement 99.6 %), matching perplexity.
* **Benchmarks and raw results**: one script per experiment in [`bench/`](bench/), JSON output and plots in
  [`results/`](results/), a measurement harness that heats the GPU and waits for a quiet machine, and a
  multi-session interleaved A/B protocol for headline claims.
* **The book**: 8 chapters, 418 pages, Typst sources and PDFs in [`book/`](book/).
* **The lab notebook**: [`PROGRESS.md`](PROGRESS.md), with the progress log and 25 bugs and lessons.

## Read the book

The combined PDF is [`book/pdf/metal-attention-book.pdf`](book/pdf/metal-attention-book.pdf) (title page,
contents, index of terms). Each chapter is also a separate PDF in [`book/pdf/`](book/pdf/), and every
[GitHub Release](https://github.com/YOUR-GITHUB-USER/metal-attention/releases) has the PDFs attached. The book is
not included in the pip package.

| # | chapter | PDF |
|---|---|---|
| 0 | GPUs, Apple Silicon, and the Roofline | [ch00-roofline.pdf](book/pdf/ch00-roofline.pdf) |
| 1 | Writing Your First Metal Kernels | [ch01-first-kernels.pdf](book/pdf/ch01-first-kernels.pdf) |
| 2 | Attention from Scratch | [ch02-attention.pdf](book/pdf/ch02-attention.pdf) |
| 3 | Online Softmax and Flash Decoding | [ch03-flash-decoding.pdf](book/pdf/ch03-flash-decoding.pdf) |
| 4 | Paging the KV Cache | [ch04-paged-kv.pdf](book/pdf/ch04-paged-kv.pdf) |
| 5 | Quantizing the Cache | [ch05-quantized-kv.pdf](book/pdf/ch05-quantized-kv.pdf) |
| 6 | Multi-head Latent Attention | [ch06-mla.pdf](book/pdf/ch06-mla.pdf) |
| 7 | From Kernel to Model | [ch07-kernel-to-model.pdf](book/pdf/ch07-kernel-to-model.pdf) |

Each chapter has learning objectives, derivations, line-by-line code walkthroughs (pinned to a commit),
results with figures from `results/`, the real bugs from [`PROGRESS.md`](PROGRESS.md), and exercises with
full solutions. The book is licensed [CC BY 4.0](book/LICENSE.md). The project was built in milestones 0–7, one per
chapter, so "Milestone N" or `mN_` in file names corresponds to Chapter N.

## Install

**Requirements:** should work on macOS 14 or later on any Apple Silicon Mac with Python ≥ 3.11 (the package
classifiers list 3.11–3.13); tested only on an M2 running macOS 15.6 with Python 3.12. The kernels are Metal, so
they do not run on Linux, Windows or Intel Macs, even though pip may install MLX there.

With pip, from GitHub:

```bash
python3 -m venv .venv && source .venv/bin/activate

pip install "metal-attention @ git+https://github.com/YOUR-GITHUB-USER/metal-attention"        # kernels only
pip install "metal-attention[lm] @ git+https://github.com/YOUR-GITHUB-USER/metal-attention"    # + mlx-lm integration
```

* The core package depends only on `mlx` and `numpy`.
* The `[lm]` extra adds `mlx-lm`. You need it for `metal_attention.integration`, `examples/generate.py`
  and the end-to-end benchmarks. Without it, importing `metal_attention.integration` raises an `ImportError`
  that tells you what to install.
* **Tested versions:** mlx 0.32.4, mlx-lm 0.32.2, numpy 2.4.6. pip installs the newest releases, which may
  differ. In particular, the integration patches mlx-lm internals that a newer mlx-lm may change.

From a clone with [uv](https://docs.astral.sh/uv/), with the exact versions used for every result in
this repository (pinned in `uv.lock`):

```bash
git clone https://github.com/YOUR-GITHUB-USER/metal-attention
cd metal-attention
uv sync                 # Python 3.12 (.python-version) + package + mlx-lm + test/benchmark deps, from uv.lock
uv run pytest -q        # kernels vs a float64 NumPy reference
```

The integration tests and the end-to-end benchmark use `mlx-community/Qwen2.5-1.5B-Instruct-4bit`
(~880 MB, downloaded on first use into the Hugging Face cache). The tests skip if it is not present. Tests that
need a Metal GPU are skipped (not failed) on a machine without one; set `METAL_ATTENTION_REQUIRE_GPU=1` to make
that an error. To rebuild the book you also need [Typst](https://typst.app/) 0.15.1 (for example
`brew install uv typst`).

## Quick start

```python
import mlx.core as mx
import numpy as np
from metal_attention.ops.attention import decode_attention
from metal_attention.reference import decode_attention as decode_attention_ref

B, Hq, Hkv, L, D = 1, 12, 2, 4096, 128                  # Qwen2.5-1.5B attention shape (GQA 6:1)
q = mx.random.normal((B, Hq, D)).astype(mx.float16)     # one new token per sequence
k = mx.random.normal((B, Hkv, L, D)).astype(mx.float16) # cached keys
v = mx.random.normal((B, Hkv, L, D)).astype(mx.float16) # cached values

out = decode_attention(q, k, v)                         # (B, Hq, D); variant="auto" picks the kernel
ref = decode_attention_ref(q, k, v)                     # float64 NumPy reference
print(out.shape, float(np.abs(np.array(out, dtype=np.float64) - ref).max()))
```

`decode_attention` takes `q` as (B, Hq, D) or (B, Hq, 1, D) and `k`, `v` as (B, Hkv, L, D), where Hq is a
multiple of Hkv (the optimized kernels also need D to be a multiple of 32). `variant=` selects one of the kernel versions from the book: `"naive"` (v0), `"online"` (v1), `"split"` (v2),
`"split_gqa"` (v3), `"split_gqa_hc"` (v4), `"split_gqa_tg"` (v5), `"split_gqa_tg_vec"` (v6); the list is
`metal_attention.ops.attention.DECODE_VARIANTS`. The default `"auto"` uses the single-kernel v1 up to L = 2048
and the split-K v6 above. The NumPy
reference accepts (B, Hq, D) only. The top-level `metal_attention` package exports only `__version__`; import
from the submodules.

Run a real model with the kernels (needs the `[lm]` extra and a clone of the repository for the example; from a
uv clone, prefix the commands with `uv run`):

```bash
python examples/generate.py --prompt "Explain the roofline model." --cache fp16
python examples/generate.py --cache k8v4      # 8-bit keys, 4-bit values
python examples/generate.py --cache stock     # mlx-lm's own path, for comparison
```

The first run downloads `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (~880 MB) into the Hugging Face cache;
`--model` picks another Qwen2 or Llama mlx-lm model.

Other entry points:

| what | where |
|---|---|
| paged KV cache + decode | `metal_attention.kv_cache.PagedKVCache`, `metal_attention.ops.paged.paged_decode` |
| quantized KV cache + decode | `metal_attention.kv_cache.QuantKVCache`, `metal_attention.ops.quant.quant_decode` (also `QuantPagedKVCache` / `quant_paged_decode`) |
| MLA decode | `metal_attention.ops.mla.mla_decode` |
| mlx-lm integration | `metal_attention.integration.patch_mlx_lm`, `unpatch_mlx_lm`, `make_cache(model, "fp16" \| "int8" \| "k8v4" \| ...)` |
| NumPy references | `metal_attention.reference` |

## Results

Measured on **Apple M2 (10-core GPU), 8 GB unified memory, MacBook Air (Mac14,15, fanless), macOS 15.6,
MLX 0.32.4, mlx-lm 0.32.2**. Timings were measured on AC power (the perplexity numbers come from a battery-powered
run; they are deterministic). Every number below is read from a JSON file in [`results/`](results/) written by a
script in [`bench/`](bench/); the book cites the same files. Single-session numbers typically move by up to ~10 %
between sessions (p10–p90 of a full Ch. 0–1 re-run: 0.81–1.12×), and small or short measurements by much more
(up to 2.6×), so the headline comparisons were also measured as a 5-session interleaved A/B (see [How sure are these claims?](#how-sure-are-these-claims)).

### Machine roofs (Chapter 0)

`results/bandwidth.json`, `results/compute.json`

| quantity | value |
|---|---|
| read bandwidth (median of 5 interleaved rounds, 256 MiB) | **83.6 GB/s** (rounds 82.6–87.6); Apple spec 100 GB/s |
| copy bandwidth | 84.9 GB/s |
| best `mx.matmul` | 3.16 TFLOP/s fp16, 2.80 TFLOP/s fp32 |

![Roofline of the M2 GPU](results/plots/roofline.png)

### Flash decoding (Chapters 2–3)

Decode attention, fp16, B = 1, L = 32768: effective KV bandwidth (`results/decode_flash.json`)

| shape | naive (v0) | one pass (v1) | final (v6) | `mx.fast` SDPA | v6 speed / SDPA speed |
|---|---|---|---|---|---|
| Llama-3.2-1B (32q / 8kv, D 64) | 18.3 GB/s | 68.2 | **81.2** | 76.9 | 1.06 |
| Qwen2.5-1.5B (12q / 2kv, D 128) | 26.0 | 42.7 | **69.5** | 68.9 | 1.01 |
| Llama-3-8B (32q / 8kv, D 128) | 19.2 | 35.1 | **85.9** | 81.6 | 1.05 |

Across all context lengths the `auto` dispatch runs at 0.82–1.07× SDPA's speed (bandwidth ratio; > 1 = ours
faster): on par at long context, slower at short context, where every kernel is overhead-bound (`auto` uses the
single-kernel v1 up to L = 2048, split-K v6 above). This single-session short-L gap is larger than the A/B
measurement below (Qwen, L = 1024: 0.85× speed here vs 1.099× time in the A/B).

![Optimization log, v0 to v6](results/plots/m3_optimization_log.png)

### Paged KV cache (Chapter 4)

`results/decode_paged.json`: the block-table indirection costs a median +3.8 % vs the contiguous kernel
(72 points; +1.2 … +10.3 % where measurably slower; the only negative values, down to −5.6 %, are at Qwen
L = 1024, within noise), almost independent of block size 8–256. For a batch of 8 sequences of 256…8192 tokens, the paged kernel takes 706 / 425 / 1124 µs
vs 1719 / 937 / 3408 µs for a contiguous cache padded to the longest sequence (Llama-3.2-1B / Qwen2.5-1.5B /
Llama-3-8B shapes), and allocates 40 / 20 / 80 MiB instead of 128 / 64 / 256 MiB.

### Quantized KV cache (Chapter 5)

`results/kv_quant_quality.json`: Qwen2.5-1.5B, teacher-forced, 1024 tokens

| cache | perplexity | bytes / token / KV head (D 128) |
|---|---|---|
| stock fp16 | 22.59 | 512 |
| ours fp16 | 22.60 | 512 |
| int8 (group 32) | 22.72 | 288 |
| **K int8 / V int4** | **22.77** | **224** |
| int4 (group 32) | 3280 (broken) | 160 |

int4 *keys* destroy the model (keys have outlier channels: up to 72× the median channel); int4 *values*
are fine (+0.7 %). Speed (`results/decode_quant.json`): fewer bytes help only where the fp16 kernel
is limited by bytes rather than by per-key work (Llama-3-8B shape: 1.28–1.38× at L = 32768); elsewhere (at
L = 32768) the fused kernel is 0.85–0.92× of fp16. Chapter 5 explains why.

### Multi-head Latent Attention (Chapter 6)

`results/decode_mla.json`, DeepSeek-V2-Lite shape (16 heads, latent 512 + RoPE 64): the KV cache takes
1,152 B per token per layer vs 10,240 B without MLA. At L = 32768 our matrix-unit kernel takes 1414 µs
(1467 µs incl. absorption and W_UV) vs 3593 µs for 16-head MHA with D = 128 (ours) and 3225 µs (SDPA). A GQA cache with 2 KV heads (1,024 B per
token per layer) is faster still: 606 µs with our v6 kernel. MLA beats MHA at equal head count, not GQA.

### End to end in mlx-lm (Chapter 7)

`results/e2e.json`: Qwen2.5-1.5B-Instruct-4bit, greedy decode, tokens/s

| context | stock tok/s | ours fp16 | ours int8 | ours K8/V4 | KV cache fp16 → K8/V4 |
|---|---|---|---|---|---|
| 512 | 70.6 | 70.9 | 59.0 | 58.7 | 21.0 → 9.2 MiB |
| 2048 | 67.4 | 65.6 | 58.2 | 57.0 | 63.0 → 27.6 MiB |
| 8192 | 59.0 | 53.7 | 48.8 | 46.6 | 231 → 101 MiB |
| 16384 | 50.2 | 45.2 | 41.1 | 39.8 | 455 → 199 MiB |

With our fp16 kernels the model produces the same greedy continuation as stock on the integration test's prompt
(12 tokens), teacher-forced top-1 agreement of 99.6 % with stock (max |Δlogit| 0.066 over 960 positions,
`results/kv_quant_quality.json`) and a perplexity of 22.596 vs 22.593. End to end it is on par with stock at 512 tokens (0.3 % faster) and 2.7–10 % slower at
2048–16384 tokens. The quantized caches save memory but cost 9–17 % of the fp16 path's tokens per second.

### How sure are these claims?

A ratio measured in one session can be off by more than the effect it reports (re-running the quantized, MLA
and end-to-end benchmarks on AC instead of battery moved single rows by up to 2.2×, and a same-conditions re-run
of Ch. 0–1 moved small transfers by up to 2.6×; see
[How the numbers were measured](#how-the-numbers-were-measured)). So each headline claim was also measured as an
**interleaved A/B ratio**, time(ours) / time(baseline), with both sides timed back to back in every round (order
alternating): 15 rounds of 8 calls per evaluation for kernels (fp16, B = 1, batched timing, L = 32768, or 1024
for `auto`), 4 rounds for end to end. This was repeated in 5 separate sessions about an hour apart on 2026-12-01
(AC, quiet machine; `results/ab/`, summary `results/ab_summary.json`). This is a different measurement from the
per-L tables above. Ratio < 1: ours faster.

| comparison (L) | median of 5 session medians | session range | verdict |
|---|---|---|---|
| v6 vs SDPA, Llama-3.2-1B (32768) | 0.936 | 0.931–0.964 | ours faster in every session |
| v6 vs SDPA, Qwen2.5-1.5B (32768) | 0.978 | 0.942–0.989 | ours faster in every session |
| v6 vs SDPA, Llama-3-8B (32768) | 0.968 | 0.953–0.978 | ours faster in every session |
| `auto` vs SDPA, Qwen2.5-1.5B (1024) | 1.099 | 1.087–1.118 | ours slower in every session |
| `auto` vs SDPA, Llama-3-8B (1024) | 1.017 | 0.914–1.038 | mixed |
| paged (block 16) vs contiguous v6, Qwen2.5-1.5B (32768) | 1.066 | 1.048–1.076 | ours slower in every session |
| paged (block 16) vs contiguous v6, Llama-3-8B (32768) | 1.008 | 1.001–1.024 | ours slower in every session |
| int8 g32 vs fp16 v6, Qwen2.5-1.5B (32768) | 1.072 | 1.051–1.086 | ours slower in every session |
| K8/V4 g32 vs fp16 v6, Qwen2.5-1.5B (32768) | 1.129 | 1.114–1.141 | ours slower in every session |
| int8 g32 vs fp16 v6, Llama-3-8B (32768) | 0.801 | 0.767–0.810 | ours faster in every session |
| K8/V4 g32 vs fp16 v6, Llama-3-8B (32768) | 0.805 | 0.764–0.816 | ours faster in every session |
| end to end, our fp16 vs stock mlx-lm, median decode step (2048) | 1.026 | 1.025–1.030 | ours slower in every session |

![A/B ratios across sessions](results/plots/ab_ratios.png)

Every qualitative claim above survives: v6 beats SDPA at long context on all three shapes (2–6 % less time), `auto` is
slower at short context on Qwen and a toss-up on Llama-3-8B, paging costs a few percent, quantization pays only on
Llama-3-8B (A/B: 1.25× for int8, 1.24× for K8/V4), and our fp16 model path is 2.6 % slower than stock.

## Is this for me? Limitations

**Use it** to learn how decode attention, flash decoding, KV-cache paging, KV quantization and MLA work on a GPU;
as a readable reference for writing Metal kernels with `mx.fast.metal_kernel`; or as an example of benchmarking
GPU kernels with honest error bars. **Do not use it** expecting faster inference than stock mlx-lm: end to end it
is slower.

* **Short contexts:** below a few thousand keys decode attention is overhead-bound; at L ≤ 4096 our `auto`
  dispatch (single-kernel v1 up to L = 2048, split-K v6 at 4096) runs at 0.82–0.88× SDPA's speed on the Qwen
  shape (A/B at L = 1024: 1.099× SDPA's time, slower in every session), and end to
  end the fp16 path is on par with stock mlx-lm at 512 tokens and 2.7–10 % slower at 2048–16384.
* **Quantized cache speed:** reading fewer bytes only pays off when the quantized kernel's per-key work stays
  below the fp16 kernel's time (being at the memory roof is neither necessary nor sufficient). On most shapes our
  fused-dequant kernel is limited by per-key work, and quantize-on-append adds ~8 small MLX ops per layer per
  token.
* **int4 keys** are unusable with per-token groups on Qwen2.5 (outlier channels); use 8-bit keys.
* **MLA matrix-unit kernel** reaches at most 0.85 TFLOP/s, well below the 3.16 TFLOP/s fp16 matmul roof.
* **Measurement:** numbers move more between sessions than within one (see
  [How the numbers were measured](#how-the-numbers-were-measured)). Read single-session per-L numbers as ±~10 % at best (small or short measurements moved by up to 2.6×);
  the headline comparisons are backed by the 5-session A/B table above. The end-to-end benchmark's peak memory
  reached 2.1 GiB at 16K tokens, above the project's 1.5 GB working-set guideline (the 4-bit model alone is
  ~0.88 GB).
* **Scope:** decode only (one query token per step), batch size 1 end to end; no prefill kernel; Qwen2 and Llama model families only
  in the integration; one machine (M2) only. Other Apple GPUs may behave differently.
* **mlx-lm coupling:** `patch_mlx_lm` replaces `scaled_dot_product_attention` in mlx-lm's `qwen2` and `llama`
  modules; it is tested with mlx-lm 0.32.2 and may break with later releases.

**What I'd do next:** amortize per-key work (several keys per SIMD-group iteration) so compression pays
everywhere; per-channel key quantization; a fused quantize-on-append kernel; one-launch decode for short
contexts; tune the MLA matrix-unit kernel (keep Q in registers, larger tiles); a FlashAttention-style prefill
kernel.

## How the numbers were measured

* **Machine:** Apple M2 (10-core GPU), 8 GB unified memory, MacBook Air (Mac14,15, fanless), macOS 15.6,
  MLX 0.32.4, mlx-lm 0.32.2. Every result JSON (except the two `comparison.json` summaries) records the device,
  macOS and MLX version, git commit (often with uncommitted changes, marked `-dirty`) and power state; files
  written since 2026-12-01 (the Ch. 5–7 AC re-runs and the A/B sessions) also record load average and user idle
  time. The mlx-lm version is not recorded per file (it is pinned in `uv.lock`).
* **Hot GPU:** benchmarks heat the GPU before timing, because Apple GPUs clock down when idle: short attention
  kernels (L = 128–512) ran 1.9–2.4× slower cold, a 4 KiB copy 1.45×, and a 256 MiB read was unaffected
  (`results/gpu_clock.json`).
* **Quiet machine:** benchmarks refuse to run on battery unless `METAL_ATTENTION_ALLOW_BATTERY=1`, and then wait
  until there has been no keyboard/mouse input for ≥ 300 s and the 1-minute load average is ≤ 4.0.
* **Provenance:** heat-up was added in Milestone 2 (commit 7abc061) and the quiet-machine gate on 2026-12-01.
  The cited Ch. 0–1 results (including the 83.6 GB/s roof) predate heat-up, and the Ch. 0–4 results predate the
  quiet-machine gate (the Ch. 0–1 hot-GPU re-run is in `results/rerun-2026-11-27-ac/`).
* **Interleaving:** the kernel and end-to-end benchmarks time the implementations they compare in interleaved
  rounds and report medians, so slow drift in the machine affects all sides alike.

> **Measurement conditions.** All cited *timings* were measured on AC power. The perplexity and outlier
> statistics (`results/kv_quant_quality.json`) come from a battery-powered run; they are deterministic and do not
> depend on power state. The Milestone 5–7 benchmarks
> (Chapters 5–7: `decode_quant`, `decode_mla`, `e2e`) were first run on battery (2026-11-26, Low Power Mode off,
> the charger was not delivering power) and **re-run on AC on a quiet machine on 2026-11-30/12-01** (local dates:
> the kernel benchmarks ended late on 2026-11-30, `e2e` on 2026-12-01; no keyboard/mouse input for ≥ 300 s and
> a 1-minute load average ≤ 4.0; each JSON records power state, load and idle time). The battery files are kept
> in `results/battery-2026-11-26/`; per matched row (speed ratio = battery median / AC median,
> `bench/compare_battery.py`) `decode_quant` has median 1.035 (range 0.95–2.22, 72 % of 76 rows within ±10 %),
> `decode_mla` 1.008 (0.93–1.13, 95 % of 39), `e2e` 0.998 (0.96–1.17, 90 % of 20).
> A later AC re-run of Milestones 0–1 (Chapters 0–1; `results/rerun-2026-11-27-ac/`) measured the read roof at
> 90.4 GB/s (vs 83.6); large transfers (≥ 64 MiB) mostly agreed (median ratio 1.02, 80 % of 103 rows within
> ±10 %, range 0.81–1.26), small ones much less: transfers under 1 MiB ran at 0.48–2.58× their original speed per
> row (only 34 % within ±10 %) (`results/rerun-2026-11-27-ac/comparison.json`). The book keeps the
> original runs as its one consistent reference (Chapter 0 discusses the difference).

## Reproducing the results

The benchmarks need a clone with `uv sync` (see [Install](#install)), take a long time, and need a quiet
machine. Each writes `results/<name>.json`; plots come from `bench/plot_*.py` (for example `bench.plot_roofline` for
`results/plots/roofline.png`).

```bash
uv run python -m bench.bandwidth        # Ch. 0: memory roof        (bench.compute: compute roof)
uv run python -m bench.gpu_clock      # Ch. 0/2: cold vs hot GPU
uv run python -m bench.compare_rerun    # Ch. 0/1 run-to-run comparison (reads results/rerun-2026-11-27-ac/)
uv run python -m bench.reduction        # Ch. 1 (also vector_add, softmax)
uv run python -m bench.decode_naive     # Ch. 2
uv run python -m bench.decode_flash     # Ch. 3 (bench.decode_experiments: diagnostics)
uv run python -m bench.decode_paged     # Ch. 4
uv run python -m bench.decode_quant     # Ch. 5 (bench.kv_quant_quality: real-model accuracy)
uv run python -m bench.decode_mla       # Ch. 6
uv run python -m bench.e2e              # Ch. 7
uv run python -m bench.compare_battery  # Ch. 5–7 battery vs AC comparison (reads results/battery-2026-11-26/)
uv run python -m bench.ab_sessions      # one interleaved A/B session -> results/ab/ (run in >= 5 separate sessions)
uv run python -m bench.ab_sessions --summarize   # all sessions -> results/ab_summary.json
uv run python -m bench.plot_ab          # results/plots/ab_ratios.{svg,png}
```

To skip the quiet-machine wait, set `METAL_ATTENTION_NO_QUIET_WAIT=1` (the load and idle time are still recorded
in every JSON).

To rebuild the book (each chapter PDF is named after its directory, then the combined PDF is assembled):

```bash
for f in book/ch*/ch*.typ; do typst compile --root . "$f" "book/pdf/$(basename "$(dirname "$f")").pdf"; done
uv run python book/tools/build_book.py
```

## Repository layout

```
src/metal_attention/  kernels/*.metal  ops/  reference.py  kv_cache/  integration/
tests/                pytest: every kernel vs a float64 NumPy reference
bench/                harness + one script per experiment + plotting (repository only, not packaged)
results/              JSON results and plots (committed)
book/                 Typst sources, template, PDFs, build tools
examples/generate.py  end-to-end demo with mlx-lm
PROGRESS.md           the lab notebook: progress log and 25 bugs & lessons
```

The `.metal` kernel sources are shipped inside the package and compiled at runtime by MLX
(`metal_attention/ops/_loader.py`).

## Citing

If you use the code or the book, please cite:

```bibtex
@misc{yang2026metalattention,
  author       = {Tony Yang},
  title        = {{metal-attention}: Decode-Attention Kernels for {Apple Silicon}, from First Principles},
  year         = {2026},
  url          = {https://github.com/YOUR-GITHUB-USER/metal-attention},
  note         = {Version 0.1.0. Software and textbook}
}
```

## License

Code: [Apache License 2.0](LICENSE). Book (`book/`, including the PDFs): [CC BY 4.0](book/LICENSE.md).
