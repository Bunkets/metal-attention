# metal-attention

Hand-written, benchmarked **decode-attention kernels for Apple Silicon**, written in Metal and called
from Python through MLX (`mx.fast.metal_kernel`) — plus an eight-chapter textbook (PDF) that explains
every step from first principles.

* **Flash-decoding kernel** (online softmax, split-K, GQA-aware head chunking) that matches or beats
  `mx.fast.scaled_dot_product_attention` at long context on three model shapes.
* **Paged KV cache** (block tables, refcounted blocks, fork + copy-on-write) with a block-table decode kernel.
* **Quantized KV cache** (int8 / int4, group-wise, separate key/value widths) with dequantization fused
  into the kernel — and a real-model study of why keys and values tolerate quantization differently.
* **Multi-head Latent Attention** (DeepSeek-V2 style) decode on the compressed latent cache, including a
  `simdgroup_matrix` (8×8 MMA) kernel.
* **End-to-end integration** into `mlx-lm` (Qwen2.5-1.5B-Instruct-4bit) with matching logits.

Everything was measured on one machine: **Apple M2 (10-core GPU), 8 GB unified memory, MacBook Air
(Mac14,15, fanless), macOS 15.6, MLX 0.32.4, mlx-lm 0.32.2**. Every number below is read from a JSON file
in [`results/`](results/) written by a script in [`bench/`](bench/); the book cites the same files.

> **Measurement caveat.** Milestones 0–4 were measured on AC power. The Milestone 5–7 benchmarks
> (`decode_quant`, `decode_mla`, `e2e`) were run **on battery** (≈ 70–87 %, Low Power Mode off) because the
> charger was not delivering power; each JSON records its power state. Those runs were noisier.
> A later AC re-run of Milestones 0–1 (`results/rerun-2026-11-27-ac/`) measured the read roof at 90.4 GB/s
> (vs 83.6); large transfers agreed within ±10 %, small ones much less. The book keeps the original runs as its
> one consistent reference (Chapter 0 discusses the difference).

## Results at a glance

**Measured machine roofs** (`results/bandwidth.json`, `results/compute.json`)

| quantity | value |
|---|---|
| read bandwidth (median of 5 interleaved rounds, 256 MiB) | **83.6 GB/s** (rounds 82.6–87.6); Apple spec 100 GB/s |
| copy bandwidth | 84.9 GB/s |
| best `mx.matmul` | 3.16 TFLOP/s fp16, 2.80 TFLOP/s fp32 |

![roofline](results/plots/roofline.png)

**Decode attention, fp16, B = 1, L = 32768 — effective KV bandwidth** (`results/decode_flash.json`)

| shape | naive (v0) | one pass (v1) | final (v6) | `mx.fast` SDPA | v6 / SDPA |
|---|---|---|---|---|---|
| Llama-3.2-1B (32q / 8kv, D 64) | 18.3 GB/s | 68.2 | **81.2** | 76.9 | 1.06 |
| Qwen2.5-1.5B (12q / 2kv, D 128) | 26.0 | 42.7 | **69.5** | 68.9 | 1.01 |
| Llama-3-8B (32q / 8kv, D 128) | 19.2 | 35.1 | **85.9** | 81.6 | 1.05 |

Across all context lengths the `auto` dispatch runs at 0.82–1.07× SDPA: on par at long context, slower at
short context (two kernel launches; overhead-bound).

![optimization log](results/plots/m3_optimization_log.png)

**Paged KV cache** (`results/decode_paged.json`): the block-table indirection costs −5.6 % … +10.3 % vs the
contiguous kernel (block sizes 8–256). For a batch of 8 sequences of 256…8192 tokens, the paged kernel
takes 706 / 425 / 1124 µs vs 1719 / 937 / 3408 µs for a contiguous cache padded to the longest sequence
(Llama-3.2-1B / Qwen2.5-1.5B / Llama-3-8B shapes), and allocates 40 / 20 / 80 MiB instead of 128 / 64 / 256 MiB.

**Quantized KV cache** (`results/kv_quant_quality.json`, Qwen2.5-1.5B, teacher-forced, 1024 tokens)

| cache | perplexity | bytes / token / KV head (D 128) |
|---|---|---|
| stock fp16 | 22.59 | 512 |
| ours fp16 | 22.60 | 512 |
| int8 (group 32) | 22.72 | 288 |
| **K int8 / V int4** | **22.77** | **224** |
| int4 (group 32) | 3280 (broken) | 160 |

int4 *keys* destroy the model (keys have outlier channels: up to 72× the median channel); int4 *values*
are fine (+0.7 %). Speed (`results/decode_quant.json`): fewer bytes help only where the fp16 kernel
already runs at the memory roof (Llama-3-8B shape: 1.24–1.31× at L = 32768); elsewhere (at L = 32768) the fused kernel is
0.74–0.92× of fp16 — see Chapter 5 for why.

**MLA decode** (`results/decode_mla.json`, DeepSeek-V2-Lite shape: 16 heads, latent 512 + RoPE 64): KV cache
1,152 B per token per layer vs 10,240 B without MLA. At L = 32768 our matrix-unit kernel takes 1421 µs
(1487 µs incl. absorption and W_UV) vs 3638 µs for 16-head MHA with D = 128 (ours) and 3085 µs (SDPA).

**End to end** (`results/e2e.json`, Qwen2.5-1.5B-Instruct-4bit, greedy decode)

| context | stock tok/s | ours fp16 | ours int8 | ours K8/V4 | KV cache fp16 → K8/V4 |
|---|---|---|---|---|---|
| 512 | 73.8 | 69.9 | 61.3 | 58.1 | 21.0 → 9.2 MiB |
| 2048 | 68.7 | 67.0 | 58.9 | 56.6 | 63.0 → 27.6 MiB |
| 8192 | 60.9 | 54.2 | 47.7 | 47.8 | 231 → 101 MiB |
| 16384 | 49.7 | 46.0 | 41.0 | 40.1 | 455 → 199 MiB |

With our fp16 kernels the model produces the same greedy text and a teacher-forced perplexity of 22.596 vs
22.593 (stock); it is 2.5–11 % slower end to end. The quantized caches save memory but are slower (see
Limitations).

## The book

One chapter per milestone, in [`book/pdf/`](book/pdf/), plus the combined
[`metal-attention-book.pdf`](book/pdf/metal-attention-book.pdf) (title page, contents, index of terms).

| # | chapter |
|---|---|
| 0 | GPUs, Apple Silicon, and the Roofline |
| 1 | Writing Your First Metal Kernels |
| 2 | Attention from Scratch |
| 3 | Online Softmax and Flash Decoding |
| 4 | Paging the KV Cache |
| 5 | Quantizing the Cache |
| 6 | Multi-head Latent Attention |
| 7 | From Kernel to Model |

Each chapter has learning objectives, derivations, line-by-line code walkthroughs (pinned to a commit),
results with figures from `results/`, the real bugs from [`PROGRESS.md`](PROGRESS.md), and exercises with
full solutions. Sources are Typst (`book/chNN-*/`); rebuild with
`typst compile --root . book/chNN-*/chNN.typ book/pdf/<name>.pdf` and `uv run python book/tools/build_book.py`.

## Setup

```bash
brew install uv typst
uv sync
uv run pytest
```

The integration tests and the end-to-end benchmark use `mlx-community/Qwen2.5-1.5B-Instruct-4bit`
(~880 MB, downloaded on first use into the Hugging Face cache); the tests skip if it is not present.

## Usage

```python
import mlx.core as mx
from metal_attention.ops.attention import decode_attention

q = mx.random.normal((1, 12, 128)).astype(mx.float16)          # (B, Hq, D): one new token
k = mx.random.normal((1, 2, 4096, 128)).astype(mx.float16)     # (B, Hkv, L, D)
v = mx.random.normal((1, 2, 4096, 128)).astype(mx.float16)
out = decode_attention(q, k, v)                                 # (B, Hq, D); "auto" picks the kernel
```

Run a real model with our kernels:

```bash
uv run python examples/generate.py --prompt "Explain the roofline model." --cache fp16
uv run python examples/generate.py --cache k8v4      # 8-bit keys, 4-bit values
```

Other entry points: `metal_attention.kv_cache.PagedKVCache` + `ops.paged.paged_decode`,
`kv_cache.QuantKVCache` + `ops.quant.quant_decode`, `ops.mla.mla_decode`,
`integration.patch_mlx_lm` / `make_cache`.

## Reproducing the results

One command per benchmark (each writes `results/<name>.json`; plots via `bench/plot_*.py`):

```bash
uv run python -m bench.bandwidth        # M0: memory roof        (bench.compute: compute roof)
uv run python -m bench.compare_rerun    # M0/M1 run-to-run comparison (reads results/rerun-2026-11-27-ac/)
uv run python -m bench.reduction        # M1 (also vector_add, softmax)
uv run python -m bench.decode_naive     # M2
uv run python -m bench.decode_flash     # M3 (bench.decode_experiments: diagnostics)
uv run python -m bench.decode_paged     # M4
uv run python -m bench.decode_quant     # M5 (bench.kv_quant_quality: real-model accuracy)
uv run python -m bench.decode_mla       # M6
uv run python -m bench.e2e              # M7
```

Benchmarks refuse to run on battery unless `METAL_ATTENTION_ALLOW_BATTERY=1`; they heat the GPU before
timing (Apple GPUs clock down when idle — short kernels run 1.9–2.4× slower "cold", `results/gpu_clock.json`).

## Repository layout

```
src/metal_attention/  kernels/*.metal  ops/  reference.py  kv_cache/  integration/
tests/                pytest: every kernel vs an fp64 NumPy reference
bench/                harness + one script per experiment + plotting
results/              JSON results and plots (committed)
book/                 Typst sources, template, PDFs
examples/generate.py  end-to-end demo
PROGRESS.md           the lab notebook: progress log and 24 bugs & lessons
```

## Limitations

* **Short contexts:** the split-K path needs two launches; for L ≤ 4096 our kernels are
  0.82–0.88× SDPA on the Qwen shape, and end to end the fp16 path is 2.5–11 % slower than stock mlx-lm.
* **Quantized cache speed:** reading fewer bytes only pays off when the fp16 kernel is bandwidth-bound; on
  most shapes our fused-dequant kernel is limited by per-key work, and quantize-on-append adds ~8 small MLX
  ops per layer per token.
* **int4 keys** are unusable with per-token groups on Qwen2.5 (outlier channels); use 8-bit keys.
* **MLA MMA kernel** reaches 0.8–0.9 TFLOP/s, well below the 3.16 TFLOP/s fp16 matmul roof.
* **Measurement:** M5–M7 numbers were taken on battery. Between sessions, numbers move more than within one:
  an AC re-run of M0/M1 measured the read roof at 90.4 vs 83.6 GB/s, and transfers under 1 MiB ran at
  0.48–2.58× their original speed per row (`results/rerun-2026-11-27-ac/comparison.json`).
  The end-to-end benchmark's peak memory reached 2.1 GiB at 16K tokens, above the
  project's 1.5 GB working-set guideline (the 4-bit model alone is ~0.87 GB).
* Batch size 1 decode only; no prefill kernel; Qwen2/Llama model families only in the integration.

## What I'd do next

Amortize per-key work (several keys per SIMD-group iteration) so compression pays everywhere; per-channel
key quantization; a fused quantize-on-append kernel; one-launch decode for short contexts; tune the MLA
MMA kernel (keep Q in registers, larger tiles); a FlashAttention-style prefill kernel.

## License

Code: [Apache License 2.0](LICENSE). Book (`book/`, including the PDFs): [CC BY 4.0](book/LICENSE.md).
