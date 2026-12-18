# metal-attention

[![CI](https://github.com/Bunkets/metal-attention/actions/workflows/ci.yml/badge.svg)](https://github.com/Bunkets/metal-attention/actions/workflows/ci.yml)
![version 0.1.0](https://img.shields.io/badge/version-0.1.0-blue)
![platform: macOS on Apple Silicon](https://img.shields.io/badge/platform-macOS%20%7C%20Apple%20Silicon-lightgrey)
[![code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-green)](LICENSE)
[![write-up: CC BY 4.0](https://img.shields.io/badge/write--up-CC%20BY%204.0-green)](book/LICENSE.md)

**Custom Metal kernels for the attention step of LLM token generation on Apple Silicon: flash-decoding, a paged KV
cache, an int8/int4 KV cache and DeepSeek-style latent attention (MLA).** The fp16 and quantized paths are integrated into
[`mlx-lm`](https://github.com/ml-explore/mlx-lm) and run a real model (Qwen2.5-1.5B). The paged cache and MLA are tested
and benchmarked at kernel level.

Seven kernel versions took the KV-cache read rate from 19.2 to 85.9 GB/s on the Llama-3-8B shape at 32K tokens of context,
about the DRAM read rate measured on this machine (83.6 GB/s). There the last version takes 2–6 % less time than MLX's own
attention kernel across three model shapes, when independent calls are batched. End to end it is slower than stock
`mlx-lm`, and [the gap is measured below](#where-it-loses-and-why).

![KV cache read rate at 32K context: naive kernel, final kernel and MLX's SDPA on three model shapes, 8 independent calls per evaluation, against the measured DRAM read roof](results/plots/hero.png)

## Results

Apple M2 (10-core GPU, 8 GB, fanless MacBook Air). Every number in this table is read from a JSON file in
[`results/`](results/). "A/B" is time(this project) / time(baseline), timed in alternation and repeated in 5 sessions; below
1 is faster. Timings without an A/B figure come from one session. Kernel rows are fp16, batch size 1 and 32K (32,768) tokens
of context unless stated, with several independent calls per evaluation
([batched timing](#measurement-protocol)). Triples are in the order Llama-3.2-1B / Qwen2.5-1.5B / Llama-3-8B shape.

| | result | source |
|---|---|---|
| **Flash-decoding vs MLX's `mx.fast` SDPA** | A/B **0.936 / 0.978 / 0.968**; faster in **every one of 5 sessions**. With one call per evaluation it [loses on two of the three shapes](#where-it-loses-and-why) | [`ab_summary`](results/ab_summary.json) |
| **Fraction of the measured read roof** | **97 / 84 / 96 %** of 83.6 GB/s (SDPA in the same run: 93 / 81 / 92 %). Against the 90.4 GB/s roof of a later re-run: 90 / 78 / 89 %. Roof and kernels were measured on different days | [`decode_quant`](results/decode_quant.json) (`fp16_v6`), [re-run](results/rerun-2026-11-27-ac/comparison.json) |
| **Optimization, naive → v6** | **4.4× / 2.7× / 4.5×** over this project's own first kernel ([by version](#from-naive-to-the-memory-roof)); 2.0–2.6× on Llama-3-8B at 4096–16384 tokens | [`decode_flash`](results/decode_flash.json) |
| **Paged KV cache**, 8 sequences of 256–8192 tokens | **2.2–3.0× faster** than v6 on the batch padded to 8192 (706 / 425 / 1124 vs 1719 / 937 / 3408 µs) and 2.2–2.9× faster than padded SDPA, in **40 / 20 / 80 MiB instead of 128 / 64 / 256**. Real tokens fill 31 % of that padded batch; the gain comes from not reading the rest | [`decode_paged`](results/decode_paged.json) |
| **Quantized KV cache**, 8-bit keys / 4-bit values | **44 % of the fp16 bytes** at +0.8 % perplexity and 94.3 % top-1 agreement (Qwen2.5-1.5B, [one short text](#measurement-protocol)). Against this project's own fp16 v6: A/B 0.805 on Llama-3-8B, 1.129 (slower) on Qwen, and slower on Llama-3.2-1B (one session) | [`kv_quant_quality`](results/kv_quant_quality.json), [`ab_summary`](results/ab_summary.json), [`decode_quant`](results/decode_quant.json) |
| **MLA**, DeepSeek-V2-Lite shape | Cache of **1,152 vs 10,240 B** per token per layer. Moving the latent kernel to the matrix unit: **4055 → 1414 µs**, 1467 µs with query absorption and output projection. GQA with 2 KV heads has a similar cache (1,024 B) and takes 606 µs | [`decode_mla`](results/decode_mla.json) |
| **Real model**, Qwen2.5-1.5B (4-bit) in `mlx-lm` | fp16 path: perplexity **22.596 vs 22.593** stock, **99.6 %** top-1 agreement | [`kv_quant_quality`](results/kv_quant_quality.json) |
| **End to end** | **Slower than stock:** 2.6 % per decode step at 2048 tokens (A/B 1.026, every session); 2.7–10 % fewer tokens/s at 2048–16384 | [`ab_summary`](results/ab_summary.json), [`e2e`](results/e2e.json) |

**Areas covered:** [GPU kernel optimization](#from-naive-to-the-memory-roof) ·
[KV-cache systems](docs/ARCHITECTURE.md#data-layouts) (paging, copy-on-write, quantization) ·
[debugging](#debugging-case-studies) · [benchmark methodology](#measurement-protocol) ·
[inference-stack integration](docs/ARCHITECTURE.md#integration-into-mlx-lm) ·
[run it](#install-and-quick-start)

Developed by Tony Yang with Claude Code, an AI coding agent; commits carry its co-author line.

## Why decode attention

Each generated token reads the whole KV cache once and does only a few operations per byte, so the limit is usually
memory bandwidth, not arithmetic. The cost grows with context: in stock `mlx-lm` on this machine, attention goes
from 17 % of a decode step at 512 tokens to 44 % at 16384, where the fp16 cache is 455 MiB
([`e2e`](results/e2e.json)).

## What's in it

```mermaid
flowchart LR
    LM["mlx-lm<br/>Qwen2 / Llama"] --> P{"patched SDPA:<br/>one query token and<br/>a metal-attention cache?"}
    P -- "no" --> S["stock MLX attention"]
    P -- "yes, fp16" --> A["decode_attention<br/>auto dispatch"]
    P -- "yes, int8 / int4" --> Q["quant_decode"]
    A -- "up to 2048 keys" --> V1["v1: one pass,<br/>online softmax"]
    A -- "above 2048 keys" --> V6["v6: split-K,<br/>shared K/V reads"]
    PC["PagedKVCache"] --> PK["paged kernel"]
    Q --> QK["quantized kernel,<br/>fused dequant"]
    L["MLA latent cache"] --> MK["MLA kernel,<br/>8x8 matrix unit"]
    V6 --> M["merge kernel"]
    PK --> M
    QK --> M
    MK --> M
```

| component | what it does | code |
|---|---|---|
| Flash-decoding, v0–v6 | Online softmax, split-K with a merge kernel, K/V read once per group of query heads. All 7 versions stay runnable | [`ops/attention.py`](src/metal_attention/ops/attention.py) |
| Paged KV cache | Block tables, refcounts, `fork` with copy-on-write, and a kernel that reads through the table | [`kv_cache/paged.py`](src/metal_attention/kv_cache/paged.py), [`decode_paged.metal`](src/metal_attention/kernels/decode_paged.metal) |
| Quantized KV cache | Group-wise int8/int4 with separate key and value widths; dequantized inside the attention kernel | [`quant_cache.py`](src/metal_attention/kv_cache/quant_cache.py), [`decode_quant.metal`](src/metal_attention/kernels/decode_quant.metal) |
| MLA | Attention on the compressed latent cache with weight absorption, on `simdgroup_matrix`. Kernel-level only: no DeepSeek model was run | [`ops/mla.py`](src/metal_attention/ops/mla.py), [`decode_mla_mma.metal`](src/metal_attention/kernels/decode_mla_mma.metal) |
| `mlx-lm` integration | Routes decode steps to these kernels and reads the preallocated cache in place | [`mlx_lm_patch.py`](src/metal_attention/integration/mlx_lm_patch.py) |
| Tests | 1,361 pass on the M2; 36 unsupported parameter combinations are skipped. Kernels are checked against float64 NumPy references | [`tests/`](tests/) |

Data layouts, dispatch rules and testing strategy are in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## From naive to the memory roof

KV cache read rate in GB/s at L = 32768, fp16, batch 1, 8 independent calls per evaluation
([`decode_flash`](results/decode_flash.json), one session):

| version | change | Llama-3.2-1B | Qwen2.5-1.5B | Llama-3-8B |
|---|---|---|---|---|
| v0 | naive: scores, then softmax, then weighted sum | 18.3 | 26.0 | 19.2 |
| v1 | one pass with online softmax | 68.2 | 42.7 | 35.1 |
| v2 | split the keys across threadgroups, then merge | 59.7 | **30.5** | 44.1 |
| v3 | read K/V once for all query heads that share it | 81.2 | **27.1** | 86.7 |
| v4 | at most 4 heads per threadgroup | 81.2 | 43.4 | 86.7 |
| v5 | both head chunks in one threadgroup | 81.1 | 69.4 | 86.1 |
| v6 | vector loads | 81.2 | 69.5 | 85.9 |
| | MLX `mx.fast` SDPA | 76.9 | 68.9 | 81.6 |

- **Qwen got slower at v2 and again at v3.** It has 6 query heads per KV head, against 4 for the Llama shapes.
  The first two case studies below explain v2 and v3.
- **v6's vector loads gave no measurable gain** over v5, so none is claimed.
- **The Llama-3-8B figure is 102.7 % of the roof.** That reflects uncertainty in the roof, not a kernel beating DRAM:
  its 5 rounds ranged from 82.6 to 87.6 GB/s, and a re-run two days later gave 90.4. The later quiet-machine run puts
  v6 at 95.8 %.

## Debugging case studies

Four case studies drawn from the 25 entries in the lab notebook. Numbers like #10 refer to entries under
["Bugs & lessons"](PROGRESS.md#bugs--lessons), not GitHub issues.

**1. More parallelism made the kernel 3× slower** (#10, #11). On the Qwen shape, going from 2 to 32 splits dropped
throughput from 45 to 15 GB/s. The merge kernel was the obvious suspect, but timing the two separately cleared it: merge
stayed at 30–40 µs while the main kernel grew from 724 to 2240 µs. The 6 query heads sharing each KV head were each
re-reading it. Six passes over 33.5 MB in 2240 µs is about 90 GB/s, which is the memory limit (measured at 83.6
and 90.4 GB/s on two days), so the kernel was saturating memory while reading 6× too much. *Fix:* read each K/V row once per group (v3).
([`decode_experiments`](results/decode_experiments.json))

**2. A cliff at 6 heads** (#12, #14). v3 took 428–466 µs for 1–5 query heads per KV head, then 1239–1440 µs for 6–8,
consistent with per-thread state no longer fitting in registers. Capping heads fixed that and exposed a second
slowdown: loops bounded by a runtime head count were not fully unrolled. *Fix:* always loop over the compile-time count
and guard only the writes. v6 takes 432–555 µs across all group sizes.
([`decode_experiments`](results/decode_experiments.json))

**3. int4 broke the model, and the kernel was not the bug** (#20). Perplexity went from 22.6 to 3280. Simulating the
same quantization under stock attention gave 3305, which cleared the kernel. Quantizing one tensor at a time found the
cause: int4 values alone gave 22.74, int4 keys alone 3654. Key channels have outliers up to 72× the median channel;
values reach 3.8×. *Fix:* separate widths, 8-bit keys with 4-bit values.
([`kv_quant_quality`](results/kv_quant_quality.json))

**4. A 1.4–1.6× speed-up that was not real** (#25). On battery, the quantized cache looked 1.41–1.63× faster than fp16
on the Qwen shape at 1024 tokens. The fp16 baseline's rounds ranged from 70 to 274 µs. On AC power and a quiet machine the same rows
came out at 0.83–0.85×, a slowdown. *Fix:* the measurement protocol below.
([battery run](results/battery-2026-11-26/decode_quant.json), [AC run](results/decode_quant.json))

**Also in the notebook:** a compiler-flag hypothesis tested and rejected (#7); a threadgroup limit that depends on the
compiled pipeline, not only the hardware (#16); an attribute named `.bits` that sent `mlx-lm` down its own quantized path and
crashed (#19); a dtype cast that tripled the cost of short-context MLA (#23).

## Where it loses, and why

| finding | measurement | diagnosis |
|---|---|---|
| **Slower end to end than stock `mlx-lm`** | A/B 1.026 at 2048 tokens, slower in every session | Timed one call at a time, this kernel is slower than SDPA on the Qwen shape at every length. Over 28 layers that is about 88 % of the gap at 8192 and 16384 tokens. Batched timing hid it (below) |
| **The 32K win needs batched calls** | One call per evaluation, vs SDPA: 1.022 / 1.067 / 0.936 on Llama-3.2-1B / Qwen / Llama-3-8B ([`decode_flash`](results/decode_flash.json), `mode: single`, one session) | Single calls include the CPU–GPU round trip and cannot overlap. v6 also needs a second launch to merge |
| **Slower at short context** | `auto` vs SDPA at 1024 tokens: A/B 1.099 on Qwen (every session); 1.017 on Llama-3-8B (mixed) | Every kernel here, SDPA included, runs below 25 % of the roof on Qwen, so fixed per-call cost dominates. Not yet isolated |
| **Slower at mid context on Llama-3.2-1B** | v6 vs SDPA: 172.7 vs 160.0 µs at 4096 tokens, 472.8 vs 448.6 µs at 16384 ([`decode_quant`](results/decode_quant.json), one session) | On this shape the repeatable win is at 32K only |
| **Compression is slower on Qwen** | A/B 1.072 (int8) and 1.129 (8-bit K / 4-bit V); Llama-3.2-1B also slower, in one session | Probably work per key, not bytes: even on Llama-3-8B at 32K, where compression wins, five quantized formats take 1213–1304 µs, a 7.5 % spread across 2.1× different sizes |
| **Quantized caches cost tokens/s** | 9–17 % fewer than the fp16 path | The slower kernel, plus about 8 small MLX operations per layer per token to quantize new entries |
| **Paging has a cost without padding to skip** | A/B 1.066 (Qwen), 1.008 (Llama-3-8B) | Block-table indirection |
| **MLA saves memory, not time, against GQA** | Complete path at 32K: 1467 µs, vs 606 µs for GQA with 2 KV heads and a similar cache size. It beats 16-head MHA (D = 128) there, 3225 µs with SDPA and 3593 µs with v6, but loses to it at 1024 tokens (264 vs 138 µs with SDPA) | At 30 FLOP/byte the roofline allows about 2.5 TFLOP/s and the kernel reaches 0.81, about a third. The limit is inside the kernel and not yet isolated. Its best is 0.85, on the 128-head DeepSeek-V2 shape |

**End to end** (Qwen2.5-1.5B-Instruct-4bit, greedy decode, tokens/s, [`e2e`](results/e2e.json), one session):

| context | stock | fp16 | int8 | 8-bit K / 4-bit V | cache, fp16 → 8/4-bit |
|---|---|---|---|---|---|
| 512 | 70.6 | 70.9 | 59.0 | 58.7 | 21.0 → 9.2 MiB |
| 2048 | 67.4 | 65.6 | 58.2 | 57.0 | 63.0 → 27.6 MiB |
| 8192 | 59.0 | 53.7 | 48.8 | 46.6 | 231 → 101 MiB |
| 16384 | 50.2 | 45.2 | 41.1 | 39.8 | 455 → 199 MiB |

Each cell is 2 rounds of 64 decode steps. Only the 2048-token slowdown was repeated in the 5-session A/B.

**How much of the fp16 gap does the kernel explain?** Single-call times account for about 88 % of it at 8192 and 16384
tokens. Batched times account for a third of it or less at those lengths, probably because independent calls can overlap
on the GPU, while a model's layers depend on each other and cannot. This is consistent with the data, not proven. The
confirming experiment is to time a chain of 28 dependent attention calls.

<details>
<summary><b>The arithmetic, and its weak points</b></summary>

(v6 − SDPA) per call on the Qwen shape from [`decode_flash`](results/decode_flash.json), multiplied by the model's 28
layers, against the fp16 − stock step time from [`e2e`](results/e2e.json):

| context | batched × 28 | single × 28 | measured gap per step (range over rounds) |
|---|---|---|---|
| 2048 | 14.8 µs → 0.41 ms | 22.9 µs → 0.64 ms | 0.41 ms (0.28–0.53) |
| 8192 | 19.4 µs → 0.54 ms | 52.1 µs → 1.46 ms | 1.66 ms (1.33–1.99) |
| 16384 | 26.3 µs → 0.74 ms | 69.8 µs → 1.96 ms | 2.22 ms (0.75–3.69) |

- Single-call times overshoot the gap at 2048 tokens, and the gap at 16384 is uncertain.
- The kernel and end-to-end files come from different days. In the later quiet-machine run
  ([`decode_quant`](results/decode_quant.json), batched only) the 16384 difference is 1.7 µs, or 0.05 ms over 28 layers,
  so the batched share there may be nearer 2 %.
- Chapter 7 of the write-up still uses the batched figures and calls the rest unattributed.

</details>

## Measurement protocol

Each rule in the benchmark harness exists because an earlier measurement was wrong.

Attention kernels are timed in two modes. **Batched** evaluates several independent calls together (4 for MLA and the
mixed paged batch, 8 elsewhere), which spreads the fixed CPU–GPU round trip (254 µs for a small kernel,
[`bandwidth`](results/bandwidth.json)) and lets calls overlap. **Single** evaluates one call and includes the whole round
trip. All kernel A/B ratios are batched; `decode_flash` has both modes.

| problem found | what the harness does now |
|---|---|
| Idle GPUs clock down: short attention kernels ran 1.9–2.4× slower cold ([`gpu_clock`](results/gpu_clock.json)) | Heats the GPU before warm-up and again before every sample |
| One kernel measured 18 and 32 GB/s in the same run because other jobs were using the GPU ([notebook](PROGRESS.md#bugs--lessons) #15; raw run not kept) | Times implementations in interleaved rounds |
| One row moved 2.22× between battery and AC ([comparison](results/battery-2026-11-26/comparison.json)) | Refuses battery power; waits for 5 idle minutes and low load; records both in the JSON |
| The read roof moved from 83.6 to 90.4 GB/s between days ([comparison](results/rerun-2026-11-27-ac/comparison.json)) | Headline comparisons are A/B ratios from 5 sessions, about an hour apart on one day. A win over SDPA, or of the quantized cache over fp16, is claimed only if it holds in all 5. The mixed paged batch, MLA and v0–v6 figures are single-session |

![All 12 A/B comparisons across 5 sessions, wins and losses](results/plots/ab_ratios.png)

Single-session numbers typically move by up to about 10 % between sessions; small or short measurements moved by up to
2.6×.

<details>
<summary><b>All 12 A/B ratios, and which files predate which rule</b></summary>

| comparison (context) | median of 5 sessions | session range | this project is |
|---|---|---|---|
| v6 vs SDPA, Llama-3.2-1B (32768) | 0.936 | 0.931–0.964 | faster in every session |
| v6 vs SDPA, Qwen2.5-1.5B (32768) | 0.978 | 0.942–0.989 | faster in every session |
| v6 vs SDPA, Llama-3-8B (32768) | 0.968 | 0.953–0.978 | faster in every session |
| `auto` vs SDPA, Qwen2.5-1.5B (1024) | 1.099 | 1.087–1.118 | slower in every session |
| `auto` vs SDPA, Llama-3-8B (1024) | 1.017 | 0.914–1.038 | mixed |
| paged vs contiguous v6, Qwen2.5-1.5B (32768) | 1.066 | 1.048–1.076 | slower in every session |
| paged vs contiguous v6, Llama-3-8B (32768) | 1.008 | 1.001–1.024 | slower in every session |
| int8 vs fp16 v6, Qwen2.5-1.5B (32768) | 1.072 | 1.051–1.086 | slower in every session |
| 8-bit K / 4-bit V vs fp16 v6, Qwen2.5-1.5B (32768) | 1.129 | 1.114–1.141 | slower in every session |
| int8 vs fp16 v6, Llama-3-8B (32768) | 0.801 | 0.767–0.810 | faster in every session |
| 8-bit K / 4-bit V vs fp16 v6, Llama-3-8B (32768) | 0.805 | 0.764–0.816 | faster in every session |
| fp16 path vs stock `mlx-lm`, decode step (2048) | 1.026 | 1.025–1.030 | slower in every session |

- The read and compute roofs (`bandwidth`, `compute`) predate the GPU heat-up rule. The AC re-run of both is in
  [`results/rerun-2026-11-27-ac/`](results/rerun-2026-11-27-ac/).
- `decode_flash`, `decode_paged` and `decode_experiments` predate the quiet-machine rule. `decode_quant`, `decode_mla`,
  `e2e` and the A/B sessions follow it.
- `kv_quant_quality` ran on battery. It measures model output, not time, on one 1024-token document (this
  repo's `PROJECT_SPEC.md`, 960 scored tokens). It is a correctness smoke test, not a quality benchmark.
- Nearly every result file records a git commit marked `-dirty`: the working tree had uncommitted changes, so the number
  cannot be tied to an exact source tree.

</details>

## Design decisions

- **Two launches or one.** Splitting keys across threadgroups fills the GPU but needs a second launch to merge, so
  `auto` keeps the one-launch kernel up to 2048 keys.
- **Split count from a sweep.** The heuristic targets 128 threadgroups with about 256 keys or more each, the best
  geometric mean on the grid tested (notebook #13; the sweep's raw data was not saved).
- **No cache copy per token.** `mlx-lm` preallocates its cache. The fp16 kernels take a capacity stride and read the valid
  prefix in place instead of slicing it.
- **One quantized kernel.** Key bits, value bits, group size and paging are template parameters of a single Metal source.
- **A different execution unit for MLA.** Absorption raises the work from about 1 to 30 FLOP/byte, close to this GPU's
  balance point of about 38, so arithmetic matters as well as bandwidth. The inner loop became two small matrix products on the 8×8 matrix unit, 2.9× faster than the
  first version.

## Install and quick start

Needs macOS on Apple Silicon and Python ≥ 3.11 (tested on an M2 with macOS 15.6, Python 3.12, MLX 0.32.4 and
`mlx-lm` 0.32.2).

```bash
# kernels only
pip install "metal-attention @ git+https://github.com/Bunkets/metal-attention"
# with the mlx-lm integration
pip install "metal-attention[lm] @ git+https://github.com/Bunkets/metal-attention"
```

```python
import mlx.core as mx
import numpy as np
from metal_attention.ops.attention import decode_attention
from metal_attention.reference import decode_attention as decode_attention_ref

# Qwen2.5-1.5B attention shape: one new token per sequence, cached keys and values
B, Hq, Hkv, L, D = 1, 12, 2, 4096, 128
q = mx.random.normal((B, Hq, D)).astype(mx.float16)
k = mx.random.normal((B, Hkv, L, D)).astype(mx.float16)
v = mx.random.normal((B, Hkv, L, D)).astype(mx.float16)

# (B, Hq, D); the default variant="auto" picks the kernel
out = decode_attention(q, k, v)
# float64 NumPy reference
ref = decode_attention_ref(q, k, v)
print(out.shape, float(np.abs(np.array(out, dtype=np.float64) - ref).max()))
```

To run a real model (downloads about 880 MB on first use) or the tests, clone the repository. `uv.lock` pins the exact
versions behind the results.

```bash
git clone https://github.com/Bunkets/metal-attention && cd metal-attention
uv sync
uv run pytest -q
# --cache: fp16, k8v4, int8 or stock
uv run python examples/generate.py --prompt "Explain the roofline model." --cache fp16
```

<details>
<summary><b>Reproducing the benchmarks</b></summary>

Each script writes `results/<name>.json`, and `bench/plot_*.py` draws the figures. They need AC power and wait for a quiet
machine; set `METAL_ATTENTION_NO_QUIET_WAIT=1` to skip the wait.

```bash
uv run python -m bench.bandwidth         # memory roof
uv run python -m bench.compute           # compute roof
uv run python -m bench.gpu_clock         # cold vs hot GPU
uv run python -m bench.decode_flash      # v0–v6 and auto vs SDPA
uv run python -m bench.decode_experiments
uv run python -m bench.decode_paged
uv run python -m bench.decode_quant
uv run python -m bench.kv_quant_quality  # perplexity and top-1 agreement on the real model
uv run python -m bench.decode_mla
uv run python -m bench.e2e               # end to end in mlx-lm
uv run python -m bench.ab_sessions       # one A/B session; run at least 5
uv run python -m bench.ab_sessions --summarize
uv run python -m bench.plot_hero
```

</details>

## Limitations and next steps

- Decode only, with no prefill kernel. End-to-end runs use batch size 1 and the Qwen2 and Llama families.
- All measurements come from one M2. Other Apple GPUs may behave differently.
- The integration replaces a function inside `mlx-lm` 0.32.2, so later releases may break it.
- The end-to-end benchmark peaked at 2.1 GiB of memory at 16384 tokens.
- int4 keys are unusable on Qwen2.5 with this grouping scheme.

Next, in order: time a chain of 28 dependent attention calls to test the end-to-end diagnosis, cut per-call cost, measure
quantized-cache perplexity on a standard corpus such as WikiText-2, and spread per-key work over several keys so that
compression can pay on more shapes.

## Deep-dive write-up

A [418-page technical write-up](book/pdf/metal-attention-book.pdf) covers the derivations, code walkthroughs and full
results behind each component (Typst sources in [`book/`](book/)). By chapter:
[roofline](book/pdf/ch00-roofline.pdf) ·
[first kernels](book/pdf/ch01-first-kernels.pdf) ·
[attention](book/pdf/ch02-attention.pdf) ·
[flash-decoding](book/pdf/ch03-flash-decoding.pdf) ·
[paging](book/pdf/ch04-paged-kv.pdf) ·
[quantization](book/pdf/ch05-quantized-kv.pdf) ·
[MLA](book/pdf/ch06-mla.pdf) ·
[model integration](book/pdf/ch07-kernel-to-model.pdf)

## About

By Tony Yang ([@Bunkets](https://github.com/Bunkets)).

<details>
<summary><b>Cite this project</b></summary>

```bibtex
@misc{yang2026metalattention,
  author       = {Tony Yang},
  title        = {{metal-attention}: Decode-Attention Kernels for {Apple Silicon}},
  year         = {2026},
  url          = {https://github.com/Bunkets/metal-attention},
  note         = {Version 0.1.0. Software and technical write-up}
}
```

</details>

Code is under the [Apache License 2.0](LICENSE). The write-up in `book/`, including the PDFs, is under
[CC BY 4.0](book/LICENSE.md).
