# Architecture

How the kernels, caches and `mlx-lm` integration fit together. Results are in the [README](../README.md); derivations
are in the [technical write-up](../book/pdf/metal-attention-book.pdf).

## Components

```mermaid
flowchart TB
    subgraph INT["integration/mlx_lm_patch.py"]
        PATCH["patched scaled_dot_product_attention"]
        MK["MetalKVCache (fp16)"]
        MQ["MetalQuantKVCache (int8 / int4)"]
    end
    subgraph KV["kv_cache/"]
        PKV["PagedKVCache"]
        QKV["QuantKVCache"]
        QPKV["QuantPagedKVCache"]
    end
    subgraph OPS["ops/ (Python launchers)"]
        DA["attention.decode_attention"]
        PD["paged.paged_decode"]
        QD["quant.quant_decode"]
        QPD["quant.quant_paged_decode"]
        MLA["mla.mla_decode"]
    end
    subgraph METAL["kernels/*.metal"]
        V1["decode_online (v1)"]
        V6["decode_split_gqa_tg (v5, v6)"]
        KP["decode_paged"]
        KQ["decode_quant"]
        KS["decode_mla (staged)"]
        KM["decode_mla_mma (8x8 matrix unit)"]
        MERGE["decode_merge"]
    end
    PATCH --> MK --> DA
    PATCH --> MQ --> QKV --> QD
    PKV --> PD --> KP
    QPKV --> QPD --> KQ
    QD --> KQ
    DA --> V1
    DA --> V6
    MLA --> KM
    MLA --> KS
    V6 --> MERGE
    KP --> MERGE
    KQ --> MERGE
    KM --> MERGE
    KS --> MERGE
```

The launchers check shapes, pick a split count and call `mx.fast.metal_kernel`. Kernels are real `.metal` files:
[`ops/_loader.py`](../src/metal_attention/ops/_loader.py) splits each into a header and a body and expands a small include
directive, so kernels can share helpers. MLX compiles them at runtime. The core package needs only `mlx` and `numpy`.

## Data layouts

`B` is batch, `Hq` / `Hkv` query and KV heads, `L` cached tokens and `D` head dimension. Queries are `(B, Hq, D)`: one
new token per sequence.

| cache | layout | notes |
|---|---|---|
| Contiguous | K and V: `(B, Hkv, capacity, D)` | v1, v5 and v6 take a capacity stride, so they can read the first `length` rows of a larger buffer without a copy |
| Paged | pools: `(num_blocks, Hkv, block_size, D)`; table: `(B, max_blocks)` int32; lengths: `(B,)` int32 | token `l` of sequence `s` is in block `table[s][l // block_size]`, slot `l % block_size` |
| Quantized | codes: `(..., D * bits / 8)` uint8; scale and zero: `(..., D / group)` fp16 | asymmetric, per token and per group; two 4-bit codes share a byte |
| MLA latent | `(B, L, d_c + d_r)` | one row per token, shared by all heads; 512 + 64 for DeepSeek-V2-Lite |

**Paging.** Blocks come from a last-in, first-out free list and are reference-counted. `fork` shares every block of the
parent. Appending to a shared, partly filled block copies that block first. `QuantPagedKVCache` overrides the
storage hooks (`_write`, `_copy_block`) and `gather`, and inherits the block bookkeeping.

**Quantization.** Entries are quantized once, on append. In the contiguous `QuantKVCache`, keys and values have independent
widths because Qwen2.5's keys have outlier channels that 4-bit groups cannot represent. `QuantPagedKVCache` uses one width
for both.

| cached K + V, D = 128, groups of 32 | bytes per token per KV head |
|---|---|
| fp16 | 512 |
| int8 | 288 |
| 8-bit K / 4-bit V | 224 |
| int4 | 160 |

Source: [`decode_quant.json`](../results/decode_quant.json).

## Kernel dispatch

`decode_attention(variant="auto")` picks by context length:

| context | kernel | launches |
|---|---|---|
| L ≤ 2048 | v1 (`online`) | 1 |
| L > 2048 | v6 (`split_gqa_tg_vec`) | 2: partials, then merge |

**Split-K.** Each threadgroup handles one chunk of keys and writes fp32 partial results: the running maximum, the
normalizer and the weighted sum. `decode_merge` combines them. `choose_splits` aims for 128 threadgroups in total and
uses at most ceil(L / 256) splits, so chunks stay close to or above 256 keys.

**Head grouping.** With grouped-query attention, several query heads share one KV head. v6 reads each K/V row once
for the whole group. It gives each set of SIMD-groups at most 4 heads, because the version that handled the group together
slowed sharply from 6 heads up, and keeps all the sets in one threadgroup.

**Other paths always split and merge:**

- `decode_paged` is v6 plus the table lookup. Splits are rounded to whole blocks.
- `decode_quant` is v6 plus dequantization, templated on key bits, value bits, group size and paging.
- `mla_decode` absorbs the key projection into the query, attends over the latent rows, then applies the value projection.
  It uses the matrix-unit kernel when the head count is a multiple of 16, the latent size a multiple of 128 and the dtype
  fp16 or fp32. Otherwise it uses the staged kernel.

The optimized decode kernels other than MLA need `D` to be a multiple of 32.

## Integration into mlx-lm

`patch_mlx_lm()` replaces `scaled_dot_product_attention` in `mlx-lm`'s `qwen2` and `llama` modules. `unpatch_mlx_lm()`
restores it.

`mx.fast.metal_kernel` makes its inputs row-contiguous by default, so passing a slice of the preallocated cache would copy it
for every layer and token. The kernels take the whole buffer and a capacity stride instead.

| call | goes to |
|---|---|
| One query token, `MetalKVCache` | `decode_attention` on the whole preallocated buffer, with `length=cache.offset` |
| One query token, `MetalQuantKVCache` | `quant_decode` |
| Prefill, or any stock cache | the original function |

`make_cache(model, kind)` builds one cache per layer; `kind` is `stock`, `fp16`, `int8`, `int4` or `k8v4`. The paged cache
and MLA are not wired into `mlx-lm`. The integration is tested with `mlx-lm` 0.32.2 and depends on its internals.

## Testing

`uv run pytest -q` gives 1,361 passed and 36 skipped on the M2.

- **Kernels** are compared with float64 NumPy references in [`reference.py`](../src/metal_attention/reference.py), across
  shapes, dtypes and lengths.
- **Paged kernel** output must be bitwise identical to the contiguous kernel when the splits align.
- **MLA** naive and absorbed references are checked against each other.
- **Integration** tests compare logits with stock `mlx-lm`, require an identical greedy continuation on a test prompt, and
  check that the patch can be undone. They skip if the model is not downloaded.
- **CI** runs on GitHub's macOS runners. Kernel tests skip there if the runner has no Metal device. Set
  `METAL_ATTENTION_REQUIRE_GPU=1` to make that an error.

## Measurement

[`bench/harness.py`](../bench/harness.py) and [`bench/ab_sessions.py`](../bench/ab_sessions.py) implement the protocol:

1. Refuse battery power. Wait for 300 s without input and a 1-minute load average of at most 4.0.
2. Heat the GPU for 1 s before warm-up and for 10 ms before every sample.
3. Interleave the implementations being compared, and report the median of the round medians.
4. For headline comparisons, time both sides back to back in alternating order and repeat in 5 sessions. Kernels get 15
   rounds, each the median of 10 samples of 8 batched calls per side; end to end gets 4 rounds.
5. Store the device, OS and MLX versions, git commit, power source and load with every result. Nearly all current files
   record a `-dirty` commit, so they cannot be tied to an exact source tree.

Kernels are timed in two modes. *Batched* evaluates several independent calls together, which spreads the CPU–GPU round trip
and lets the calls overlap. *Single* evaluates one call at a time and includes the round trip. The kernel A/B ratios are
batched. `decode_flash.json` has both modes, and the choice matters: with single calls at L = 32768, v6 is slower than SDPA
on two of three shapes ([details](../README.md#where-it-loses-and-why)).

Some result files predate steps 1 and 2 or record less metadata; the README's measurement section lists which.
