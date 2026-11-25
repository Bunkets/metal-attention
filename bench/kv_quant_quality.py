"""Quality of a quantized KV cache on a real model (Milestones 5 and 7).

Writes results/kv_quant_quality.json. Model: mlx-community/Qwen2.5-1.5B-Instruct-4bit.
Text: the first 1024 tokens of this repository's PROJECT_SPEC.md (deterministic).
Teacher forcing: prefill PREFILL tokens, then feed the TEXT token by token (not
the model's own choices), so every cache variant sees identical inputs and we can
compare logits position by position.

Variants
  stock          mlx-lm KVCache + mx.fast SDPA (the reference)
  ours_fp16      our decode kernels on mlx-lm's fp16 cache
  ours_int8_g32, ours_int8_g128, ours_k8v4_g32 (8-bit K, 4-bit V), ours_int4_g32, ours_int4_g128
                 our quantized cache + fused-dequant kernel (the real thing)
  fake_k_int4 / fake_v_int4 / fake_kv_int4 (group 32)
                 stock SDPA on a cache whose K (or V, or both) is quantized then
                 immediately dequantized ("fake quantization"): isolates WHICH tensor
                 tolerates 4 bits.
Also per-layer channel statistics of K and V: for each layer, the ratio
max over channels of (max |x| in that channel) / median over channels of the same,
an "outlier-channel" score (1 = all channels alike).
Accuracy only, no timing: does not require AC power.
Run:  uv run python -m bench.kv_quant_quality
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import KVCache

from bench.harness import REPO_ROOT, save_results
from metal_attention.integration import make_cache, patch_mlx_lm
from metal_attention.integration.mlx_lm_patch import MetalQuantKVCache
from metal_attention.kv_cache import dequantize, quantize

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
N_TOKENS = 1024
PREFILL = 64


class FakeQuantKVCache(KVCache):
    """Stores quantize->dequantize(K and/or V) in mlx-lm's normal cache; stock SDPA reads it."""

    def __init__(self, k_bits=None, v_bits=None, group=32):
        super().__init__()
        self.kb, self.vb, self.g = k_bits, v_bits, group

    def update_and_fetch(self, keys, values):
        if self.kb:
            keys = dequantize(quantize(keys, self.kb, self.g), keys.dtype)
        if self.vb:
            values = dequantize(quantize(values, self.vb, self.g), values.dtype)
        return super().update_and_fetch(keys, values)


def main() -> None:
    model, tok = load(MODEL)
    patch_mlx_lm()
    ids = tok.encode((REPO_ROOT / "PROJECT_SPEC.md").read_text())[:N_TOKENS]
    x = mx.array(ids)[None]
    tgt = mx.array(ids[PREFILL:])
    n_layers = len(model.layers)

    def run(cache):
        out = [model(x[:, :PREFILL], cache=cache)[:, -1, :]]
        for t in range(PREFILL, len(ids) - 1):
            out.append(model(x[:, t:t + 1], cache=cache)[:, -1, :])
            if t % 64 == 0:
                mx.eval(out)
        lg = mx.concatenate(out).astype(mx.float32)
        mx.eval(lg)
        return lg

    def nll(lg):
        return mx.mean(mx.logsumexp(lg, -1) - mx.take_along_axis(lg, tgt[:, None], -1)[:, 0]).item()

    variants = {
        "stock": lambda: make_cache(model, "stock"),
        "ours_fp16": lambda: make_cache(model, "fp16"),
        "ours_int8_g32": lambda: [MetalQuantKVCache(8, 32) for _ in range(n_layers)],
        "ours_int8_g128": lambda: [MetalQuantKVCache(8, 128) for _ in range(n_layers)],
        "ours_k8v4_g32": lambda: [MetalQuantKVCache(8, 32, v_bits=4) for _ in range(n_layers)],
        "ours_int4_g32": lambda: [MetalQuantKVCache(4, 32) for _ in range(n_layers)],
        "ours_int4_g128": lambda: [MetalQuantKVCache(4, 128) for _ in range(n_layers)],
        "fake_k_int4_g32": lambda: [FakeQuantKVCache(k_bits=4) for _ in range(n_layers)],
        "fake_v_int4_g32": lambda: [FakeQuantKVCache(v_bits=4) for _ in range(n_layers)],
        "fake_kv_int4_g32": lambda: [FakeQuantKVCache(k_bits=4, v_bits=4) for _ in range(n_layers)],
        "fake_k_int8_g32": lambda: [FakeQuantKVCache(k_bits=8) for _ in range(n_layers)],
    }
    ref = None
    rows = []
    stock_cache = None
    for name, mk in variants.items():
        cache = mk()
        lg = run(cache)
        if name == "stock":
            ref, stock_cache = lg, cache
        d = mx.abs(lg - ref)
        row = {"variant": name, "perplexity": float(np.exp(nll(lg))),
               "max_abs_logit_diff": d.max().item(), "mean_abs_logit_diff": d.mean().item(),
               "top1_agreement": (mx.argmax(lg, -1) == mx.argmax(ref, -1)).astype(mx.float32).mean().item()}
        rows.append(row)
        print(row)

    stats = []
    for i, c in enumerate(stock_cache):
        k, v = c.keys[..., : c.offset, :], c.values[..., : c.offset, :]
        for nm, t in (("K", k), ("V", v)):
            ch = mx.max(mx.abs(t.astype(mx.float32)), axis=(0, 2))           # (Hkv, D): per-channel max |x|
            ch = np.asarray(ch).reshape(-1)
            stats.append({"layer": i, "tensor": nm, "max_channel_absmax": float(ch.max()),
                          "median_channel_absmax": float(np.median(ch)),
                          "outlier_ratio": float(ch.max() / np.median(ch))})
    for nm in ("K", "V"):
        r = [s["outlier_ratio"] for s in stats if s["tensor"] == nm]
        print(nm, "outlier ratio: median over layers", np.median(r), "max", max(r))
    save_results("kv_quant_quality", {"model": MODEL, "n_tokens": len(ids), "prefill": PREFILL,
                                      "text": "PROJECT_SPEC.md (first tokens)", "variants": rows,
                                      "channel_stats": stats})


if __name__ == "__main__":
    main()
