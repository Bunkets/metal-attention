"""Run mlx-lm models with metal-attention's decode kernels (Milestone 7).

How mlx-lm computes attention (version 0.32.2): each model's Attention module
calls ``scaled_dot_product_attention(queries, keys, values, cache=..., scale=...,
mask=...)``, a helper imported from ``mlx_lm.models.base`` into the model's
module (e.g. ``mlx_lm.models.qwen2``), which calls ``mx.fast.scaled_dot_product_attention``.
Its KVCache keeps a preallocated buffer (grown in steps of 256 tokens) and
hands attention a SLICE ``keys[..., :offset, :]`` of it.

We replace that helper, per model module, by one that:
  * for a DECODE step (one query token) on one of OUR caches, calls our kernel
    on the whole preallocated buffer with ``length = offset`` — no slicing,
    so no copy of the cache per layer per token;
  * otherwise (prefill, or a stock cache) calls the original helper.
Our caches:
  * MetalKVCache       — identical storage to mlx-lm's KVCache (fp16/bf16);
  * MetalQuantKVCache  — int8/int4 group-quantized storage (Milestone 5),
    quantized on append, dequantized inside the attention kernel.
"""

from __future__ import annotations

import importlib

import mlx.core as mx
from mlx_lm.models.cache import KVCache

from ..kv_cache import QuantKVCache
from ..kv_cache.quant import QTensor, dequantize
from ..ops import attention as att
from ..ops.quant import quant_decode

PATCHED_MODULES = ("mlx_lm.models.qwen2", "mlx_lm.models.llama")
_originals: dict[str, object] = {}


class MetalKVCache(KVCache):
    """mlx-lm's KVCache, tagged so the patched attention routes decode to our kernels."""

    metal_attention = True


class MetalQuantKVCache:
    """Growable int8/int4 KV cache with mlx-lm's cache interface (offset, update_and_fetch, state)."""

    metal_attention = True
    step = 256

    def __init__(self, bits: int = 8, group_size: int = 32, v_bits: int | None = None):
        # NOT named `bits` / `group_size`: mlx-lm decides a cache is ITS quantized
        # format with hasattr(cache, "bits") and would take its own code path
        # (bug #19 in PROGRESS.md).
        self.q_bits, self.q_group_size = bits, group_size
        self.q_v_bits = bits if v_bits is None else v_bits
        self.q: QuantKVCache | None = None
        self.offset = 0

    def _grow(self, B: int, Hkv: int, D: int, need: int) -> None:
        cap = -(-need // self.step) * self.step
        new = QuantKVCache(B, Hkv, D, cap, self.q_bits, self.q_group_size, v_bits=self.q_v_bits)
        if self.q is not None and self.offset > 0:
            for src, dst in ((self.q.k, new.k), (self.q.v, new.v)):
                dst.data[:, :, : self.offset] = src.data[:, :, : self.offset]
                dst.scale[:, :, : self.offset] = src.scale[:, :, : self.offset]
                dst.zero[:, :, : self.offset] = src.zero[:, :, : self.offset]
            new.length = self.offset
        self.q = new

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        B, Hkv, n, D = keys.shape
        prev = self.offset
        if self.q is None or prev + n > self.q.cap:
            self._grow(B, Hkv, D, prev + n)
        self.q.append(keys, values)
        self.offset += n
        if n > 1 and prev > 0:
            # A prefill chunk after earlier tokens needs ALL keys for the SDPA
            # fallback: dequantize them (rare in our use: one prefill per prompt).
            k, v = self.q.dequantized()
            return k.astype(keys.dtype), v.astype(values.dtype)
        return keys, values  # decode never reads these; first prefill uses them directly

    def size(self) -> int:
        return self.offset

    def is_trimmable(self) -> bool:
        return False

    @property
    def state(self):
        if self.q is None:
            return []
        return [a for p in (self.q.k, self.q.v) for a in (p.data, p.scale, p.zero)]

    @property
    def nbytes(self) -> int:
        return 0 if self.q is None else self.q.nbytes()


def _make_patched(original):
    def scaled_dot_product_attention(queries, keys, values, cache, scale, mask, sinks=None):
        if queries.shape[2] == 1 and sinks is None and getattr(cache, "metal_attention", False):
            if isinstance(cache, MetalQuantKVCache):
                return quant_decode(cache.q, queries, scale=scale)
            return att.decode_attention(queries, cache.keys, cache.values, scale=scale, length=cache.offset)
        if sinks is None:
            return original(queries, keys, values, cache=cache, scale=scale, mask=mask)
        return original(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)

    scaled_dot_product_attention.__wrapped__ = original
    return scaled_dot_product_attention


def patch_mlx_lm() -> None:
    """Route decode attention of supported mlx-lm models through our kernels (idempotent)."""
    for name in PATCHED_MODULES:
        mod = importlib.import_module(name)
        if name not in _originals:
            _originals[name] = mod.scaled_dot_product_attention
            mod.scaled_dot_product_attention = _make_patched(_originals[name])


def unpatch_mlx_lm() -> None:
    for name, fn in _originals.items():
        importlib.import_module(name).scaled_dot_product_attention = fn
    _originals.clear()


def make_cache(model, kind: str = "fp16") -> list:
    """One cache per layer. kind: "stock" (mlx-lm KVCache), "fp16" (ours), "int8", "int4",
    or "k8v4" (8-bit keys, 4-bit values: the accuracy/memory sweet spot measured in Ch. 5)."""
    n = len(model.layers)
    if kind == "stock":
        return [KVCache() for _ in range(n)]
    if kind == "fp16":
        return [MetalKVCache() for _ in range(n)]
    if kind in ("int8", "int4"):
        return [MetalQuantKVCache(bits=int(kind[3:]), group_size=32) for _ in range(n)]
    if kind == "k8v4":
        return [MetalQuantKVCache(bits=8, group_size=32, v_bits=4) for _ in range(n)]
    raise ValueError(kind)


def cache_nbytes(cache: list) -> int:
    total = 0
    for c in cache:
        if isinstance(c, MetalQuantKVCache):
            total += c.nbytes
        elif getattr(c, "keys", None) is not None:
            total += c.keys.nbytes + c.values.nbytes
    return total


# keep the import of QTensor/dequantize available for users inspecting caches
__all__ = ["MetalKVCache", "MetalQuantKVCache", "patch_mlx_lm", "unpatch_mlx_lm", "make_cache",
           "cache_nbytes", "QTensor", "dequantize"]
