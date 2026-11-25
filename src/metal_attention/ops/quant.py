"""Decode attention over a quantized KV cache with fused dequantization (Milestone 5)."""

from __future__ import annotations

import math

import mlx.core as mx

from ..kv_cache import QuantKVCache, QuantPagedKVCache
from .attention import MAX_HEADS_PER_THREADGROUP, _kernel, _merge, choose_splits

_quant = _kernel("decode_quant",
                 ["q", "kq", "vq", "ks", "kz", "vs", "vz", "block_table", "lengths",
                  "Hq", "MB", "cap", "chunk", "scale"],
                 ["part_m", "part_z", "part_acc"])
_DUMMY_TABLE = None


def _launch(q, kpool, vpool, table, lengths, max_len, Hkv, bits, qg, paged, bs, cap, scale, threadgroup, n_splits,
            units_B):
    q_shape = q.shape
    if q.ndim == 4:
        q = q.reshape(q.shape[0], q.shape[1], q.shape[3])
    B, Hq, D = q.shape
    assert Hq % Hkv == 0 and D % 32 == 0 and qg % (D // 32) == 0
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    group = Hq // Hkv
    nch = -(-group // MAX_HEADS_PER_THREADGROUP)
    hpt = -(-group // nch)
    assert (threadgroup // 32) % nch == 0 and threadgroup // 32 <= 8
    S = n_splits or choose_splits(max_len, B * Hkv)
    chunk = -(-max_len // S)
    if paged:
        chunk = -(-chunk // bs) * bs
    S = -(-max_len // chunk)
    part_m, part_z, part_acc = _quant(
        inputs=[q, kpool.data, vpool.data, kpool.scale, kpool.zero, vpool.scale, vpool.zero, table, lengths,
                Hq, table.shape[1], cap, chunk, scale],
        template=[("T", q.dtype), ("D", D), ("GROUP", group), ("HPT", hpt), ("KBITS", kpool.bits),
                  ("VBITS", vpool.bits), ("QG", qg),
                  ("PAGED", paged), ("BS", bs)],
        grid=(B * Hkv * threadgroup, S, 1), threadgroup=(threadgroup, 1, 1),
        output_shapes=[(B * Hq, S), (B * Hq, S), (B * Hq, S, D)], output_dtypes=[mx.float32] * 3,
    )
    (out,) = _merge(
        inputs=[part_m, part_z, part_acc, S], template=[("T", q.dtype), ("D", D)],
        grid=(B * Hq * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(B * Hq, D)], output_dtypes=[q.dtype],
    )
    return out.reshape(q_shape)


def quant_decode(cache: QuantKVCache, q: mx.array, scale: float | None = None, threadgroup: int = 256,
                 n_splits: int | None = None) -> mx.array:
    """q (B, Hq, D) attends to all ``cache.length`` tokens of the contiguous quantized cache."""
    B = q.shape[0]
    lengths = mx.full((B,), cache.length, dtype=mx.int32)
    table = mx.zeros((B, 1), dtype=mx.int32)  # unused when PAGED = false
    return _launch(q, cache.k, cache.v, table, lengths, cache.length, cache.Hkv, cache.bits, cache.group_size,
                   False, 1, cache.cap, scale, threadgroup, n_splits, B)


def quant_paged_decode(cache: QuantPagedKVCache, seqs: list[int], q: mx.array, scale: float | None = None,
                       threadgroup: int = 256, n_splits: int | None = None) -> mx.array:
    table, lengths = cache.block_table(seqs)
    return _launch(q, cache.kq, cache.vq, table, lengths, max(cache.length(s) for s in seqs), cache.n_kv_heads,
                   cache.bits, cache.group_size, True, cache.block_size, 0, scale, threadgroup, n_splits, len(seqs))
