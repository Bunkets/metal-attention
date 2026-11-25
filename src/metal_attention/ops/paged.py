"""Decode attention over a PagedKVCache (Milestone 4)."""

from __future__ import annotations

import math

import mlx.core as mx

from ..kv_cache import PagedKVCache
from .attention import MAX_HEADS_PER_THREADGROUP, _kernel, _merge, choose_splits

_paged = _kernel("decode_paged",
                 ["q", "k_pool", "v_pool", "block_table", "lengths", "Hq", "MB", "chunk", "scale"],
                 ["part_m", "part_z", "part_acc"])


def paged_decode_attention(q: mx.array, k_pool: mx.array, v_pool: mx.array, block_table: mx.array,
                           lengths: mx.array, max_len: int, scale: float | None = None,
                           threadgroup: int = 256, n_splits: int | None = None, vec: bool = True) -> mx.array:
    """One query token per sequence, K/V read through ``block_table``.

    q: (B, Hq, D) or (B, Hq, 1, D); pools: (NB, Hkv, BS, D); block_table (B, MB)
    int32; lengths (B,) int32; ``max_len`` = max(lengths) (a Python int, so the
    split count is known without reading the GPU array back).
    """
    q_shape = q.shape
    if q.ndim == 4:
        q = q.reshape(q.shape[0], q.shape[1], q.shape[3])
    B, Hq, D = q.shape
    NB, Hkv, BS, Dk = k_pool.shape
    assert Dk == D and v_pool.shape == k_pool.shape and Hq % Hkv == 0 and D % 32 == 0
    assert block_table.dtype == mx.int32 and lengths.dtype == mx.int32
    assert block_table.shape[0] == B and lengths.shape == (B,) and max_len >= 1
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    group = Hq // Hkv
    nch = -(-group // MAX_HEADS_PER_THREADGROUP)
    hpt = -(-group // nch)
    assert threadgroup // 32 <= 8 and (threadgroup // 32) % nch == 0
    S = n_splits or choose_splits(max_len, B * Hkv)
    chunk = -(-max_len // S)
    chunk = -(-chunk // BS) * BS            # whole blocks per split
    S = -(-max_len // chunk)
    MB = block_table.shape[1]
    part_m, part_z, part_acc = _paged(
        inputs=[q, k_pool, v_pool, block_table, lengths, Hq, MB, chunk, scale],
        template=[("T", q.dtype), ("D", D), ("GROUP", group), ("HPT", hpt), ("BS", BS), ("VEC", vec)],
        grid=(B * Hkv * threadgroup, S, 1), threadgroup=(threadgroup, 1, 1),
        output_shapes=[(B * Hq, S), (B * Hq, S), (B * Hq, S, D)], output_dtypes=[mx.float32] * 3,
    )
    (out,) = _merge(
        inputs=[part_m, part_z, part_acc, S], template=[("T", q.dtype), ("D", D)],
        grid=(B * Hq * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(B * Hq, D)], output_dtypes=[q.dtype],
    )
    return out.reshape(q_shape)


def paged_decode(cache: PagedKVCache, seqs: list[int], q: mx.array, **kw) -> mx.array:
    """Convenience: decode attention for ``seqs`` (one query each) from ``cache``."""
    table, lengths = cache.block_table(seqs)
    return paged_decode_attention(q, cache.k_pool, cache.v_pool, table, lengths,
                                  max(cache.length(s) for s in seqs), **kw)
