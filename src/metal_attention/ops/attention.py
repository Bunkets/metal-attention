"""Decode-attention ops (Milestone 2+).

Shapes follow mlx-lm: q (B, Hq, D) — or (B, Hq, 1, D) — and a KV cache
k, v of shape (B, Hkv, L, D). Output has q's shape.
"""

from __future__ import annotations

import math

import mlx.core as mx

from ._loader import load_kernel_source


def _kernel(name: str, inputs: list[str], outputs: list[str]):
    header, body = load_kernel_source(name)
    return mx.fast.metal_kernel(
        name=name, input_names=inputs, output_names=outputs, source=body, header=header
    )


_naive = _kernel("decode_naive", ["q", "k", "v", "Hq", "L", "scale"], ["out", "scores"])


def _check(q: mx.array, k: mx.array, v: mx.array) -> tuple[mx.array, tuple, int, int, int, int, int]:
    q_shape = q.shape
    if q.ndim == 4:
        assert q.shape[2] == 1, "decode attention takes exactly one query token"
        q = q.reshape(q.shape[0], q.shape[1], q.shape[3])
    B, Hq, D = q.shape
    Bk, Hkv, L, Dk = k.shape
    assert k.shape == v.shape and Bk == B and Dk == D, (q.shape, k.shape, v.shape)
    assert Hq % Hkv == 0, "query heads must be a multiple of KV heads"
    assert q.dtype == k.dtype == v.dtype
    assert L >= 1
    return q, q_shape, B, Hq, Hkv, L, D


def decode_attention_naive(q: mx.array, k: mx.array, v: mx.array, scale: float | None = None,
                           threadgroup: int = 256) -> mx.array:
    """softmax(scale * q k^T) v for one query token; the unoptimized baseline kernel."""
    q, q_shape, B, Hq, Hkv, L, D = _check(q, k, v)
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    out, _scores = _naive(
        inputs=[q, k, v, Hq, L, scale],
        template=[("T", q.dtype), ("D", D), ("GROUP", Hq // Hkv)],
        grid=(B * Hq * threadgroup, 1, 1),
        threadgroup=(threadgroup, 1, 1),
        output_shapes=[(B, Hq, D), (B, Hq, L)],
        output_dtypes=[q.dtype, mx.float32],
    )
    return out.reshape(q_shape)
