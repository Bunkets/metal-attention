"""fp32/fp64 NumPy reference implementations of every op in this repo.

These are deliberately simple and slow: they define what "correct" means.
Tests compare every Metal kernel against them. Inputs may be ``mx.array`` or
NumPy arrays; outputs are NumPy arrays.
"""

from __future__ import annotations

import numpy as np


def _np(x, dtype=np.float64) -> np.ndarray:
    # mx.array -> numpy goes through float32 for half/bfloat16 inputs.
    try:
        import mlx.core as mx

        if isinstance(x, mx.array):
            x = np.asarray(x.astype(mx.float32))
    except ImportError:  # pragma: no cover
        pass
    return np.asarray(x, dtype=dtype)


def vector_add(a, b) -> np.ndarray:
    return _np(a) + _np(b)


def reduce_sum(x) -> np.float64:
    return _np(x).sum()


def reduce_max(x) -> np.float64:
    return _np(x).max()


def softmax(x, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax in float64."""
    x = _np(x)
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


# --------------------------------------------------------------------------
# Attention (Milestone 2)
#
# Shapes follow MLX / mlx-lm conventions:
#   q: (B, Hq,  Lq, D)     k, v: (B, Hkv, Lk, D)     out: (B, Hq, Lq, D)
# Grouped-query attention (GQA): Hq is a multiple of Hkv; query head h reads
# KV head h // (Hq // Hkv). Hkv == Hq is ordinary multi-head attention (MHA),
# Hkv == 1 is multi-query attention (MQA).
# --------------------------------------------------------------------------


def attention(q, k, v, scale: float | None = None, causal: bool = False) -> np.ndarray:
    """softmax(q k^T * scale [+ causal mask]) v, computed in float64.

    With ``causal=True`` the queries are taken to be the LAST Lq positions of
    the sequence (positions Lk - Lq ... Lk - 1), so query i may attend keys
    0 ... Lk - Lq + i. This covers both prefill (Lq == Lk) and decode with a
    KV cache (Lq == 1: the single new token attends everything).
    """
    q, k, v = _np(q), _np(k), _np(v)
    B, Hq, Lq, D = q.shape
    _, Hkv, Lk, _ = k.shape
    assert k.shape == v.shape[:3] + (D,) and v.shape[:3] == (B, Hkv, Lk)
    assert Hq % Hkv == 0, "query heads must be a multiple of KV heads"
    group = Hq // Hkv
    if scale is None:
        scale = 1.0 / np.sqrt(D)
    # Expand KV heads so every query head has its own (shared) copy.
    k = np.repeat(k, group, axis=1)
    v = np.repeat(v, group, axis=1)
    scores = np.einsum("bhqd,bhkd->bhqk", q, k) * scale
    if causal:
        qpos = np.arange(Lq)[:, None] + (Lk - Lq)
        kpos = np.arange(Lk)[None, :]
        scores = np.where(kpos <= qpos, scores, -np.inf)
    p = softmax(scores, axis=-1)
    return np.einsum("bhqk,bhkd->bhqd", p, v)


def decode_attention(q, k, v, scale: float | None = None) -> np.ndarray:
    """One new token per sequence: q (B, Hq, D), k/v (B, Hkv, L, D) -> (B, Hq, D)."""
    q = _np(q)
    return attention(q[:, :, None, :], k, v, scale=scale)[:, :, 0, :]
