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


# --------------------------------------------------------------------------
# Multi-head Latent Attention (Milestone 6), following DeepSeek-V2's notation.
#
# Per token j the cache holds only
#   c_j   (d_c)   — the compressed KV latent,  c_j = W_DKV h_j
#   kr_j  (d_r)   — the decoupled RoPE key, shared by all heads, already rotated
# Per head i the query is split into a "no-position" part qn_i (d_n) and a
# RoPE part qr_i (d_r). With up-projections W_UK[i] (d_n x d_c), W_UV[i] (d_v x d_c):
#   key_ij   = [W_UK[i] c_j ; kr_j]      value_ij = W_UV[i] c_j
#   score_ij = (qn_i . W_UK[i] c_j + qr_i . kr_j) * scale,  scale = 1/sqrt(d_n + d_r)
# --------------------------------------------------------------------------


def rope(x, positions, base: float = 10000.0) -> np.ndarray:
    """Rotary position embedding on the last axis (pairs (2t, 2t+1) rotated by pos * base^(-2t/d))."""
    x = _np(x)
    d = x.shape[-1]
    assert d % 2 == 0
    inv = base ** (-np.arange(0, d, 2) / d)                       # (d/2,)
    ang = np.asarray(positions, dtype=np.float64)[..., None] * inv  # (..., d/2)
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def mla_decode_naive(qn, qr, c, kr, W_UK, W_UV, scale: float | None = None) -> np.ndarray:
    """MLA decode WITHOUT absorption: materialize every head's keys and values.

    qn (B, H, d_n), qr (B, H, d_r), c (B, L, d_c), kr (B, L, d_r),
    W_UK (H, d_n, d_c), W_UV (H, d_v, d_c)  ->  out (B, H, d_v)
    """
    qn, qr, c, kr, W_UK, W_UV = map(_np, (qn, qr, c, kr, W_UK, W_UV))
    if scale is None:
        scale = 1.0 / np.sqrt(qn.shape[-1] + qr.shape[-1])
    k_nope = np.einsum("hnc,blc->bhln", W_UK, c)            # (B, H, L, d_n): per-head keys
    v = np.einsum("hvc,blc->bhlv", W_UV, c)                 # (B, H, L, d_v): per-head values
    s = (np.einsum("bhn,bhln->bhl", qn, k_nope) + np.einsum("bhr,blr->bhl", qr, kr)) * scale
    p = softmax(s, axis=-1)
    return np.einsum("bhl,bhlv->bhv", p, v)


def mla_absorb_query(qn, qr, W_UK) -> np.ndarray:
    """q~_i = [W_UK[i]^T qn_i ; qr_i]  (B, H, d_c + d_r): the query that attends to [c_j ; kr_j] directly."""
    qn, qr, W_UK = _np(qn), _np(qr), _np(W_UK)
    return np.concatenate([np.einsum("hnc,bhn->bhc", W_UK, qn), qr], axis=-1)


def mla_decode_absorbed(qn, qr, c, kr, W_UK, W_UV, scale: float | None = None) -> np.ndarray:
    """MLA decode WITH weight absorption — mathematically identical to mla_decode_naive.

    score_ij = qn_i . (W_UK[i] c_j) = (W_UK[i]^T qn_i) . c_j          (associativity)
    out_i    = sum_j p_ij W_UV[i] c_j = W_UV[i] (sum_j p_ij c_j)        (linearity)
    So attention runs on the LATENT cache: keys [c_j ; kr_j], values c_j, one
    "KV head" shared by all H query heads; W_UV is applied once at the end.
    """
    c, kr, W_UV = _np(c), _np(kr), _np(W_UV)
    if scale is None:
        scale = 1.0 / np.sqrt(_np(qn).shape[-1] + _np(qr).shape[-1])
    qa = mla_absorb_query(qn, qr, W_UK)                       # (B, H, d_c + d_r)
    keys = np.concatenate([c, kr], axis=-1)                   # (B, L, d_c + d_r)
    s = np.einsum("bhk,blk->bhl", qa, keys) * scale
    p = softmax(s, axis=-1)
    latent_out = np.einsum("bhl,blc->bhc", p, c)              # (B, H, d_c)
    return np.einsum("hvc,bhc->bhv", W_UV, latent_out)


def mla_kv_bytes_per_token(d_c: int, d_r: int, itemsize: int = 2) -> int:
    return (d_c + d_r) * itemsize
