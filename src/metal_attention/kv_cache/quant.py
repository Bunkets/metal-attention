"""Group-wise asymmetric integer quantization of the KV cache (Milestone 5).

Every K or V row (one token, one KV head, D numbers) is cut into groups of
``group_size`` consecutive elements. Each group gets its own
    zero  = min(group)                       (stored as float16)
    scale = (max(group) - min(group)) / (2^bits - 1)   (float16)
and every element is stored as an unsigned integer code
    c = round((x - zero) / scale)    in [0, 2^bits - 1]
so it decodes as  x' = c * scale + zero.  "Asymmetric" because the range
[min, max] need not be centred on 0. For 4 bits, two codes share a byte:
element 2i in the LOW nibble, element 2i+1 in the HIGH nibble.

Storage per token per KV head (D = 128, group 32):
    fp16: 256 B;  int8: 128 + 4 groups * 4 B = 144 B;  int4: 64 + 16 = 80 B.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx


@dataclass
class QTensor:
    """Quantized rows: ``data`` (..., D * bits / 8) uint8, ``scale``/``zero`` (..., D / group) float16."""

    data: mx.array
    scale: mx.array
    zero: mx.array
    bits: int
    group_size: int


def quantize(x: mx.array, bits: int, group_size: int) -> QTensor:
    assert bits in (4, 8)
    *lead, D = x.shape
    assert D % group_size == 0 and (bits == 8 or group_size % 2 == 0)
    g = x.astype(mx.float32).reshape(*lead, D // group_size, group_size)
    lo = g.min(axis=-1, keepdims=True)
    hi = g.max(axis=-1, keepdims=True)
    levels = (1 << bits) - 1
    # Store scale/zero in fp16 FIRST and quantize with the stored values, so
    # that dequantization is exactly consistent with what we stored.
    scale = ((hi - lo) / levels).astype(mx.float16)
    zero = lo.astype(mx.float16)
    s32 = mx.where(scale == 0, 1.0, scale.astype(mx.float32))   # constant group: any scale works
    c = mx.clip(mx.round((g - zero.astype(mx.float32)) / s32), 0, levels).astype(mx.uint8)
    c = c.reshape(*lead, D)
    if bits == 4:
        c = c.reshape(*lead, D // 2, 2)
        c = c[..., 0] | (c[..., 1] << 4)
    return QTensor(c, scale[..., 0], zero[..., 0], bits, group_size)


def dequantize(qt: QTensor, dtype=mx.float32) -> mx.array:
    c = qt.data
    if qt.bits == 4:
        lo = c & 0xF
        hi = c >> 4
        c = mx.stack([lo, hi], axis=-1).reshape(*c.shape[:-1], c.shape[-1] * 2)
    *lead, D = c.shape
    g = c.astype(mx.float32).reshape(*lead, D // qt.group_size, qt.group_size)
    x = g * qt.scale.astype(mx.float32)[..., None] + qt.zero.astype(mx.float32)[..., None]
    return x.reshape(*lead, D).astype(dtype)


def bytes_per_token_per_head(D: int, bits: int | None, group_size: int = 32) -> int:
    """KV storage for ONE of K or V. ``bits=None`` means fp16."""
    if bits is None:
        return 2 * D
    return D * bits // 8 + 2 * 2 * (D // group_size)
