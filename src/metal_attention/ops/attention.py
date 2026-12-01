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


# ---------------------------------------------------------------- Milestone 3
_online = _kernel("decode_online", ["q", "k", "v", "Hq", "L", "cap", "scale"], ["out"])
_split = _kernel("decode_split", ["q", "k", "v", "Hq", "L", "chunk", "scale"], ["part_m", "part_z", "part_acc"])
_split_gqa = _kernel("decode_split_gqa", ["q", "k", "v", "Hq", "L", "chunk", "scale"],
                     ["part_m", "part_z", "part_acc"])
_split_gqa_tg = _kernel("decode_split_gqa_tg", ["q", "k", "v", "Hq", "L", "cap", "chunk", "scale"],
                        ["part_m", "part_z", "part_acc"])
_merge = _kernel("decode_merge", ["part_m", "part_z", "part_acc", "n_splits"], ["out"])

DECODE_VARIANTS = ("naive", "online", "split", "split_gqa", "split_gqa_hc", "split_gqa_tg", "split_gqa_tg_vec")
MAX_HEADS_PER_THREADGROUP = 4  # register-pressure cliff above this (Ch. 3, bug #10)


def choose_splits(L: int, n_heads: int, min_chunk: int = 256, target_threadgroups: int = 128) -> int:
    """How many chunks to cut the key sequence into.

    Enough threadgroups in total to fill the GPU (``target_threadgroups``
    across ``n_heads`` head-units), but never chunks shorter than
    ``min_chunk`` keys: tiny chunks make the merge cost dominate.
    Defaults chosen by a sweep (Ch. 3): min_chunk in {32..256} x target in
    {128, 256, 512}; (256, 128) had the best geometric-mean bandwidth.
    """
    want = max(1, -(-target_threadgroups // n_heads))
    return max(1, min(want, -(-L // min_chunk)))


# "auto": below this context length the single-kernel v1 wins (no merge
# launch); above it v6 does. Threshold from results/decode_flash.json (Ch. 3).
AUTO_SINGLE_KERNEL_MAX_L = 2048


def decode_attention(q: mx.array, k: mx.array, v: mx.array, scale: float | None = None,
                     variant: str = "auto", threadgroup: int = 256,
                     n_splits: int | None = None, length: int | None = None) -> mx.array:
    """Decode attention with the chosen kernel variant (see DECODE_VARIANTS, or "auto").

    ``length``: attend only to the first ``length`` rows of k/v, which may be a
    larger preallocated buffer (B, Hkv, capacity, D). Supported by "online",
    "split_gqa_tg", "split_gqa_tg_vec" and "auto"; avoids slicing (= copying)
    the cache on every decode step (Ch. 7).
    """
    cap = k.shape[2]
    L_valid = cap if length is None else length
    assert 1 <= L_valid <= cap
    if variant == "auto":
        variant = "online" if L_valid <= AUTO_SINGLE_KERNEL_MAX_L else "split_gqa_tg_vec"
    if L_valid != cap and variant not in ("online", "split_gqa_tg", "split_gqa_tg_vec"):
        k, v, cap = k[:, :, :L_valid], v[:, :, :L_valid], L_valid   # other variants: slice (copies)
    if variant == "naive":
        return decode_attention_naive(q, k, v, scale, threadgroup)
    q, q_shape, B, Hq, Hkv, _, D = _check(q, k, v)
    L = L_valid
    assert D % 32 == 0, "optimized kernels need head_dim to be a multiple of 32"
    assert threadgroup % 32 == 0 and 32 <= threadgroup <= 1024
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    group = Hq // Hkv
    tmpl = [("T", q.dtype), ("D", D), ("GROUP", group)]

    if variant == "online":
        (out,) = _online(
            inputs=[q, k, v, Hq, L, cap, scale], template=tmpl,
            grid=(B * Hq * threadgroup, 1, 1), threadgroup=(threadgroup, 1, 1),
            output_shapes=[(B, Hq, D)], output_dtypes=[q.dtype],
        )
        return out.reshape(q_shape)

    if variant == "split":
        units, kern = B * Hq, _split
    elif variant in ("split_gqa", "split_gqa_hc"):
        assert threadgroup <= 256, "split_gqa merges at most 8 SIMD-groups"
        if variant == "split_gqa":
            hpt = group                                     # version 3: all heads together
        else:
            nch = -(-group // MAX_HEADS_PER_THREADGROUP)    # version 4: <= 4 heads each
            hpt = -(-group // nch)
        nch = -(-group // hpt)
        units, kern = B * Hkv * nch, _split_gqa
        tmpl = tmpl + [("HPT", hpt)]
    elif variant in ("split_gqa_tg", "split_gqa_tg_vec"):
        nch = -(-group // MAX_HEADS_PER_THREADGROUP)
        hpt = -(-group // nch)
        n_sg = threadgroup // 32
        assert n_sg <= 8 and n_sg % nch == 0, "need SIMD-groups divisible by head chunks"
        units, kern = B * Hkv, _split_gqa_tg
        tmpl = tmpl + [("HPT", hpt), ("VEC", variant.endswith("_vec"))]
    else:
        raise ValueError(f"unknown variant {variant!r}; choose one of {DECODE_VARIANTS + ('auto',)}")
    S = n_splits or choose_splits(L, units)
    chunk = -(-L // S)
    S = -(-L // chunk)  # drop splits that would be empty
    extra = [cap] if kern is _split_gqa_tg else []
    part_m, part_z, part_acc = kern(
        inputs=[q, k, v, Hq, L, *extra, chunk, scale], template=tmpl,
        grid=(units * threadgroup, S, 1), threadgroup=(threadgroup, 1, 1),
        output_shapes=[(B * Hq, S), (B * Hq, S), (B * Hq, S, D)],
        output_dtypes=[mx.float32] * 3,
    )
    (out,) = _merge(
        inputs=[part_m, part_z, part_acc, S], template=[("T", q.dtype), ("D", D)],
        grid=(B * Hq * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(B * Hq, D)], output_dtypes=[q.dtype],
    )
    return out.reshape(q_shape)
