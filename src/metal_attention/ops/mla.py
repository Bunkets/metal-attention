"""MLA decode on the compressed latent cache (Milestone 6)."""

from __future__ import annotations

import math

import mlx.core as mx

from .attention import _kernel, _merge, choose_splits

_mla = _kernel("decode_mla", ["qa", "ckv", "L", "chunk", "scale"], ["part_m", "part_z", "part_acc"])
_mla_mma = _kernel("decode_mla_mma", ["qa", "ckv", "H", "L", "Lcap", "chunk", "scale"],
                   ["part_m", "part_z", "part_acc"])
MMA_HEADS = 16   # heads per threadgroup in the matrix kernel
MMA_KT = 32      # keys per tile


def mla_latent_attention_mma(qa: mx.array, ckv: mx.array, d_c: int, scale: float, L: int | None = None,
                             n_splits: int | None = None) -> mx.array:
    """Matrix-instruction version of mla_latent_attention (H multiple of 16, half/float).

    ``ckv`` may hold more rows than ``L`` (preallocated capacity); it must have
    at least ceil(L / 32) * 32 rows — if not, it is zero-padded here (a copy).
    """
    B, H, DK = qa.shape
    L = L or ckv.shape[1]
    assert H % MMA_HEADS == 0 and d_c % 128 == 0 and (DK - d_c) % 8 == 0
    assert qa.dtype in (mx.float16, mx.float32) and qa.dtype == ckv.dtype
    need = -(-L // MMA_KT) * MMA_KT
    if ckv.shape[1] < need:
        ckv = mx.pad(ckv, [(0, 0), (0, need - ckv.shape[1]), (0, 0)])
    S = n_splits or choose_splits(L, B * H // MMA_HEADS)
    chunk = -(-L // S)
    chunk = -(-chunk // MMA_KT) * MMA_KT     # splits start on tile boundaries
    S = -(-L // chunk)
    part_m, part_z, part_acc = _mla_mma(
        inputs=[qa, ckv, H, L, ckv.shape[1], chunk, scale],
        template=[("T", qa.dtype), ("DC", d_c), ("DR", DK - d_c), ("HG", MMA_HEADS), ("KT", MMA_KT)],
        grid=(B * (H // MMA_HEADS) * 256, S, 1), threadgroup=(256, 1, 1),
        output_shapes=[(B * H, S), (B * H, S), (B * H, S, d_c)], output_dtypes=[mx.float32] * 3,
    )
    (out,) = _merge(
        inputs=[part_m, part_z, part_acc, S], template=[("T", qa.dtype), ("D", d_c)],
        grid=(B * H * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(B * H, d_c)], output_dtypes=[qa.dtype],
    )
    return out.reshape(B, H, d_c)


def absorb_query(qn: mx.array, qr: mx.array, W_UK: mx.array) -> mx.array:
    """q~ = [W_UK^T qn ; qr]: (B, H, d_c + d_r). qn (B, H, d_n), qr (B, H, d_r), W_UK (H, d_n, d_c)."""
    # Batched matmul in the weights' dtype (MLX accumulates in fp32 internally).
    # Casting W_UK to fp32 on every call would read and write H*d_n*d_c*4 extra
    # bytes per decode step (32 MiB for 128 heads) — bug #23.
    qc = (qn.transpose(1, 0, 2) @ W_UK.astype(qn.dtype)).transpose(1, 0, 2)    # (B, H, d_c)
    return mx.concatenate([qc, qr], axis=-1)


# SIMD-groups per threadgroup. Metal caps threads per threadgroup PER PIPELINE
# (the limit depends on the compiled kernel's register use): this kernel was
# refused at 1024 threads (limit 448, Ch. 6), so we stay at <= 8 SIMD-groups
# (256 threads) unless asked otherwise.
DEFAULT_SIMDGROUPS = 8
MAX_THREADGROUP_MEMORY = 32 * 1024  # bytes; Metal rejected 36864 (Ch. 6)


def mla_latent_attention(qa: mx.array, ckv: mx.array, d_c: int, scale: float, tile: int = 16,
                         n_splits: int | None = None, simdgroups: int | None = None) -> mx.array:
    """sum_j softmax_j(scale * qa_h . ckv_j) * ckv_j[:d_c]  ->  (B, H, d_c).

    qa (B, H, d_c + d_r) absorbed queries; ckv (B, L, d_c + d_r) cache rows [c_j ; kr_j].
    """
    B, H, DK = qa.shape
    Bc, L, DK2 = ckv.shape
    assert Bc == B and DK2 == DK and d_c % 32 == 0 and (DK - d_c) % 32 == 0
    assert qa.dtype == ckv.dtype
    # Threadgroup memory is capped at 32 KiB on this GPU: a tile of fp32 rows of
    # 576 numbers fits only 14 rows. Shrink the tile to what fits.
    tile = max(1, min(tile, MAX_THREADGROUP_MEMORY // (DK * qa.itemsize)))
    n_sg = min(H, simdgroups or DEFAULT_SIMDGROUPS)
    hps = -(-H // n_sg)                   # heads per SIMD-group
    S = n_splits or choose_splits(L, B)
    chunk = -(-L // S)
    S = -(-L // chunk)
    part_m, part_z, part_acc = _mla(
        inputs=[qa, ckv, L, chunk, scale],
        template=[("T", qa.dtype), ("DC", d_c), ("DR", DK - d_c), ("H", H), ("HPS", hps), ("TILE", tile)],
        grid=(B * 32 * n_sg, S, 1), threadgroup=(32 * n_sg, 1, 1),
        output_shapes=[(B * H, S), (B * H, S), (B * H, S, d_c)], output_dtypes=[mx.float32] * 3,
    )
    (out,) = _merge(
        inputs=[part_m, part_z, part_acc, S], template=[("T", qa.dtype), ("D", d_c)],
        grid=(B * H * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(B * H, d_c)], output_dtypes=[qa.dtype],
    )
    return out.reshape(B, H, d_c)


def mla_decode(qn: mx.array, qr: mx.array, ckv: mx.array, W_UK: mx.array, W_UV: mx.array,
               scale: float | None = None, **kw) -> mx.array:
    """Full MLA decode with absorption: (B, H, d_v). ckv (B, L, d_c + d_r)."""
    d_c = W_UK.shape[2]
    if scale is None:
        scale = 1.0 / math.sqrt(qn.shape[-1] + qr.shape[-1])
    qa = absorb_query(qn, qr, W_UK)
    use_mma = kw.pop("mma", None)
    if use_mma is None:
        use_mma = qn.shape[1] % MMA_HEADS == 0 and qn.dtype in (mx.float16, mx.float32) and d_c % 128 == 0
    if use_mma:
        latent = mla_latent_attention_mma(qa, ckv, d_c, scale, **kw)
    else:
        latent = mla_latent_attention(qa, ckv, d_c, scale, **kw)      # (B, H, d_c)
    # out_h = W_UV[h] @ latent_h, batched over heads, in the input dtype (bug #23).
    return (latent.transpose(1, 0, 2) @ W_UV.astype(latent.dtype).transpose(0, 2, 1)).transpose(1, 0, 2)
