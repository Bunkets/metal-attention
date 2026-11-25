"""Milestone 6: Multi-head Latent Attention — reference identities and decode kernels."""

import mlx.core as mx
import numpy as np
import pytest

from metal_attention import reference as ref
from metal_attention.ops.mla import absorb_query, mla_decode, mla_latent_attention, mla_latent_attention_mma

DN, DR, DC, DV = 128, 64, 512, 128


def weights(H, dn=DN, dc=DC, dv=DV, dtype=mx.float32, seed=0):
    mx.random.seed(seed)
    return ((mx.random.normal((H, dn, dc)) / np.sqrt(dc)).astype(dtype),
            (mx.random.normal((H, dv, dc)) / np.sqrt(dc)).astype(dtype))


def inputs(B, H, L, dtype, seed=0, dn=DN, dr=DR, dc=DC):
    mx.random.seed(seed + 100)
    return (mx.random.normal((B, H, dn)).astype(dtype), mx.random.normal((B, H, dr)).astype(dtype),
            mx.random.normal((B, L, dc + dr)).astype(dtype))


# ----------------------------------------------------------------- reference identities
@pytest.mark.parametrize("H,L", [(1, 1), (4, 37), (16, 200)])
def test_absorption_is_exact(H, L):
    rng = np.random.default_rng(H + L)
    qn, qr = rng.normal(size=(2, H, 32)), rng.normal(size=(2, H, 16))
    c, kr = rng.normal(size=(2, L, 64)), rng.normal(size=(2, L, 16))
    W_UK, W_UV = rng.normal(size=(H, 32, 64)) / 8, rng.normal(size=(H, 24, 64)) / 8
    a = ref.mla_decode_naive(qn, qr, c, kr, W_UK, W_UV)
    b = ref.mla_decode_absorbed(qn, qr, c, kr, W_UK, W_UV)
    assert np.abs(a - b).max() < 1e-12


def test_mla_equals_mha_on_materialized_heads():
    # MLA is ordinary MHA whose per-head keys/values happen to be generated from the latent.
    rng = np.random.default_rng(3)
    H, L = 4, 50
    qn, qr = rng.normal(size=(1, H, 32)), rng.normal(size=(1, H, 16))
    c, kr = rng.normal(size=(1, L, 64)), rng.normal(size=(1, L, 16))
    W_UK, W_UV = rng.normal(size=(H, 32, 64)) / 8, rng.normal(size=(H, 32, 64)) / 8
    k = np.concatenate([np.einsum("hnc,blc->bhln", W_UK, c), np.broadcast_to(kr[:, None], (1, H, L, 16))], -1)
    v = np.einsum("hvc,blc->bhlv", W_UV, c)
    q = np.concatenate([qn, qr], -1)
    mha = ref.decode_attention(q, k, np.pad(v, [(0, 0), (0, 0), (0, 0), (0, 16)]))[..., :32]
    assert np.abs(mha - ref.mla_decode_naive(qn, qr, c, kr, W_UK, W_UV)).max() < 1e-12


def test_rope_properties():
    rng = np.random.default_rng(0)
    q, k = rng.normal(size=8), rng.normal(size=8)
    assert np.isclose(ref.rope(q, 7) @ ref.rope(k, 3), ref.rope(q, 104) @ ref.rope(k, 100))   # relative position
    assert np.isclose(np.linalg.norm(ref.rope(q, 5)), np.linalg.norm(q))                       # rotation
    assert np.allclose(ref.rope(q, 0), q)


def test_kv_bytes():
    assert ref.mla_kv_bytes_per_token(512, 64) == 1152


# ----------------------------------------------------------------- kernels
ATOL = {mx.float32: 2e-5, mx.float16: 2e-3, mx.bfloat16: 1.6e-2}


@pytest.mark.parametrize("kernel", ["staged", "mma"])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
@pytest.mark.parametrize("L", [1, 7, 31, 32, 33, 1000, 4096])
@pytest.mark.parametrize("H", [16, 32])
def test_decode_vs_naive_reference(kernel, dtype, L, H):
    W_UK, W_UV = weights(H, dtype=dtype)
    qn, qr, ckv = inputs(1, H, L, dtype, seed=L)
    out = mla_decode(qn, qr, ckv, W_UK, W_UV, mma=(kernel == "mma"))
    want = ref.mla_decode_naive(qn, qr, ckv[..., :DC], ckv[..., DC:], W_UK, W_UV)
    assert np.abs(np.asarray(out.astype(mx.float32)) - want).max() <= ATOL[dtype]


@pytest.mark.parametrize("H", [1, 4, 40])
def test_staged_kernel_any_head_count_and_bf16(H):
    W_UK, W_UV = weights(H, dtype=mx.bfloat16)
    qn, qr, ckv = inputs(2, H, 300, mx.bfloat16)
    out = mla_decode(qn, qr, ckv, W_UK, W_UV)          # auto: falls back to the staged kernel
    want = ref.mla_decode_naive(qn, qr, ckv[..., :DC], ckv[..., DC:], W_UK, W_UV)
    assert np.abs(np.asarray(out.astype(mx.float32)) - want).max() <= ATOL[mx.bfloat16]


def test_mma_128_heads_batch_and_capacity_padding():
    H = 128
    W_UK, W_UV = weights(H, dtype=mx.float16)
    qn, qr, ckv = inputs(2, H, 70, mx.float16)
    qa = absorb_query(qn, qr, W_UK)
    # Capacity larger than L, filled with garbage beyond L: must be ignored.
    cap = mx.concatenate([ckv, mx.full((2, 26, DC + DR), 7.0).astype(mx.float16)], axis=1)
    lat = mla_latent_attention_mma(qa, cap, DC, 1 / np.sqrt(DN + DR), L=70)
    lat_ref = mla_latent_attention(qa, ckv, DC, 1 / np.sqrt(DN + DR))
    assert np.abs(np.asarray(lat.astype(mx.float32)) - np.asarray(lat_ref.astype(mx.float32))).max() <= 2e-3


@pytest.mark.parametrize("S", [1, 2, 5, 64])
def test_mma_split_counts(S):
    H = 16
    W_UK, W_UV = weights(H, dtype=mx.float32)
    qn, qr, ckv = inputs(1, H, 999, mx.float32)
    qa = absorb_query(qn, qr, W_UK)
    lat = mla_latent_attention_mma(qa, ckv, DC, 0.07, n_splits=S)
    ref_lat = mla_latent_attention(qa, ckv, DC, 0.07, n_splits=1)
    assert np.abs(np.asarray(lat) - np.asarray(ref_lat)).max() <= 2e-5
