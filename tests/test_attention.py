"""Milestone 2: reference attention and the naive decode kernel."""

import math

import mlx.core as mx
import numpy as np
import pytest

from metal_attention import reference as ref
from metal_attention.ops import attention as att

DTYPES = [mx.float32, mx.float16, mx.bfloat16]
ATOL = {mx.float32: 2e-5, mx.float16: 2e-3, mx.bfloat16: 1.6e-2}


def make(B, Hq, Hkv, L, D, dtype, seed=0):
    mx.random.seed(seed)
    q = mx.random.normal((B, Hq, D)).astype(dtype)
    k = mx.random.normal((B, Hkv, L, D)).astype(dtype)
    v = mx.random.normal((B, Hkv, L, D)).astype(dtype)
    return q, k, v


# ----------------------------------------------------------------- reference
def test_reference_matches_mlx_sdpa_prefill_causal():
    q = mx.random.normal((2, 8, 9, 32))
    k = mx.random.normal((2, 2, 9, 32))
    v = mx.random.normal((2, 2, 9, 32))
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / math.sqrt(32), mask="causal")
    assert np.allclose(ref.attention(q, k, v, causal=True), np.asarray(want), atol=1e-5)


def test_reference_decode_is_last_row_of_causal_prefill():
    q = mx.random.normal((1, 4, 6, 16))
    k = mx.random.normal((1, 4, 6, 16))
    v = mx.random.normal((1, 4, 6, 16))
    full = ref.attention(q, k, v, causal=True)
    dec = ref.decode_attention(q[:, :, -1, :], k, v)
    assert np.allclose(full[:, :, -1, :], dec)


def test_reference_single_key_returns_value():
    q, k, v = make(1, 4, 2, 1, 8, mx.float32)
    assert np.allclose(ref.decode_attention(q, k, v), np.repeat(np.asarray(v), 2, axis=1)[:, :, 0, :])


def test_reference_gqa_equals_mha_with_repeated_kv():
    q, k, v = make(1, 8, 2, 20, 16, mx.float32)
    kr, vr = mx.repeat(k, 4, axis=1), mx.repeat(v, 4, axis=1)
    assert np.allclose(ref.decode_attention(q, k, v), ref.decode_attention(q, kr, vr))


# ----------------------------------------------------------------- naive kernel (spec sweep)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("L", [1, 7, 128, 1000, 4096])
@pytest.mark.parametrize("group", [1, 4, 8])
@pytest.mark.parametrize("D", [64, 128])
def test_decode_naive_sweep(D, group, L, dtype):
    Hkv = 2
    q, k, v = make(1, Hkv * group, Hkv, L, D, dtype, seed=L + D + group)
    got = np.asarray(att.decode_attention_naive(q, k, v).astype(mx.float32))
    want = ref.decode_attention(q, k, v)
    assert np.abs(got - want).max() <= ATOL[dtype], np.abs(got - want).max()


@pytest.mark.parametrize("dtype", DTYPES)
def test_decode_naive_matches_mlx_sdpa(dtype):
    q, k, v = make(2, 32, 8, 777, 128, dtype)
    ours = att.decode_attention_naive(q, k, v)
    theirs = mx.fast.scaled_dot_product_attention(q[:, :, None, :], k, v, scale=1 / math.sqrt(128))[:, :, 0, :]
    diff = np.abs(np.asarray(ours.astype(mx.float32)) - np.asarray(theirs.astype(mx.float32))).max()
    assert diff <= 2 * ATOL[dtype]


def test_decode_naive_batch_and_4d_query():
    q, k, v = make(3, 8, 8, 50, 64, mx.float32)
    out4 = att.decode_attention_naive(q[:, :, None, :], k, v)
    assert out4.shape == (3, 8, 1, 64)
    assert np.allclose(np.asarray(out4[:, :, 0, :]), ref.decode_attention(q, k, v), atol=2e-5)


def test_decode_naive_custom_scale_and_large_logits():
    # Large scale -> huge logits: stability depends on max subtraction.
    q, k, v = make(1, 4, 4, 300, 64, mx.float32)
    got = np.asarray(att.decode_attention_naive(q, k, v, scale=50.0))
    assert np.isfinite(got).all()
    assert np.allclose(got, ref.decode_attention(q, k, v, scale=50.0), atol=1e-4)


@pytest.mark.parametrize("tg", [32, 128, 1024])
def test_decode_naive_threadgroup_sizes(tg):
    q, k, v = make(1, 8, 2, 513, 128, mx.float16)
    got = np.asarray(att.decode_attention_naive(q, k, v, threadgroup=tg).astype(mx.float32))
    assert np.abs(got - ref.decode_attention(q, k, v)).max() <= ATOL[mx.float16]


def test_decode_rejects_bad_shapes():
    q, k, v = make(1, 6, 4, 10, 64, mx.float32)  # 6 % 4 != 0
    with pytest.raises(AssertionError):
        att.decode_attention_naive(q, k, v)
