"""Milestone 3: optimized decode-attention variants vs the fp64 reference."""

import math

import mlx.core as mx
import numpy as np
import pytest

from metal_attention import reference as ref
from metal_attention.ops import attention as att

DTYPES = [mx.float32, mx.float16, mx.bfloat16]
ATOL = {mx.float32: 2e-5, mx.float16: 2e-3, mx.bfloat16: 1.6e-2}
FAST = [v for v in att.DECODE_VARIANTS if v != "naive"]


def make(B, Hq, Hkv, L, D, dtype, seed=0):
    mx.random.seed(seed)
    return (mx.random.normal((B, Hq, D)).astype(dtype),
            mx.random.normal((B, Hkv, L, D)).astype(dtype),
            mx.random.normal((B, Hkv, L, D)).astype(dtype))


def err(out, q, k, v, **kw):
    return np.abs(np.asarray(out.astype(mx.float32)) - ref.decode_attention(q, k, v, **kw)).max()


@pytest.mark.parametrize("variant", FAST)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("L", [1, 7, 128, 1000, 4096])
@pytest.mark.parametrize("group", [1, 4, 8])
@pytest.mark.parametrize("D", [64, 128])
def test_variants_spec_sweep(variant, D, group, L, dtype):
    q, k, v = make(1, 2 * group, 2, L, D, dtype, seed=L + D + group)
    assert err(att.decode_attention(q, k, v, variant=variant), q, k, v) <= ATOL[dtype]


@pytest.mark.parametrize("variant", FAST)
@pytest.mark.parametrize("group", [2, 3, 5, 6, 7])  # odd groups: uneven head chunks
def test_variants_odd_group_sizes(variant, group):
    q, k, v = make(2, 2 * group, 2, 333, 128, mx.float32)
    assert err(att.decode_attention(q, k, v, variant=variant), q, k, v) <= 2e-5


@pytest.mark.parametrize("variant", ["split", "split_gqa", "split_gqa_hc", "split_gqa_tg", "split_gqa_tg_vec"])
@pytest.mark.parametrize("S", [1, 2, 3, 17, 64])
def test_split_counts_incl_uneven_and_more_than_needed(variant, S):
    q, k, v = make(1, 8, 2, 100, 64, mx.float32)
    assert err(att.decode_attention(q, k, v, variant=variant, n_splits=S), q, k, v) <= 2e-5


@pytest.mark.parametrize("variant", FAST)
@pytest.mark.parametrize("tg", [64, 128, 256])
def test_threadgroup_sizes(variant, tg):
    q, k, v = make(1, 12, 2, 777, 128, mx.float16)
    assert err(att.decode_attention(q, k, v, variant=variant, threadgroup=tg), q, k, v) <= ATOL[mx.float16]


@pytest.mark.parametrize("variant", FAST)
def test_large_logits_stay_finite(variant):
    q, k, v = make(1, 8, 2, 500, 64, mx.float32)
    out = att.decode_attention(q, k, v, variant=variant, scale=40.0)
    assert np.isfinite(np.asarray(out)).all()
    assert err(out, q, k, v, scale=40.0) <= 1e-4


@pytest.mark.parametrize("variant", FAST)
def test_matches_mlx_sdpa_model_shape(variant):
    q, k, v = make(1, 32, 8, 2048, 128, mx.float16)
    ours = att.decode_attention(q, k, v, variant=variant)
    theirs = mx.fast.scaled_dot_product_attention(q[:, :, None, :], k, v, scale=1 / math.sqrt(128))[:, :, 0, :]
    d = np.abs(np.asarray(ours.astype(mx.float32)) - np.asarray(theirs.astype(mx.float32))).max()
    assert d <= 2 * ATOL[mx.float16]


def test_choose_splits_bounds():
    assert att.choose_splits(1, 8) == 1
    assert att.choose_splits(100_000, 1) == 128          # capped by the threadgroup target
    assert att.choose_splits(1024, 1, min_chunk=256) == 4  # capped by min chunk length
    assert att.choose_splits(10**6, 1000) == 1


def test_unknown_variant():
    q, k, v = make(1, 4, 4, 8, 64, mx.float32)
    with pytest.raises(ValueError):
        att.decode_attention(q, k, v, variant="nope")


def test_head_dim_must_be_multiple_of_32():
    q, k, v = make(1, 4, 4, 8, 48, mx.float32)
    with pytest.raises(AssertionError):
        att.decode_attention(q, k, v, variant="online")


@pytest.mark.parametrize("L", [1, 2048, 2049, 5000])
def test_auto_dispatch(L):
    q, k, v = make(1, 12, 2, L, 128, mx.float16, seed=L)
    assert err(att.decode_attention(q, k, v), q, k, v) <= ATOL[mx.float16]
