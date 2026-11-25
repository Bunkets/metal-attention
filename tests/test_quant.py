"""Milestone 5: group-wise int8/int4 KV quantization and fused-dequant decode attention."""

import mlx.core as mx
import numpy as np
import pytest

from metal_attention import reference as ref
from metal_attention.kv_cache import QuantKVCache, QuantPagedKVCache, dequantize, quantize
from metal_attention.kv_cache.quant import bytes_per_token_per_head
from metal_attention.ops.quant import quant_decode, quant_paged_decode

# Kernel vs fp64 attention on the DEQUANTIZED cache: only fp16-output rounding remains.
KERNEL_ATOL = 2e-3


# ----------------------------------------------------------------- quantize / dequantize
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("G", [32, 64, 128])
def test_roundtrip_error_within_half_step(bits, G):
    x = mx.random.normal((3, 7, 128)) * 3
    qt = quantize(x, bits, G)
    err = np.abs(np.asarray(dequantize(qt)) - np.asarray(x)).reshape(3, 7, 128 // G, G)
    step = np.asarray(qt.scale.astype(mx.float32))[..., None]
    # half a step, plus slack for float16 rounding of scale and zero
    assert (err <= 0.5 * step * 1.01 + 1e-3).all()


def test_shapes_and_dtypes():
    qt = quantize(mx.zeros((2, 5, 64)), 4, 32)
    assert qt.data.shape == (2, 5, 32) and qt.data.dtype == mx.uint8
    assert qt.scale.shape == (2, 5, 2) and qt.scale.dtype == mx.float16
    assert quantize(mx.zeros((2, 5, 64)), 8, 32).data.shape == (2, 5, 64)


def test_int4_nibble_order():
    # group = [0, 1, ..., 15, 0, 1, ...]: min 0, max 15, scale 1 -> code == value
    x = mx.array([[float(i % 16) for i in range(32)]])
    qt = quantize(x, 4, 32)
    b = np.asarray(qt.data)[0]
    assert b[0] == (0 | (1 << 4)) and b[1] == (2 | (3 << 4))   # element 2i low, 2i+1 high
    assert np.array_equal(np.asarray(dequantize(qt)), np.asarray(x))


def test_constant_group_is_exact():
    x = mx.full((1, 64), 3.25)
    for bits in (4, 8):
        assert np.allclose(np.asarray(dequantize(quantize(x, bits, 32))), 3.25)


def test_extremes_hit_end_codes():
    x = mx.random.normal((4, 128))
    c = np.asarray(quantize(x, 8, 32).data).reshape(4, 4, 32)
    assert (c.min(-1) == 0).all() and (c.max(-1) >= 254).all()   # fp16 scale rounding may cost one code


def test_bytes_per_token():
    assert bytes_per_token_per_head(128, None) == 256
    assert bytes_per_token_per_head(128, 8, 32) == 144
    assert bytes_per_token_per_head(128, 4, 32) == 80
    assert bytes_per_token_per_head(128, 4, 128) == 68


# ----------------------------------------------------------------- contiguous kernel
def _check_contig(B, Hq, Hkv, L, D, bits, G, dtype=mx.float16, chunks=(1,)):
    mx.random.seed(L + D + bits + G)
    c = QuantKVCache(B, Hkv, D, capacity=L + 5, bits=bits, group_size=G)
    k, v = mx.random.normal((B, Hkv, L, D)), mx.random.normal((B, Hkv, L, D))
    bounds = np.linspace(0, L, len(chunks) + 1).astype(int)
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            c.append(k[:, :, a:b], v[:, :, a:b])
    q = mx.random.normal((B, Hq, D)).astype(dtype)
    kd, vd = c.dequantized()
    got = np.asarray(quant_decode(c, q).astype(mx.float32))
    assert np.abs(got - ref.decode_attention(q, kd, vd)).max() <= KERNEL_ATOL


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("G", [32, 64, 128])
@pytest.mark.parametrize("L", [1, 7, 128, 1000, 4096])
@pytest.mark.parametrize("group", [1, 4, 6])
@pytest.mark.parametrize("D", [64, 128])
def test_kernel_matches_dequantized_reference(D, group, L, G, bits):
    if G > D:
        pytest.skip("group larger than head dim")
    _check_contig(1, 2 * group, 2, L, D, bits, G)


@pytest.mark.parametrize("bits", [8, 4])
def test_append_in_chunks_and_batch(bits):
    _check_contig(3, 8, 2, 777, 128, bits, 32, chunks=(1, 2, 3, 4))


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_query_dtypes(dtype):
    _check_contig(1, 8, 2, 300, 64, 8, 32, dtype=dtype)


def test_capacity_exceeded():
    c = QuantKVCache(1, 1, 64, capacity=4)
    with pytest.raises(AssertionError):
        c.append(mx.zeros((1, 1, 5, 64)), mx.zeros((1, 1, 5, 64)))


@pytest.mark.parametrize("bits,limit", [(8, 0.01), (4, 0.1)])
def test_accuracy_vs_unquantized(bits, limit):
    # End-to-end quantization error on random data stays small (sanity, not a spec).
    c = QuantKVCache(1, 2, 128, capacity=2048, bits=bits, group_size=32)
    k, v = mx.random.normal((1, 2, 2048, 128)), mx.random.normal((1, 2, 2048, 128))
    c.append(k, v)
    q = mx.random.normal((1, 8, 128)).astype(mx.float16)
    got = np.asarray(quant_decode(c, q).astype(mx.float32))
    assert np.abs(got - ref.decode_attention(q, k, v)).max() < limit


# ----------------------------------------------------------------- paged quantized
@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("bs", [8, 16, 64])
def test_paged_quant_matches_contiguous_quant(bits, bs):
    L = 513
    k, v = mx.random.normal((1, 2, L, 128)), mx.random.normal((1, 2, L, 128))
    c = QuantKVCache(1, 2, 128, capacity=L, bits=bits, group_size=32)
    c.append(k, v)
    pc = QuantPagedKVCache(-(-L // bs) + 2, bs, 2, 128, bits, 32)
    s = pc.new_sequence()
    pc.append(s, k[0], v[0])
    q = mx.random.normal((1, 12, 128)).astype(mx.float16)
    a = np.asarray(quant_decode(c, q).astype(mx.float32))
    b = np.asarray(quant_paged_decode(pc, [s], q).astype(mx.float32))
    assert np.abs(a - b).max() <= 1e-3


@pytest.mark.parametrize("bits", [8, 4])
def test_paged_quant_variable_lengths_and_fork(bits):
    pc = QuantPagedKVCache(80, 16, 2, 64, bits, 32)
    root = pc.new_sequence()
    pc.append(root, mx.random.normal((2, 40, 64)), mx.random.normal((2, 40, 64)))
    kid = pc.fork(root)
    pc.append(kid, mx.random.normal((2, 9, 64)), mx.random.normal((2, 9, 64)))   # copy-on-write path
    other = pc.new_sequence()
    pc.append(other, mx.random.normal((2, 3, 64)), mx.random.normal((2, 3, 64)))
    seqs = [root, kid, other]
    q = mx.random.normal((3, 8, 64)).astype(mx.float16)
    out = np.asarray(quant_paged_decode(pc, seqs, q).astype(mx.float32))
    for i, s in enumerate(seqs):
        kd, vd = pc.gather(s)
        assert np.abs(out[i] - ref.decode_attention(q[i:i + 1], kd[None], vd[None])[0]).max() <= KERNEL_ATOL
    assert pc.length(root) == 40 and pc.length(kid) == 49


@pytest.mark.parametrize("kb,vb", [(8, 4), (4, 8)])
def test_mixed_key_value_bits(kb, vb):
    c = QuantKVCache(1, 2, 128, capacity=600, bits=kb, group_size=32, v_bits=vb)
    k, v = mx.random.normal((1, 2, 600, 128)), mx.random.normal((1, 2, 600, 128))
    c.append(k, v)
    assert c.k.data.shape[-1] == 128 * kb // 8 and c.v.data.shape[-1] == 128 * vb // 8
    q = mx.random.normal((1, 8, 128)).astype(mx.float16)
    kd, vd = c.dequantized()
    got = np.asarray(quant_decode(c, q).astype(mx.float32))
    assert np.abs(got - ref.decode_attention(q, kd, vd)).max() <= KERNEL_ATOL
