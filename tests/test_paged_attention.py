"""Milestone 4: paged decode attention == contiguous decode attention."""

import mlx.core as mx
import numpy as np
import pytest

from metal_attention import reference as ref
from metal_attention.kv_cache import PagedKVCache
from metal_attention.ops import attention as att
from metal_attention.ops.paged import paged_decode, paged_decode_attention

ATOL = {mx.float32: 2e-5, mx.float16: 2e-3, mx.bfloat16: 1.6e-2}


def filled_cache(lengths, Hkv=2, D=128, bs=16, dtype=mx.float16, seed=0, num_blocks=None):
    mx.random.seed(seed)
    nb = num_blocks or sum(-(-n // bs) for n in lengths) + 4
    c = PagedKVCache(nb, bs, Hkv, D, dtype)
    seqs = []
    for n in lengths:
        s = c.new_sequence()
        c.append(s, mx.random.normal((Hkv, n, D)), mx.random.normal((Hkv, n, D)))
        seqs.append(s)
    return c, seqs


@pytest.mark.parametrize("bs", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("S", [1, 2, 4])
def test_bitwise_identical_to_contiguous_when_splits_align(bs, S):
    # L = 1024 with S splits gives chunk = 1024 / S, a multiple of every block
    # size here, so both kernels visit keys in the same order: identical bits.
    L, Hq, Hkv, D = 1024, 12, 2, 128
    c, (s,) = filled_cache([L], Hkv, D, bs)
    q = mx.random.normal((1, Hq, D)).astype(mx.float16)
    k, v = c.gather(s)
    contiguous = att.decode_attention(q, k[None], v[None], variant="split_gqa_tg_vec", n_splits=S)
    paged = paged_decode(c, [s], q, n_splits=S)
    assert np.array_equal(np.asarray(contiguous), np.asarray(paged))


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("lengths", [[1], [7], [16], [17], [1000], [1, 2, 3], [5, 300, 4096, 33]])
@pytest.mark.parametrize("group", [1, 4, 6, 8])
def test_variable_lengths_vs_reference(lengths, dtype, group):
    Hkv, D = 2, 64
    c, seqs = filled_cache(lengths, Hkv, D, 16, dtype, seed=len(lengths) + group)
    q = mx.random.normal((len(seqs), Hkv * group, D)).astype(dtype)
    out = np.asarray(paged_decode(c, seqs, q).astype(mx.float32))
    for i, s in enumerate(seqs):
        k, v = c.gather(s)
        want = ref.decode_attention(q[i:i + 1], k[None], v[None])[0]
        assert np.abs(out[i] - want).max() <= ATOL[dtype]


def test_many_sequences():
    lengths = [int(x) for x in np.random.default_rng(0).integers(1, 400, size=24)]
    c, seqs = filled_cache(lengths, 2, 128, 16)
    q = mx.random.normal((24, 8, 128)).astype(mx.float16)
    out = np.asarray(paged_decode(c, seqs, q).astype(mx.float32))
    for i, s in enumerate(seqs):
        k, v = c.gather(s)
        assert np.abs(out[i] - ref.decode_attention(q[i:i + 1], k[None], v[None])[0]).max() <= ATOL[mx.float16]


def test_forked_sequences_attend_to_their_own_tokens():
    c = PagedKVCache(64, 16, 2, 64, mx.float32)
    root = c.new_sequence()
    c.append(root, mx.random.normal((2, 40, 64)), mx.random.normal((2, 40, 64)))
    a, b = c.fork(root), c.fork(root)
    c.append(a, mx.random.normal((2, 5, 64)), mx.random.normal((2, 5, 64)))     # COW of block 2
    c.append(b, mx.random.normal((2, 30, 64)), mx.random.normal((2, 30, 64)))
    seqs = [root, a, b]
    q = mx.random.normal((3, 8, 64))
    out = np.asarray(paged_decode(c, seqs, q))
    for i, s in enumerate(seqs):
        k, v = c.gather(s)
        assert np.abs(out[i] - ref.decode_attention(q[i:i + 1], k[None], v[None])[0]).max() <= 2e-5
    assert c.block_ids(a)[:2] == c.block_ids(root)[:2] == c.block_ids(b)[:2]   # prefix blocks shared


def test_scattered_blocks():
    # Allocate, free, re-allocate so a sequence's blocks are not in order in the pool.
    c = PagedKVCache(32, 8, 2, 64, mx.float32)
    tmp = [c.new_sequence() for _ in range(4)]
    for t in tmp:
        c.append(t, mx.random.normal((2, 8, 64)), mx.random.normal((2, 8, 64)))
    c.free_sequence(tmp[1])
    c.free_sequence(tmp[3])
    s = c.new_sequence()
    c.append(s, mx.random.normal((2, 20, 64)), mx.random.normal((2, 20, 64)))
    assert c.block_ids(s) != sorted(c.block_ids(s)) or len(set(c.block_ids(s))) == 3
    q = mx.random.normal((1, 4, 64))
    k, v = c.gather(s)
    assert np.abs(np.asarray(paged_decode(c, [s], q))[0] - ref.decode_attention(q, k[None], v[None])[0]).max() <= 2e-5


def test_4d_query_and_explicit_arguments():
    c, seqs = filled_cache([50, 70], 2, 64, 16, mx.float32)
    table, lengths = c.block_table(seqs)
    q = mx.random.normal((2, 4, 1, 64))
    out = paged_decode_attention(q, c.k_pool, c.v_pool, table, lengths, max_len=70)
    assert out.shape == (2, 4, 1, 64)
