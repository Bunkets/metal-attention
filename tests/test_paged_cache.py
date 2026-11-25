"""Milestone 4: PagedKVCache bookkeeping (block allocation, fork, copy-on-write)."""

import mlx.core as mx
import numpy as np
import pytest

from metal_attention.kv_cache import PagedKVCache

H, D = 2, 8


def tok(n, seed):
    mx.random.seed(seed)
    return mx.random.normal((H, n, D)).astype(mx.float16), mx.random.normal((H, n, D)).astype(mx.float16)


def same(a, b):
    return np.array_equal(np.asarray(a.astype(mx.float32)), np.asarray(b.astype(mx.float32)))


@pytest.mark.parametrize("n", [1, 3, 4, 5, 15, 16, 17])  # around multiples of block_size = 4
def test_append_and_gather_roundtrip(n):
    c = PagedKVCache(num_blocks=8, block_size=4, n_kv_heads=H, head_dim=D)
    s = c.new_sequence()
    k, v = tok(n, n)
    c.append(s, k, v)
    gk, gv = c.gather(s)
    assert c.length(s) == n and same(gk, k) and same(gv, v)
    assert len(c.block_ids(s)) == -(-n // 4)
    assert c.num_free_blocks == 8 - len(c.block_ids(s))


def test_token_by_token_equals_bulk():
    c = PagedKVCache(16, 4, H, D)
    a, b = c.new_sequence(), c.new_sequence()
    k, v = tok(11, 1)
    c.append(a, k, v)
    for i in range(11):
        c.append(b, k[:, i, :], v[:, i, :])
    assert same(c.gather(a)[0], c.gather(b)[0]) and same(c.gather(a)[1], c.gather(b)[1])


def test_interleaved_sequences_do_not_mix():
    c = PagedKVCache(16, 4, H, D)
    seqs = [c.new_sequence() for _ in range(3)]
    data = {s: tok(9, s) for s in seqs}
    for i in range(9):
        for s in seqs:
            c.append(s, data[s][0][:, i, :], data[s][1][:, i, :])
    for s in seqs:
        assert same(c.gather(s)[0], data[s][0])


def test_fork_shares_blocks_and_cow_on_partial_block():
    c = PagedKVCache(16, 4, H, D)
    p = c.new_sequence()
    k, v = tok(6, 0)  # blocks: [full(4), partial(2)]
    c.append(p, k, v)
    ch = c.fork(p)
    assert c.block_ids(ch) == c.block_ids(p)
    assert all(c.ref_count(b) == 2 for b in c.block_ids(p))
    free_before = c.num_free_blocks
    k2, v2 = tok(1, 99)
    c.append(ch, k2, v2)  # writes into the shared partial block -> copy-on-write
    assert c.block_ids(ch)[0] == c.block_ids(p)[0]          # full block still shared
    assert c.block_ids(ch)[1] != c.block_ids(p)[1]          # partial block copied
    assert c.num_free_blocks == free_before - 1
    assert same(c.gather(p)[0], k)                           # parent unchanged
    assert same(c.gather(ch)[0], mx.concatenate([k, k2], axis=1))


def test_fork_at_block_boundary_needs_no_copy():
    c = PagedKVCache(16, 4, H, D)
    p = c.new_sequence()
    c.append(p, *tok(8, 0))
    ch = c.fork(p)
    free_before = c.num_free_blocks
    c.append(ch, *tok(1, 1))  # starts a fresh block: nothing shared is written
    assert c.num_free_blocks == free_before - 1
    assert c.block_ids(ch)[:2] == c.block_ids(p)


def test_free_returns_blocks_only_when_unshared():
    c = PagedKVCache(8, 4, H, D)
    p = c.new_sequence()
    c.append(p, *tok(8, 0))
    ch = c.fork(p)
    c.free_sequence(p)
    assert c.num_free_blocks == 6            # child still holds both blocks
    c.free_sequence(ch)
    assert c.num_free_blocks == 8


def test_out_of_blocks():
    c = PagedKVCache(2, 4, H, D)
    s = c.new_sequence()
    c.append(s, *tok(8, 0))
    with pytest.raises(MemoryError):
        c.append(s, *tok(1, 1))


def test_block_table_padding_and_lengths():
    c = PagedKVCache(16, 4, H, D)
    a, b = c.new_sequence(), c.new_sequence()
    c.append(a, *tok(9, 0))
    c.append(b, *tok(2, 1))
    table, lengths = c.block_table([a, b])
    assert table.shape == (2, 3) and table.dtype == mx.int32
    assert lengths.tolist() == [9, 2]
    assert table[0].tolist() == c.block_ids(a)
    assert table[1, :1].tolist() == c.block_ids(b)


def test_many_sequences_fork_tree():
    c = PagedKVCache(64, 4, H, D)
    root = c.new_sequence()
    prefix_k, prefix_v = tok(10, 0)
    c.append(root, prefix_k, prefix_v)
    kids = [c.fork(root) for _ in range(5)]
    for i, kid in enumerate(kids):
        c.append(kid, *tok(3 + i, 10 + i))
    for i, kid in enumerate(kids):
        gk, _ = c.gather(kid)
        assert same(gk[:, :10], prefix_k)
        assert same(gk[:, 10:], tok(3 + i, 10 + i)[0])
    assert same(c.gather(root)[0], prefix_k)
