"""A paged KV cache: fixed-size blocks, a free list, per-sequence block tables.

Why paging? A contiguous cache must reserve memory for a sequence's MAXIMUM
length up front, or be copied whenever it grows. Serving many sequences of
unknown length that way wastes memory (internal fragmentation) and fragments
the free space (external fragmentation). Paging borrows the operating-system
trick: memory is a pool of equal-size BLOCKS (pages); a sequence owns a list
of block ids (its BLOCK TABLE, like a page table) and grows one block at a
time. The attention kernel translates "token l of sequence s" into
"block table[s][l // block_size], slot l % block_size".

Layout of the pools (one for K, one for V):
    pool[block, kv_head, slot, d]     shape (num_blocks, Hkv, block_size, D)
so one block holds `block_size` consecutive tokens of every KV head, and the
D-vector of one (head, token) is contiguous: the kernel's coalesced row read.

Sharing: fork() makes a child sequence that shares ALL of the parent's blocks
(reference counts go up), e.g. several completions of one prompt. Appending
to a sequence whose last block is shared first COPIES that block
(copy-on-write), so the other owners never see the new tokens. Full shared
blocks are never written again, so they stay shared forever.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx


@dataclass
class _Seq:
    blocks: list[int] = field(default_factory=list)
    length: int = 0


class PagedKVCache:
    def __init__(self, num_blocks: int, block_size: int, n_kv_heads: int, head_dim: int,
                 dtype=mx.float16):
        assert num_blocks > 0 and block_size > 0
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        shape = (num_blocks, n_kv_heads, block_size, head_dim)
        self.k_pool = mx.zeros(shape, dtype=dtype)
        self.v_pool = mx.zeros(shape, dtype=dtype)
        # LIFO free list: the most recently freed block is reused first (it is
        # the most likely to still be in a cache).
        self._free: list[int] = list(range(num_blocks - 1, -1, -1))
        self._ref = [0] * num_blocks
        self._seqs: dict[int, _Seq] = {}
        self._next_id = 0

    # ------------------------------------------------------------ bookkeeping
    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    def length(self, seq: int) -> int:
        return self._seqs[seq].length

    def block_ids(self, seq: int) -> list[int]:
        return list(self._seqs[seq].blocks)

    def ref_count(self, block: int) -> int:
        return self._ref[block]

    def _alloc(self) -> int:
        if not self._free:
            raise MemoryError("PagedKVCache: out of blocks")
        b = self._free.pop()
        assert self._ref[b] == 0
        self._ref[b] = 1
        return b

    def _release(self, b: int) -> None:
        assert self._ref[b] > 0
        self._ref[b] -= 1
        if self._ref[b] == 0:
            self._free.append(b)

    # ------------------------------------------------------------ sequences
    def new_sequence(self) -> int:
        sid = self._next_id
        self._next_id += 1
        self._seqs[sid] = _Seq()
        return sid

    def free_sequence(self, seq: int) -> None:
        for b in self._seqs.pop(seq).blocks:
            self._release(b)

    def fork(self, seq: int) -> int:
        """New sequence sharing all of ``seq``'s tokens (no copying yet)."""
        parent = self._seqs[seq]
        child = self.new_sequence()
        self._seqs[child] = _Seq(blocks=list(parent.blocks), length=parent.length)
        for b in parent.blocks:
            self._ref[b] += 1
        return child

    def append(self, seq: int, k: mx.array, v: mx.array) -> None:
        """Append tokens: k, v of shape (Hkv, n, D) (or (Hkv, D) for one token)."""
        if k.ndim == 2:
            k, v = k[:, None, :], v[:, None, :]
        assert k.shape == v.shape and k.shape[0] == self.n_kv_heads and k.shape[2] == self.head_dim
        s = self._seqs[seq]
        n, done = k.shape[1], 0
        while done < n:
            slot = s.length % self.block_size
            if slot == 0:
                s.blocks.append(self._alloc())          # previous block is full
            elif self._ref[s.blocks[-1]] > 1:
                self._copy_on_write(s)                   # partially filled and shared
            take = min(self.block_size - slot, n - done)
            self._write(s.blocks[-1], slot, k[:, done:done + take, :], v[:, done:done + take, :])
            s.length += take
            done += take

    # Storage hooks: subclasses with a different pool format (e.g. quantized,
    # Milestone 5) override these two; all bookkeeping above is shared.
    def _write(self, block: int, slot: int, k: mx.array, v: mx.array) -> None:
        n = k.shape[1]
        k, v = k.astype(self.dtype), v.astype(self.dtype)
        self.k_pool[block, :, slot:slot + n, :] = k
        self.v_pool[block, :, slot:slot + n, :] = v

    def _copy_block(self, dst: int, src: int) -> None:
        self.k_pool[dst] = self.k_pool[src]
        self.v_pool[dst] = self.v_pool[src]

    def _copy_on_write(self, s: _Seq) -> None:
        old = s.blocks[-1]
        new = self._alloc()
        self._copy_block(new, old)
        self._release(old)
        s.blocks[-1] = new

    # ------------------------------------------------------------ kernel inputs
    def block_table(self, seqs: list[int]) -> tuple[mx.array, mx.array]:
        """(len(seqs), max_blocks) int32 block table (padded with 0) and int32 lengths."""
        mb = max(1, max(len(self._seqs[s].blocks) for s in seqs))
        rows = [self._seqs[s].blocks + [0] * (mb - len(self._seqs[s].blocks)) for s in seqs]
        return mx.array(rows, dtype=mx.int32), mx.array([self._seqs[s].length for s in seqs], dtype=mx.int32)

    def gather(self, seq: int) -> tuple[mx.array, mx.array]:
        """Contiguous (Hkv, L, D) copies of one sequence's K and V (for tests/reference)."""
        s = self._seqs[seq]
        if s.length == 0:
            z = mx.zeros((self.n_kv_heads, 0, self.head_dim), dtype=self.dtype)
            return z, z
        idx = mx.array(s.blocks, dtype=mx.int32)
        k = self.k_pool[idx].transpose(1, 0, 2, 3).reshape(self.n_kv_heads, -1, self.head_dim)
        v = self.v_pool[idx].transpose(1, 0, 2, 3).reshape(self.n_kv_heads, -1, self.head_dim)
        return k[:, :s.length], v[:, :s.length]
