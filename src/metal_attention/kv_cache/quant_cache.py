"""Quantized KV caches (Milestone 5): contiguous and paged, quantize-on-append."""

from __future__ import annotations

import mlx.core as mx

from .paged import PagedKVCache
from .quant import QTensor, dequantize, quantize


class _QPool:
    """Codes + per-group scale/zero for one of K or V. Rows are addressed by a
    leading index tuple; the last axis is the row's bytes / groups."""

    def __init__(self, lead: tuple, D: int, bits: int, group_size: int):
        self.bits, self.group_size, self.D = bits, group_size, D
        self.data = mx.zeros((*lead, D * bits // 8), dtype=mx.uint8)
        self.scale = mx.zeros((*lead, D // group_size), dtype=mx.float16)
        self.zero = mx.zeros((*lead, D // group_size), dtype=mx.float16)

    def qtensor(self) -> QTensor:
        return QTensor(self.data, self.scale, self.zero, self.bits, self.group_size)


class QuantKVCache:
    """Contiguous quantized cache for B sequences of equal length, preallocated to ``capacity``.

    Layout per pool: (B, Hkv, capacity, D * bits / 8) codes and (B, Hkv, capacity, D / group) scales/zeros.
    """

    def __init__(self, batch: int, n_kv_heads: int, head_dim: int, capacity: int,
                 bits: int = 8, group_size: int = 32, v_bits: int | None = None):
        """``bits`` for keys; ``v_bits`` for values (default: same as keys)."""
        self.B, self.Hkv, self.D, self.cap = batch, n_kv_heads, head_dim, capacity
        self.bits, self.group_size = bits, group_size
        self.v_bits = bits if v_bits is None else v_bits
        lead = (batch, n_kv_heads, capacity)
        self.k = _QPool(lead, head_dim, bits, group_size)
        self.v = _QPool(lead, head_dim, self.v_bits, group_size)
        self.length = 0

    def append(self, k: mx.array, v: mx.array) -> None:
        """k, v: (B, Hkv, n, D) new tokens; quantized here, once (quantize-on-append)."""
        n = k.shape[2]
        assert self.length + n <= self.cap, "QuantKVCache: capacity exceeded"
        sl = slice(self.length, self.length + n)
        for pool, x in ((self.k, k), (self.v, v)):
            qt = quantize(x, pool.bits, self.group_size)
            pool.data[:, :, sl, :] = qt.data
            pool.scale[:, :, sl, :] = qt.scale
            pool.zero[:, :, sl, :] = qt.zero
        self.length += n

    def dequantized(self) -> tuple[mx.array, mx.array]:
        """(B, Hkv, L, D) float32 K and V exactly as the kernel will see them."""
        L = self.length
        def dq(p):
            return dequantize(QTensor(p.data[:, :, :L], p.scale[:, :, :L], p.zero[:, :, :L], p.bits, self.group_size))
        return dq(self.k), dq(self.v)

    def nbytes(self) -> int:
        return sum(a.nbytes for p in (self.k, self.v) for a in (p.data, p.scale, p.zero))


class QuantPagedKVCache(PagedKVCache):
    """PagedKVCache whose blocks hold int8/int4 codes + scales instead of fp16."""

    def __init__(self, num_blocks: int, block_size: int, n_kv_heads: int, head_dim: int,
                 bits: int = 8, group_size: int = 32):
        self.bits, self.group_size = bits, group_size
        super().__init__(num_blocks, block_size, n_kv_heads, head_dim, dtype=mx.float16)
        lead = (num_blocks, n_kv_heads, block_size)
        self.kq = _QPool(lead, head_dim, bits, group_size)
        self.vq = _QPool(lead, head_dim, bits, group_size)
        # The fp16 pools of the parent class are not used: free them.
        self.k_pool = self.v_pool = None

    def _write(self, block: int, slot: int, k: mx.array, v: mx.array) -> None:
        n = k.shape[1]
        for pool, x in ((self.kq, k), (self.vq, v)):
            qt = quantize(x, self.bits, self.group_size)
            pool.data[block, :, slot:slot + n, :] = qt.data
            pool.scale[block, :, slot:slot + n, :] = qt.scale
            pool.zero[block, :, slot:slot + n, :] = qt.zero

    def _copy_block(self, dst: int, src: int) -> None:
        for pool in (self.kq, self.vq):
            pool.data[dst] = pool.data[src]
            pool.scale[dst] = pool.scale[src]
            pool.zero[dst] = pool.zero[src]

    def gather(self, seq: int) -> tuple[mx.array, mx.array]:
        """Dequantized contiguous (Hkv, L, D) float32 K and V of one sequence."""
        s = self._seqs[seq]
        idx = mx.array(s.blocks, dtype=mx.int32)
        out = []
        for pool in (self.kq, self.vq):
            qt = QTensor(pool.data[idx], pool.scale[idx], pool.zero[idx], self.bits, self.group_size)
            x = dequantize(qt).transpose(1, 0, 2, 3).reshape(self.n_kv_heads, -1, self.head_dim)
            out.append(x[:, :s.length])
        return out[0], out[1]
