"""Milestone 4: cost of paging, and what it buys.  Writes results/decode_paged.json.

1. overhead: one sequence of length L; paged kernel (block sizes 8..256) vs the
   contiguous v6 kernel with the SAME split count, fp16, hot GPU, 3 interleaved
   rounds. Overhead = paged time / contiguous time - 1.
2. mixed_batch: 8 sequences with lengths spread over [256, 8192]. A contiguous
   cache must pad every sequence to the longest (memory AND attention work for
   padding); the paged cache stores and reads only real tokens. Reports time
   and KV bytes allocated for both.
Run:  uv run python -m bench.decode_paged
"""

from __future__ import annotations

import statistics

import mlx.core as mx

from bench.attention_shapes import SHAPES, kv_bytes
from bench.harness import cool_down, gpu_heat, require_ac_power, save_results, time_fn
from metal_attention.kv_cache import PagedKVCache
from metal_attention.ops import attention as att
from metal_attention.ops.paged import paged_decode_attention

BLOCK_SIZES = [8, 16, 32, 64, 128, 256]
LENGTHS = [1024, 4096, 16384, 32768]
ROUNDS = 3
BATCH = 8



def contiguous_to_paged(k, v, bs):
    """Lay a (1, Hkv, L, D) cache out as blocks in REVERSED pool order (so the
    block table really is an indirection, not the identity)."""
    _, Hkv, L, D = k.shape
    nb = -(-L // bs)
    pad = nb * bs - L
    kp = mx.pad(k[0], [(0, 0), (0, pad), (0, 0)]).reshape(Hkv, nb, bs, D).transpose(1, 0, 2, 3)[::-1]
    vp = mx.pad(v[0], [(0, 0), (0, pad), (0, 0)]).reshape(Hkv, nb, bs, D).transpose(1, 0, 2, 3)[::-1]
    table = mx.array([list(range(nb - 1, -1, -1))], dtype=mx.int32)
    kp, vp = mx.contiguous(kp), mx.contiguous(vp)
    mx.eval(kp, vp, table)
    return kp, vp, table


def main() -> None:
    require_ac_power()
    cool_down(5)
    overhead = []
    for name, (Hq, Hkv, D) in SHAPES.items():
        for L in LENGTHS:
            q = mx.random.normal((1, Hq, D)).astype(mx.float16)
            k = mx.random.normal((1, Hkv, L, D)).astype(mx.float16)
            v = mx.random.normal((1, Hkv, L, D)).astype(mx.float16)
            mx.eval(q, k, v)
            S = att.choose_splits(L, Hkv)
            lengths = mx.array([L], dtype=mx.int32)
            layouts = {bs: contiguous_to_paged(k, v, bs) for bs in BLOCK_SIZES}
            fns = {"contiguous_v6": lambda: att.decode_attention(q, k, v, variant="split_gqa_tg_vec", n_splits=S)}
            for bs, (kp, vp, table) in layouts.items():
                fns[f"paged_bs{bs}"] = (lambda kp=kp, vp=vp, table=table:
                                        paged_decode_attention(q, kp, vp, table, lengths, L, n_splits=S))
            gpu_heat(1.0)
            per = {kk: [] for kk in fns}
            for _ in range(ROUNDS):
                for kk, f in fns.items():
                    per[kk].append(time_fn(f, warmup=2, iters=10, inner=BATCH, heat_s=0).median_s)
            base = statistics.median(per["contiguous_v6"])
            nbytes = kv_bytes(Hkv, L, D, 2)
            for kk, ts in per.items():
                t = statistics.median(ts)
                overhead.append({"shape": name, "L": L, "impl": kk,
                                 "block_size": int(kk[8:]) if kk.startswith("paged") else None,
                                 "n_splits": S, "median_s": t, "round_medians_s": ts,
                                 "gbps": nbytes / t / 1e9, "overhead_vs_contiguous": t / base - 1})
            print(f"{name:13s} L={L:6d}: " + " ".join(
                f"{r['impl'].replace('paged_', '')}={100 * r['overhead_vs_contiguous']:+.1f}%" for r in overhead[-len(fns):]))
            del q, k, v, layouts
        cool_down(3)

    # Mixed-length batch
    mixed = []
    lengths_list = [256, 512, 1024, 1500, 2048, 3000, 4096, 8192]
    for name, (Hq, Hkv, D) in SHAPES.items():
        B, Lmax, bs = len(lengths_list), max(lengths_list), 16
        mx.random.seed(0)
        c = PagedKVCache(sum(-(-n // bs) for n in lengths_list), bs, Hkv, D, mx.float16)
        seqs = []
        for n in lengths_list:
            s = c.new_sequence()
            c.append(s, mx.random.normal((Hkv, n, D)), mx.random.normal((Hkv, n, D)))
            seqs.append(s)
        table, lens = c.block_table(seqs)
        mx.eval(c.k_pool, c.v_pool, table, lens)
        q = mx.random.normal((B, Hq, D)).astype(mx.float16)
        kpad = mx.random.normal((B, Hkv, Lmax, D)).astype(mx.float16)   # contiguous, padded to Lmax
        vpad = mx.random.normal((B, Hkv, Lmax, D)).astype(mx.float16)
        mx.eval(q, kpad, vpad)
        fns = {"paged_bs16": lambda: paged_decode_attention(q, c.k_pool, c.v_pool, table, lens, Lmax),
               "contiguous_padded_v6": lambda: att.decode_attention(q, kpad, vpad, variant="split_gqa_tg_vec"),
               "contiguous_padded_mlx_sdpa": lambda: mx.fast.scaled_dot_product_attention(
                   q[:, :, None, :], kpad, vpad, scale=D ** -0.5)}
        gpu_heat(1.0)
        per = {kk: [] for kk in fns}
        for _ in range(ROUNDS):
            for kk, f in fns.items():
                per[kk].append(time_fn(f, warmup=2, iters=10, inner=4, heat_s=0).median_s)
        real = sum(kv_bytes(Hkv, n, D, 2) for n in lengths_list)
        for kk, ts in per.items():
            mixed.append({"shape": name, "impl": kk, "lengths": lengths_list, "median_s": statistics.median(ts),
                          "round_medians_s": ts, "real_kv_bytes": real,
                          "allocated_kv_bytes": (c.k_pool.nbytes + c.v_pool.nbytes) if kk.startswith("paged")
                          else kpad.nbytes + vpad.nbytes})
        print(name, {r["impl"]: f"{r['median_s'] * 1e6:.0f}us" for r in mixed[-3:]})
        del c, kpad, vpad
    save_results("decode_paged", {"block_sizes": BLOCK_SIZES, "overhead": overhead, "mixed_batch": mixed})


if __name__ == "__main__":
    main()
