"""Milestone 3 diagnostic experiments (the evidence behind the optimization log).

Writes results/decode_experiments.json with three experiments, all fp16, B = 1,
D = 128, Hkv = 2, L = 32768 (Qwen2.5-1.5B's KV shape), hot-GPU protocol:

1. group_cliff: v3 (split_gqa, all GROUP heads in one threadgroup) for GROUP
   1..8 at a fixed KV cache, 64 splits. Time per head should FALL as GROUP
   grows (the same K/V serves more heads) — unless something else limits it.
2. splits_sweep: v2 (split, one head per threadgroup) and v5 (split_gqa_tg)
   vs the number of splits. Tests whether more parallelism helps.
3. kernel_split: v2 and v3's two kernels timed separately (partial vs merge)
   to locate where time goes as splits increase.
Run:  uv run python -m bench.decode_experiments
"""

from __future__ import annotations

import math

import mlx.core as mx

from bench.attention_shapes import kv_bytes
from bench.harness import cool_down, gpu_heat, require_ac_power, save_results, time_fn, timing_dict
from metal_attention.ops import attention as att

Hkv, D, L = 2, 128, 32768
SPLITS = [1, 2, 4, 8, 16, 32, 64, 128]


def main() -> None:
    require_ac_power()
    cool_down(5)
    k = mx.random.normal((1, Hkv, L, D)).astype(mx.float16)
    v = mx.random.normal((1, Hkv, L, D)).astype(mx.float16)
    mx.eval(k, v)
    nbytes = kv_bytes(Hkv, L, D, 2)

    cliff = []
    for G in range(1, 9):
        q = mx.random.normal((1, Hkv * G, 1, D)).astype(mx.float16)
        mx.eval(q)
        gpu_heat(0.5)
        for vn in ("split_gqa", "split_gqa_tg_vec"):
            t = time_fn(lambda: att.decode_attention(q, k, v, variant=vn, n_splits=64), warmup=3, iters=15,
                        inner=8, heat_s=0)
            cliff.append({"variant": vn, "group": G, "Hq": Hkv * G, **timing_dict(t),
                          "us_per_query_head": t.median_s * 1e6 / (Hkv * G),
                          "gbps_compulsory": nbytes / t.median_s / 1e9})
        print("group", G, [f"{c['variant']}={c['median_s']*1e6:.0f}us" for c in cliff[-2:]])

    sweep = []
    q = mx.random.normal((1, 12, 1, D)).astype(mx.float16)
    mx.eval(q)
    for vn in ("split", "split_gqa", "split_gqa_tg_vec"):
        gpu_heat(0.5)
        for S in SPLITS:
            t = time_fn(lambda: att.decode_attention(q, k, v, variant=vn, n_splits=S), warmup=3, iters=15,
                        inner=8, heat_s=0)
            sweep.append({"variant": vn, "n_splits": S, **timing_dict(t), "gbps_compulsory": nbytes / t.median_s / 1e9})
        print(vn, [f"S{r['n_splits']}={r['gbps_compulsory']:.0f}" for r in sweep[-len(SPLITS):]])

    parts = []
    qq = q.reshape(1, 12, D)
    scale = 1 / math.sqrt(D)
    for vn, kern, units in (("split", att._split, 12), ("split_gqa", att._split_gqa, Hkv)):
        tmpl = [("T", mx.float16), ("D", D), ("GROUP", 6)] + ([("HPT", 6)] if vn == "split_gqa" else [])
        for S in (2, 8, 32, 128):
            chunk = -(-L // S)
            f1 = lambda: kern(inputs=[qq, k, v, 12, L, chunk, scale], template=tmpl,
                              grid=(units * 256, S, 1), threadgroup=(256, 1, 1),
                              output_shapes=[(12, S), (12, S), (12, S, D)], output_dtypes=[mx.float32] * 3)
            pm, pz, pa = f1()
            mx.eval(pm, pz, pa)
            f2 = lambda: att._merge(inputs=[pm, pz, pa, S], template=[("T", mx.float16), ("D", D)],
                                    grid=(12 * 32, 1, 1), threadgroup=(32, 1, 1),
                                    output_shapes=[(12, D)], output_dtypes=[mx.float16])
            gpu_heat(0.3)
            t1 = time_fn(f1, warmup=3, iters=15, inner=8, heat_s=0)
            t2 = time_fn(f2, warmup=3, iters=15, inner=8, heat_s=0)
            parts.append({"variant": vn, "n_splits": S, "partial_us": t1.median_s * 1e6, "merge_us": t2.median_s * 1e6})
            print(parts[-1])

    save_results("decode_experiments", {"setup": {"Hkv": Hkv, "D": D, "L": L, "dtype": "float16", "kv_bytes": nbytes},
                                        "group_cliff": cliff, "splits_sweep": sweep, "kernel_split": parts})


if __name__ == "__main__":
    main()
