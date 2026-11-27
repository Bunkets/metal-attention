"""Milestone 5: quantized KV cache — speed, memory, accuracy.  Writes results/decode_quant.json.

1. speed: fp16 cache (our v6 kernel, and mx.fast SDPA) vs int8 / int4 caches with
   group sizes 32 and 128 (fused-dequant kernel), 3 shapes x L in LENGTHS, B = 1,
   hot GPU, 3 interleaved rounds. Reports time, speedup vs fp16 v6, the bytes the
   kernel really reads (codes + scales + zeros), and GB/s on those bytes.
2. memory: KV bytes per token per KV head for every format (D = 64 and 128).
3. accuracy (SYNTHETIC data, labelled as such): max / mean |out - out_fp16| of the
   attention output for each format, on (a) i.i.d. normal K, V and (b) K with a few
   "outlier channels" (8 of 128 dims scaled by 10), the pattern real LLM keys are
   reported to show. Also int4 applied to K only vs V only. Real-model numbers: M7.
Run:  uv run python -m bench.decode_quant
"""

from __future__ import annotations

import statistics

import mlx.core as mx
import numpy as np

from bench.attention_shapes import SHAPES, kv_bytes
from bench.harness import cool_down, gpu_heat, peak_read_gbps, require_ac_power, save_results, time_fn
from metal_attention.kv_cache import QuantKVCache, dequantize, quantize
from metal_attention.kv_cache.quant import bytes_per_token_per_head
from metal_attention.ops import attention as att
from metal_attention.ops.quant import quant_decode

LENGTHS = [1024, 4096, 16384, 32768]
FORMATS = [(8, 32), (8, 128), (4, 32), (4, 128)]
MIXED = [(8, 4, 32)]   # (key bits, value bits, group): the real-model sweet spot (kv_quant_quality.json)
ROUNDS = 5  # battery runs are noisier: more interleaved rounds
BATCH = 8


def speed(peak: float) -> list[dict]:
    rows = []
    for name, (Hq, Hkv, D) in SHAPES.items():
        for L in LENGTHS:
            q = mx.random.normal((1, Hq, D)).astype(mx.float16)
            k = mx.random.normal((1, Hkv, L, D)).astype(mx.float16)
            v = mx.random.normal((1, Hkv, L, D)).astype(mx.float16)
            caches = {}
            for bits, G in FORMATS:
                if G > D:
                    continue
                c = QuantKVCache(1, Hkv, D, capacity=L, bits=bits, group_size=G)
                c.append(k, v)
                mx.eval(c.k.data, c.k.scale, c.k.zero, c.v.data, c.v.scale, c.v.zero)
                caches[(bits, G)] = c
            mx.eval(q, k, v)
            S = att.choose_splits(L, Hkv)
            fns = {"fp16_v6": (lambda: att.decode_attention(q, k, v, variant="split_gqa_tg_vec", n_splits=S),
                               kv_bytes(Hkv, L, D, 2)),
                   "fp16_mlx_sdpa": (lambda: mx.fast.scaled_dot_product_attention(
                       q[:, :, None, :], k, v, scale=D ** -0.5), kv_bytes(Hkv, L, D, 2))}
            for (bits, G), c in caches.items():
                fns[f"int{bits}_g{G}"] = (lambda c=c: quant_decode(c, q, n_splits=S),
                                          2 * Hkv * L * bytes_per_token_per_head(D, bits, G))
            for kb, vb, G in MIXED:
                cm = QuantKVCache(1, Hkv, D, capacity=L, bits=kb, group_size=G, v_bits=vb)
                cm.append(k, v)
                mx.eval(cm.k.data, cm.v.data, cm.k.scale, cm.v.scale, cm.k.zero, cm.v.zero)
                fns[f"k{kb}v{vb}_g{G}"] = (lambda cm=cm: quant_decode(cm, q, n_splits=S),
                                           Hkv * L * (bytes_per_token_per_head(D, kb, G) + bytes_per_token_per_head(D, vb, G)))
            gpu_heat(1.0)
            per = {kk: [] for kk in fns}
            for _ in range(ROUNDS):
                for kk, (f, _) in fns.items():
                    per[kk].append(time_fn(f, warmup=2, iters=10, inner=BATCH, heat_s=0).median_s)
            base = statistics.median(per["fp16_v6"])
            for kk, ts in per.items():
                t = statistics.median(ts)
                nb = fns[kk][1]
                rows.append({"shape": name, "L": L, "format": kk, "median_s": t, "round_medians_s": ts,
                             "bytes_read": nb, "gbps_on_bytes_read": nb / t / 1e9,
                             "pct_of_peak_read": 100 * nb / t / 1e9 / peak, "speedup_vs_fp16_v6": base / t})
            print(f"{name:13s} L={L:6d}: " + " ".join(f"{r['format']}={r['speedup_vs_fp16_v6']:.2f}x"
                                                    for r in rows[-len(fns):]))
            del q, k, v, caches
        cool_down(3)
    return rows


def accuracy() -> dict:
    mx.random.seed(0)
    Hq, Hkv, D, L = 32, 8, 128, 4096
    out = {"setup": {"Hq": Hq, "Hkv": Hkv, "D": D, "L": L, "queries": 16,
                     "note": "SYNTHETIC data; fp16 cache output is the reference"}, "rows": []}
    q = mx.random.normal((16, Hq, D)).astype(mx.float16)
    base_k = mx.random.normal((1, Hkv, L, D))
    v = mx.random.normal((1, Hkv, L, D)).astype(mx.float16)
    outlier = mx.ones((D,)).at[mx.arange(0, D, D // 8)].multiply(10.0)
    datasets = {"iid_normal": base_k.astype(mx.float16),
                "k_outlier_channels": (base_k * outlier).astype(mx.float16)}

    def attn(kk, vv):
        return np.asarray(att.decode_attention(q, mx.broadcast_to(kk, (16, Hkv, L, D)),
                                               mx.broadcast_to(vv, (16, Hkv, L, D)),
                                               variant="split_gqa_tg_vec").astype(mx.float32))

    for dname, k in datasets.items():
        ref16 = attn(k, v)
        for bits, G in FORMATS:
            kq = dequantize(quantize(k, bits, G), mx.float16)
            vq = dequantize(quantize(v, bits, G), mx.float16)
            for which, (kk, vv) in {"both": (kq, vq), "k_only": (kq, v), "v_only": (k, vq)}.items():
                e = np.abs(attn(kk, vv) - ref16)
                out["rows"].append({"data": dname, "bits": bits, "group": G, "quantized": which,
                                    "max_abs_err": float(e.max()), "mean_abs_err": float(e.mean()),
                                    "output_rms": float(np.sqrt((ref16 ** 2).mean()))})
            print(dname, bits, G, {r["quantized"]: f"{r['max_abs_err']:.2e}" for r in out["rows"][-3:]})
    return out


def main() -> None:
    require_ac_power()
    cool_down(5)
    peak = peak_read_gbps()
    memory = [{"D": D, "format": fmt, "bytes_per_token_per_head_K_plus_V": 2 * bytes_per_token_per_head(D, b, G)}
              for D in (64, 128) for fmt, b, G in [("fp16", None, 32)] + [(f"int{b}_g{G}", b, G) for b, G in FORMATS]
              if G <= D]
    memory += [{"D": D, "format": f"k{kb}v{vb}_g{G}",
                "bytes_per_token_per_head_K_plus_V": bytes_per_token_per_head(D, kb, G) + bytes_per_token_per_head(D, vb, G)}
               for D in (64, 128) for kb, vb, G in MIXED]
    acc = accuracy()
    rows = speed(peak)
    save_results("decode_quant", {"peak_read_gbps_used": peak, "memory": memory, "accuracy": acc, "speed": rows})


if __name__ == "__main__":
    main()
