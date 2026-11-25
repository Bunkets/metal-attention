"""Milestone 6: MLA decode vs MHA/GQA decode.  Writes results/decode_mla.json.

Shapes from the published Hugging Face configs (fetched 2026-11-25):
  deepseek-ai/DeepSeek-V2-Lite: 16 heads, kv_lora_rank 512, qk_rope_head_dim 64,
      qk_nope_head_dim 128, v_head_dim 128, 27 layers
  deepseek-ai/DeepSeek-V2:     128 heads, same dims, 60 layers
For each, at L in LENGTHS, B = 1, fp16, hot GPU, 3 interleaved rounds:
  mla_staged / mla_mma   — latent attention kernels only (ours)
  mla_full_mma           — + query absorption and the W_UV projection (MLX matmuls)
  mha_v6 / mha_sdpa      — the SAME head count as MHA with D = 128 (K and V per head)
  gqa8_v6                — GQA with H/8 KV heads, D = 128 (a common non-MLA alternative)
Also KV-cache bytes per token per layer for MLA (latent + RoPE key), MHA as the
model would need without MLA (16 x (192 key + 128 value)), and the benchmark MHA/GQA.
Run:  uv run python -m bench.decode_mla
"""

from __future__ import annotations

import math
import statistics

import mlx.core as mx

from bench.harness import cool_down, gpu_heat, require_ac_power, save_results, time_fn
from metal_attention.ops import attention as att
from metal_attention.ops.mla import absorb_query, mla_decode, mla_latent_attention, mla_latent_attention_mma

MODELS = {
    "deepseek-v2-lite": {"H": 16, "d_c": 512, "d_r": 64, "d_n": 128, "d_v": 128, "layers": 27,
                         "source": "https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/raw/main/config.json"},
    "deepseek-v2": {"H": 128, "d_c": 512, "d_r": 64, "d_n": 128, "d_v": 128, "layers": 60,
                    "source": "https://huggingface.co/deepseek-ai/DeepSeek-V2/raw/main/config.json"},
}
LENGTHS = [1024, 4096, 16384, 32768]
ROUNDS = 3


def main() -> None:
    require_ac_power()
    cool_down(5)
    rows, memory = [], []
    for name, m in MODELS.items():
        H, dc, dr, dn, dv = m["H"], m["d_c"], m["d_r"], m["d_n"], m["d_v"]
        memory.append({"model": name,
                       "mla_bytes_per_token_per_layer": (dc + dr) * 2,
                       "mha_without_mla_bytes_per_token_per_layer": H * ((dn + dr) + dv) * 2,
                       "bench_mha_d128_bytes_per_token_per_layer": 2 * H * 128 * 2,
                       "bench_gqa8_d128_bytes_per_token_per_layer": 2 * (H // 8) * 128 * 2})
        for L in LENGTHS:
            if H == 128 and L > 16384:
                continue  # MHA comparison cache would be 2 GiB+: beyond our memory budget
            mx.random.seed(0)
            qn = mx.random.normal((1, H, dn)).astype(mx.float16)
            qr = mx.random.normal((1, H, dr)).astype(mx.float16)
            ckv = mx.random.normal((1, L, dc + dr)).astype(mx.float16)
            W_UK = (mx.random.normal((H, dn, dc)) / math.sqrt(dc)).astype(mx.float16)
            W_UV = (mx.random.normal((H, dv, dc)) / math.sqrt(dc)).astype(mx.float16)
            qa = absorb_query(qn, qr, W_UK)
            scale = 1 / math.sqrt(dn + dr)
            q128 = mx.random.normal((1, H, 1, 128)).astype(mx.float16)
            kmha = mx.random.normal((1, H, L, 128)).astype(mx.float16)
            vmha = mx.random.normal((1, H, L, 128)).astype(mx.float16)
            kg = kmha[:, : H // 8]
            vg = vmha[:, : H // 8]
            mx.eval(qn, qr, ckv, W_UK, W_UV, qa, q128, kmha, vmha, kg, vg)
            fns = {
                "mla_staged": (lambda: mla_latent_attention(qa, ckv, dc, scale), (dc + dr) * 2 * L,
                               2 * H * L * (dc + dr + dc)),
                "mla_mma": (lambda: mla_latent_attention_mma(qa, ckv, dc, scale), (dc + dr) * 2 * L,
                            2 * H * L * (dc + dr + dc)),
                "mla_full_mma": (lambda: mla_decode(qn, qr, ckv, W_UK, W_UV, mma=True), (dc + dr) * 2 * L,
                                 2 * H * L * (dc + dr + dc)),
                "mha_v6": (lambda: att.decode_attention(q128, kmha, vmha, variant="split_gqa_tg_vec"),
                           2 * H * L * 128 * 2, 4 * H * L * 128),
                "mha_sdpa": (lambda: mx.fast.scaled_dot_product_attention(q128, kmha, vmha, scale=128 ** -0.5),
                             2 * H * L * 128 * 2, 4 * H * L * 128),
                "gqa8_v6": (lambda: att.decode_attention(q128, kg, vg, variant="split_gqa_tg_vec"),
                            2 * (H // 8) * L * 128 * 2, 4 * H * L * 128),
            }
            if H == 128:
                del fns["mla_staged"]   # > 100 ms per call: register spilling (see Ch. 6)
            gpu_heat(1.0)
            per = {k: [] for k in fns}
            for _ in range(ROUNDS):
                for k, (f, _, _) in fns.items():
                    per[k].append(time_fn(f, warmup=2, iters=8, inner=4, heat_s=0).median_s)
            for k, ts in per.items():
                t = statistics.median(ts)
                _, nbytes, flops = fns[k]
                rows.append({"model": name, "H": H, "L": L, "impl": k, "median_s": t, "round_medians_s": ts,
                             "kv_bytes": nbytes, "flops": flops, "gbps": nbytes / t / 1e9,
                             "tflops": flops / t / 1e12, "intensity_flop_per_byte": flops / nbytes})
            print(f"{name} L={L}: " + "  ".join(f"{r['impl']}={r['median_s'] * 1e6:.0f}us" for r in rows[-len(fns):]))
            del ckv, kmha, vmha, kg, vg
        cool_down(3)
    save_results("decode_mla", {"models": MODELS, "memory": memory, "rows": rows})


if __name__ == "__main__":
    main()
