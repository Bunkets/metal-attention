"""Interleaved A/B comparisons, repeated across sessions (how sure are the headline claims?).

The headline claims of the book compare two implementations ("ours" vs a baseline). A
ratio measured in one session can be off by the between-session variation (Chapter 0,
results/rerun-2026-11-27-ac/comparison.json). This script measures each claim as an
interleaved A/B ratio: in every round both implementations are timed back to back
(order alternating between rounds), so slow drifts in clock, heat or background load
hit both and largely cancel in the per-round ratio

    ratio = time(ours) / time(baseline)        (< 1: ours faster)

Run it in several separate sessions (different times; ideally different days), then
summarize:

    uv run python -m bench.ab_sessions              # one session -> results/ab/session-<UTC>.json
    uv run python -m bench.ab_sessions --summarize  # all sessions -> results/ab_summary.json

Kernel comparisons: fp16, B = 1, hot GPU, batched timing (BATCH calls per evaluation).
The end-to-end comparison uses bench.e2e.run_one (median decode step of a real model).
Run with nothing else using the machine.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx

from bench.attention_shapes import SHAPES
from bench.harness import RESULTS_DIR, cool_down, gpu_heat, machine_metadata, require_ac_power, system_load, time_fn

ROUNDS = 15
BATCH = 8
LONG_L = 32768
SHORT_L = 1024
E2E_L = 2048
E2E_ROUNDS = 4
AB_DIR = RESULTS_DIR / "ab"


def _qkv(Hq: int, Hkv: int, D: int, L: int):
    q = mx.random.normal((1, Hq, D)).astype(mx.float16)
    k = mx.random.normal((1, Hkv, L, D)).astype(mx.float16)
    v = mx.random.normal((1, Hkv, L, D)).astype(mx.float16)
    mx.eval(q, k, v)
    return q, k, v


def kernel_comparisons():
    """Yield (name, description, ours_fn, baseline_fn). Built lazily: one set of tensors live at a time."""
    from bench.decode_paged import contiguous_to_paged
    from metal_attention.kv_cache import QuantKVCache
    from metal_attention.ops import attention as att
    from metal_attention.ops.paged import paged_decode_attention
    from metal_attention.ops.quant import quant_decode

    def sdpa(q, k, v, D):
        return lambda: mx.fast.scaled_dot_product_attention(q[:, :, None, :], k, v, scale=1 / math.sqrt(D))

    # 1. Flash decoding vs MLX SDPA (Chapter 3 headline), long and short context.
    for shape, (Hq, Hkv, D) in SHAPES.items():
        q, k, v = _qkv(Hq, Hkv, D, LONG_L)
        yield (f"v6_vs_sdpa/{shape}/L{LONG_L}", "our final kernel (v6) vs mx.fast SDPA",
               lambda q=q, k=k, v=v: att.decode_attention(q, k, v, variant="split_gqa_tg_vec"), sdpa(q, k, v, D))
        del q, k, v
    for shape in ("qwen2.5-1.5b", "llama3-8b"):
        Hq, Hkv, D = SHAPES[shape]
        q, k, v = _qkv(Hq, Hkv, D, SHORT_L)
        yield (f"auto_vs_sdpa/{shape}/L{SHORT_L}", "auto dispatch vs mx.fast SDPA at short context",
               lambda q=q, k=k, v=v: att.decode_attention(q, k, v, variant="auto"), sdpa(q, k, v, D))
        del q, k, v

    # 2. Paged vs contiguous (Chapter 4 headline): block size 16, same split count.
    for shape in ("qwen2.5-1.5b", "llama3-8b"):
        Hq, Hkv, D = SHAPES[shape]
        q, k, v = _qkv(Hq, Hkv, D, LONG_L)
        S = att.choose_splits(LONG_L, Hkv)
        kp, vp, table = contiguous_to_paged(k, v, 16)
        lengths = mx.array([LONG_L], dtype=mx.int32)
        yield (f"paged_bs16_vs_contiguous/{shape}/L{LONG_L}", "paged kernel (block 16) vs contiguous v6, same splits",
               lambda: paged_decode_attention(q, kp, vp, table, lengths, LONG_L, n_splits=S),
               lambda: att.decode_attention(q, k, v, variant="split_gqa_tg_vec", n_splits=S))
        del q, k, v, kp, vp, table

    # 3. Quantized cache vs fp16 (Chapter 5 headline): int8 and K8/V4, group 32.
    for shape in ("qwen2.5-1.5b", "llama3-8b"):
        Hq, Hkv, D = SHAPES[shape]
        q, k, v = _qkv(Hq, Hkv, D, LONG_L)
        S = att.choose_splits(LONG_L, Hkv)
        fp16 = (lambda q=q, k=k, v=v: att.decode_attention(q, k, v, variant="split_gqa_tg_vec", n_splits=S))
        for label, kb, vb in (("int8", 8, 8), ("k8v4", 8, 4)):
            c = QuantKVCache(1, Hkv, D, capacity=LONG_L, bits=kb, group_size=32, v_bits=vb)
            c.append(k, v)
            mx.eval(c.k.data, c.k.scale, c.k.zero, c.v.data, c.v.scale, c.v.zero)
            yield (f"{label}_vs_fp16/{shape}/L{LONG_L}", f"{label} g32 fused-dequant kernel vs fp16 v6, same splits",
                   lambda c=c, q=q: quant_decode(c, q, n_splits=S), fp16)
            del c
        del q, k, v


def run_kernel_comparison(name, desc, ours, base) -> dict:
    gpu_heat(1.0)
    t_ours, t_base, ratios = [], [], []
    for r in range(ROUNDS):
        order = (("ours", ours), ("base", base)) if r % 2 == 0 else (("base", base), ("ours", ours))
        t = {}
        for who, f in order:
            t[who] = time_fn(f, warmup=2, iters=10, inner=BATCH, heat_s=0.0).median_s
        t_ours.append(t["ours"])
        t_base.append(t["base"])
        ratios.append(t["ours"] / t["base"])
    row = {"name": name, "description": desc, "rounds": ROUNDS, "calls_per_eval": BATCH,
           "ours_median_s": statistics.median(t_ours), "baseline_median_s": statistics.median(t_base),
           "round_ratios": ratios, "median_ratio": statistics.median(ratios),
           "min_ratio": min(ratios), "max_ratio": max(ratios)}
    print(f"{name:45s} ratio={row['median_ratio']:.3f} (rounds {row['min_ratio']:.3f}..{row['max_ratio']:.3f})")
    return row


def run_e2e_comparison() -> dict:
    from mlx_lm import load

    from bench.e2e import MODEL, run_one, tokens_of_length
    from metal_attention.integration import patch_mlx_lm

    model, tok = load(MODEL)
    patch_mlx_lm()
    ids = tokens_of_length(tok, E2E_L)
    t_ours, t_base, ratios = [], [], []
    for r in range(E2E_ROUNDS):
        order = ("fp16", "stock") if r % 2 == 0 else ("stock", "fp16")
        t = {kind: run_one(model, ids, kind)[0] for kind in order}
        t_ours.append(t["fp16"])
        t_base.append(t["stock"])
        ratios.append(t["fp16"] / t["stock"])
    row = {"name": f"e2e_fp16_vs_stock/qwen2.5-1.5b-4bit/L{E2E_L}",
           "description": "median decode step, our fp16 kernels vs stock mlx-lm (bench.e2e.run_one)",
           "rounds": E2E_ROUNDS, "ours_median_s": statistics.median(t_ours),
           "baseline_median_s": statistics.median(t_base), "round_ratios": ratios,
           "median_ratio": statistics.median(ratios), "min_ratio": min(ratios), "max_ratio": max(ratios)}
    print(f"{row['name']:45s} ratio={row['median_ratio']:.3f} (rounds {row['min_ratio']:.3f}..{row['max_ratio']:.3f})")
    return row


def session() -> Path:
    require_ac_power()  # also waits for a quiet machine (bench.harness.wait_for_quiet)
    start_load = system_load()
    cool_down(5)
    start = datetime.now(timezone.utc)
    rows = []
    for name, desc, ours, base in kernel_comparisons():
        rows.append(run_kernel_comparison(name, desc, ours, base))
        mx.clear_cache()
    cool_down(3)
    rows.append(run_e2e_comparison())
    AB_DIR.mkdir(parents=True, exist_ok=True)
    path = AB_DIR / f"session-{start.strftime('%Y%m%dT%H%M%SZ')}.json"
    doc = {"benchmark": "ab_sessions", "metadata": machine_metadata(), "session_start_utc": start.isoformat(),
           "load_at_start": start_load, "duration_s": (datetime.now(timezone.utc) - start).total_seconds(),
           "definition": "ratio = time(ours) / time(baseline) per interleaved round (< 1: ours faster)",
           "comparisons": rows}
    path.write_text(json.dumps(doc, indent=2) + "\n")
    print("wrote", path)
    return path


def summarize() -> Path:
    sessions = [json.loads(p.read_text()) for p in sorted(AB_DIR.glob("session-*.json"))]
    names = list(dict.fromkeys(c["name"] for s in sessions for c in s["comparisons"]))
    out = []
    for n in names:
        per = [(s["session_start_utc"], s["metadata"].get("power_source"), c)
               for s in sessions for c in s["comparisons"] if c["name"] == n]
        meds = [c["median_ratio"] for _, _, c in per]
        pooled = [r for _, _, c in per for r in c["round_ratios"]]
        out.append({"name": n, "description": per[0][2]["description"], "n_sessions": len(per),
                    "session_median_ratios": meds, "session_starts_utc": [t for t, _, _ in per],
                    "power_sources": [p for _, p, _ in per],
                    "median_of_session_medians": statistics.median(meds),
                    "min_session_median": min(meds), "max_session_median": max(meds),
                    "pooled_round_p10": sorted(pooled)[int(0.1 * (len(pooled) - 1))],
                    "pooled_round_p90": sorted(pooled)[int(round(0.9 * (len(pooled) - 1)))],
                    "ours_faster_in_every_session": all(m < 1 for m in meds),
                    "ours_slower_in_every_session": all(m > 1 for m in meds)})
    doc = {"benchmark": "ab_summary", "metadata": machine_metadata(), "n_sessions": len(sessions),
           "definition": "ratio = time(ours) / time(baseline); per-session value = median over interleaved rounds",
           "comparisons": out}
    path = RESULTS_DIR / "ab_summary.json"
    path.write_text(json.dumps(doc, indent=2) + "\n")
    for c in out:
        print(f"{c['name']:45s} sessions={c['n_sessions']} median={c['median_of_session_medians']:.3f} "
              f"range={c['min_session_median']:.3f}..{c['max_session_median']:.3f}")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", action="store_true")
    (summarize if ap.parse_args().summarize else session)()
