"""Plot Milestone-5 figures from results/decode_quant.json and results/kv_quant_quality.json.

Outputs (results/plots/): m5_quant_speedup, m5_quant_memory, m5_quant_quality, m5_channel_outliers
Run:  uv run python -m bench.plot_m5
"""

from __future__ import annotations

import numpy as np

from bench.plotting import INK, INK_2, SERIES, load, plt, save, style

SHAPE_LABEL = {"llama3.2-1b": "Llama-3.2-1B (D=64)", "qwen2.5-1.5b": "Qwen2.5-1.5B (D=128)",
               "llama3-8b": "Llama-3-8B (D=128)"}
FMT_ORDER = ["fp16_v6", "fp16_mlx_sdpa", "int8_g32", "int8_g128", "k8v4_g32", "int4_g32", "int4_g128"]
FMT_LABEL = {"fp16_v6": "fp16 (ours v6)", "fp16_mlx_sdpa": "fp16 (mx.fast SDPA)", "int8_g32": "int8, g32",
             "int8_g128": "int8, g128", "k8v4_g32": "K int8 / V int4, g32", "int4_g32": "int4, g32",
             "int4_g128": "int4, g128"}


def speedup(d: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.2), sharey=True)
    for ax, shape in zip(axes, SHAPE_LABEL):
        for i, f in enumerate(FMT_ORDER):
            rs = [r for r in d["speed"] if r["shape"] == shape and r["format"] == f]
            if not rs:
                continue
            ax.plot([r["L"] for r in rs], [r["speedup_vs_fp16_v6"] for r in rs], marker="o", markersize=3.5,
                    color=SERIES[i], label=FMT_LABEL[f], ls="--" if f == "fp16_mlx_sdpa" else "-")
        ax.axhline(1, color=INK_2, lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("L")
        ax.set_title(SHAPE_LABEL[shape], loc="left", fontsize=8)
    axes[0].set_ylabel("Speed-up vs fp16 cache (ours)")
    axes[1].legend(fontsize=6.3, loc="upper right")
    save(fig, "m5_quant_speedup")


def memory(d: dict) -> None:
    rows = [r for r in d["memory"] if r["D"] == 128]
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    names = [r["format"] for r in rows]
    vals = [r["bytes_per_token_per_head_K_plus_V"] for r in rows]
    bars = ax.barh(range(len(rows)), vals, color=SERIES[0], height=0.6)
    for b, v in zip(bars, vals):
        ax.text(v + 4, b.get_y() + b.get_height() / 2, f"{v} B ({100 * v / vals[0]:.0f}%)", va="center",
                fontsize=7.5, color=INK)
    ax.set_yticks(range(len(rows)), names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("KV bytes per token per KV head (K + V), D = 128")
    ax.set_xlim(0, max(vals) * 1.35)
    ax.grid(axis="y", visible=False)
    save(fig, "m5_quant_memory")


def quality(q: dict) -> None:
    rows = [r for r in q["variants"] if r["variant"] != "stock"]
    stock = next(r for r in q["variants"] if r["variant"] == "stock")["perplexity"]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    names = [r["variant"] for r in rows]
    ppl = [r["perplexity"] for r in rows]
    colors = [SERIES[7] if p > 2 * stock else SERIES[2] for p in ppl]
    bars = ax.barh(range(len(rows)), ppl, color=colors, height=0.6)
    for b, p in zip(bars, ppl):
        ax.text(p * 1.15, b.get_y() + b.get_height() / 2, f"{p:.2f}", va="center", fontsize=7.5, color=INK)
    ax.axvline(stock, color=INK_2, ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(range(len(rows)), names, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel(f"Perplexity (log scale); stock cache = {stock:.2f}")
    ax.set_title("Qwen2.5-1.5B, teacher-forced, 1024 tokens", loc="left", fontsize=9)
    ax.grid(axis="y", visible=False)
    save(fig, "m5_quant_quality")


def outliers(q: dict) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 3.0))
    for i, t in enumerate(("K", "V")):
        rs = [r for r in q["channel_stats"] if r["tensor"] == t]
        ax.plot([r["layer"] for r in rs], [r["outlier_ratio"] for r in rs], "-o", markersize=3.5,
                color=SERIES[i], label=f"{t}: max / median channel |x|")
    ax.set_yscale("log")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Outlier ratio")
    ax.set_title("Keys have outlier channels; values do not", loc="left", fontsize=9)
    ax.legend(fontsize=7.5)
    save(fig, "m5_channel_outliers")


def main() -> None:
    style()
    q = load("kv_quant_quality")
    quality(q)
    outliers(q)
    try:
        d = load("decode_quant")
        speedup(d)
        memory(d)
    except FileNotFoundError:
        print("results/decode_quant.json missing: run bench.decode_quant (needs AC power)")
    print("wrote results/plots/m5_*")


if __name__ == "__main__":
    main()
