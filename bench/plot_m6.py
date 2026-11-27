"""Plot Milestone-6 figures from results/decode_mla.json.

Outputs (results/plots/): m6_mla_time, m6_kv_bytes, m6_mla_roofline
Run:  uv run python -m bench.plot_m6
"""

from __future__ import annotations

import numpy as np

from bench.plotting import INK, INK_2, SERIES, load, plt, save, style

IMPL = {"mla_staged": ("MLA latent, staged (ours)", SERIES[3]), "mla_mma": ("MLA latent, matrix MMA (ours)", SERIES[0]),
        "mla_full_mma": ("MLA full: absorb + MMA + W_UV", SERIES[6]), "mha_v6": ("MHA D=128 (ours v6)", SERIES[1]),
        "mha_sdpa": ("MHA D=128 (mx.fast SDPA)", SERIES[4]), "gqa8_v6": ("GQA, H/8 KV heads (ours v6)", SERIES[2])}
TITLE = {"deepseek-v2-lite": "DeepSeek-V2-Lite shape (16 heads)", "deepseek-v2": "DeepSeek-V2 shape (128 heads)"}


def mla_time(d: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    for ax, model in zip(axes, TITLE):
        for impl, (lab, col) in IMPL.items():
            rs = [r for r in d["rows"] if r["model"] == model and r["impl"] == impl]
            if rs:
                ax.plot([r["L"] for r in rs], [r["median_s"] * 1e6 for r in rs], marker="o", markersize=3.5, color=col,
                        label=lab, ls="--" if impl == "mha_sdpa" else "-")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("L")
        ax.set_title(TITLE[model], loc="left", fontsize=8.5)
    axes[0].set_ylabel("Time per decode step, one layer (µs)")
    axes[0].legend(fontsize=6.3)
    save(fig, "m6_mla_time")


def kv_bytes(d: dict) -> None:
    m = next(r for r in d["memory"] if r["model"] == "deepseek-v2-lite")
    items = [("MLA cache (latent 512 + RoPE key 64)", m["mla_bytes_per_token_per_layer"]),
             ("same model without MLA (16 × (192 + 128))", m["mha_without_mla_bytes_per_token_per_layer"]),
             ("benchmark MHA, 16 heads, D = 128", m["bench_mha_d128_bytes_per_token_per_layer"]),
             ("benchmark GQA, 2 KV heads, D = 128", m["bench_gqa8_d128_bytes_per_token_per_layer"])]
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    bars = ax.barh(range(len(items)), [v for _, v in items], color=[SERIES[0], SERIES[7], SERIES[1], SERIES[2]], height=0.6)
    for b, (_, v) in zip(bars, items):
        ax.text(v + 120, b.get_y() + b.get_height() / 2, f"{v:,} B", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(items)), [n for n, _ in items], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("KV-cache bytes per token per layer (fp16), DeepSeek-V2-Lite head count")
    ax.set_xlim(0, max(v for _, v in items) * 1.25)
    ax.grid(axis="y", visible=False)
    save(fig, "m6_kv_bytes")


def mla_roofline(d: dict) -> None:
    bw = load("bandwidth")["summary"]["peak_read_gbps"]
    pi = load("compute")["summary"]["matmul_best_tflops_fp16"] * 1e3
    ai = np.logspace(0, 3, 300)
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(ai, np.minimum(ai * bw, pi), color=INK_2, lw=1.5, label=f"roof: {bw:.1f} GB/s, {pi / 1e3:.2f} TFLOP/s fp16")
    for i, model in enumerate(TITLE):
        Lmax = max(r["L"] for r in d["rows"] if r["model"] == model)
        for impl, mk in (("mla_mma", "o"), ("mha_v6", "s"), ("gqa8_v6", "^")):
            r = next(r for r in d["rows"] if r["model"] == model and r["impl"] == impl and r["L"] == Lmax)
            ax.plot([r["intensity_flop_per_byte"]], [r["tflops"] * 1e3], mk, color=SERIES[i], markersize=8,
                    markeredgecolor="white", label=f"{IMPL[impl][0].split(' (')[0]}, {model}, L={Lmax}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP / KV byte)")
    ax.set_ylabel("GFLOP/s")
    ax.legend(fontsize=6.2, loc="lower right")
    ax.set_title("MLA moves decode attention toward the compute roof", loc="left", fontsize=9)
    save(fig, "m6_mla_roofline")


def main() -> None:
    style()
    d = load("decode_mla")
    mla_time(d)
    kv_bytes(d)
    mla_roofline(d)
    print("wrote results/plots/m6_*")


if __name__ == "__main__":
    main()
