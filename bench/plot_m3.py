"""Plot Milestone-3 figures from results/decode_flash.json and results/decode_experiments.json.

Outputs (results/plots/): m3_optimization_log, m3_bandwidth_vs_L, m3_group_cliff, m3_splits_sweep
Run:  uv run python -m bench.plot_m3
"""

from __future__ import annotations

import numpy as np

from bench.plotting import INK, INK_2, SERIES, load, plt, save, style

SHAPE_LABEL = {"llama3.2-1b": "Llama-3.2-1B (32q/8kv, D=64)",
               "qwen2.5-1.5b": "Qwen2.5-1.5B (12q/2kv, D=128)",
               "llama3-8b": "Llama-3-8B (32q/8kv, D=128)"}
SHORT = {"v0_naive": "v0 naive", "v1_online": "v1 online", "v2_split": "v2 split-K",
         "v3_split_gqa": "v3 +GQA share", "v4_split_gqa_hc": "v4 ≤4 heads/TG",
         "v5_split_gqa_tg": "v5 chunks in 1 TG", "v6_split_gqa_tg_vec": "v6 +vector loads",
         "mlx_sdpa": "mx.fast SDPA"}


def optimization_log(d: dict, peak: float) -> None:
    impls = list(SHORT)
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 7.2), sharex=True)
    for ax, shape in zip(axes, SHAPE_LABEL):
        vals = [d["summary"][shape]["gbps_at_Lmax"][i] for i in impls]
        colors = [SERIES[0]] * 7 + [SERIES[1]]
        bars = ax.bar(range(len(impls)), vals, color=colors, width=0.62)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.0f}", ha="center", fontsize=7.5, color=INK)
        ax.axhline(peak, color=INK_2, ls=":", lw=1)
        ax.set_ylim(0, 105)
        ax.set_ylabel("GB/s")
        ax.set_title(SHAPE_LABEL[shape] + ", L = 32768", loc="left", fontsize=8.5)
        ax.grid(axis="x", visible=False)
    axes[-1].set_xticks(range(len(impls)), [SHORT[i] for i in impls], rotation=25, ha="right", fontsize=7.5)
    axes[0].text(len(impls) - 0.5, peak + 2, f"measured roof {peak:.1f} GB/s", ha="right", fontsize=7, color=INK_2)
    save(fig, "m3_optimization_log")


def bandwidth_vs_L(d: dict, peak: float) -> None:
    show = ["v0_naive", "v1_online", "v2_split", "v3_split_gqa", "v6_split_gqa_tg_vec", "mlx_sdpa"]
    colors = dict(zip(show, [SERIES[7], SERIES[3], SERIES[4], SERIES[2], SERIES[0], SERIES[1]]))
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.2), sharey=True)
    for ax, shape in zip(axes, SHAPE_LABEL):
        for impl in show:
            rs = [r for r in d["rows"] if r["shape"] == shape and r["impl"] == impl and r["mode"] == "batched"]
            ax.plot([r["L"] for r in rs], [r["gbps_median"] for r in rs], marker="o", markersize=3.5,
                    color=colors[impl], label=SHORT[impl], ls="--" if impl == "mlx_sdpa" else "-")
        ax.axhline(peak, color=INK_2, ls=":", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("L")
        ax.set_title(SHAPE_LABEL[shape], loc="left", fontsize=7.5)
    axes[0].set_ylabel("KV bytes / time (GB/s)")
    axes[0].set_ylim(0, 100)
    axes[0].legend(fontsize=6.5, loc="upper left")
    save(fig, "m3_bandwidth_vs_L")


def group_cliff(e: dict) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for i, (vn, lab) in enumerate((("split_gqa", "v3: all GROUP heads in one thread"),
                                   ("split_gqa_tg_vec", "v6: ≤ 4 heads per thread"))):
        rs = [r for r in e["group_cliff"] if r["variant"] == vn]
        ax.plot([r["group"] for r in rs], [r["median_s"] * 1e6 for r in rs], "-o", color=SERIES[i], label=lab)
    ax.set_xlabel("GROUP = query heads per KV head (KV cache fixed: 2 heads × 32768 × 128, fp16)")
    ax.set_ylabel("Time per decode step (µs)")
    ax.set_ylim(0, None)
    ax.set_title("A register-pressure cliff between GROUP = 5 and 6", loc="left")
    ax.legend(fontsize=7.5)
    save(fig, "m3_group_cliff")


def splits_sweep(e: dict) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    labels = {"split": "v2: one head per threadgroup", "split_gqa": "v3: all 6 heads per threadgroup",
              "split_gqa_tg_vec": "v6: 2 head chunks inside one threadgroup"}
    for i, vn in enumerate(labels):
        rs = [r for r in e["splits_sweep"] if r["variant"] == vn]
        ax.plot([r["n_splits"] for r in rs], [r["gbps_compulsory"] for r in rs], "-o", color=SERIES[i], label=labels[vn])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Number of splits of the key sequence")
    ax.set_ylabel("Compulsory GB/s")
    ax.set_ylim(0, 100)
    ax.set_title("Qwen2.5-1.5B shape, L = 32768", loc="left")
    ax.legend(fontsize=7.5)
    save(fig, "m3_splits_sweep")


def main() -> None:
    style()
    d = load("decode_flash")
    peak = d["peak_read_gbps_used"]
    optimization_log(d, peak)
    bandwidth_vs_L(d, peak)
    e = load("decode_experiments")
    group_cliff(e)
    splits_sweep(e)
    print("wrote results/plots/m3_*")


if __name__ == "__main__":
    main()
