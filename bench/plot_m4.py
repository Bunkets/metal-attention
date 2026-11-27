"""Plot Milestone-4 figures from results/decode_paged.json.

Outputs (results/plots/): m4_paging_overhead, m4_mixed_batch  (.svg + .png)
Run:  uv run python -m bench.plot_m4
"""

from __future__ import annotations

from matplotlib.lines import Line2D

from bench.plotting import INK, INK_2, SERIES, load, plt, save, style

SHAPE_LABEL = {"llama3.2-1b": "Llama-3.2-1B", "qwen2.5-1.5b": "Qwen2.5-1.5B", "llama3-8b": "Llama-3-8B"}


def overhead(d: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.0), sharey=True)
    Ls = sorted({r["L"] for r in d["overhead"]})
    for ax, shape in zip(axes, SHAPE_LABEL):
        for i, L in enumerate(Ls):
            rs = [r for r in d["overhead"] if r["shape"] == shape and r["L"] == L and r["block_size"]]
            ax.plot([r["block_size"] for r in rs], [100 * r["overhead_vs_contiguous"] for r in rs], "-o",
                    color=SERIES[i], label=f"L = {L}")
        ax.axhline(0, color=INK_2, lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Block size (tokens)")
        ax.set_title(SHAPE_LABEL[shape], loc="left", fontsize=8.5)
    axes[0].set_ylabel("Paged time vs contiguous (%)")
    axes[0].legend(fontsize=7)
    save(fig, "m4_paging_overhead")


def mixed_batch(d: dict) -> None:
    rows = d["mixed_batch"]
    impls = [("paged_bs16", "paged (bs 16)", SERIES[0]),
             ("contiguous_padded_v6", "contiguous, padded: ours v6", SERIES[2]),
             ("contiguous_padded_mlx_sdpa", "contiguous, padded: mx.fast SDPA", SERIES[1])]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
    x = range(len(SHAPE_LABEL))
    w = 0.26
    for j, (impl, lab, col) in enumerate(impls):
        t = [next(r for r in rows if r["shape"] == s and r["impl"] == impl)["median_s"] * 1e6 for s in SHAPE_LABEL]
        b = axes[0].bar([i + (j - 1) * w for i in x], t, w, color=col, label=lab)
        for bb, tt in zip(b, t):
            axes[0].text(bb.get_x() + w / 2, tt + 40, f"{tt:.0f}", ha="center", fontsize=6.5, color=INK)
        mb = [next(r for r in rows if r["shape"] == s and r["impl"] == impl)["allocated_kv_bytes"] / 1e6
              for s in SHAPE_LABEL]
        axes[1].bar([i + (j - 1) * w for i in x], mb, w, color=col, label=lab)
    real = [next(r for r in rows if r["shape"] == s)["real_kv_bytes"] / 1e6 for s in SHAPE_LABEL]
    for i, rv in enumerate(real):
        axes[1].plot([i - 1.5 * w, i + 1.5 * w], [rv, rv], color=INK, lw=1.2)
    axes[0].set_ylabel("Time per decode step (µs)")
    axes[1].set_ylabel("KV memory allocated (MB = 10$^6$ bytes)")
    axes[1].legend(handles=[Line2D([], [], color=INK, lw=1.2, label="bytes of real tokens")], fontsize=6.5,
                   loc="upper left")
    for ax in axes:
        ax.set_xticks(list(x), list(SHAPE_LABEL.values()), fontsize=7.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_title("8 sequences, lengths 256…8192", loc="left", fontsize=8.5)
    axes[1].set_title("Memory for the same batch", loc="left", fontsize=8.5)
    axes[0].legend(fontsize=6.5)
    save(fig, "m4_mixed_batch")


def main() -> None:
    style()
    d = load("decode_paged")
    overhead(d)
    mixed_batch(d)
    print("wrote results/plots/m4_*")


if __name__ == "__main__":
    main()
