"""Plot the README hero figure: naive v0 vs final v6 vs mx.fast SDPA, against the read roof.

One group per model shape (fp16, batch 1, L = 32768, batched timing: 8 independent calls
per evaluation), all bars from the same
run (results/decode_flash.json). The roof is the measured read bandwidth with its range over
the 5 rounds (results/bandwidth.json, "headline"); one v6 bar lies inside that range but above
its median, which is why the range is drawn and not only the line.
Output: results/plots/hero.{svg,png}
Run:  uv run python -m bench.plot_hero
"""

from __future__ import annotations

from bench.plotting import INK, INK_2, SERIES, load, plt, save, style

L = 32768
IMPLS = [("v0_naive", "naive kernel (v0)", "#b9b7b0"),
         ("v6_split_gqa_tg_vec", "final kernel (v6)", SERIES[0]),
         ("mlx_sdpa", "mx.fast SDPA (MLX's own)", SERIES[1])]
SHAPES = {"llama3.2-1b": "Llama-3.2-1B", "qwen2.5-1.5b": "Qwen2.5-1.5B", "llama3-8b": "Llama-3-8B"}


def main() -> None:
    d = load("decode_flash")
    roof = load("bandwidth")["headline"]["read"]
    rows = {(r["shape"], r["impl"]): r for r in d["rows"]
            if r["L"] == L and r["mode"] == "batched" and r["dtype"] == "float16"}
    style()
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    w = 0.27
    ax.axhspan(roof["min_gbps"], roof["max_gbps"], color=INK_2, alpha=0.14, lw=0, zorder=1)
    ax.axhline(roof["median_gbps"], color=INK_2, lw=1.0, ls=(0, (4, 2)), zorder=1.5)
    for j, (impl, label, col) in enumerate(IMPLS):
        for i, s in enumerate(SHAPES):
            g = rows[s, impl]["gbps_median"]
            x = i + (j - 1) * (w + 0.02)
            ax.bar(x, g, w, color=col, label=label if i == 0 else None, zorder=2)
            txt = f"{g:.1f}"
            if impl.startswith("v6"):
                txt += f"\n{g / rows[s, 'v0_naive']['gbps_median']:.1f}× v0"
            ax.text(x, g - 2 if g > 40 else g + 1.5, txt, ha="center", va="top" if g > 40 else "bottom",
                    fontsize=7.5, color="white" if g > 40 else INK, zorder=3, linespacing=1.25)
    ax.text(2.46, roof["max_gbps"] + 1.2, f"measured DRAM read roof: {roof['median_gbps']:.1f} GB/s "
            f"(band: range of {len(roof['rounds_gbps'])} rounds)", ha="right", va="bottom", fontsize=7.5, color=INK_2)
    heads = {s: (r["Hq"], r["Hkv"], r["D"]) for (s, _), r in rows.items()}
    ax.set_xticks(range(len(SHAPES)))
    ax.set_xticklabels([f"{n} shape\n{heads[s][0]} query / {heads[s][1]} KV heads, D = {heads[s][2]}"
                        for s, n in SHAPES.items()], fontsize=8, color=INK)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("KV cache read rate (GB/s)")
    m = d["metadata"]
    fig.suptitle("Decode attention over a 32K-token KV cache: naive kernel to final kernel", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold", y=1.07)
    fig.text(0.01, 0.985, f"{m['device_name']} (10-core GPU), fp16, batch 1, L = {L:,}, MLX {m['mlx_version']}; "
             f"{rows['llama3-8b', 'mlx_sdpa']['calls_per_eval']} independent calls per evaluation; one session", fontsize=8, color=INK_2, va="center")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.14), ncol=3, fontsize=8, handlelength=1.1, columnspacing=1.6)
    save(fig, "hero")


if __name__ == "__main__":
    main()
