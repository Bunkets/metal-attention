"""Plot Milestone-1 figures from results/{vector_add,reduction,softmax}.json.

Outputs (results/plots/): m1_reduction_progression, m1_reduction_vs_n,
m1_vector_add, m1_softmax   (.svg + .png)
Run:  uv run python -m bench.plot_m1
"""

from __future__ import annotations

from bench.plotting import INK, INK_2, SERIES, load, plt, save, style

VARIANT_LABEL = {
    "metal_serial": "v1 serial",
    "metal_tree": "v2 tree (tg mem)",
    "metal_simd": "v3 SIMD-group",
    "metal_simd_vec": "v4 SIMD + float4,\nmany elems/thread",
    "mlx_sum": "mx.sum",
}


def reduction_progression(red: dict, peak: float) -> None:
    s = red["summary"]
    names = list(VARIANT_LABEL)
    vals = [s["gbps"][k] for k in names]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    colors = [SERIES[0]] * 4 + [SERIES[1]]
    bars = ax.bar(range(len(names)), vals, color=colors, width=0.6)
    for i, (b, v) in enumerate(zip(bars, vals)):
        sp = s["speedup_vs_serial"][names[i]]
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f} GB/s\n{sp:.1f}×", ha="center", fontsize=7.5, color=INK)
    ax.axhline(peak, color=INK_2, ls=":", lw=1)
    ax.text(-0.45, peak + 1.5, f"measured roof {peak:.1f} GB/s", ha="left", fontsize=7.5, color=INK_2)
    ax.set_xticks(range(len(names)), [VARIANT_LABEL[k] for k in names], fontsize=7.5)
    ax.set_ylabel("Effective bandwidth (GB/s)")
    ax.set_ylim(0, max(max(vals), peak) * 1.25)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Sum of {s['n'] // 2**20}M fp32 values (batched): each step's speedup over v1", loc="left")
    save(fig, "m1_reduction_progression")


def reduction_vs_n(red: dict, peak: float) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for i, impl in enumerate(VARIANT_LABEL):
        rs = [r for r in red["rows"] if r["op"] == "sum" and r["impl"] == impl and r["mode"] == "batched"]
        ax.plot([r["n"] for r in rs], [r["gbps_median"] for r in rs], "-o", color=SERIES[i],
                label=VARIANT_LABEL[impl].replace("\n", " "))
    ax.axhline(peak, color=INK_2, ls=":", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Number of fp32 elements")
    ax.set_ylabel("Effective bandwidth (GB/s)")
    ax.set_title("Sum reduction vs input size (batched)", loc="left")
    ax.legend(fontsize=7)
    save(fig, "m1_reduction_vs_n")


def vector_add(va: dict, peak: float) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    i = 0
    for dt in ("float32", "float16"):
        for impl, ls in (("metal_vector_add", "-"), ("mlx_add", "--")):
            rs = [r for r in va["rows"] if r["dtype"] == dt and r["impl"] == impl and r["mode"] == "batched"]
            ax.plot([r["n"] for r in rs], [r["gbps_median"] for r in rs], ls, marker="o",
                    color=SERIES[0 if dt == "float32" else 1], label=f"{'ours' if impl.startswith('metal') else 'mx.add'} {dt}")
            i += 1
    ax.axhline(peak, color=INK_2, ls=":", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Elements per vector")
    ax.set_ylabel("Bandwidth, 3 n × itemsize (GB/s)")
    ax.set_title("Vector add (batched)", loc="left")
    ax.legend(fontsize=7)
    save(fig, "m1_vector_add")


def softmax(sm: dict, peak: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    impls = (("metal_softmax_threadgroup", "ours: threadgroup per row", SERIES[0]),
             ("metal_softmax_simd", "ours: SIMD-group per row", SERIES[2]),
             ("mlx_softmax", "mx.softmax", SERIES[1]))
    for ax, dt in zip(axes, ("float32", "float16")):
        for impl, label, color in impls:
            rs = [r for r in sm["rows"] if r["dtype"] == dt and r["impl"] == impl and r["mode"] == "batched"]
            ax.plot([r["cols"] for r in rs], [r["gbps_compulsory"] for r in rs], "-o", color=color, label=label)
        ax.axhline(peak, color=INK_2, ls=":", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Row length (cols); rows × cols = 4M")
        ax.set_title(dt, loc="left")
    axes[0].set_ylabel("Compulsory-byte bandwidth (GB/s)")
    axes[0].set_ylim(0, 110)
    axes[1].legend(fontsize=7, loc="lower center")
    save(fig, "m1_softmax")


def main() -> None:
    style()
    peak = load("bandwidth")["summary"]["peak_read_gbps"]
    reduction_progression(load("reduction"), peak)
    reduction_vs_n(load("reduction"), peak)
    vector_add(load("vector_add"), peak)
    softmax(load("softmax"), peak)
    print("wrote results/plots/m1_*")


if __name__ == "__main__":
    main()
