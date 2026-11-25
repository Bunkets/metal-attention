"""Plot Milestone-2 figures from results/decode_naive.json (+ bandwidth/compute for the roofline).

Outputs (results/plots/): m2_decode_time, m2_decode_bandwidth, m2_decode_roofline (.svg + .png)
Run:  uv run python -m bench.plot_m2
"""

from __future__ import annotations

import numpy as np

from bench.plotting import INK_2, SERIES, load, plt, save, style

SHAPE_LABEL = {"llama3.2-1b": "Llama-3.2-1B (32q/8kv, D=64)",
               "qwen2.5-1.5b": "Qwen2.5-1.5B (12q/2kv, D=128)",
               "llama3-8b": "Llama-3-8B (32q/8kv, D=128)"}
IMPL = {"metal_naive": ("ours: naive", "-"), "mlx_sdpa": ("mx.fast SDPA", "--")}


def decode_flops(Hq: int, L: int, D: int) -> int:
    """QK^T (2LD) + PV (2LD) per query head; softmax's O(L) work is ignored."""
    return 4 * Hq * L * D


def _rows(d, shape, impl, mode="batched"):
    return [r for r in d["rows"] if r["shape"] == shape and r["impl"] == impl and r["mode"] == mode]


def decode_time(d: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, shape in enumerate(SHAPE_LABEL):
        for impl, (lab, ls) in IMPL.items():
            rs = _rows(d, shape, impl)
            ax.plot([r["L"] for r in rs], [r["median_s"] * 1e6 for r in rs], ls, marker="o", color=SERIES[i],
                    label=f"{lab}, {shape}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Context length L (tokens in the KV cache)")
    ax.set_ylabel("Time per decode step, one layer (µs)")
    ax.set_title("Decode attention latency, fp16, B = 1 (batched timing)", loc="left")
    ax.legend(fontsize=6.5, ncol=2)
    save(fig, "m2_decode_time")


def decode_bandwidth(d: dict, peak: float) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.0), sharey=True)
    for ax, shape in zip(axes, SHAPE_LABEL):
        for j, (impl, (lab, ls)) in enumerate(IMPL.items()):
            rs = _rows(d, shape, impl)
            ax.plot([r["L"] for r in rs], [r["gbps_median"] for r in rs], "-o", color=SERIES[j], label=lab)
        ax.axhline(peak, color=INK_2, ls=":", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_title(SHAPE_LABEL[shape], loc="left", fontsize=8)
        ax.set_xlabel("L")
    axes[0].set_ylabel("KV bytes / time (GB/s)")
    axes[0].set_ylim(0, 100)
    axes[0].legend(fontsize=7, loc="upper left")
    save(fig, "m2_decode_bandwidth")


def decode_roofline(d: dict, bw: dict, cp: dict) -> None:
    beta = bw["summary"]["peak_read_gbps"]
    pi = cp["summary"]["matmul_best_tflops_fp16"] * 1e3
    ai = np.logspace(0, 2.5, 300)
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.plot(ai, np.minimum(ai * beta, pi), color=INK_2, lw=1.5, label=f"roof: {beta:.1f} GB/s, {pi / 1e3:.2f} TFLOP/s fp16")
    L = 32768
    for i, shape in enumerate(SHAPE_LABEL):
        for impl, marker in (("metal_naive", "o"), ("mlx_sdpa", "s")):
            r = [x for x in _rows(d, shape, impl) if x["L"] == L][0]
            flops = decode_flops(r["Hq"], L, r["D"])
            x = flops / r["kv_bytes"]
            y = flops / r["median_s"] / 1e9
            ax.plot([x], [y], marker, color=SERIES[i], markersize=8, markeredgecolor="white",
                    label=f"{IMPL[impl][0]}, {shape}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 300)
    ax.set_ylim(10, 5000)
    ax.axvline(pi / beta, color=INK_2, ls=":", lw=1)
    ax.text(pi / beta * 1.08, 1500, f"ridge {pi / beta:.0f} FLOP/B", fontsize=7.5, color=INK_2)
    ax.set_xlabel("Arithmetic intensity (FLOP / byte of KV cache) = Hq / Hkv for fp16")
    ax.set_ylabel("GFLOP/s")
    ax.set_title(f"Decode attention on the measured roofline (L = {L})", loc="left")
    # Opaque legend in the empty lower-right corner (the ridge label sits above it, under the flat roof).
    ax.legend(fontsize=6.5, loc="lower right", frameon=True, framealpha=1.0, facecolor="white",
              edgecolor="#d4d3ce")
    save(fig, "m2_decode_roofline")


def main() -> None:
    style()
    d = load("decode_naive")
    bw, cp = load("bandwidth"), load("compute")
    decode_time(d)
    decode_bandwidth(d, bw["summary"]["peak_read_gbps"])
    decode_roofline(d, bw, cp)
    print("wrote results/plots/m2_*")


if __name__ == "__main__":
    main()
