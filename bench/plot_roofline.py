"""Plot Milestone-0 figures from results/bandwidth.json and results/compute.json.

Outputs (results/plots/): roofline, bandwidth_vs_size, thread_sweep,
dispatch_overhead, matmul_throughput   (.svg + .png)
Run:  uv run python -m bench.plot_roofline
"""

from __future__ import annotations

import numpy as np

from bench.plotting import INK_2, SERIES, load, plt, save, style


def roofline(bw: dict, cp: dict) -> None:
    peak_bw = bw["summary"]["peak_read_gbps"]                 # GB/s
    roofs = [
        ("FMA probe, fp16", cp["summary"]["fma_peak_tflops_fp16"] * 1e3, SERIES[1]),
        ("FMA probe, fp32", cp["summary"]["fma_peak_tflops_fp32"] * 1e3, SERIES[0]),
    ]
    ai = np.logspace(-2, 3, 400)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for label, peak, color in roofs:
        y = np.minimum(ai * peak_bw, peak)
        ax.plot(ai, y, color=color, label=f"{label}: {peak / 1e3:.2f} TFLOP/s")
        ridge = peak / peak_bw
        ax.plot([ridge], [peak], "o", color=color, markersize=6, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"ridge ≈ {ridge:.0f} FLOP/B", (ridge, peak), textcoords="offset points",
                    xytext=(6, -14), color=INK_2, fontsize=8)
    # Measured matmul points: AI = 2n^3 / (3 n^2 * itemsize)  (compulsory traffic only)
    sizes = {"float32": 4, "float16": 2}
    markers = {"float32": "s", "float16": "^"}
    for dt, color in (("float32", SERIES[0]), ("float16", SERIES[1])):
        rows = [r for r in cp["matmul"] if r["dtype"] == dt]
        x = [2 * r["n"] ** 3 / (3 * r["n"] ** 2 * sizes[dt]) for r in rows]
        y = [r["tflops_median"] * 1e3 for r in rows]
        ax.plot(x, y, markers[dt], color=color, markeredgecolor="white", markersize=7,
                label=f"mx.matmul {dt} (n = 256…4096)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP per byte of DRAM traffic)")
    ax.set_ylabel("Attainable performance (GFLOP/s)")
    ax.set_title(f"Measured roofline, Apple M2 (memory roof {peak_bw:.0f} GB/s)", loc="left")
    ax.set_ylim(1, 1e4)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "roofline")


def bandwidth_vs_size(bw: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, kind in zip(axes, ("read", "copy")):
        impls = sorted({r["impl"] for r in bw["sweep"] if r["kind"] == kind})
        i = 0
        for impl in impls:
            for mode, ls in (("batched", "-"), ("single", "--")):
                rows = [r for r in bw["sweep"] if r["kind"] == kind and r["impl"] == impl and r["mode"] == mode]
                ax.plot([r["size_mib"] for r in rows], [r["gbps_median"] for r in rows], ls,
                        marker="o", color=SERIES[i], label=f"{impl} ({mode})")
            i += 1
        ax.axhline(bw["summary"]["apple_spec_gbps"], color=INK_2, lw=1, ls=":")
        ax.text(1, bw["summary"]["apple_spec_gbps"] + 2, "Apple spec 100 GB/s", fontsize=7, color=INK_2)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Data size (MiB)")
        ax.set_title(f"{kind}", loc="left")
        ax.legend(fontsize=6.5, loc="lower right")
    axes[0].set_ylabel("Effective bandwidth (GB/s)")
    axes[0].set_ylim(0, 110)
    save(fig, "bandwidth_vs_size")


def thread_sweep(bw: dict) -> None:
    rows = bw["thread_sweep"]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot([r["n_threads"] for r in rows], [r["gbps_median"] for r in rows], "-o", color=SERIES[0])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Threads in the grid")
    ax.set_ylabel("Read bandwidth (GB/s)")
    ax.set_ylim(0, 100)
    ax.set_title("Reading 256 MiB: bandwidth needs parallelism", loc="left")
    save(fig, "thread_sweep")


def dispatch_overhead(bw: dict) -> None:
    rows = bw["dispatch_overhead"]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot([r["calls_per_eval"] for r in rows], [r["median_s"] * 1e6 for r in rows], "-o", color=SERIES[0])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Kernel calls per mx.eval")
    ax.set_ylabel("Time per call (µs)")
    ax.set_title("Fixed cost of a tiny kernel, amortized by batching", loc="left")
    save(fig, "dispatch_overhead")


def matmul_throughput(cp: dict) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for i, dt in enumerate(("float32", "float16", "bfloat16")):
        rows = [r for r in cp["matmul"] if r["dtype"] == dt]
        ax.plot([r["n"] for r in rows], [r["tflops_median"] for r in rows], "-o", color=SERIES[i], label=dt)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Matrix size n (n×n @ n×n)")
    ax.set_ylabel("TFLOP/s")
    ax.set_title("mx.matmul throughput", loc="left")
    ax.legend()
    save(fig, "matmul_throughput")


def main() -> None:
    style()
    bw, cp = load("bandwidth"), load("compute")
    roofline(bw, cp)
    bandwidth_vs_size(bw)
    thread_sweep(bw)
    dispatch_overhead(bw)
    matmul_throughput(cp)
    print("wrote results/plots/")


if __name__ == "__main__":
    main()
