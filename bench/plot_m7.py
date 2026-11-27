"""Plot Milestone-7 figures from results/e2e.json.

Outputs (results/plots/): m7_tokens_per_s, m7_attention_share, m7_memory
Run:  uv run python -m bench.plot_m7
"""

from __future__ import annotations

from bench.plotting import INK, INK_2, SERIES, load, plt, save, style

KIND = {"stock": ("mlx-lm stock (mx.fast SDPA)", SERIES[1], "--"), "fp16": ("ours, fp16 cache", SERIES[0], "-"),
        "int8": ("ours, int8 cache", SERIES[2], "-"), "k8v4": ("ours, K int8 / V int4", SERIES[3], "-"),
        "no_attn": ("no decode attention (timing only)", INK_2, ":")}


def tokens(d: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    for kind, (lab, col, ls) in KIND.items():
        rs = [r for r in d["rows"] if r["kind"] == kind]
        ax.plot([r["L"] for r in rs], [r["tokens_per_s"] for r in rs], marker="o", ls=ls, color=col, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Context length (tokens in the KV cache)")
    ax.set_ylabel("Decode tokens / s")
    ax.set_ylim(0, None)
    ax.set_title("Qwen2.5-1.5B-Instruct-4bit, greedy decode, B = 1", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    save(fig, "m7_tokens_per_s")


def attention_share(d: dict) -> None:
    Ls = sorted({r["L"] for r in d["rows"]})
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for kind in ("stock", "fp16"):
        share = []
        for L in Ls:
            t = next(r for r in d["rows"] if r["L"] == L and r["kind"] == kind)["median_step_s"]
            t0 = next(r for r in d["rows"] if r["L"] == L and r["kind"] == "no_attn")["median_step_s"]
            share.append(100 * (t - t0) / t)
        ax.plot(Ls, share, "-o", color=KIND[kind][1], label=KIND[kind][0])
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Context length")
    ax.set_ylabel("Decode attention share of a step (%)")
    ax.set_title("Attention's share of decode time (Amdahl's f)", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    save(fig, "m7_attention_share")


def memory(d: dict) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for kind in ("stock", "fp16", "int8", "k8v4"):
        rs = [r for r in d["rows"] if r["kind"] == kind]
        ax.plot([r["L"] for r in rs], [r["kv_cache_bytes"] / 2**20 for r in rs], marker="o", color=KIND[kind][1],
                ls=KIND[kind][2], label=KIND[kind][0])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Context length")
    ax.set_ylabel("KV cache (MiB, all 28 layers)")
    ax.legend(fontsize=7)
    save(fig, "m7_memory")


def main() -> None:
    style()
    d = load("e2e")
    tokens(d)
    attention_share(d)
    memory(d)
    print("wrote results/plots/m7_*")


if __name__ == "__main__":
    main()
