"""Plot the interleaved A/B ratios of results/ab_summary.json (bench.ab_sessions).

One row per comparison: every session median (dots), the median over sessions (bar),
and the pooled p10..p90 of all rounds (line). Ratio = time(ours) / time(baseline); < 1: ours faster.
Output: results/plots/ab_ratios.{svg,png}
Run:  uv run python -m bench.plot_ab
"""

from __future__ import annotations

from bench.plotting import INK, INK_2, SERIES, load, plt, save, style

LABEL = {"v6_vs_sdpa": "v6 vs SDPA", "auto_vs_sdpa": "auto vs SDPA", "paged_bs16_vs_contiguous": "paged (bs 16) vs contiguous",
         "int8_vs_fp16": "int8 vs fp16", "k8v4_vs_fp16": "K8/V4 vs fp16", "e2e_fp16_vs_stock": "end to end: ours vs stock"}


def main() -> None:
    d = load("ab_summary")
    cs = d["comparisons"]
    style()
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(cs) + 0.9))
    for i, c in enumerate(cs):
        y = len(cs) - 1 - i
        col = SERIES[0] if c["ours_faster_in_every_session"] else SERIES[1] if c["ours_slower_in_every_session"] else INK_2
        ax.plot([c["pooled_round_p10"], c["pooled_round_p90"]], [y, y], color=col, lw=1.2, alpha=0.5)
        ax.scatter(c["session_median_ratios"], [y] * len(c["session_median_ratios"]), s=10, color=col, zorder=3)
        ax.plot([c["median_of_session_medians"]] * 2, [y - 0.3, y + 0.3], color=INK, lw=1.4, zorder=4)
    kind, shape, L = zip(*(c["name"].split("/") for c in cs))
    ax.set_yticks(range(len(cs)))
    ax.set_yticklabels([f"{LABEL.get(k, k)}  ·  {s}  ·  {l}" for k, s, l in zip(kind, shape, L)][::-1], fontsize=7)
    ax.axvline(1.0, color=INK_2, lw=0.9)
    ax.set_xlabel("time(ours) / time(baseline)   (< 1: ours faster)")
    ax.set_title(f"Interleaved A/B ratios, {d['n_sessions']} sessions: dots = session medians, "
                 "bar = median, line = p10–p90 of rounds", loc="left", fontsize=8)
    save(fig, "ab_ratios")


if __name__ == "__main__":
    main()
