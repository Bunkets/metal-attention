# Chapter 3 outline (shared contract for all three part files)

Code commit: **a0b60be** (`git show a0b60be:<path>`). Numbers ONLY from results/decode_flash.json,
results/decode_experiments.json (plus bandwidth.json summary.peak_read_gbps = 83.6 and decode_naive.json
for recall). Figures: results/plots/m3_optimization_log.svg, m3_bandwidth_vs_L.svg, m3_group_cliff.svg,
m3_splits_sweep.svg. Listings via code-listing + numbered(start)[...] (verbatim).
Code: src/metal_attention/kernels/decode_common.metal, decode_online.metal (v1), decode_split.metal (v2),
decode_merge.metal, decode_split_gqa.metal (v3 when HPT=GROUP; v4 when HPT≤4), decode_split_gqa_tg.metal
(v5; v6 = VEC), ops/attention.py (choose_splits, decode_attention, variants, AUTO_SINGLE_KERNEL_MAX_L),
tests/test_decode_flash.py, bench/decode_flash.py, bench/decode_experiments.py, bench/plot_m3.py.
PROGRESS.md bugs #10–#15 are this chapter's lab notebook — tell them as the story of the chapter.
Earlier: Ch. 0 (roofline, measuring), Ch. 1 (reductions, simd_sum, softmax, register arrays), Ch. 2
(attention math, KV cache, decode is memory-bound at intensity Hq/Hkv, naive kernel and why slow,
hot-GPU protocol). Refer back; don't re-teach.

New terms: online softmax, running max / running sum, rescaling, partial state (m, z, acc), associative
merge (a monoid!), split-K / flash decoding, occupancy (more precisely than Ch. 0), register pressure
& spilling (state honestly what we measured vs inferred), loop unrolling, dynamic indexing of register
arrays, cache reuse across threadgroups vs within a threadgroup, vector load, dispatch heuristics.

## part1.typ
= Learning objectives / = Prerequisites and where this fits
= Motivation (naive 18–26 GB/s at L=32768 vs SDPA ~68–79; target: the roof 83.6 GB/s)
= Online softmax (the one-pass recurrence; derivation from the definition; worked example BY HAND on
  scores [2, 1, 3] with scalar values — show m, z, acc after each step and that the result equals the
  two-pass softmax; VERIFY with python)
= Proof that it is exact (invariant: after processing keys 1..j, z_j = Σ e^{s_i - m_j} and
  acc_j = Σ e^{s_i - m_j} v_i — induction; final division gives softmax; note on -inf start and the
  rescale() helper that avoids (-inf)-(-inf))
= Merging partial results (merge rule for two disjoint key sets; proof; associativity & commutativity
  → any split tree works (monoid); identity element (-inf, 0, 0); numerical stability argument)

## part2.typ
= Version 1: one pass, coalesced (decode_online.metal walkthrough; lane-splits-D layout: lane i owns
  elements [iE, iE+E); one key row = one coalesced 256-byte read for D=128 fp16; cetz diagram;
  SIMD-groups stride over keys; threadgroup merge; results v0→v1)
= Why split-K (B·Hq threadgroups vs 10 cores; occupancy; Little's-law argument from Ch. 0)
= Version 2: split-K + merge kernel (decode_split.metal, decode_merge.metal, choose_splits; result:
  v2 is often SLOWER than v1 — the surprise)
= Diagnosing v2 (bug #10: timing the two kernels separately; bug #11: bytes really moved — GQA
  redundancy arithmetic 6 × 33.5 MB / 2.21 ms ≈ 91 GB/s; the splits-sweep figure)
= Version 3: share K/V across the GQA group (decode_split_gqa.metal; per-thread state per head)

## part3.typ
= The register cliff (bug #12: group-cliff figure; v3 fast for GROUP ≤ 5, ~2.7× slower ≥ 6; what
  registers/occupancy/spilling are — state carefully that the mechanism is inferred, not observed with
  a profiler; v4 = cap heads per threadgroup at 4; why v4 alone fails (2× traffic); v5 = head chunks
  inside one threadgroup sharing rows via the core's cache; bug #14: runtime loop bounds kill unrolling
  — the fix; the corrected v6 curve in the cliff figure)
= Version 6: vector loads (no measurable gain; why that is plausible; honest)
= Putting it together: results (optimization-log figure, bandwidth-vs-L figure; % of the 83.6 GB/s
  roof at L=32768 per shape; ratio vs SDPA by L from summary.ratio_auto_vs_sdpa_by_L; short-L
  overhead-bound regime and the "auto" dispatch threshold 2048; what limits us at short L)
= Bugs and lessons (#10–#15, PROGRESS numbering)
= Summary
= Exercises (8–12: online softmax by hand, prove merge associativity, split-count reasoning, bytes-moved
  calculations, register budget estimate, modify choose_splits, implement a different HPT, predict a new
  GROUP; graded)
= Glossary
= Further reading (ONLY certain: Milakov & Gimelshein, "Online normalizer calculation for softmax",
  2018, arXiv:1805.02867; Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with
  IO-Awareness", NeurIPS 2022, arXiv:2205.14135; Tri Dao, Daniel Haziza, Francisco Massa, Grigory
  Sizov, "Flash-Decoding for long-context inference", PyTorch blog / Stanford CRFM, 2023 (blog post —
  cite as such, verify); Dao, "FlashAttention-2", arXiv:2307.08691. Verify; omit any doubt.)
#appendix[ = Solutions to exercises ]
