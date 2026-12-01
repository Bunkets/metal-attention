# Chapter 7 outline
Code commit: **8b8b894** (`git show 8b8b894:<path>`). Listings via code-listing + numbered(start)[...] verbatim.
IMPORTANT measurement note: the results of this chapter were first produced ON BATTERY (owner-approved override;
kept in results/battery-2026-11-26/). They were RE-RUN ON AC on a quiet machine (2026-12-01; harness waits for
>=300 s without input and 1-min load <= 4.0); results/e2e.json is now the AC run and the cited data. One provenance
aside (part1, Motivation) gives bench/compare_battery.py's numbers for e2e.json (20 rows, median 0.998, range
0.96–1.17, 90% within ±10%; no_attn rows 8–17% slower on battery). Two rounds per point: quote ranges
(round_medians_s) where rounds disagree. Headline claims are cross-checked by interleaved A/B sessions
(results/ab_summary.json, bench/ab_sessions.py) in part3's section "How sure are the headline claims?"
(<sec:ab-sessions>).
Earlier chapters 0–4 taught: roofline & measuring; Metal kernels & reductions; attention & KV cache & decode
intensity Hq/Hkv; online softmax, split-K, v6 kernel (GQA head chunks in one threadgroup, register cliff,
compile-time loops); paged KV cache. Refer back by section; do not re-teach.
Numbers ONLY from results/e2e.json and results/kv_quant_quality.json (+ decode_flash.json for kernel-level
comparison). Figures: results/plots/m7_tokens_per_s.svg, m7_attention_share.svg, m7_memory.svg.
Code: src/metal_attention/integration/mlx_lm_patch.py, examples/generate.py, tests/test_integration.py,
bench/e2e.py, bench/plot_m7.py, the cap/length change in kernels/decode_online.metal and
decode_split_gqa_tg.metal and ops/attention.py (decode_attention(length=...)). mlx-lm==0.32.2 internals
quoted only as described in mlx_lm_patch.py's docstring (do not paste mlx-lm source; describe it).
PROGRESS.md bugs #19, #22 and the whole log for the retrospective.

New terms: autoregressive decode loop (recall), transformer block anatomy (attention, MLP, norms, residual,
embedding, LM head), monkey-patching, prompt cache, prefill chunking, tokens/s, peak memory, Amdahl's law,
end-to-end vs kernel-level speedup.

## part1.typ
= Learning objectives / = Prerequisites and where this fits
= Motivation (attention share of a decode step grows with context: from e2e.json no_attn vs stock/fp16)
= Anatomy of a decode step (transformer block; where attention sits; what else runs: 4-bit weight matmuls,
  norms, MLP, LM head; why weights dominate at short context: bytes of a 4-bit 1.5B model per token vs KV bytes —
  derive from config: 28 layers, 2 KV heads, D=128 → 2·28·2·128·2 = 28 KiB per token)
= How mlx-lm runs attention (Attention module → helper → mx.fast SDPA; KVCache step-256 growth and the slice it
  returns; why slicing would copy for our kernels (ensure_row_contiguous) → the cap/length change)

## part2.typ
= Integrating a custom op (mlx_lm_patch.py walkthrough: patched helper, routing rule decode vs prefill,
  MetalKVCache, MetalQuantKVCache, attribute-name collision bug #19, patch/unpatch idempotence)
= Verifying correctness end to end (teacher forcing; logits & perplexity: ours fp16 22.596 vs stock 22.593,
  top-1 99.6%; greedy text identical; tests/test_integration.py; quantized caches' quality recap from Ch. 5)
= examples/generate.py walkthrough

## part3.typ
= Results (tokens/s figure; KV memory figure; ours fp16 ties stock at L=512 and is 2.7–10.0% slower in tok/s at 2048–16384 (exact per-L ratios from e2e.json; A/B at 2048: 1.026) — report exact
  ranges and say why we think so only with evidence (kernel-level ratios from decode_flash.json at matching
  shapes; per-call overheads); quantized caches slower (bug #22))
= Amdahl's law with our numbers (derive speedup = 1/((1-f)+f/s); f from attention-share figure; what a 2×
  faster attention kernel would buy at 512 vs 16384 tokens; compare kernel-level vs end-to-end)
= Retrospective of the whole project (what worked, what did not, the bug log as a curriculum — summarize the
  23 entries by theme: measurement, resource limits, numerics; honest list of limitations: first run on battery
  in Ch. 5–7 (re-run on AC), short-L overhead, quantized speed, M0/M1 cold measurements revised)
= How sure are the headline claims? <sec:ab-sessions> (between-session variation, Ch. 0 re-run numbers; interleaved
  A/B method of bench/ab_sessions.py; figure ab_ratios.svg; table of 12 comparisons; what each headline claim becomes)
= What I'd do next (amortize per-key work; KIVI-style per-channel keys; fused quantize-on-append kernel;
  paged+quantized in the model; prefill kernel; MMA tuning)
= Summary / = Exercises (6–10, graded; Amdahl calcs, weights-vs-KV bytes, design a fused append kernel,
  extend patch to another mlx-lm model) / = Glossary
= Further reading (ONLY certain: Amdahl, "Validity of the single processor approach to achieving large scale
  computing capabilities", AFIPS 1967; MLX documentation; mlx-lm repository. Verify; omit doubt.)
#appendix[ = Solutions to exercises ]
