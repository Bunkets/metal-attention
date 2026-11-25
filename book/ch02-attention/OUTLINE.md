# Chapter 2 outline (shared contract for all three part files)

Code commit: **7abc061** (`git show 7abc061:<path>`). Numbers ONLY from results/decode_naive.json (plus
results/bandwidth.json summary.peak_read_gbps = 83.6 and results/compute.json summary.matmul_best_tflops_fp16
= 3.16 for roofline placement). Figures: results/plots/m2_decode_time.svg, m2_decode_bandwidth.svg,
m2_decode_roofline.svg. Listings via `code-listing` + `numbered(start)[...]` as in Ch. 0/1 (verbatim).
Relevant code: src/metal_attention/reference.py (attention, decode_attention, softmax),
src/metal_attention/kernels/decode_naive.metal, src/metal_attention/ops/attention.py,
tests/test_attention.py, bench/decode_naive.py, bench/attention_shapes.py, bench/plot_m2.py,
bench/harness.py (gpu_heat, rewarm), PROGRESS.md bug #9.
Earlier chapters: Ch. 0 (execution model, roofline, benchmarking), Ch. 1 (metal_kernel mechanics,
reductions incl. threadgroup_reduce in reduce_common.metal, softmax kernels, latency- vs bandwidth-bound
diagnosis). Refer back; don't re-teach.

The reader knows NO machine learning. Build attention from zero with tiny worked examples.

New terms (define at first use): token, embedding / hidden vector, transformer layer (only as much as
needed), query/key/value, projection matrices W_Q W_K W_V, dot-product similarity, attention weights,
scaled dot-product attention, the 1/sqrt(d) scale (variance argument), head, head dimension D, multi-head
attention (MHA), grouped-query attention (GQA), multi-query attention (MQA), group size Hq/Hkv,
autoregressive generation, prefill vs decode, causal mask, KV cache, context length L, batch B,
memory-bound decode, arithmetic intensity of decode (= Hq/Hkv FLOP/byte for fp16 — derive),
DVFS / GPU clock scaling (from bug #9), hot vs cold GPU timing.

## part1.typ
= Learning objectives
= Prerequisites and where this fits
= Motivation (number: naive kernel 18–33 GB/s vs SDPA up to 84.2 GB/s at L=32768; one layer of
  Llama-3-8B-shaped attention at L=32768 takes 6709 µs naive vs 1594 µs SDPA — and a model has many
  layers: say so carefully without inventing layer counts unless you derive from a cited config;
  safest: "per layer")
= Attention as a soft dictionary lookup (intuition: query matched against keys, weights from softmax,
  output = weighted mix of values; tiny worked example by hand: 3 tokens, D=2, compute scores,
  softmax, output — VERIFY numerically with python)
= Scaled dot-product attention, precisely (matrix form softmax(QK^T/√D)V; shapes; derivation of the
  1/√D scale: if q,k have iid zero-mean unit-variance components, Var(q·k) = D; show step by step;
  what goes wrong without it (softmax saturates))
= Many heads: MHA, GQA, MQA (why multiple heads; the KV-head sharing; index map kvh = h // (Hq/Hkv);
  cetz diagram of 8 query heads sharing 2 KV heads; our shapes table from bench/attention_shapes.py)

## part2.typ
= Generating text one token at a time (autoregressive loop; prefill vs decode; causal mask and the
  "lower-right" alignment used by reference.attention and MLX's "causal" mask; why decode re-uses past
  K/V → the KV cache; layout (B, Hkv, L, D); KV bytes per token per layer = 2·Hkv·D·itemsize, worked
  numbers for our three shapes; growth with L)
= Why decode is memory-bound (FLOP count 4·Hq·L·D (state what is ignored), bytes 2·Hkv·L·D·2,
  intensity = Hq/Hkv FLOP/byte; place on Ch. 0's roofline: ridge ≈ 38 FLOP/B → deeply memory-bound;
  lower bound time = bytes/β: compute it for each shape at L=32768 and compare to measurements)
= The reference implementation (reference.py attention + decode_attention walkthrough; float64; GQA
  via np.repeat; causal via positions; tests that pin it to mx.fast SDPA)

## part3.typ
= A first decode kernel (decode_naive.metal line by line: one threadgroup per (b, head); phase 1
  scores with strided keys; the uncoalesced access pattern — quantify bytes apart; device scratch
  `scores`; phase 2; the mem_device barrier before phase 3; phase 3 uses only D threads; recomputes exp
  L times per thread; ops/attention.py wrapper (_check, template D and GROUP, two outputs))
= Testing it (the sweep in tests/test_attention.py; tolerances per dtype and why)
= Results (figures; hot vs cold timing discovery (bug #9) — tell the story with the numbers from
  PROGRESS.md; latency vs L; GB/s vs L; roofline placement; diagnosis of why naive is slow: count
  threadgroups vs GPU cores (B·Hq = 32 or 12), uncoalesced keys, scratch round trip, idle threads;
  the L=32768 Llama-3-8B drop to 20.0 GB/s — report it, do not invent a cause; offer hypotheses
  clearly labelled; what Chapter 3 will fix)
= Bugs and lessons (#9 hot GPU, plus any M2 items; PROGRESS numbering)
= Summary
= Exercises (8–12: attention by hand, scale derivation variant, KV-cache sizing for a given model,
  intensity for MQA/MHA, causal mask indices, kernel-reading questions, coding: add an optional
  causal-free "sliding window" to the reference, predict naive time for a new shape; graded)
= Glossary
= Further reading (ONLY certain: Vaswani et al. "Attention Is All You Need", NeurIPS 2017,
  arXiv:1706.03762; Ainslie et al. "GQA: Training Generalized Multi-Query Transformer Models from
  Multi-Head Checkpoints", 2023, arXiv:2305.13245; Shazeer "Fast Transformer Decoding: One Write-Head
  is All You Need", 2019, arXiv:1911.02150 — verify each id; omit any doubt)
#appendix[ = Solutions to exercises ]
