# Chapter 5 outline
Code commit: **8b8b894** (`git show 8b8b894:<path>`). Listings via code-listing + numbered(start)[...] verbatim.
IMPORTANT measurement note: the speed results of this chapter were first produced ON BATTERY POWER (2026-11-26;
charger not delivering power). They were RE-RUN ON AC on a quiet machine (2026-12-01; bench/harness.py
require_ac_power + wait_for_quiet); results/decode_quant.json and results/e2e.json are now the AC files and the
cited data. Battery files are kept in results/battery-2026-11-26/ and compared by bench/compare_battery.py
(comparison.json; decode_quant: 76 rows, battery/AC median ratio 1.035, range 0.95–2.22, 72% within ±10%). Say
so once (part1 motivation aside). Accuracy/memory results are deterministic and identical in both runs;
kv_quant_quality.json was measured without timing (on battery; irrelevant). Interleaved A/B ratios
(results/ab_summary.json: int8_vs_fp16, k8v4_vs_fp16 at L32768 for qwen2.5-1.5b and llama3-8b) back the signs
of the speed claims.
Earlier chapters 0–4 taught: roofline & measuring; Metal kernels & reductions; attention & KV cache & decode
intensity Hq/Hkv; online softmax, split-K, v6 kernel (GQA head chunks in one threadgroup, register cliff,
compile-time loops); paged KV cache. Refer back by section; do not re-teach.
Numbers ONLY from results/decode_quant.json (speed, memory, synthetic accuracy) and results/kv_quant_quality.json
(real model: Qwen2.5-1.5B-Instruct-4bit, teacher-forced perplexity; kv_quant_quality was measured WITHOUT timing,
power state irrelevant). Figures: results/plots/m5_quant_speedup.svg, m5_quant_memory.svg, m5_quant_quality.svg,
m5_channel_outliers.svg. Code: src/metal_attention/kv_cache/quant.py, quant_cache.py (QuantKVCache,
QuantPagedKVCache via _write/_copy_block hooks), kernels/decode_quant.metal (KBITS/VBITS, PAGED flag, vector code
loads), ops/quant.py, tests/test_quant.py, bench/decode_quant.py, bench/kv_quant_quality.py, bench/plot_m5.py.
PROGRESS.md bugs #19, #20, #21, #22.

New terms: number formats (fp32/fp16/bf16 bit layouts; int8/int4), quantization, dequantization, code, scale,
zero point, symmetric vs asymmetric, group-wise quantization, group size, quantization error (≤ half a step),
bit packing (nibbles), fused dequantization, quantize-on-append, outlier channel, perplexity, teacher forcing,
top-1 agreement, fake quantization.

## part1.typ
= Learning objectives / = Prerequisites and where this fits
= Motivation (KV bytes per token: fp16 256 B vs int8 144 vs int4 80 vs k8v4 112 per KV head (D=128,
  group 32); a memory-bound op should speed up proportionally — the hypothesis this chapter tests)
= Number formats (fp32/fp16/bf16 bit layouts with a worked encoding by hand; integers; dynamic range vs
  precision; why bf16 exists)
= Quantization from first principles (affine map x ≈ c·s + z; symmetric vs asymmetric; error bound ≤ s/2 with
  proof; worked example by hand on a group of 8 numbers, int4; group-wise scales and the outlier problem;
  storing scale/zero in fp16 — quantize with the STORED values for consistency)
= Bit packing (int4 nibbles: element 2i low, 2i+1 high; worked byte by hand; bytes-per-token formula and table)

## part2.typ
= The quantized cache (quant.py quantize/dequantize; QuantKVCache & quantize-on-append; QuantPagedKVCache via
  the storage hooks of Ch. 4)
= Fusing dequantization into attention (decode_quant.metal: what changed vs v6 — dequant_slice with vector code
  loads, KBITS/VBITS, PAGED flag selecting the row address; why decoded floats never touch memory)
= Testing (kernel vs fp64 attention on the DEQUANTIZED cache — separates kernel bugs from quantization error;
  error-bound tests; nibble order; paged vs contiguous)
= Accuracy on synthetic data (decode_quant.json accuracy: iid vs outlier-channel keys; k_only vs v_only)

## part3.typ
= Accuracy on a real model (kv_quant_quality.json: perplexity table; the int4 collapse; fake-quant isolation:
  K int4 → 3654, V int4 → 22.74; channel outlier statistics figure (K up to 72×, V ≤ 3.8×); WHY keys vs values
  differ (keys enter a dot product whose error is amplified by softmax's exponential; outlier channels force
  large group ranges; values are averaged); the k8v4 format: +0.8% perplexity at 44% of fp16 bytes; mention
  per-channel key quantization (KIVI) only if you can cite it with certainty — otherwise describe the idea
  without a citation)
= Speed (speedup figure + table: mostly ≤ 1× except Llama-3-8B at long L; bug #21 diagnosis — only kernels
  whose quantized work floor lies below the fp16 time gain from fewer bytes; being at the roof is neither
  necessary (Llama-3-8B at 4K: 78% of the roof, still 1.11–1.13x faster) nor sufficient (Llama-3.2-1B at 32K
  is at 97% of the roof but still loses); tie to roofline: dequant adds per-key work to a kernel that is
  already near the per-key compute/latency limit for small GROUP shapes; be explicit about what is measured vs
  inferred; ranges of round medians; A/B ratios; the battery-era Qwen L=1024 artifact as a lesson)
= Memory (memory figure; what you can fit in a fixed budget)
= Bugs and lessons (#19 duck typing, #20 int4 keys, #21 compression is not speed, #22 quantize-on-append cost)
= Summary / = Exercises (8–12, graded; incl. quantize by hand, packing, error bound proof, choose group size,
  design symmetric int8 variant, predict speedup from roofline position) / = Glossary
= Further reading (ONLY certain sources; e.g. IEEE 754; Dettmers et al. "LLM.int8()" (arXiv:2208.07339) for
  outlier features; verify every citation or omit)
#appendix[ = Solutions to exercises ]
