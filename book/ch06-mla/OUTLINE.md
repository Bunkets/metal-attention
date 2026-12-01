# Chapter 6 outline
Code commit: **8b8b894** (`git show 8b8b894:<path>`). Listings via code-listing + numbered(start)[...] verbatim.
Measurement note: the results of this chapter were first produced ON BATTERY POWER (2026-11-26; owner-approved
because the charger was not delivering power). They were RE-RUN ON AC POWER on a quiet machine (2026-12-01;
bench/harness.py require_ac_power + wait_for_quiet); results/decode_mla.json is now the AC run and is what the text
cites. The battery file is kept in results/battery-2026-11-26/ and compared by bench/compare_battery.py
(comparison.json: 39 rows, median battery/AC ratio 1.008, range 0.93–1.13, 95% within ±10%). Say so once, in the
Results pitfall, as a lesson; quote ranges (round_medians_s) where results disagree with each other.
Earlier chapters 0–4 taught: roofline & measuring; Metal kernels & reductions; attention & KV cache & decode
intensity Hq/Hkv; online softmax, split-K, v6 kernel (GQA head chunks in one threadgroup, register cliff,
compile-time loops); paged KV cache. Refer back by section; do not re-teach.
Numbers ONLY from results/decode_mla.json (+ bandwidth.json / compute.json roofs). Figures:
results/plots/m6_mla_time.svg, m6_kv_bytes.svg, m6_mla_roofline.svg. Model configs: results/decode_mla.json
"models" (DeepSeek-V2-Lite: 16 heads, kv_lora_rank 512, rope 64, nope 128, v 128, 27 layers; DeepSeek-V2: 128
heads, 60 layers; source URLs in the JSON). Code: reference.py (rope, mla_decode_naive, mla_absorb_query,
mla_decode_absorbed, mla_kv_bytes_per_token), kernels/decode_mla.metal (staged), kernels/decode_mla_mma.metal
(simdgroup_matrix), ops/mla.py, tests/test_mla.py, bench/decode_mla.py, bench/plot_m6.py. PROGRESS.md bugs #16,
#17, #18, #23.

New terms: low-rank projection, latent vector, down/up projections W_DKV / W_UK / W_UV, rotary position embedding
(RoPE), decoupled RoPE, weight absorption, compute-bound decode, matrix multiply-accumulate (MMA),
simdgroup_matrix, tile, threadgroup memory staging, pipeline limits (max threads per threadgroup per kernel,
32 KiB threadgroup memory).

## part1.typ
= Learning objectives / = Prerequisites and where this fits
= Motivation (KV bytes per token per layer: MLA 1152 B vs 10240 B for the same model without MLA; m6_kv_bytes)
= Low-rank compression of the KV cache (c_j = W_DKV h_j; keys/values reconstructed by W_UK, W_UV; rank argument;
  worked tiny example by hand)
= RoPE and why it breaks compression (rotation per position; relative-position property with proof;
  RoPE between W_UK and the dot product prevents absorption; decoupled RoPE key kr_j shared by heads)
= Weight absorption (full derivation: q·(W_UK c) = (W_UKᵀ q)·c by associativity; out = W_UV Σ p c by linearity;
  numeric check (reference identity to 1e-16); what the decode kernel now looks like: MQA with H query heads on
  one 576-wide KV row whose first 512 entries are also the value)

## part2.typ
= Arithmetic intensity of MLA decode (derive ≈ 2H(576+512)/(1152) ≈ 1.9H FLOP/B; H=16 → ~30, H=128 → ~240;
  place on the roofline: near or beyond the ridge — MLA turns decode compute-bound)
= Kernel 1: staged in threadgroup memory (decode_mla.metal; cooperative tile copy; one SIMD-group per head;
  lanes own 16 latent + 2 RoPE elements, reuse latent registers as value; pipeline limits bugs #16/#17)
= Why it is slow (bug #18: 0.28 TFLOP/s at H=16, register spills at H=128)

## part3.typ
= Kernel 2: the matrix unit (decode_mla_mma.metal: simdgroup_matrix 8×8 tiles; S = Q~Kᵀ per 32-key tile, one
  tile per SIMD-group; online softmax row step in threadgroup memory; O = diag(corr)·O + P·C with diag as an
  MMA; output tiles ownership; padding/masking rule; cetz diagram of tile ownership)
= Results (time figure; MLA MMA vs MHA/GQA at equal head counts; roofline figure; full path incl. absorption
  (bug #23 fix); MLA vs GQA honest comparison: GQA with H/8 KV heads reads similar bytes but stays memory-bound
  and is faster in our kernels; what limits MMA kernel (0.81–0.84 TFLOP/s at the longest contexts vs 3.16 matmul) — inferred causes
  labelled as such)
= Bugs and lessons (#16 #17 #18 #23)
= Summary / = Exercises (8–12, graded; absorption derivation variants, intensity calc, RoPE proof, tile
  ownership counting, register budget, design a FP16-accumulate variant) / = Glossary
= Further reading (ONLY certain: DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient
  Mixture-of-Experts Language Model", 2024, arXiv:2405.04434; Su et al., "RoFormer: Enhanced Transformer with
  Rotary Position Embedding", arXiv:2104.09864; Apple Metal Shading Language Specification (simdgroup matrix
  functions). Verify; omit doubt.)
#appendix[ = Solutions to exercises ]
