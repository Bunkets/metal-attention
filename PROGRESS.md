# PROGRESS

## Current milestone
**All milestones 0–7 complete** (code, tests, benchmarks, chapters, combined book). M0/M1 re-run on AC with the hot-GPU
protocol (2026-11-27) is published as a reproducibility check (results/rerun-2026-11-27-ac/, bug #24). M5–M7 re-run on
AC on a quiet machine (2026-11-30/12-01 local time; battery files kept in results/battery-2026-11-26/, bug #25) and headline claims
checked by 5-session interleaved A/B (results/ab_summary.json). Chapters 5–7 / combined book to be updated to the AC data.

## Status by milestone
| # | Milestone | Code | Tests | Bench | Chapter PDF | Commit |
|---|-----------|------|-------|-------|-------------|--------|
| 0 | Setup & hardware characterization | ✅ | ✅ 22 | ✅ | ✅ ch00 (47 pp) | ✅ |
| 1 | Metal kernel fundamentals | ✅ | ✅ 254 | ✅ | ✅ ch01 (54 pp) | ✅ |
| 2 | Attention: math + naive kernel | ✅ | ✅ 103 | ✅ | ✅ ch02 (46 pp) | ✅ |
| 3 | Flash-decoding | ✅ | ✅ 632 | ✅ | ✅ ch03 (54 pp) | ✅ |
| 4 | Paged KV cache | ✅ | ✅ 118 | ✅ | ✅ ch04 (46 pp) | ✅ |
| 5 | Quantized KV cache | ✅ | ✅ 178 | ✅ (AC re-run 2026-11-30) | ✅ ch05 (56 pp) | ✅ |
| 6 | MLA decode | ✅ | ✅ 70 | ✅ (AC re-run 2026-11-30) | ✅ ch06 (54 pp) | ✅ |
| 7 | E2E integration & release | ✅ | ✅ 5 | ✅ (AC re-run 2026-12-01) | ✅ ch07 (56 pp) | ✅ |

## Log
- 2026-12-17: **README repositioned as an engineering project.** Added docs/ARCHITECTURE.md, bench/plot_hero.py and
  results/plots/hero.{png,svg}. Review found that the 32K win over SDPA holds for batched timing only (decode_flash
  mode=single: 1.022 / 1.067 / 0.936), and that single-call times × 28 layers give about 88 % of the e2e gap at
  8192/16384 (batched: about a third). README, ARCHITECTURE and CHANGELOG now say so. Open: Ch. 7 still uses the batched
  attribution; confirm by timing a chain of 28 dependent attention calls.
- 2026-12-01: **Phase 2 (publishability), v0.1.0 prepared.** Packaging: runtime deps loosened to mlx>=0.32.4,
  numpy>=2.0, mlx-lm moved to the `lm` extra (clear ImportError without it); exact pins kept in the uv `bench` group
  and uv.lock; wheel (67 KB) contains all 23 .metal kernels, sdist excludes book/ and results/; verified in a fresh
  pip venv from outside the repo. CI (.github/workflows/ci.yml): pytest on macos-15 (macos-14 arm64 image is retired on GitHub; first run 2026-12-18: book + macos-15 green)
  (conftest probes for a usable Metal device and skips the 1349 GPU tests with a reason if absent;
  METAL_ATTENTION_REQUIRE_GPU=1 makes that a failure; model tests skip offline) + book build on Ubuntu.
  README rewritten for strangers (honest first screen: learning/reference implementation, slower than stock end
  to end), CHANGELOG.md (0.1.0), .python-version 3.12. Reviewed by a "stranger" install test and a fact check
  (33 issues, 30 fixed). GitHub URLs point at github.com/Bunkets/metal-attention (owner-provided, 2026-12-17).
- 2026-12-01: **M5–M7 re-run on AC on a quiet machine; headline claims measured as interleaved A/B across sessions.**
  - Quiet-machine gate added to bench/harness.py: `require_ac_power()` now calls `wait_for_quiet()` (≥ 300 s without
    keyboard/mouse input and 1-min load ≤ 4.0; skip with METAL_ATTENTION_NO_QUIET_WAIT=1); every JSON's metadata now
    records load_avg_1m/5m/15m and user_idle_s (no process names). Why: the first Phase-1 attempt ran with a high
    load average from background processes (that attempt's JSON was not kept).
  - Re-run on AC (UTC end times from metadata): decode_quant 04:11:55, decode_mla 04:12:50 (both battery 76 %, load
    2.37 / 3.72, idle 405 / 460 s). e2e was run once more because user input was detected near the end of the first
    AC attempt (that attempt's JSON was not kept); the cited run ended 05:51:33 (battery 80 %, load 3.01, idle 807 s).
    The battery JSONs moved to results/battery-2026-11-26/; bench/compare_battery.py → comparison.json (see #25).
    Accuracy and memory sections are byte-identical (deterministic); kv_quant_quality.json unchanged. Plots
    m5_*/m6_*/m7_* regenerated from the AC files.
  - 5 A/B sessions (bench/ab_sessions.py), 05:51, 06:53, 07:55, 08:57, 09:59 UTC, ~115 s each, AC, start load
    1.65–3.01: ratio = time(ours)/time(baseline) per interleaved round (order alternating), 15 rounds × 8 calls per
    evaluation for kernels (fp16, B = 1, L = 32768, or 1024 for auto), 4 rounds for e2e. Summary
    (results/ab_summary.json, median of session medians, session range): v6/SDPA 0.936 (0.931–0.964) Llama-3.2-1B,
    0.978 (0.942–0.989) Qwen2.5-1.5B, 0.968 (0.953–0.978) Llama-3-8B — ours faster in every session; auto/SDPA at
    L = 1024 1.099 (1.087–1.118) Qwen, slower in every session, and 1.017 (0.914–1.038) Llama-3-8B, mixed; paged
    (block 16)/contiguous 1.066 (1.048–1.076) Qwen and 1.008 (1.001–1.024) Llama-3-8B, slower in every session;
    int8 / k8v4 vs fp16 on Qwen 1.072 (1.051–1.086) / 1.129 (1.114–1.141), slower in every session, on Llama-3-8B
    0.801 (0.767–0.810) / 0.805 (0.764–0.816), faster in every session; e2e fp16/stock decode step at L = 2048
    1.026 (1.025–1.030), slower in every session. No headline claim flips.
  - New scripts: bench/ab_sessions.py (one session → results/ab/session-<UTC>.json; --summarize → ab_summary.json),
    bench/compare_battery.py, bench/plot_ab.py (results/plots/ab_ratios.{svg,png}). README updated (AC numbers,
    A/B table, reproduction commands, quiet-machine gate).
  - Book revised via a workflow (editor → adversarial number check against the JSONs → fixer, per chapter):
    Ch. 5–7 now cite the AC files throughout (battery asides replaced by provenance notes); Ch. 5's bug #21
    diagnosis rewritten ("fewer bytes help only above the work floor": being at the roof is neither necessary nor
    sufficient); new Ch. 7 section "How sure are the headline claims?" (fig. ab_ratios, table, exercise, glossary);
    A/B asides in Ch. 3 (v6/auto vs SDPA) and Ch. 4 (paging overhead). Pages: ch03 54, ch05 56, ch06 54, ch07 56;
    combined book 418 pages, 194 index terms.
- 2026-11-27: Charger working. **M0/M1 re-run on AC with the hot-GPU protocol** (bandwidth, compute, vector_add,
  reduction, softmax) → results/rerun-2026-11-27-ac/ + bench/compare_rerun.py (comparison.json,
  plots/m01_rerun_variation). The re-run did not confirm the "small sizes were measured cold" expectation, and its
  read roof (90.4 GB/s) lies outside the original 5-round spread (bug #24). Owner decision: keep the original
  results as the cited ones (one consistent 83.6 GB/s roof across Ch. 0–7) and add re-run sections to Ch. 0 and 1. Ch. 0 → 47 pp
  (§0.10.9, Bug 24, Ex. 11), Ch. 1 → 54 pp (§1.15.8); combined book rebuilt: 409 pages, 193 index terms.
- 2026-11-26: **Chapters 5–7 done** (3 chapter workflows in parallel, each draft → 4 reviewers → fixer; then
  hand-checked). Combined book: book/pdf/metal-attention-book.pdf, 402 pages, title + contents + index of 192 terms
  (book/tools/build_book.py). README with results, usage, reproduction, limitations. 1361 tests pass.
- 2026-11-26: Charger not delivering power; owner approved running M5–M7 benchmarks ON BATTERY (87%, Low Power
  Mode off) via METAL_ATTENTION_ALLOW_BATTERY=1. Those JSONs record power_source = battery; chapters must say so.
- 2026-11-26: **M4 done** (Ch. 4, 46 pp; fixer step re-run after a network error). M5–M7 benchmarks blocked: on battery.
- 2026-11-25 (evening): Ch. 3 done (53 pp). mlx-lm==0.32.2 installed; Qwen2.5-1.5B-Instruct-4bit downloaded
  (owner approved, ~880 MB, HF cache). M5/M6 benches refused to start: machine on battery (guard works) —
  waiting for AC.
- 2026-11-25: **M2 done** (Ch. 2, 45 pp; hot/cold table now from bench/gpu_clock.py). **M3 code done**: v0..v6 +
  auto; at L=32768 v6/SDPA = 1.055 (Llama-3.2-1B), 1.008 (Qwen2.5-1.5B), 1.053 (Llama-3-8B); auto/SDPA over all L
  0.82–1.07 (short L slower: two launches). **M4 code done**: PagedKVCache (free list, refcounts, fork, COW) +
  decode_paged.metal (v6 + block-table indirection). Bitwise identical to contiguous v6 when splits align.
  Paging overhead +1…+10% (block size 8–256 makes little difference); mixed batch of 8 (256…8192 tokens):
  paged 2.4–3.0× faster than contiguous padded to max (v6 or SDPA) and uses the real-token memory only.
- 2026-11-25: **M1 done.** Chapter 1 (51 pp) via the parameterized chapter workflow; listings pinned to 9cea1a5;
  hand-checked rendered pages. Template: wrapped listing lines get a hanging indent (Ch. 0 PDF rebuilt).
- 2026-11-25: **M0 done.** Chapter 0 written by a workflow (3 parallel part writers → compile → 4 independent
  reviewers: code accuracy, numbers/citations, pedagogy, visual → single fixer; ~125 findings applied), then
  checked by hand (rendered all 43 pages; fixed eq. 0.4 overlap; ran Solution 10's kernel: correct).
  Headline numbers: read 83.6 GB/s (median of 5 rounds, 82.6–87.6), copy 84.9 GB/s, dispatch overhead
  0.2–0.25 ms/eval, matmul fp16 3.16 / fp32 2.80 TFLOP/s. Listings pinned to c8df901.
- 2026-11-25: Owner plugged in (AC, 80%). Harness now records power source/battery/low-power mode and
  `require_ac_power()` refuses to run on battery; cool-downs between experiments; robust 5-round headline;
  60 s sustained-load test. Matmul now sane (fp16 3.16 > fp32 2.80 TFLOP/s).
- 2026-11-24 (later): brew-installed uv 0.13.9 + typst 0.15.1 (owner approved). `.venv` (Python 3.12) with
  mlx==0.32.4, numpy==2.4.6, matplotlib==3.11.2, pytest==9.2.0. Wrote kernel loader, probe kernels
  (copy / read_sum / fma_peak), `bench/harness.py` (single + batched timing), `bench/bandwidth.py`,
  `bench/compute.py`, `bench/plot_roofline.py`, tests, `book/template.typ`.
  **Battery-run benchmarks were INVALID** — taken on battery at ≤ 9% charge on a fanless MacBook Air
  (Mac14,15); results noisy and inconsistent (see bugs #3–#4). Must rerun on AC power.
- 2026-11-24: Session start. Machine: Apple M2, 8 GB, macOS 15.6 (Darwin 24.6), Xcode Metal toolchain present.
  `uv` and `typst` not installed; system Python 3.13 (miniforge), MLX not installed. git repo initialized.

## Next
- Ch. 3 workflow running; then Ch. 4 (outline + workflow). M5 quantized cache code now. Note for M7: mlx-lm KV cache is a slice of a
  preallocated buffer; ensure_row_contiguous=True would copy it every step — handle strides then.
- M1 results: reduction sum 16M fp32 batched: serial 7.2 → tree 47.5 → simd 87.2 GB/s (12.1×); simd_vec 82.5
  (wins at 256K–1M: 35.8 vs 25.2 / 64.6 vs 53.0; at large n already bandwidth-bound — MAX_GROUPS 64–4096 all
  73–79). Softmax: SIMD-group-per-row kernel 1.3–2.7× over threadgroup-per-row for cols ≤ 1024. Several
  batched short-row softmax / vector-add points reach 96–106 GB/s ≥ the DRAM spec → cache-inflated
  (8–16 MiB inputs reused across the batch); say so in Ch. 1.
- Known nit: roofline plot labels round to integers (84 GB/s); caption in ch00 explains. Change to .1f later.

## Open problems
- **FMA probe fp32 ceiling.** Our FMA probe is pinned at 1.46 TFLOP/s fp32 (2.7–2.9 fp16) regardless of
  vector width (scalar vs float4), number of independent chains (2–32), math_mode (safe/fast), `fma()` vs
  `a*b+c`, and threadgroup size (32–1024) — while `mx.matmul` fp32 reaches 2.80 TFLOP/s on the same
  machine. Unexplained; not guessing. Roofline uses best measured matmul as the compute roof (spec says
  "peak-ish compute with a matmul"); FMA probe shown dashed. Candidate follow-up: matmul via
  `simdgroup_matrix` (Ch. 1 exercise?).
- **Run-to-run noise ≈ ±10%** on this laptop with other apps open (sustained 60 s read: median 81 GB/s,
  dips to 38–60 GB/s that recover within seconds; no monotonic thermal decline). Headline bandwidth is the
  median over 5 interleaved rounds with min/max recorded.
- One-off batched copy at 256 MiB measured 112 GB/s (> the ~102 GB/s LPDDR5 limit); 5 reruns gave
  63–80 GB/s. Treated as a timing artifact; kept in the raw JSON for honesty.
- `mx.sum` at 128 MiB batched read at ~15 GB/s in the two *battery* runs; normal (92 GB/s) on AC.

## Bugs & lessons
<!-- Format: **symptom** → diagnosis → fix → lesson -->
1. **`ValueError: Invalid template argument` when passing `("T4", "half4")` to a metal_kernel** →
   MLX 0.32.4 template args must be `Dtype`, `int` or `bool` (checked the `__call__` signature) →
   pass only `("T", dtype)` and write `using T4 = vec<T, 4>;` in the kernel body →
   *Lesson:* verify the API of the installed version; derive types inside Metal instead of passing strings.
2. **1 MiB copy "ran at 9 GB/s", 10× below large copies** → timing a 4 KiB kernel gave ~188 µs per
   eval regardless of size: the time was the fixed CPU→GPU→CPU round trip of `mx.eval` + `mx.synchronize`,
   not data movement → added `inner=k` to `time_fn` (k independent calls per eval); per-call cost drops to
   ~11 µs at k=32 → *Lesson:* small kernels are latency-bound; always state whether a number is
   single-dispatch or throughput (batched). Batched numbers on small inputs can be cache-inflated.
3. **Bandwidth bench drove the M2 into 9 GB of swap** → batched mode keeps all k outputs alive until the
   eval completes; 16 × 512 MiB copy outputs = 8 GiB → cap k so k·output_bytes ≤ 512 MiB
   (`MAX_LIVE_OUT`) → *Lesson:* batching for throughput multiplies the working set; budget memory first.
4. **Same benchmark gave 85 GB/s one run and 42 GB/s the next; 4096² matmul fell to 1.09 TFLOP/s late in
   the run** → machine is a fanless MacBook Air running on battery at 9%, and it entered system sleep
   during a run (`pmset -g log`) → rerun on AC power with cooldowns → *Lesson:* record power source and
   check thermal/power state; a laptop's benchmark numbers are only as good as its power and cooling.
5. **Metal compile error `reinterpret_cast from 'const constant float *' to 'const device float4 *'` only for
   4-element inputs** → printed generated signatures with `verbose=True`: MLX 0.32.4 binds inputs with
   < 8 elements as `const constant T*`, ≥ 8 as `const device T*` → overloaded `load_float4` helper for both
   address spaces → *Lesson:* Metal pointers carry an address space; test tiny shapes, they take other code paths.
6. **Read kernel slower than `mx.sum` on small inputs (11 vs 15 GB/s at 1 MiB, batched)** → the grid was
   fixed at 1M threads; for 1 MiB (64K float4s) ~94% of threads had no work but still had to be launched
   and retired → clamp `n_threads` to the number of float4s → *Lesson:* size the grid to the work.
7. **Hypothesis rejected: "the slow fp32 FMA probe is due to math_mode='safe'".** Same 1.46 TFLOP/s with
   `fast`. *Lesson:* test the cheap hypothesis, record that it failed, move on.
8. **Short-row fp16 softmax at ~36 GB/s while mx.softmax hit ~90** → fp16 halved the bytes per row but
   not the time per row: one threadgroup per 128-element row spends its time on 4 barriers and dependent
   reductions, i.e. latency-bound → new kernel: one SIMD-group per row, row held in registers, simd_max /
   simd_sum, zero barriers, single read → 72–101 GB/s → *Lesson:* if GB/s scales with bytes-per-item, you
   are bandwidth-bound; if time-per-item is constant, you are latency/overhead-bound.
9. **Naive decode on llama3-8b shape: 279 µs at L=512 but 141 µs at L=1024 (non-monotonic); SDPA 60 µs at
   L=128 even batched** → hypothesis: GPU clock (DVFS) drops between short bursts. Test: same kernel after
   2 s idle vs after 1 s of sustained 64 MiB copies: SDPA L=128 96 → 49 µs, L=512 145 → 71 µs; 256 MiB
   read unchanged (92 GB/s, the kernel heats the GPU itself) → harness `gpu_heat()`; `time_fn` now heats
   1 s before warmup and re-heats 10 ms before every sample (defaults); two repeats agree within ~2% →
   *Lesson:* a GPU's clock is a hidden variable; time short kernels on a GPU kept as busy as in production.
   **Consequence (suspected):** M0's dispatch-overhead numbers (cold k=1: 283 µs vs hot 194 µs) and M1's
   small-size points were measured partly cold. Re-run with the hot protocol on 2026-11-27: NOT confirmed — see #24.
10. **Hypothesis rejected: "split-K is slow because the merge kernel is latency-bound".** Timed the two
   kernels separately (Qwen shape, L=32768): merge 31–41 µs at any split count; the PARTIAL kernel grew
   732 → 2210 µs from 2 → 128 splits. *Lesson:* time the pieces before optimizing one.
11. **More splits made split-K slower (Qwen, 46 → 15 GB/s from S=2 to S≥32).** Arithmetic: 6 query heads
   share each KV head; at 128 splits 6 × 33.5 MB / 2.21 ms ≈ 91 GB/s — the DRAM roof. With few splits
   the 6 heads' threadgroups run concurrently and share rows via cache; with many they don't → v3 reads
   K/V once per KV head for all GROUP heads. *Lesson:* compute the bytes your kernel REALLY moves.
12. **v3 (GQA sharing) fast for Llama (GROUP 4) but 28 GB/s for Qwen (GROUP 6).** Experiment: fixed KV,
   GROUP 1..8 in one threadgroup: ~430 µs for GROUP ≤ 5, ~1200 µs for GROUP ≥ 6 → register-pressure
   cliff (per-thread state grows with GROUP) → v4 caps heads per threadgroup at 4 (two threadgroups of 3
   for Qwen): 26 → 42 GB/s, but the two threadgroups each pull K/V from DRAM (2 × traffic ≈ 42 GB/s
   effective) → v5 puts both head chunks in ONE threadgroup (SIMD-group pairs on the same key): 67 GB/s,
   on par with SDPA. *Lesson:* a cliff in a sweep is a resource limit; find which one.
13. **v6 vectorized loads (half4) gave no measurable gain** (±3%) — the compiler/memory system already
   coalesce E-element slices. Split heuristic sweep: (min_chunk 256, target 128 threadgroups) best
   geomean; short L stays overhead-bound (2 kernels; Qwen L=1024: 15.6 vs SDPA 20.6 GB/s).
14. **v6 slow at GROUP 5, 7, 8 (2-3x) but fast at 6** (group-cliff experiment). Cause: head loops bounded by
   the runtime `n_h` (or `break` at n_h) are not fully unrolled → per-head register arrays indexed
   dynamically → leave registers. Even splits (GROUP 6, 8) let the compiler prove n_h == HPT; uneven
   (5 = 3+2, 7 = 4+3) don't. Fix: always run all HPT heads (missing heads get q = 0), guard only the writes
   → v6 flat 450–630 µs for GROUP 1–8. *Lesson:* register arrays need compile-time indices; keep loop
   bounds compile-time and predicate instead.
15. **Same kernel, two numbers: `auto` (= v1 at L ≤ 2048) measured 18 GB/s and v1 32 GB/s in one run**
   (Llama-3.2-1B, L=1024). Cause: benchmarks ran while chapter-writing agents compiled Typst and ran
   MLX kernels — contention. Fix: decode_flash now interleaves all implementations over 3 rounds and
   reports the median of round medians; benchmarks run only when nothing else uses the GPU.
   *Lesson:* a measurement that disagrees with itself is the cheapest bug detector you have.
16. **`Thread group size (1024) is greater than the maximum allowed threads per threadgroup (448)`** (MLA
   staged kernel, 40 heads → 32 SIMD-groups). The per-PIPELINE limit (Metal's maxTotalThreadsPerThreadgroup)
   depends on the compiled kernel's register/threadgroup-memory use; 1024 is only the hardware ceiling →
   default 8 SIMD-groups → *Lesson:* a kernel's resource use sets its maximum launch shape.
17. **`Threadgroup memory size (36864) exceeds the maximum threadgroup memory allowed (32768)`** — a 16-row
   fp32 tile of 576-wide latent rows. → tile = min(tile, 32 KiB / row bytes). *Lesson:* 32 KiB of
   threadgroup memory on this GPU; size tiles by bytes, not rows.
18. **MLA staged kernel slow: 16 heads 2.7 ms (L=32768, 0.42 TFLOP/s); 128 heads > 130 ms.** After absorption
   all H heads read every latent row: intensity ≈ 1.9·H FLOP/byte (30 at H=16, 240 at H=128) — at or past
   the ridge (~38). Per-lane state grows with heads per SIMD-group (H=128 → 16 heads/lane-set → spills).
   → rewrite as two small GEMMs per tile with simdgroup_matrix 8×8 MMA (half inputs, fp32 accumulators,
   diag(corr) rescale as an MMA): 1.42 ms / 9.8 ms (0.8–0.93 TFLOP/s). *Lesson:* when absorption turns a
   memory-bound op compute-bound, switch to the matrix unit.
- M5 code: group-wise asymmetric int8/int4 quantization (fp16 scale+zero per group of 32/64/128),
  quantize-on-append (QuantKVCache contiguous; QuantPagedKVCache via _write/_copy_block hooks),
  decode_quant.metal = v6 + fused dequant, PAGED template flag. Kernel vs dequantized reference ≤ 6e-5;
  176 tests. Bench pending (GPU busy with chapter workflow).
- M6 code: reference MLA (naive and absorbed; identity to 1e-16), RoPE helper, staged + MMA kernels;
  70 tests. Shapes verified against HF config.json of DeepSeek-V2-Lite (16 heads) and DeepSeek-V2 (128).
19. **mlx-lm crashed in `quantized_matmul` when prefilling into our quantized cache.** mlx-lm's helper picks its
   own quantized-attention path with `hasattr(cache, "bits")`; our MetalQuantKVCache had `.bits` → renamed
   to `q_bits`. *Lesson:* duck typing cuts both ways — your attribute names are part of someone else's API.
20. **int4 KV cache destroyed Qwen2.5-1.5B (perplexity 22.6 → 3280) while int8 cost +0.5%.** Kernel was not the
   cause: fake-quantized K+V under stock SDPA gives 3305. Isolation: int4 V only → 22.74 (+0.7%); int4 K only
   → 3654. Keys have outlier channels (per-layer max/median channel |k| up to 72×; values ≤ 3.8×), and
   per-token groups along D must stretch their range over the outlier → small channels quantize to ~0.
   Fix: separate key/value widths (KBITS/VBITS): 8-bit K + 4-bit V → 22.77 (+0.8%) at 44% of fp16 bytes.
   *Lesson:* measure quantization on real activations; K and V are not the same kind of data.
- M7 integration: patch mlx_lm.models.{qwen2,llama}.scaled_dot_product_attention; decode on our caches →
  our kernels on the full preallocated buffer (new `cap` stride in v1/v6, no per-step slice copy). fp16:
  teacher-forced perplexity 22.596 vs 22.593 stock, top-1 agreement 99.6%; free-run 20 tokens identical.
21. **Quantized KV cache was NOT faster (0.83–0.97× of fp16 v6) except Llama-3-8B at long L (1.15–1.36×)**,
   although it reads 1.8–3.2× fewer bytes. Hypothesis 1: too many tiny load instructions (E byte loads per lane)
   → vectorized code loads (uchar4 / one ushort for int4): small effect (Llama-3-8B 16K int8 1.15→1.21×,
   others unchanged). Diagnosis from existing data: only the shape whose fp16 kernel already runs AT the roof
   (Llama-3-8B, ~83 GB/s) gains; Qwen / Llama-3.2-1B fp16 run below the roof at these L, i.e. the per-key work
   (simd_sum, exp, rescale per head) — not bytes — sets the time, and dequant adds a little more of it.
   *Lesson:* compressing data only speeds up a kernel that is actually bandwidth-bound; check where you sit
   on the roofline before compressing. Next step (not done): amortize per-key work (several keys per SIMD-group
   iteration, fewer simd_sums), then compression pays off everywhere.
22. **End-to-end with quantized caches is slower than fp16** (Qwen2.5-1.5B 16K: int8 41.3 vs fp16 44.6 tok/s):
   kernel above, plus quantize-on-append runs ~8 small MLX ops per layer per token (28 layers).
23. **"Full" MLA decode cost 3× the latent kernel at short L (408 vs 130 µs, 16 heads, L=1024).** absorb_query
   and the W_UV projection cast the weights to fp32 every call (4 MiB / 32 MiB per step for 16 / 128 heads)
   → batched matmuls in the weights' dtype. *Lesson:* a dtype cast is a full read + write of the tensor.
24. **Re-running M0/M1 two days later (AC, hot-GPU protocol) moved the read roof 83.6 → 90.4 GB/s**, outside the
   original 5-round spread (82.6–87.6). Expected the hot protocol to speed up small sizes (#9); instead the
   single-dispatch overhead barely moved (253.7 → 238.8 µs) and rows < 1 MiB got slower (median speed ratio
   0.90; only 34% within ±10%); rows ≥ 64 MiB agree (median 1.02, 80% within ±10%)
   (results/rerun-2026-11-27-ac/comparison.json). Untested confounds: battery charging (42–48% vs a steady 80%),
   fanless thermal state, background activity. → kept the original files as the cited results; published the
   re-run beside them; Ch. 0/1 explain it. *Lesson:* the spread *within* one session underestimates the spread
   *between* sessions; quote percent-of-roof numbers as ±~10%, and small-size numbers as rough.
25. **Battery-era M5–M7 numbers vs AC.** The M5–M7 benchmarks were first run on battery (2026-11-26 local; metadata
   2026-11-27 01:38–01:42 UTC) and re-run on AC on a quiet machine (kernels ended 2026-11-30 23:11–23:13 local,
   e2e 2026-12-01; dates local, America/New_York). Per matched row (speed ratio = battery median / AC median,
   results/battery-2026-11-26/comparison.json): decode_quant median 1.035 (0.95–2.22, 72 % of 76 rows within ±10 %),
   decode_mla 1.008 (0.93–1.13, 95 % of 39), e2e 0.998 (0.96–1.17, 90 % of 20). Most rows agree, but the rows that
   moved carried qualitative claims in Ch. 5–7:
   - Qwen L = 1024 fp16 v6 was 2.22× slower on battery (bimodal rounds): the "1.4–1.6×" quantized "speed-ups" there
     (already flagged as an artifact in Ch. 5) become 0.83–0.85×; SDPA/v6 2.29 → 1.24.
   - Llama-3.2-1B L = 32768: fp16 v6 1044.7 → 823.3 µs (77 → 97.5 % of the read roof); quantized 0.74–0.87 →
     0.88–0.92×; SDPA was 1.09× faster than v6 there, now v6 is faster on all three shapes at L = 32768 (SDPA 0.96×).
     So bug #21's "only the shape whose fp16 kernel runs at the roof gains" no longer separates the shapes:
     Llama-3.2-1B is at the roof too and still loses. Ch. 5's per-row work-floor model does (and Llama-3-8B gains 1.11–1.13× already at L = 4096 with fp16 at 78 % of
     the roof, so being at the roof is neither necessary nor sufficient; Ch. 5's diagnosis section was renamed
     "fewer bytes help only above the work floor"): per row, fp16 3.14 ns
     (roof 3.06 ns at D = 64) vs quantized 3.42–3.58 ns — with D = 64 the per-row work is above the fp16 byte time.
   - Llama-3-8B quantized gains 1.07–1.09 / 1.22–1.24 / 1.24–1.31× → 1.11–1.13 / 1.24–1.27 / 1.28–1.38× at
     L = 4096 / 16384 / 32768 (A/B at 32768: 1.25× int8, 1.24× k8v4); at L = 1024 7–11 % → 3.6–6.5 % slower; all other
     quantized rows 1–17 % slower. At L = 32768 the five formats span 1212.9–1303.9 µs (7.5 %, was 5 %) for 2.1×
     different bytes: still not bandwidth-bound.
   - e2e: fp16 vs stock 2.4–11.0 % slower → on par at 512 (0.3 % faster), 2.7 / 8.9 / 10.0 % slower at 2048 / 8192 /
     16384 (largest gap now at 16K, not 8K); int8 now beats k8v4 at 8192 (48.8 vs 46.6 tok/s; was 47.7 vs 47.8);
     quantized caches cost 9–17 % (was 11–17 %) of fp16 tok/s. The `no_attn` timing variant was 8–17 % slower on
     battery, so the attention share f_stock was underestimated: 6.4 / 18.7 / 23.3 / 35.2 % → 16.9 / 27.3 / 35.9 /
     43.8 % at 512 / 2048 / 8192 / 16384, and the Amdahl ceiling at 512 tokens 6.8 → 20.4 %.
   - MLA: orderings unchanged except DeepSeek-V2-Lite at L = 16384 (battery: our 16-head MHA v6 beat SDPA; AC: SDPA
     faster at every L); SDPA at L = 32768 3085 → 3225 µs; best MMA throughput 0.90 → 0.85 TFLOP/s.
   → cited files are now the AC ones; battery files kept beside them; Ch. 5–7 to be rewritten where claims changed;
   headline claims re-measured as interleaved A/B over 5 sessions (none flipped). *Lesson:* a single session's
   ratio is not a claim — especially one that rests on a row whose rounds disagree. Time "ours" and the baseline
   interleaved in the same rounds, and repeat across sessions; claim only what holds in every session.
- **Spec deviation (memory):** bench/e2e.py peak memory 1.49 / 1.76 / 2.11 GiB at L = 2048 / 8192 / 16384 (fp16 cache)
  exceeds the ~1.5 GB working-set guideline (4-bit model alone ≈ 0.87 GB). Swap was not monitored during the run. Disclosed in
  README Limitations and Ch. 7.

## Final summary (2026-11-26; M5–M7 numbers updated to the AC re-run 2026-11-30/12-01)
- **Built:** naive → flash-decoding kernels (v0–v6 + auto), paged KV cache + kernel, int8/int4 quantized KV cache
  with fused dequant and separate K/V widths, MLA decode (staged + simdgroup_matrix MMA), mlx-lm integration.
- **Headline results:** decode attention at L=32768 at 1.01–1.06× mx.fast SDPA on three shapes (81–86 GB/s of a
  measured 83.6 GB/s roof); paging overhead −6…+10% and 2.2–3.0× faster than padded batches; 8-bit K / 4-bit V
  cache costs +0.8% perplexity at 44% of fp16 bytes; quantized kernel 1.28–1.38× fp16 on Llama-3-8B at L=32768,
  0.85–0.92× on the other shapes; MLA KV 1,152 B/token/layer vs 10,240 B (MMA kernel 1414 µs vs 3225 µs SDPA MHA
  at L=32768); real model runs on our kernels with identical greedy text, on par with stock at 512 tokens and
  2.7–10% slower at 2048–16384.
- **A/B verdicts (5 sessions, results/ab_summary.json):** v6 faster than SDPA at L=32768 on all three shapes in
  every session (ratios 0.936 / 0.978 / 0.968); auto slower than SDPA at L=1024 on Qwen (1.099) and mixed on
  Llama-3-8B (1.017); paging slower in every session (1.066 Qwen, 1.008 Llama-3-8B); int8/k8v4 faster on
  Llama-3-8B (0.801 / 0.805) and slower on Qwen (1.072 / 1.129) in every session; e2e fp16 slower than stock at
  L=2048 in every session (1.026).
- **Known limitations:** short-L overhead (two launches), quantized cache faster only where the fp16 byte time per
  row exceeds the per-row work (Llama-3-8B, D = 128; bugs #21, #25), int4 keys unusable per-token, MLA MMA at ≤ 0.85 TFLOP/s,
  e2e peak memory 2.1 GiB at 16K (> 1.5 GB guideline), between-session variation of M0/M1 numbers (read roof 83.6 vs
  90.4 GB/s in an AC re-run; small sizes least repeatable, bug #24; M5–M7 battery vs AC rows moved 0.93–2.22×,
  bug #25).
- **Next steps:** amortize per-key work, per-channel key quantization, fused quantize-on-append, single-launch
  short-L decode, MMA tuning, prefill kernel.
