// part3.typ — Chapter 7, third part: results (three figures), Amdahl's law with our numbers, a retrospective of
// the whole project, what I'd do next, summary, exercises, glossary, further reading, appendix with solutions.
// Every number below comes from results/e2e.json (the AC re-run of 2026-12-01), results/kv_quant_quality.json,
// results/decode_flash.json, results/ab_summary.json (+ results/ab/session-*.json, bench/ab_sessions.py),
// results/battery-2026-11-26/comparison.json or results/rerun-2026-11-27-ac/comparison.json, or is arithmetic on
// those numbers shown in the text. Headline e2e numbers: fp16 / stock = 0.997, 1.027, 1.098, 1.112 at
// L = 512, 2048, 8192, 16384; f_stock = 16.9, 27.3, 35.9, 43.8%; A/B e2e fp16 vs stock at L = 2048: 1.026. Listings: `git show 8b8b894:<path>`, line ranges in captions.
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
#show "GB/s": it => box(it)
#show "tok/s": it => box(it)

// Keep short callouts on one page (a callout split after its title reads badly).
#let key-idea(body) = block(breakable: false, width: 100%, _key-idea(body))
#let pitfall(body) = block(breakable: false, width: 100%, _pitfall(body))
#let check(body) = block(breakable: false, width: 100%, _check(body))


// A bug story: symptom → diagnosis → fix → lesson (same helper as part 2).
#let bug(title, symptom, diagnosis, fix, lesson) = block(
  width: 100%,
  breakable: true,
  above: 1.1em,
  below: 0.9em,
  [
    #set par(justify: true)
    #text(font: sans-font, weight: "bold", size: 9.5pt)[#title]
    #v(-2pt)
    *Symptom.* #symptom

    *Diagnosis.* #diagnosis

    *Fix.* #fix

    *Lesson.* #lesson
  ],
)

#let _tbl(cols, align: auto, ..cells) = table(
  columns: cols,
  align: align,
  stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
  inset: (x: 5pt, y: 3.5pt),
  ..cells,
)

// Cross-reference to a level-1 section of parts 1 and 2 by the start of its title (their labels are chosen by
// other writers, so we look the heading up instead of guessing a label).
#let _plain(c) = {
  if type(c) == str { c } else if c.has("text") { c.text } else if c.has("children") {
    c.children.map(_plain).sum(default: "")
  } else if c.has("body") { _plain(c.body) } else { " " }
}
#let _sec(title) = context {
  let hs = query(heading.where(level: 1)).filter(h => _plain(h.body).trim().starts-with(title))
  if hs.len() == 0 { [Section ?] } else {
    let h = hs.first()
    link(h.location())[Section #numbering(h.numbering, ..counter(heading).at(h.location()))]
  }
}

= Results <sec:e2e3-results>

We now have a model that generates the same text with our kernels as without them (#_sec("Verifying")). This
section asks the question a user of the model cares about: *how fast does it generate, and how much memory does it
take?* All numbers come from `results/e2e.json`, written by `bench/e2e.py` on AC power on a quiet machine (the
re-run described in the aside of #_sec("Motivation"); the first, battery run is kept for comparison). We compare
numbers from the *same* run when we can and quote the spread between rounds where rounds disagree. Comparisons
with Chapter 3's kernel timings (also AC) cross two different benchmarks on different days, so we treat them as
approximate.

One more piece of provenance. The metadata of `results/e2e.json` records the working tree as `9057d84-dirty`.
Between `8b8b894`, the commit this chapter's listings come from, and `9057d84`, `git diff` shows no change under
`src/` and none in `bench/e2e.py` or `bench/harness.py`; the uncommitted change is the quiet-machine check added
to `bench/harness.py`, which runs before the benchmark and records the load in the metadata. So the re-run timed
exactly the code of this chapter's listings, including the vectorized code loads of bug \#21 in the `int8` and
`k8v4` kernels. (The first, battery run was taken from a working tree recorded as `aac0e74-dirty`, for which
that last point was not recorded.)

== How the benchmark measures a decode step <sec:e2e3-method>

For each context length $L in {512, 2048, 8192, 16384}$ the benchmark fills the cache with $L$ prompt tokens and
then times 64 decode steps, for five *kinds* of run:

- `stock`: mlx-lm's own `KVCache` and `mx.fast.scaled_dot_product_attention` (SDPA). Because `bench/e2e.py` calls
  `patch_mlx_lm()` once before any run (line 93), these calls reach SDPA through our wrapper's fallback, which adds
  only a Python-level check of three conditions.
- `fp16`: our `MetalKVCache` and our decode kernels with the `auto` rule of `ops/attention.py` line 102 — version 1
  (the single-kernel online softmax of Chapter 3) when the valid length is at most 2048, version 6 (split-K with
  both head chunks in one threadgroup) above that. Since every timed step attends to $L + 1$ to $L + 64$ tokens, the
  $L = 512$ runs use version 1 and all the others version 6.
- `int8`: our `MetalQuantKVCache` with 8-bit keys and values in groups of 32, read by Chapter 5's fused-dequantize
  kernel.
- `k8v4`: 8-bit keys and 4-bit values, the accuracy/memory compromise of Chapter 5 (bug \#20).
- `no_attn`: the timing-only run of #_sec("Motivation"), with decode attention returning zeros.

The timing loop is @lst:k2m-run-one (#_sec("Anatomy")): prefill in chunks of 2048 tokens, a reset of the
peak-memory counter, then 64 steps, each ending with `y.item()`, so every step includes building MLX's graph in
Python, running it on the GPU and the CPU–GPU round trip — everything a user waits for. Each run reports the median
of its 64 step times. The benchmark runs `ROUNDS = 2` *interleaved* rounds — each round runs all five kinds one
after the other — and the file keeps both round medians and their median (with two values, their mean).
Interleaving was the lesson of bug \#15 (Chapter 3): if the machine's state drifts, every kind sees the same drift.

The `no_attn` patch is @lst:k2-noattn (#_sec("Integrating")). For the Amdahl analysis below, one property of it
matters: the replaced helper is called *after* the Attention module has computed queries, keys and values, applied
RoPE and appended to the cache, so `no_attn` removes the attention *computation* — our kernel or SDPA, plus the
Python code that launches it — and nothing else. It also uses our fp16 cache (line 70 of @lst:k2m-run-one), whose
storage is identical to the stock cache, so it is the common "everything but attention" baseline for both `stock`
and `fp16`.

== Tokens per second <sec:e2e3-tokens>

#figure(
  placement: auto,
  image("../../results/plots/m7_tokens_per_s.svg", width: 92%),
  caption: [Decode speed of Qwen2.5-1.5B-Instruct-4bit, one sequence ($B = 1$), greedy decoding, against the
    number of tokens already in the KV cache (log scale). Each point is $1 \/ $(median step time); medians of
    2 interleaved rounds of 64 steps. AC power, quiet machine. Data: `results/e2e.json`.],
) <fig:e2e3-tokens>

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (right, right, right, right, right, right),
    table.header([$L$], [`stock`], [`fp16` (ours)], [`int8` (ours)], [`k8v4` (ours)], [`no_attn`]),
    [512], [14.16 / 70.6], [14.11 / 70.9], [16.95 / 59.0], [17.03 / 58.7], [11.76 / 85.0],
    [2048], [14.84 / 67.4], [15.24 / 65.6], [17.17 / 58.2], [17.55 / 57.0], [10.79 / 92.6],
    [8192], [16.95 / 59.0], [18.62 / 53.7], [20.48 / 48.8], [21.47 / 46.6], [10.87 / 92.0],
    [16384], [19.92 / 50.2], [22.14 / 45.2], [24.33 / 41.1], [25.14 / 39.8], [11.19 / 89.4],
  ),
  caption: [The data of @fig:e2e3-tokens: median step time in ms / tokens per second (tok/s), `results/e2e.json`.
    A step time $T$ in seconds gives $1 \/ T$ tok/s; for example the unrounded stock median at 512 tokens,
    0.014160 s, gives $1 \/ 0.014160 = 70.6$.],
) <tab:e2e3-tokens>

@fig:e2e3-tokens and @tab:e2e3-tokens hold four observations.

*1. Decode slows down as the context grows, for every kind that does attention.* Stock mlx-lm goes from 70.6 tok/s
at 512 tokens to 50.2 tok/s at 16384: the step time grows from 14.16 to 19.92 ms, by 5.76 ms. The `no_attn` line,
by contrast, is roughly flat (10.79–11.76 ms per step): without attention, nothing in a decode step depends on how
long the context is. The growth of every other line is the cost of reading a longer KV cache, which is the
roofline story of Chapter 2 seen from the outside.

*2. Our fp16 path ties stock at 512 tokens and is slower at every longer length, increasingly so.*
@tab:e2e3-gap computes the gap.

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (right, right, right, right, right, right),
    table.header([$L$], [$T_"fp16" \/ T_"stock"$], [tok/s lost], [$Delta T$ (ms)], [$Delta T$ range (ms)],
      [$Delta T \/ 28$ (µs)]),
    [512], [0.997], [−0.3%], [−0.05], [−0.46–0.37], [−1.7],
    [2048], [1.027], [2.7%], [0.41], [0.28–0.53], [14.5],
    [8192], [1.098], [8.9%], [1.66], [1.33–1.99], [59.4],
    [16384], [1.112], [10.0%], [2.22], [0.75–3.69], [79.3],
  ),
  caption: [Our fp16 path against stock mlx-lm. $Delta T = T_"fp16" - T_"stock"$ from the medians; the range
    pairs the two round medians of each kind in the most and least favourable way (smallest `fp16` minus largest
    `stock`, and the reverse). "tok/s lost" is $1 - T_"stock" \/ T_"fp16"$; negative means ours was faster. Last
    column: per layer.],
) <tab:e2e3-gap>

Let us check one row by hand. At $L = 8192$: $T_"fp16" \/ T_"stock" = 18.616 \/ 16.954 = 1.098$, so a step takes
9.8% longer; in tokens per second, $53.72 \/ 58.98 = 0.911$, an 8.9% loss. (The two percentages differ because
$1 \/ 1.098 = 0.911$: "9.8% slower" in time is "8.9% fewer" in rate.) The round medians were 18.908 and 18.324 ms
for `fp16` and 16.916 and 16.992 ms for `stock`, so the gap lies between $18.324 - 16.992 = 1.33$ and
$18.908 - 16.916 = 1.99$ ms however we pair the rounds. At 2048, 8192 and 16384 tokens the range excludes zero:
the fp16 path is slower by 2.7–10.0% in tokens per second, the gap grows with the context, and the noise between
rounds does not explain it away. At 512 tokens it does: the medians differ by 0.05 ms *in our favour*, while the
two `stock` rounds alone differ by 0.68 ms, so the two paths are indistinguishable there. (The first, battery run
had put our path 5.5% behind at 512 tokens; that difference did not survive the re-run.) The 2048-token gap was
also measured a second way, as an interleaved A/B ratio in five separate sessions (@sec:ab-sessions): our fp16
path took 1.026 times stock's step time (median of the five session medians; sessions 1.025–1.030), slower in
every session — the same 2.6–2.7% as @tab:e2e3-gap.

*3. The quantized caches are slower still* — by 9.0–16.8% (`int8`) and 12.0–17.1% (`k8v4`) in tok/s relative to
our own fp16 path, at every length (@sec:e2e3-quant).

*4. Nothing beats `no_attn`.* That line is an upper bound on what any attention kernel could deliver in this
model: a kernel that took zero time would still leave a 10.8–11.8 ms step. We return to this bound in
@sec:e2e3-2x.

== Why is our fp16 path slower? What the evidence says <sec:e2e3-why>

A decode step of the `fp16` run and of the `stock` run differ in exactly one place: the attention helper. Weights,
cache storage, projections, MLP — all identical. So the whole gap $Delta T$ is spent inside, or because of, our
attention call. There are two candidate explanations, and we can test the first with numbers we already have.

*Candidate 1: our kernel is slower than SDPA at these shapes.* Chapter 3 timed both kernels on exactly this
model's shape (12 query heads, 2 KV heads, $D = 128$) in `results/decode_flash.json`. The right timing mode to
compare with is *batched* (8 independent calls per evaluation): inside a decode step the 28 attention calls run
back to back in one graph, with no CPU round trip between them, which is what batched mode measures. (Single-call
mode includes a full round trip per call — bug \#2 — and would overstate each call.) We must also compare the
kernel the model *actually runs*. Every timed step attends to $L + 1$ to $L + 64$ tokens, so the `auto` rule picks
version 1 at $L = 512$ and version 6 at the other three lengths. In `decode_flash.json`, the `auto` row at
$L = 2048$ is version 1 (exactly 2048 keys), so for that length we take the version 6 row instead.

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto, auto, auto),
    align: (right, right, center, right, right, right, right, right),
    table.header([$L$], [SDPA (µs)], [ours], [ours (µs)], [ratio], [$28 times$ diff (ms)],
      [e2e $Delta T$ (ms)], [explained]),
    [512], [42.3], [v1], [51.8], [1.22], [0.27], [−0.05], [—],
    [2048], [65.0], [v6], [79.7], [1.23], [0.41], [0.41], [101%],
    [8192], [148.3], [v6], [168.0], [1.13], [0.55], [1.66], [33%],
    [16384], [260.9], [v6], [283.3], [1.09], [0.63], [2.22], [28%],
  ),
  caption: [Kernel-level timings on the Qwen2.5-1.5B shape (`results/decode_flash.json`, `qwen2.5-1.5b`, batched
    mode, median of 3 rounds; AC power) against the end-to-end gap of @tab:e2e3-gap. "ours" is the kernel the
    model runs at that length: the `auto` row at 512, 8192 and 16384 (version 1, 6 and 6) and the
    `v6_split_gqa_tg_vec` row at 2048. "$28 times$ diff" is $28 times ("ours" - "SDPA")$: what the slower kernel
    alone would add to a step of 28 layers. At 512 tokens there is no measurable end-to-end gap to explain.],
) <tab:e2e3-kernel>

The arithmetic for the first row: $51.8 - 42.3 = 9.5$ µs per call, $28 times 9.5 = 266$ µs $approx 0.27$ ms per
step. The measured gap at 512 tokens is $-0.05$ ms with a range of $-0.46$ to $0.37$ ms, which contains 0.27: the
rounds cannot tell a step 0.27 ms slower from no difference at all, so at this length there is nothing to
attribute. At 2048 tokens, version 6's excess over SDPA, $79.7 - 65.0 = 14.7$ µs per call, would add
$28 times 14.7 = 0.41$ ms per step — the same as the 0.41 ms measured (range 0.28–0.53 ms): the kernel-level
difference accounts for the whole end-to-end gap. Since the two files come from different benchmarks on
different days, "the whole gap, within the precision of the comparison" is the honest reading. At 8192 and 16384
tokens it accounts for only 33% and 28%.

#key-idea[
  *Kernel-level and end-to-end speed are different quantities.* A kernel-level ratio compares two kernels on the
  same input, alone, under the same timing protocol. An end-to-end ratio compares two whole programs, in which the
  kernel is one part among many and its *integration* — the Python wrapper, the extra launches, how its inputs are
  laid out — is also part of the cost. Measure both; the difference between them is information.
]

*Candidate 2: something outside the kernel costs us time.* At the two longest lengths, 67% and 72% of the gap is
not explained by kernel time as measured in Chapter 3. We have *not* measured where it goes, and we will not
pretend otherwise. What we can say from the code and the data is this:

- Each of our calls runs more Python than the stock call before the GPU sees any work: `decode_attention` checks
  shapes, chooses a variant and a split count, and builds template arguments (`ops/attention.py` lines 98–159).
  Because `y.item()` waits for the whole step, any CPU time spent building the graph adds directly to the step
  time — 28 times per step. This would add a cost that does *not* grow with $L$.
- Launch counts differ in a way we cannot pin down. Version 6 issues two kernels (partial and merge); version 1,
  which the model runs at 512 tokens, issues one. MLX's SDPA has a two-pass form of its own — the kernel library
  of our installation contains kernels named `sdpa_vector_2pass_1` and `sdpa_vector_2pass_2` — which, according to
  MLX's source, it selects for long key sequences. We did not check at which length MLX 0.32.4 switches, so we
  cannot say at which of our lengths the two paths differ in launches.
- The unexplained part is not constant: from @tab:e2e3-kernel it is $-0.05 - 0.27 = -0.31$ ms at 512 tokens
  (inside the noise), $0.41 - 0.41 approx 0$ ms at 2048, $1.66 - 0.55 = 1.11$ ms at 8192 and $2.22 - 0.63 = 1.59$ ms
  at 16384. It is zero within the noise at the two short lengths and *grows with the context* at the two long
  ones. A per-call overhead that does not depend on $L$ cannot produce that shape. (The 16384-token value is the
  least certain: its `stock` rounds differ by 2.23 ms, so its gap ranges from 0.75 to 3.69 ms.)
- The kernel in `e2e.json` is not byte-for-byte the kernel of `decode_flash.json`: Milestone 7 added the `cap`
  stride (the cache is read inside a larger preallocated buffer, #_sec("How mlx-lm")), and the context length
  in the model grows from $L + 1$ to $L + 64$ during the 64 timed steps. Inside the model, the 868.5 MB of
  weights also stream through the memory system between two attention calls, which a kernel benchmark that calls
  attention back to back never sees. Each of these could cost time in proportion to $L$ — the shape the data
  show — but none of them was measured.

So our honest conclusion is: *the kernel-level gap explains the end-to-end gap at 2048 tokens and about 30% of it
at 8192 and 16384; at 512 tokens there is no measurable gap. The rest is unattributed, and it grows with the
context.* Exercise 11 asks you to design the experiment that would attribute it.

#pitfall[
  *Do not explain a gap with the first plausible story.* "Python overhead" is plausible and perhaps part of the
  answer, but it predicts a constant cost per step, and the data show a cost that grows with the context. A hypothesis must predict the
  *shape* of the data, not only its sign — the same discipline as bug \#7 (Chapter 0), where the cheap hypothesis
  was tested, failed, and was recorded as failed.
]

== The KV cache's memory <sec:e2e3-memory>

#figure(
  placement: auto,
  image("../../results/plots/m7_memory.svg", width: 86%),
  caption: [Bytes of KV cache allocated for all 28 layers at the end of the 64 decode steps, in MiB
    ($2^20$ bytes), `kv_cache_bytes` of `results/e2e.json`. The stock and our fp16 cache have identical storage,
    so their lines coincide (the dashed stock line is hidden under the fp16 line).],
) <fig:e2e3-memory>

The cache sizes in @fig:e2e3-memory can be predicted *exactly*. For the stock and fp16 caches, #_sec("How mlx-lm")
already did it (@fig:k2m-capacity): the capacities 768, 2304, 8448 and 16640 times 28 672 bytes per token slot
give 21.0, 63.0, 231.0 and 455.0 MiB, exactly the measured values. Our `MetalQuantKVCache` grows to the same
capacities (its `_grow` rounds up to a multiple of 256, line 59 of `mlx_lm_patch.py`), so only the bytes per row
differ.

For the quantized caches, Chapter 5's storage rule (the docstring of `kv_cache/quant.py`) applies: per token per KV
head, an 8-bit row of 128 elements takes 128 bytes of codes plus, for each of the 4 groups of 32, a two-byte scale
and a two-byte zero — $128 + 4 dot 4 = 144$ bytes, against 256 bytes in fp16. A 4-bit row takes $64 + 16 = 80$
bytes. So `int8` stores $144 \/ 256 = 56.25%$ of the fp16 bytes and `k8v4` stores $(144 + 80) \/ 512 = 43.75%$.
Check at $L = 16384$: $0.5625 dot 455.0 = 255.9$ MiB (measured: 255.94) and $0.4375 dot 455.0 = 199.1$ MiB
(measured: 199.06).

The quantized caches do what Chapter 5 promised for memory: at 16384 tokens, `k8v4` saves
$455.0 - 199.1 = 255.9$ MiB of cache. In exchange (`results/kv_quant_quality.json`, recalled from Chapter 5), the
teacher-forced perplexity on our 1024-token test text rises from 22.593 (stock) to 22.766 for `k8v4` (+0.77%) and
to 22.717 for `int8` (+0.55%).

*Peak memory.* `peak_memory_bytes` is larger than the cache: for our fp16 path it is 0.99, 1.49, 1.76 and 2.11 GiB
at the four lengths (1 GiB = $2^30$ bytes); for `k8v4`, 0.97, 1.43, 1.52 and 1.64 GiB. The difference between the
peak and the cache grows with $L$ too (for fp16, from 0.97 GiB at 512 tokens to 1.67 GiB at 16384), so the peak is
not simply "weights plus cache". We did not break it down further. One consequence must be stated plainly: the
project specification asks for working sets of at most about 1.5 GB on this 8 GB machine, and *every* run at 2048,
8192 and 16384 tokens exceeded it, for every kind including the quantized caches and `no_attn` (the fp16 peak of
1.49 GiB at 2048 tokens is 1.60 GB; even `k8v4` peaks at 1.53, 1.63 and 1.76 GB, and `no_attn` at 1.56, 1.74 and
1.97 GB). Only the 512-token runs, at 1.04–1.06 GB, stayed under. Swap use was not monitored during the run, so we
cannot rule out that the longest runs paid for paging to disk; the `stock` and `fp16` peaks at each length are
within 0.2% of each other, so those two would have paid alike.

== Quantized caches: less memory, more time <sec:e2e3-quant>

Chapter 5 found that the fused-dequantize kernel was not faster than fp16 version 6 on this model's shape even
though it reads fewer bytes, because at these shapes the kernel's time is set by per-key work, not by bytes
(bug \#21). End to end, the quantized caches are slower still, by these amounts per step:
$
  T_"int8" - T_"fp16" = 2.84, thick 1.93, thick 1.86, thick 2.19 "ms" quad "at" L = 512, 2048, 8192, 16384.
$
Notice the shape: about 2 ms at every length, with no clear growth in $L$. The 512-token value is the least
reliable — its two `int8` rounds measured 16.296 and 17.611 ms, 1.31 ms apart — so we fit a straight line by hand
through the 2048 and 16384 points instead: the slope is $(2.193 - 1.927) \/ (16384 - 2048) = 0.266 \/ 14336$ ms per
token $approx 19$ ns per token, and the intercept is $1.927 - 2048 dot 0.0000186 approx 1.89$ ms. So roughly 2 ms per
step — 67 µs per layer — is spent on something whose cost does not depend on the context length. (The first,
battery run gave the same picture, an intercept of about 2.00 ms, from its end points.)

An attention kernel's cost grows with $L$. What does not? The *quantize-on-append* step, which runs once per layer
per token whatever the context length:

#block(breakable: false)[#code-listing("src/metal_attention/kv_cache/quant_cache.py", lines: "42–52")[
#numbered(42)[
```python
    def append(self, k: mx.array, v: mx.array) -> None:
        """k, v: (B, Hkv, n, D) new tokens; quantized here, once (quantize-on-append)."""
        n = k.shape[2]
        assert self.length + n <= self.cap, "QuantKVCache: capacity exceeded"
        sl = slice(self.length, self.length + n)
        for pool, x in ((self.k, k), (self.v, v)):
            qt = quantize(x, pool.bits, self.group_size)
            pool.data[:, :, sl, :] = qt.data
            pool.scale[:, :, sl, :] = qt.scale
            pool.zero[:, :, sl, :] = qt.zero
        self.length += n
```]] <lst:e2e3-append>]

For each of K and V (line 47), line 48 calls Chapter 5's `quantize`, which is written with ordinary MLX array
operations — a conversion to fp32, a group minimum and maximum, a subtraction and division for the scale, two
conversions to fp16, a guard against zero scales, the rounding and clipping of the codes, and a conversion to
`uint8` (lines 39–48 of `kv_cache/quant.py`). Lines 49–51 then write three slices into the pools. Each operation is
a separate GPU kernel acting on a tiny tensor — one token, two heads, 128 elements — so each is pure
latency (bug \#2, Chapter 0: a small kernel costs its fixed per-launch time, not its bytes). This happens for K
and for V, in each of 28 layers, at every step. A fixed per-step cost of this kind is what the intercept
measures. This is bug \#22 of `PROGRESS.md` (told in @sec:e2e3-bugs-lessons): the end-to-end loss of the quantized caches comes from the
kernel (the slope) *plus* quantize-on-append (the intercept). The match is evidence, not proof: we did not time
`append` in isolation.

#check[
  The `k8v4` step at 512 tokens (17.03 ms) is slower than `int8` (16.95 ms), yet `k8v4` stores fewer bytes. Using
  the two round medians of `k8v4` at 512 tokens (16.698 and 17.355 ms) and of `int8` (16.296 and 17.611 ms), is
  the difference larger than the noise between rounds? (Answer: no. The difference of medians is 0.07 ms, while
  the `int8` rounds alone differ by 1.31 ms. Pairing the rounds, the smallest `k8v4` round minus the largest
  `int8` round is $16.698 - 17.611 = -0.91$ ms and the largest minus the smallest is $17.355 - 16.296 = 1.06$ ms:
  the range contains zero, so two rounds cannot say which is faster. The first, battery run had `k8v4` slower in
  both rounds, by 0.45 ms at least; the re-run shows how little two rounds can settle.)
]

== Measuring $f$ <sec:e2e3-f>

We now apply Amdahl's law (@sec:e2e3-amdahl) to the measured numbers. The `no_attn` run gives $T_"rest"$ directly, because it is the same step with attention removed
(@lst:k2-noattn). Then $T_"attn" = T - T_"rest"$ and
$
  f = (T - T_"no_attn") / T.
$ <eq:e2e3-f>
That is exactly what `bench/plot_m7.py` computes for the attention-share figure:

#block(breakable: false)[#code-listing("bench/plot_m7.py", lines: "30–38")[
#numbered(30)[
```python
def attention_share(d: dict) -> None:
    Ls = sorted({r["L"] for r in d["rows"]})
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for kind in ("stock", "fp16"):
        share = []
        for L in Ls:
            t = next(r for r in d["rows"] if r["L"] == L and r["kind"] == kind)["median_step_s"]
            t0 = next(r for r in d["rows"] if r["L"] == L and r["kind"] == "no_attn")["median_step_s"]
            share.append(100 * (t - t0) / t)
```]] <lst:e2e3-share>]

#figure(
  placement: auto,
  image("../../results/plots/m7_attention_share.svg", width: 84%),
  caption: [Attention's share $f$ of a decode step, @eq:e2e3-f, for stock mlx-lm and for our fp16 path, from the
    median step times of `results/e2e.json` (AC power). See @tab:e2e3-f for the spread between rounds.],
) <fig:e2e3-share>

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto, auto),
    align: (right, right, right, right, right, right, right),
    table.header([$L$], [$T_"stock"$ rounds (ms)], [$T_"no_attn"$ rounds (ms)], [$f_"stock"$], [$f_"stock"$ range],
      [$f_"fp16"$], [$T_"attn, stock" \/ 28$ (µs)]),
    [512], [13.82, 14.50], [12.57, 10.96], [16.9%], [9.0–24.4%], [16.7%], [85.6],
    [2048], [14.83, 14.85], [10.79, 10.79], [27.3%], [27.2–27.3%], [29.2%], [144.4],
    [8192], [16.92, 16.99], [10.77, 10.97], [35.9%], [35.2–36.6%], [41.6%], [217.4],
    [16384], [18.81, 21.03], [11.20, 11.17], [43.8%], [40.4–46.9%], [49.5%], [311.8],
  ),
  caption: [The attention share. "Range" recomputes $f_"stock"$ for each of the four pairings of a `stock` round
    median with a `no_attn` round median. Last column: the attention time per layer implied by
    $T_"stock" - T_"no_attn"$.],
) <tab:e2e3-f>

A worked example at 16384 tokens: $T_"stock" = 19.918$ ms and $T_"no_attn" = 11.187$ ms, so
$T_"attn" = 8.731$ ms and $f = 8.731 \/ 19.918 = 0.438$. Attention is over two fifths of a step at 16384 tokens
and about a sixth at 512. This is the number that #_sec("Motivation") used to motivate the chapter, now with its
error bars.

Two remarks on reliability. First, look at the rounds at the two ends: at 512 tokens the `no_attn` rounds differ
by 1.62 ms, and at 16384 tokens the `stock` rounds differ by 2.23 ms. Since $f$ is computed from a *difference* of
two step times, that noise lands in full on the numerator, and at 512 tokens the range of $f_"stock"$ is
9.0–24.4% — the median 16.9% should be read as "somewhere between a tenth and a quarter". At 2048 and 8192 tokens
the rounds agree and the range is at most 1.5 percentage points wide. AC power and a quiet machine did not remove
this noise; only more rounds can narrow it. Second, a sanity check on what the subtraction measures: the last
column of @tab:e2e3-f divides $T_"attn"$ among the 28 layers and can be set beside the time Chapter 3 measured for
SDPA alone on this shape (@tab:e2e3-kernel). The subtraction is larger at every length: 85.6 against 42.3 µs at
512 tokens and 144.4 against 65.0 µs at 2048 (about twice), 217.4 against 148.3 µs at 8192 (47% more) and 311.8
against 260.9 µs at 16384 (20% more). So attention costs more inside the model than in a kernel benchmark that
calls it back to back; relative to the kernel time, the excess is largest at short context and smallest at
the longest. (The battery run seemed
to agree within 10% at the long lengths; that agreement came from its too-slow `no_attn` rows.) Part of the excess
is per call — the Python wrapper and launches that a batched benchmark amortizes — and part grows with $L$, the
same shape as the unattributed gap of @sec:e2e3-why; we did not measure either part. The subtraction still
measures what Amdahl's law needs: how much of the step removing attention would save.

== What a 2× faster attention kernel would buy <sec:e2e3-2x>

Take stock mlx-lm as the baseline and imagine replacing SDPA by a kernel twice as fast ($s = 2$). By
@eq:e2e3-amdahl, at 512 tokens with $f = 0.169$:
$
  S = 1 / (0.831 + 0.169 \/ 2) = 1 / (0.831 + 0.0845) = 1 / 0.9155 = 1.092.
$
At 16384 tokens with $f = 0.438$:
$
  S = 1 / (0.562 + 0.438 \/ 2) = 1 / (0.562 + 0.219) = 1 / 0.781 = 1.280.
$
The same kernel improvement is worth 9.2% of decode speed at 512 tokens and 28% at 16384 tokens.
@tab:e2e3-amdahl adds the other lengths, a 4× faster kernel, and the ceiling.

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (right, right, right, right, right, right),
    table.header([$L$], [$f_"stock"$], [$S(s = 2)$], [$S(s = 4)$], [ceiling $1 \/ (1 - f)$],
      [$s$ needed for $S = 1.1$]),
    [512], [0.169], [1.092], [1.145], [1.204], [2.16],
    [2048], [0.273], [1.158], [1.257], [1.375], [1.50],
    [8192], [0.359], [1.219], [1.368], [1.560], [1.34],
    [16384], [0.438], [1.281], [1.490], [1.781], [1.26],
  ),
  caption: [Amdahl's law, @eq:e2e3-amdahl and @eq:e2e3-inverse, with $f$ from @tab:e2e3-f (stock). Values use the
    unrounded $f$; at 512 tokens the wide range of $f$ (9.0–24.4%) makes every entry of that row uncertain.],
) <tab:e2e3-amdahl>

Read the last column with @eq:e2e3-inverse. For a 10% faster model at 512 tokens we would need
$s = 0.169 \/ (0.909 - 0.831) = 0.169 \/ 0.078 = 2.2$: a kernel more than twice as fast as SDPA, and even an
infinitely fast one would give only 20%. With the ends of the range of $f$ at 512 tokens the answer runs from
"impossible" to about 1.6 (Exercise 5) — which shows how much a decision can hang on two noisy rounds. At 16384
tokens, $s = 0.438 \/ (0.909 - 0.562) = 0.438 \/ 0.347 = 1.26$: a kernel 26% faster than SDPA would do.

#key-idea[
  *Optimize where the time is.* At short contexts, a decode step of this model is dominated by everything except
  attention — mostly reading the 4-bit weights for the matrix multiplications (#_sec("Anatomy")). Attention
  kernel work pays off in proportion to $f$, and $f$ grows with the context length. Before optimizing a part,
  measure its share; @eq:e2e3-ceiling then tells you, before you write a line of code, the most you can win.
]

== Kernel-level against end-to-end <sec:e2e3-k-vs-e2e>

Amdahl's law also runs backwards: it *predicts* the end-to-end effect of a kernel that is slower ($s < 1$). Write
$r = t_"ours" \/ t_"SDPA" = 1 \/ s$ for the kernel-level time ratio of @tab:e2e3-kernel. Then
$T' \/ T = (1 - f) + f r$. At 16384 tokens, $r = 283.3 \/ 260.9 = 1.086$ and $f = 0.438$:
$
  T' / T = 0.562 + 0.438 dot 1.086 = 0.562 + 0.476 = 1.038.
$
Amdahl predicts our fp16 path to take 3.8% longer per step than stock. It measured 11.2% (@tab:e2e3-gap). At 2048
tokens, with version 6's $r = 79.7 \/ 65.0 = 1.226$ and $f = 0.273$, the prediction is
$0.727 + 0.273 dot 1.226 = 1.062$, 6.2%, against a measured 2.7% — an *overshoot*, although the direct comparison
of @tab:e2e3-kernel matched the gap at this length exactly. The two methods disagree because Amdahl multiplies
all of $T_"attn"$ by $r$, and $T_"attn"$ measured by subtraction (144.4 µs per layer) is more than twice SDPA's
kernel time (65.0 µs): much of attention's time in the model is per-call cost that our path and stock pay alike,
not kernel time that grows by the factor $r$. At 512 and 8192 tokens (Exercise 7 asks you to compute them) the
prediction overshoots the measured $-0.3%$ and falls short of the measured 9.8%. The law is not wrong; its
assumptions are. It assumes that all of $T_"attn"$ is kernel time and that our integration changes *only* the
time of the kernel. At short contexts the first assumption fails and the law overshoots; at long contexts the
second fails and it falls short — something else in our attention path costs time that grows with $L$, the same
conclusion that @sec:e2e3-why reached by subtraction, reached here from the other side.

Keep the scale of all this in mind. Chapter 3's best result for this shape was version 6 at
$L = 32768$: 69.5 GB/s, 1.008 times SDPA's bandwidth (`decode_flash.json`, summary). Measured again as an
interleaved A/B ratio in five sessions (@sec:ab-sessions; $L = 32768$, $B = 1$, batched timing), version 6 took
0.978 of SDPA's time on this shape (sessions 0.942–0.989), faster in every session: an advantage of about 2%. Even
if that carried over to the model, @eq:e2e3-amdahl with $f approx 0.44$ (the share at 16384 tokens, the longest
we measured) would turn it into $1 \/ (0.562 + 0.438 dot 0.978) = 1.010$ — a 1% faster model; with Chapter 3's
0.8%, $1 \/ (0.562 + 0.438 \/ 1.008) = 1.003$. A kernel that ties a well-tuned library kernel buys
nothing end to end; the value of this project's kernels lies elsewhere — in what we learned building them, and in
the features SDPA does not have (paging, quantized caches, MLA).

#check[
  (a) Using @eq:e2e3-ceiling, what is the largest end-to-end speedup any attention kernel could give stock mlx-lm
  at 8192 tokens? (b) Our fp16 path's attention share at 8192 tokens is 41.6%, larger than stock's 35.9%. Does a
  larger $f$ mean our path has *more* to gain from a faster kernel, and is that good news? (Answers: (a)
  $1 \/ (1 - 0.359) = 1.56$. (b) Yes, more to gain, but only because our attention is slower: $f$ grew because
  $T_"attn"$ grew, not because the rest shrank. A larger share is an opportunity, never an achievement.)
]

= Bugs and lessons <sec:e2e3-bugs-lessons>

Two entries of `PROGRESS.md` belong to this milestone. The first was told in full in Chapter 5; we add only what
the integration explains. The second is new.

#bug(
  [Bug \#19 — duck typing cuts both ways (seen from the routing rule)],
  [The first `MetalQuantKVCache` stored its bit widths as `bits` and `group_size`, and prefilling a prompt into it
   crashed inside `quantized_matmul`, an MLX function none of our code calls. Chapter 5 (Section 5.14) tells the
   story.],
  [mlx-lm's helper decides that a cache is in *its own* quantized format by testing `hasattr(cache, "bits")`, so
   it took mlx-lm's quantized path with our fp16 arrays. What the routing rule of @fig:k2-route adds is why *only
   prefill* crashed: decode calls on our caches never reach the original helper, because the wrapper intercepts
   them first; prefill calls always do.],
  [Rename the attributes to `q_bits`, `q_group_size`, `q_v_bits` (@lst:k2-qcache-a, lines 50–54), with a comment
   so that nobody tidies them back.],
  [Your attribute names are part of someone else's API. Before handing an object to a library, search the library
   for `hasattr` and `getattr` on the parameter you are filling — and remember that a wrapper which handles some
   calls itself hides the bug in the calls it does not handle.],
)

#bug(
  [Bug \#22 — the quantized caches are slower end to end, although they read fewer bytes],
  [`int8` and `k8v4` gave 9.0–17.1% fewer tokens per second than our own fp16 path at every measured length
   (@tab:e2e3-tokens), although their caches hold only 56.25% and 43.75% of the fp16 bytes.],
  [Two causes, separated by their shape in $L$ (@sec:e2e3-quant). The per-step gap of `int8` over `fp16` is
   1.86–2.84 ms with no clear trend in $L$, and a straight line through its 2048- and 16384-token points has an
   intercept of about 1.89 ms that does not depend on $L$. Quantize-on-append (@lst:e2e3-append) runs about eight small MLX operations per layer per token
   (`PROGRESS.md`), each a launch-latency-bound kernel on 256 elements, for K and V in 28 layers — a fixed cost
   per step. The small slope is the kernel-level per-key cost of bug \#21: the fused-dequantize kernel is not
   bandwidth-bound on this shape, so reading fewer bytes does not make it faster.],
  [Not done at commit `8b8b894`. The fix is a fused quantize-on-append kernel, one launch per layer
   (Exercise 9); the per-key cost needs the work of bug \#21's "next step" (@sec:e2e3-next).],
  [A fixed per-step cost hides behind a per-byte one. When a change that should save bytes does not save time,
   fit time against size and look at the intercept: the part that does not scale is often where the time went.],
)

= Retrospective of the whole project <sec:e2e3-retro>

Eight milestones ago this project started with a question about one machine — how fast can an Apple M2 read
memory? — and ended with a 1.5-billion-parameter language model generating text through kernels we wrote. This
section looks back over the whole log in `PROGRESS.md`: what worked, what did not, and what the bugs taught.

== The arc in one table <sec:e2e3-arc>

#figure(
  placement: none,
  _tbl(
    (auto, 1fr),
    align: (left, left),
    table.header([Milestone], [What it established]),
    [0. Roofline], [How to measure: a hot GPU, interleaved rounds, the read roof (recorded as 83.6 GB/s in
      `decode_flash.json`'s `peak_read_gbps_used`) and the compute roof; the roofline as the compass for every
      later chapter.],
    [1. First kernels], [Threads, threadgroups, SIMD-groups; reductions from serial to SIMD-level; softmax as a
      row-wise reduction.],
    [2. Attention], [Attention's math, the KV cache, and why decode attention has the arithmetic intensity
      $approx H_q \/ H_"kv"$ FLOP per byte — far left of the ridge, memory-bound.],
    [3. Flash-decoding], [Online softmax, split-K, GQA sharing, the register cliff, compile-time loops. Version 6
      reached 81.2, 69.5 and 85.9 GB/s at $L = 32768$ on the three model shapes, 1.055, 1.008 and 1.053 times
      SDPA (`decode_flash.json`).],
    [4. Paged KV cache], [Block tables, reference counts, copy-on-write; a cheap indirection in the kernel (at
      $L = 32768$, block size 16: 0.8% on Llama-3-8B and 6.6% on Qwen2.5-1.5B in the A/B sessions of
      @sec:ab-sessions).],
    [5. Quantized cache], [Group-wise int8/int4 with fused dequantization; keys have outlier channels (layer 0: the
      largest channel's maximum is 71.9 times the median channel's for K, 3.8 times for V,
      `kv_quant_quality.json`), so 8-bit keys with 4-bit values.],
    [6. MLA], [Weight absorption turns a memory-bound operation compute-bound; the matrix unit (8×8 MMA).],
    [7. Integration], [Our kernels inside mlx-lm: same text, perplexity 22.596 vs 22.593, top-1 agreement 99.6%;
      level with stock at 512 tokens, 2.7–10.0% fewer tokens per second at 2048–16384.],
  ),
  caption: [The project in one table. Numbers only where `results/decode_flash.json`,
    `results/kv_quant_quality.json`, `results/e2e.json` or `results/ab_summary.json` hold them.],
) <tab:e2e3-arc>

One footnote to the Milestone 3 row: Llama-3-8B's 85.9 GB/s is *above* the 83.6 GB/s read roof of Chapter 0. A
roof is itself a measurement with an error bar, not a law of nature — a fact this project met more than once.

== What worked <sec:e2e3-worked>

*Measure before you optimize, and know what you are measuring.* Every optimization in Chapter 3 started from a
measurement that disagreed with an expectation, and the roofline told us *which* expectation: a kernel at 30 GB/s
on a memory-bound problem has 50 GB/s of headroom; a kernel at 85 GB/s has none. Bug \#11 ("more splits made it
slower") was solved by computing the bytes the kernel really moved, not the bytes we thought it moved.

*Oracles.* Every kernel had a slow, obviously correct reference to compare against — the plain reference
attention of Chapter 2, the contiguous kernel for the paged one (bit for bit), the dequantized cache for the
quantized one, stock mlx-lm for the integrated model. Each new kernel was a diff against an old, trusted one, so a
failing test always pointed at a small change.

*Small, explicit steps.* Versions 0 to 6 of Chapter 3 each changed one idea. When version 3 got *slower* on the
Qwen shape, we knew exactly which idea to suspect.

*A written log.* `PROGRESS.md` recorded every surprising result, including the hypotheses that failed
(bugs \#7 and \#10). Writing "this did not work" down is what stopped us from trying it again.

== What did not work, or not yet <sec:e2e3-not>

*Quantization did not speed up this model.* The quantized caches save memory and keep quality (with 8-bit keys),
but on the Qwen shape they are slower, at kernel level (bug \#21; in the A/B sessions of @sec:ab-sessions `int8`
took 1.072 and `k8v4` 1.129 times the fp16 kernel's time at $L = 32768$, slower in every session) and end to end
(bug \#22, @sec:e2e3-quant). On Llama-3-8B the same kernels took 0.801 and
0.805 times the fp16 time, faster in every session. That contrast is the lesson of bug \#21 and the most
important "negative" result of the project: compressing data pays only when the quantized kernel's per-row work
stays below the fp16 kernel's time. Being at the roof makes that likely but neither guarantees nor is required
for it (Llama-3-8B already gains 1.11–1.13 times at $L = 4096$, where its fp16 kernel is at 78% of the roof): on
Llama-3.2-1B the fp16 kernel runs at 97.5% of the read roof at $L = 32768$, yet `int8`, `int4` and
`k8v4` reach only 0.878–0.918 of its speed there (`decode_quant.json`; Chapter 5, section "Diagnosis: fewer bytes
help only above the work floor").

*Matching SDPA on this shape.* On the Qwen shape our kernels are slower than SDPA at every length the model ran,
512 to 16384 tokens (1.09–1.23 times in time, @tab:e2e3-kernel); `decode_flash.json` puts `auto` ahead of SDPA on
this shape only at 32768. The A/B sessions confirm both ends: `auto` took 1.099 times SDPA's time at
$L = 1024$, slower in every session, and version 6 took 0.978 times at $L = 32768$, faster in every session. At short $L$, version 1's fixed per-call costs dominate (a short decode attention is a
few microseconds of work wrapped in fixed costs); at long $L$, per-key work keeps version 6 below the roof
(bug \#21).

*Integration costs more than the kernel.* @sec:e2e3-why found a gap between kernel-level and end-to-end that we
could not fully attribute.

== The bug log as a curriculum <sec:e2e3-bugs>

`PROGRESS.md` lists 23 bugs and rejected hypotheses. Read by theme rather than by date, they form a curriculum of
their own.

#figure(
  placement: auto,
  _tbl(
    (auto, 1fr, 2.4fr),
    align: (left, left, left),
    table.header([Theme], [Bugs], [Lesson]),
    [Measurement], [\#2, \#4, \#9, \#15, \#24, \#25], [A number is a measurement of a *situation*: launch latency
      (\#2), power and sleep state (\#4, \#25), GPU clock (\#9), other programs on the GPU (\#15), the session
      itself (\#24). Record the situation with the number; interleave what you compare, across sessions.],
    [Hypotheses that failed], [\#7, \#10], [Test the cheap hypothesis, time the pieces before optimizing one, and
      write down what was ruled out.],
    [Resource limits], [\#3, \#6, \#12, \#14, \#16, \#17], [Memory for batched outputs (\#3); grid size (\#6);
      registers (\#12, \#14: a cliff in a sweep is a resource limit); threads per threadgroup (\#16); 32 KiB of
      threadgroup memory (\#17). Every resource has a limit, and a sweep finds it.],
    [Bytes and the roofline], [\#8, \#11, \#13, \#18, \#21, \#22, \#23], [Count the bytes the kernel really moves
      (\#11, \#23: a dtype cast is a full read and write); know which side of the ridge you are on (\#8, \#18,
      \#21); a change that does not change the bottleneck changes nothing (\#13); a fixed per-step cost hides
      behind a per-byte one (\#22).],
    [Interfaces], [\#1, \#5, \#19], [Check the installed API (\#1); tiny inputs take other code paths (\#5); your
      attribute names are part of someone else's API (\#19).],
    [Numerics], [\#20], [Measure quantization on real activations: keys and values are different kinds of data.],
  ),
  caption: [The 25 entries of `PROGRESS.md`'s "Bugs & lessons", grouped by theme. Each appears once.],
) <tab:e2e3-bugs>

If you remember one row, remember *measurement*. Six of the 25 entries are not bugs in the code at all; they are
bugs in the *experiment*. A kernel that is correct but measured in the wrong situation produces a wrong conclusion
just as surely as a kernel with an off-by-one error, and it is harder to notice, because nothing crashes.

== Honest limitations <sec:e2e3-limits>

- *A first run on battery.* The benchmarks of Chapters 5–7 were first run on battery (owner-approved). They were
  re-run on AC power on a quiet machine, and the re-runs are the cited data; the battery files are kept in
  `results/battery-2026-11-26/`. Most rows agreed within ±10%, but not all: for this chapter the `no_attn` rows
  were 8–17% slower on battery, enough to change the attention share and an explanation built on it
  (#_sec("Motivation")). Every number in the book is still a single run of a benchmark, or five A/B sessions on
  one day (@sec:ab-sessions); none was repeated on another machine.
- *Two rounds.* The end-to-end benchmark used two interleaved rounds per point; at some points the rounds
  disagree by up to 2.2 ms (@tab:e2e3-f), and at 512 tokens they cannot tell our fp16 path from stock.
- *fp16 path slower than stock.* 2.7–10.0% fewer tok/s at 2048 to 16384 tokens, growing with the context (level
  at 512), and the cause is only partly attributed (@sec:e2e3-why).
- *Quantized speed.* The quantized caches are slower than fp16 at every measured length.
- *Peak memory above the guideline.* Every run at 2048, 8192 and 16384 tokens, for every cache kind including
  `no_attn`, peaked above the project's 1.5 GB working-set guideline (@sec:e2e3-memory); swap was not
  monitored.
- *Cold measurements in Chapters 0–1.* Bug \#9 showed that short kernels must be timed on a hot GPU. Chapter 0's
  dispatch-overhead numbers and some of Chapter 1's smallest-size points were measured before that protocol
  existed, and `PROGRESS.md` still lists re-running them as a to-do. Large-transfer results, such as the read
  roof, are unaffected.
- *Scope.* Batch size 1, decode only (prefill uses mlx-lm's own path), and two mlx-lm model families (Qwen2 and
  Llama, `PATCHED_MODULES` in `mlx_lm_patch.py`).

= How sure are the headline claims? <sec:ab-sessions>

Every headline of this book is a *ratio*: our kernel against a baseline, our model path against stock mlx-lm.
Almost all of them come from one run of one benchmark: one *session*, in which a few interleaved rounds were
taken one after another. The spread between those rounds says how much the measurement wobbles *within* a
session. It says nothing about how much the whole session might sit above or below another one.

Chapter 0 measured that second kind of spread, the *between-session variation*, and found it larger (Chapter 0,
section “A second run, two days later”). Its bandwidth and Chapter 1 benchmarks were re-run two days later, also
on AC, with the hot-GPU protocol that had been added in the meantime (`results/rerun-2026-11-27-ac/comparison.json`).
The read roof moved from 83.6 to 90.4 GB/s, outside the original run's own five-round range of 82.6–87.6 GB/s. Of
the 374 matched memory rows only 63% agreed within ±10%, and the 10th and 90th percentiles of the speed ratio
were 0.81 and 1.12. Large transfers (at least 64 MiB, 103 rows) repeated better — median ratio 1.016, 80% within
±10% — and small ones (below 1 MiB, 71 rows) worse, only 34% within ±10%. The battery and AC runs of this chapter
tell the same story: most rows agreed within a few percent, and a few moved by 8–17% (#_sec("Motivation")). If a
whole session can move by several percent, a claim such as "3% faster than SDPA" taken from one session might
be nothing more than the luck of that session.

== The interleaved A/B method <sec:ab-method>

`bench/ab_sessions.py` re-measures each headline claim as an *interleaved A/B ratio*, and repeats the measurement
in several separate sessions.

*One comparison.* Both implementations get the same inputs: random fp16 tensors of a model's attention shape,
batch $B = 1$, at $L = 32768$ (or $L = 1024$ for the short-context comparison of `auto` against SDPA). The GPU is
heated for 1 s. Then come 15 *rounds*. In each round, A ("ours") and B (the baseline) are timed back to back with
the harness's `time_fn`: 2 warm-up evaluations, then 10 timed evaluations, each of which runs 8 independent calls
in one `mx.eval` (the *batched* timing mode of Chapter 3) after a 10 ms burst of GPU heat; the round's time for each
side is the median per call. The order *alternates*: ours first in even rounds, the baseline first in odd ones.
Each round yields one ratio,
$
  rho = t_"ours" \/ t_"baseline",
$
below 1 when ours is faster. The session's value for the comparison is the median of its 15 ratios.

*The end-to-end comparison.* For our model path against stock mlx-lm, a round runs `bench/e2e.py`'s `run_one`
(@lst:k2m-run-one) for both kinds at $L = 2048$, again in alternating order; each run's value is the median of its
64 decode steps. A model run takes seconds rather than milliseconds, so a session has 4 such rounds.

*One session.* A session first waits for AC power and a quiet machine (`require_ac_power`: at least 300 s without
keyboard or mouse input and a 1-minute load average of at most 4.0), cools down for 5 s, runs the 11 kernel
comparisons, cools down for 3 s and runs the end-to-end comparison — about 115 s in all — and writes
`results/ab/session-<time>.json`. Five sessions were run on 2026-12-01, starting at 05:51, 06:53, 07:55, 08:57 and
09:59 UTC, all on AC. `python -m bench.ab_sessions --summarize` then writes `results/ab_summary.json`: for each
comparison, the *median of the five session medians*, the smallest and largest session median, the 10th and 90th
percentiles of all rounds pooled (75 rounds per kernel comparison, 20 for the end-to-end one), and whether ours was
faster — or slower — in *every* session.

*Why interleave, and why alternate.* The machine's state drifts: the GPU clock, the temperature of a fanless
laptop, background work. Drift that is slow compared with one round — a fraction of a second for a kernel
comparison — hits both sides of the round almost equally and cancels in $rho$; two separate runs, minutes apart,
would carry it in full into their ratio. Alternating the order cancels a *position* effect: if whichever side runs
second gains from a hotter GPU or from data left in a cache, then ours enjoys that advantage in half the rounds and
the baseline in the other half, and the median sees no bias. What interleaving cannot cancel is drift faster than a
round, a change of state that helps one implementation more than the other, and anything that stays the same all
day. All five sessions ran on one machine, with one MLX version, within about four hours: "between sessions"
here means hours apart, not different days, an operating-system update or another M2.

#figure(
  placement: auto,
  image("../../results/plots/ab_ratios.svg", width: 92%),
  caption: [Interleaved A/B ratios $t_"ours" \/ t_"baseline"$ of the book's headline comparisons, five sessions on
    2026-12-01 (AC power). Dots: the five session medians; bar: their median; line: 10th–90th percentile of all
    rounds pooled. Blue: ours faster in every session; orange: slower in every session; grey: mixed. Kernel
    comparisons at $L = 32768$ (`auto`: $L = 1024$), fp16, $B = 1$, batched timing; the end-to-end comparison at
    $L = 2048$. Data: `results/ab_summary.json`.],
) <fig:ab-ratios>

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right, left),
    table.header([Comparison], [Shape], [$L$], [Median], [Sessions], [Rounds p10–p90], [Verdict]),
    [v6 vs SDPA], [Llama-3.2-1B], [32768], [0.936], [0.931–0.964], [0.929–0.967], [faster],
    [v6 vs SDPA], [Qwen2.5-1.5B], [32768], [0.978], [0.942–0.989], [0.939–0.993], [faster],
    [v6 vs SDPA], [Llama-3-8B], [32768], [0.968], [0.953–0.978], [0.931–0.997], [faster],
    [`auto` vs SDPA], [Qwen2.5-1.5B], [1024], [1.099], [1.087–1.118], [1.046–1.138], [slower],
    [`auto` vs SDPA], [Llama-3-8B], [1024], [1.017], [0.914–1.038], [0.885–1.054], [mixed],
    [paged vs contiguous], [Qwen2.5-1.5B], [32768], [1.066], [1.048–1.076], [1.032–1.095], [slower],
    [paged vs contiguous], [Llama-3-8B], [32768], [1.008], [1.001–1.024], [0.981–1.024], [slower],
    [`int8` vs fp16], [Qwen2.5-1.5B], [32768], [1.072], [1.051–1.086], [1.041–1.094], [slower],
    [`k8v4` vs fp16], [Qwen2.5-1.5B], [32768], [1.129], [1.114–1.141], [1.097–1.148], [slower],
    [`int8` vs fp16], [Llama-3-8B], [32768], [0.801], [0.767–0.810], [0.757–0.815], [faster],
    [`k8v4` vs fp16], [Llama-3-8B], [32768], [0.805], [0.764–0.816], [0.749–0.822], [faster],
    [model step vs stock], [Qwen2.5-1.5B 4-bit], [2048], [1.026], [1.025–1.030], [1.004–1.052], [slower],
  ),
  caption: [The twelve A/B comparisons of `results/ab_summary.json`, as time ratios $t_"ours" \/ t_"baseline"$
    (below 1: ours faster). "Median": median of the five session medians; "Sessions": smallest and largest
    session median; "Rounds p10–p90": 10th and 90th percentiles of all rounds pooled; "Verdict": ours faster in
    every session, slower in every session, or mixed. "v6": version 6; "paged": block size 16; "fp16": fp16
    version 6; "model step": our fp16 path's decode step against stock mlx-lm. The paged and quantized
    kernels use the same split count as the fp16 kernel they are compared with; the quantized ones use groups of
    32.],
) <tab:ab-ratios>

The A/B ratios are *not* the same measurement as the per-$L$ tables of Chapters 3–5. Those tables time each
implementation on its own, over a range of lengths, and divide medians taken minutes apart; the A/B sessions time
one length per claim, in alternation, five times over. Where the two disagree — on Qwen at $L = 32768$, for
example, Chapter 3's table has version 6 at 1.008 times SDPA's bandwidth, a time ratio of about 0.99, while the
A/B median is 0.978 — the A/B number is the better-controlled one, and the difference is a measure of how far a
single table entry can be trusted.

*What each headline claim becomes.*

- *Version 6 beats SDPA at $L = 32768$* (Chapter 3): it holds, on all three shapes and in every session, by 6.4%
  of SDPA's time on Llama-3.2-1B, 2.2% on Qwen2.5-1.5B and 3.2% on Llama-3-8B. The margins are small, but the
  largest session median, 0.989, is still below 1.
- *`auto` at short context* (Chapter 3): at $L = 1024$ it is about 10% slower than SDPA on Qwen (1.099), in every
  session. On Llama-3-8B the median is 1.017 but the sessions run from 0.914 to 1.038 — faster in some, slower in
  others — so no claim either way can be made from these data.
- *Paging is cheap* (Chapter 4): at $L = 32768$ with blocks of 16 tokens, the paged kernel costs 6.6% on Qwen and
  0.8% on Llama-3-8B. Both are slower in every session, so even the 0.8% is real; on Qwen the indirection is
  cheap, not free.
- *A quantized cache is faster* (Chapter 5): on Llama-3-8B, where the quantized kernels' per-row work stays
  below the fp16 kernel's time, `int8` and `k8v4` take 0.801 and 0.805 of the
  fp16 time — about 20% less — in every session. On Qwen, where it does not, they are 7.2% and 12.9%
  slower, in every session. Both halves of the claim hold, and they are the two halves of bug \#21.
- *End to end* (this chapter): our fp16 path takes 1.026 times stock's decode step at 2048 tokens, with session
  medians from 1.025 to 1.030 — 2.6% slower in every session, in agreement with the 1.027 of @tab:e2e3-gap.

Two things stand out. The five session medians lie within 0.006 of each other for the end-to-end comparison and
within 0.024–0.053 for the kernel comparisons — except `auto` on Llama-3-8B, whose session medians span 0.124. And
the pooled rounds are almost always wider than the session medians (never narrower): a single round can say more or less anything within
a few percent, which is why each session's value is the median of 15 rounds, and why each claim rests on five
sessions rather than one.

#key-idea[
  A ratio measured in one session carries that session's luck. To call A faster than B, measure them interleaved,
  alternating the order, in several separate sessions, and report the median of the session medians together with
  their range. A claim that holds in every session is a result; one that flips between sessions is noise until
  more data say otherwise.
]

= What I'd do next <sec:e2e3-next>

Each item below follows from a measurement in this book, and each says what result would show it worked.

*Amortize per-key work.* Bug \#21's diagnosis: on the Qwen and Llama-3.2-1B shapes, the quantized kernel's
per-row work — a dot product, a `simd_sum` per head, an `exp`, a rescale, plus the dequantization — sets a time
floor that lies above the fp16 kernel's byte time, so reading fewer bytes cannot help. (On Llama-3.2-1B the fp16
kernel itself is at the roof, 97.5% at $L = 32768$; on Qwen it reaches 84.1%.) Processing several keys per
SIMD-group iteration would pay for one reduction per several keys and lower that floor. Success would look like
the quantized kernel's per-row time dropping below the fp16 byte time on these shapes, and the quantized kernel
finally beating fp16 there, as it already does on Llama-3-8B.

*Per-channel key quantization.* Bug \#20: keys have outlier *channels*, so grouping along the head dimension (one
group per token) stretches each group's range over the outlier. Grouping keys along the *token* axis, one scale per
channel, as some published KV-cache quantization methods do, gives each outlier channel its own range. The test
is ready-made: `kv_quant_quality.json` shows int4 keys alone (`fake_k_int4_g32`) at a perplexity of 3654 with
per-token groups; a per-channel scheme should bring int4 keys close to the 22.6 baseline.

*A fused quantize-on-append kernel.* @sec:e2e3-quant estimated roughly 2 ms per step of $L$-independent overhead in
the quantized path, consistent with many small MLX operations per layer. One kernel that reads the new K and V
rows, computes each group's minimum and maximum, and writes codes, scales and zeros would replace them with one
launch per layer (Exercise 9). Success: the intercept of the `int8 - fp16` line shrinks toward zero.

*Paged and quantized caches in the model.* Chapters 4 and 5 built `QuantPagedKVCache`, but the integration uses
contiguous caches. Wiring the paged cache into mlx-lm would enable many sequences of different lengths in one batch
— Chapter 4's mixed-batch result, end to end.

*A prefill kernel.* Prefill (many query tokens at once) is compute-bound, not memory-bound, and wants the matrix
unit, as MLA did in Chapter 6 — a FlashAttention-style tiled kernel.

*Tune the MMA kernel and the short-context path.* Chapter 6's MMA kernel sits well below the compute roof; and a
single-launch path for short contexts would attack the fixed costs that dominate at small $L$.

= Summary <sec:e2e3-summary>

- *A model is more than its attention.* A decode step of Qwen2.5-1.5B-4bit runs projections, MLP, norms and the LM
  head in every layer; without attention it takes 10.8–11.8 ms per token whatever the context length. Attention's
  share of the step grows with context: about 17% at 512 tokens, about 44% at 16384 (stock mlx-lm).
- *Integration is an engineering problem of its own.* Monkey-patching the attention helper, routing only decode
  steps on our own caches to our kernels, and reading the preallocated cache buffer in place (the `cap`/`length`
  change) gave identical greedy text and a perplexity within 0.02% of stock.
- *Results.* Our fp16 path ties stock at 512 tokens and gives 2.7–10.0% fewer tokens per second at 2048 to 16384,
  a gap that grows with the context; Chapter 3's kernel-level timings of the kernel the model actually runs explain
  all of it at 2048 tokens and only about 30% at 8192 and 16384. Quantized caches cut KV memory to 56.25%
  (`int8`) or 43.75% (`k8v4`) of fp16, exactly as the storage formula predicts, but cost 9–17% of the fp16
  path's tokens per second, including a roughly constant 2 ms per step consistent with quantize-on-append.
- *Amdahl's law*, $S = 1 \/ ((1 - f) + f \/ s)$, turns one measured fraction into the value of any optimization:
  a 2× faster attention kernel would make this model 9.2% faster at 512 tokens and 28% faster at 16384, and no
  attention kernel can give more than 20% at 512.
- *Kernel-level and end-to-end speedups differ.* Use Amdahl to predict one from the other; when the prediction
  fails, the integration — not the kernel — is costing time.
- *Measurement is the hardest part.* Power source, GPU clock, contention and the number of rounds all move the
  numbers; record them, interleave, and quote ranges where results disagree. Re-running on AC changed this
  chapter's attention shares and overturned explanations that had been built on the battery run.
- *How sure are the headline claims?* Measured as interleaved A/B ratios in five sessions, each headline
  comparison of the book either held in every session — version 6 beats SDPA at $L = 32768$ by 2–6%, our fp16
  model path is 2.6% slower than stock at 2048 tokens — or turned out smaller or mixed (`auto` at $L = 1024$ on
  Llama-3-8B). A claim is as sure as its spread *between* sessions, not within one.
- *The bug log is the real curriculum*: measurement, resource limits, bytes and the roofline, interfaces,
  numerics.

= Exercises <sec:e2e3-exercises>

Exercises marked *easy* need only this chapter's tables; *medium* ones combine several; *hard* ones ask you to
design or write code against the repository. Full solutions are in the appendix.

#exercise("easy")[
  *Amdahl by hand.* Using $f_"stock" = 0.359$ at $L = 8192$ (@tab:e2e3-f): (a) what end-to-end speedup would a
  1.5× faster attention kernel give? (b) What is the ceiling? (c) What fraction of the ceiling's *gain* does the
  1.5× kernel already capture?
]

#exercise("easy")[
  *Predict the cache size.* A prompt of $L = 5000$ tokens is prefilled in chunks of 2048 tokens (as
  `bench/e2e.py` does), and then 300 tokens are decoded. (a) Using mlx-lm's growth rule (#_sec("How mlx-lm")),
  give the capacity after each prefill chunk and at the end, and the fp16 `kv_cache_bytes` for the 28 layers.
  (b) Compute the `int8` cache bytes at the end from the 144-bytes-per-row rule. (c) Why are the stock and fp16
  lines of @fig:e2e3-memory identical?
]

#exercise("easy")[
  *Strides by hand.* A layer's fp16 key buffer has shape $(1, 2, 768, 128)$ — $B = 1$, $H_"kv" = 2$,
  $"cap" = 768$, $D = 128$ — and holds $L = 600$ valid tokens. (a) At which element offset of the buffer is head 1,
  row 5, element 3? (b) At which offset would a kernel that assumes a row-contiguous $(1, 2, 600, 128)$ array look
  for it, and what does it find there? (c) How many bytes per step would a row-contiguous copy of the valid K and V
  rows move for all 28 layers, and how long would that take at the 83.6 GB/s read roof?
]

#exercise("medium")[
  *Weights versus KV bytes, for another model.* A hypothetical model has 16 layers, $H_"kv" = 8$, $D = 64$, an fp16
  KV cache and 4-bit weights totalling 700 MB (given; $1 "MB" = 10^6$ bytes). Repeat the byte count of
  #_sec("Anatomy") for it. (a) How many bytes of KV cache does one token of context add? (b) At what context length
  do the KV bytes read per step equal the weight bytes? (c) What attention share of the bytes do you predict at
  $L = 8192$? (d) #_sec("Anatomy") found that for Qwen the byte share *underpredicts* the time share at every
  length — by 15 percentage points at $L = 512$ and still by 9 at 16384. Would you expect the measured time share
  at 8192 tokens to be above or below your answer to (c), and which two effects would push it there?
]

#exercise("medium")[
  *Inverse Amdahl.* (a) Derive @eq:e2e3-inverse from @eq:e2e3-amdahl. (b) For stock at $L = 512$, using the two
  ends of the $f$ range in @tab:e2e3-f (9.0% and 24.4%), compute the kernel speedup $s$ needed for a 10% faster
  model. (c) What does the difference between the two answers tell you about how many rounds the benchmark should
  have run?
]

#exercise("medium")[
  *Separating fixed and growing costs.* (a) Repeat the hand fit of @sec:e2e3-quant for `k8v4 - fp16`
  ($T_"k8v4" - T_"fp16"$ = 2.91, 2.31, 2.85, 3.01 ms at the four lengths) using the end points 512 and 16384. (b)
  The middle points do not lie on your line. Using the round medians of `k8v4` at 512 tokens (16.698 and 17.355
  ms), say whether the misfit is larger than the noise. (c) Why is a two-point fit an especially poor tool here, and
  what would you do instead with more data?
]

#exercise("medium")[
  *Kernel-level prediction.* (a) Using the kernel times of @tab:e2e3-kernel and $f_"stock"$ from @tab:e2e3-f,
  compute the Amdahl prediction $T' \/ T$ at $L = 512$ and at $L = 8192$, and compare with @tab:e2e3-gap. (b) Instead of Amdahl, predict $T_"fp16"$ at 8192 tokens as
  $T_"stock" + 28 (t_"ours" - t_"SDPA")$. Do the two methods agree? Should they? (c) Which of the two methods is
  less sensitive to the noise in $T_"no_attn"$, and why?
]

#exercise("medium")[
  *What a logit bound guarantees.* Against stock, the `ours_int8_g32` run of `results/kv_quant_quality.json` has a
  maximum absolute logit difference of 5.12 over the 960 teacher-forced positions, and top-1 agreement 932/960.
  (a) Using the argument of #_sec("Verifying"), how far must stock's best token lead its runner-up at a position for
  the int8 run to be *guaranteed* the same top-1 token? (b) Does 932/960 contradict the bound, follow from it, or
  neither? (c) For `ours_fp16` (maximum difference 0.066, 956/960), what can you conclude about the number of
  positions at which stock's two best logits were within 0.133 of each other?
]

#exercise("hard")[
  *Design a fused quantize-on-append kernel.* For one decode step of one layer, the new K and V tensors have
  shape $(1, 2, 1, 128)$ (fp16). Design one Metal kernel that replaces `quantize` plus the slice writes of
  @lst:e2e3-append for both K and V, with 8-bit codes and groups of 32. (a) Choose a grid and threadgroup shape and
  say which thread computes what. (b) Which SIMD-group operations compute each group's minimum and maximum? (c)
  What does the kernel read and write, in bytes, and how does that compare with the cache bytes the attention
  kernel reads at $L = 512$? (d) What are the kernel's inputs, including where in the pools to write? (e) How would
  you test it?
]

#exercise("hard")[
  *Extend the patch to another model family.* Suppose mlx-lm 0.32.2 contains a third model module whose Attention
  class, like `qwen2`'s, computes queries, keys and values, applies RoPE, calls `cache.update_and_fetch`, and then
  calls a `scaled_dot_product_attention` helper imported from `mlx_lm.models.base` into that module. (a) What is the
  smallest change to `mlx_lm_patch.py` that routes its decode steps to our kernels? (b) List three properties of the
  model you must check before trusting the result (think about what our kernels assume about $D$, $H_q \/ H_"kv"$,
  masks and `sinks`). (c) What would you add to `tests/test_integration.py`?
]

#exercise("hard")[
  *Attribute the unexplained gap.* @sec:e2e3-why left 67% and 72% of the fp16-vs-stock gap unattributed at 8192
  and 16384 tokens, a part that grows with the context. Design an experiment, using only tools in this repository and MLX, that separates (i) CPU time spent
  building the graph for our attention calls, (ii) GPU time of our kernels in the model's context, and (iii)
  anything else. Say what you would measure, what each hypothesis predicts, and how you would control for the power
  source, background load and the GPU clock. (You need not run it.)
]

#exercise("medium")[
  *Why alternate?* `bench/ab_sessions.py` times "ours" and the baseline back to back in each round and alternates
  which goes first (@sec:ab-method). (a) Suppose the GPU clock rises slowly by 1% per round during a comparison.
  What happens to the per-round ratio $rho$, and what would happen to a ratio of two medians taken in two separate
  runs, one after the other? (b) Suppose instead that whichever side runs *second* in a round is always 3% faster,
  because the first warmed something up. What is $rho$ in even and in odd rounds, and what does the median over 15
  rounds report? What if the order were never alternated? (c) Name one kind of drift that interleaving and
  alternation cannot cancel, and say what in @tab:ab-ratios tells you whether such drift moved a result between
  sessions.
]

= Glossary <sec:e2e3-glossary>

#glossary(
  ([Amdahl's law], [If a fraction $f$ of a program's time is sped up by a factor $s$ and the rest is unchanged, the
    whole program speeds up by $S = 1 \/ ((1 - f) + f \/ s)$, which is always less than $1 \/ (1 - f)$.]),
  ([Attention share ($f$)], [The fraction of a decode step spent in decode attention, measured here as
    $(T - T_"no_attn") \/ T$.]),
  ([Attention sinks], [An optional extra per-head term that some model families add to the attention softmax;
    our kernels do not implement it, so calls that carry sinks fall back to mlx-lm's helper.]),
  ([Autoregressive decode loop], [Generation one token at a time: each new token is fed back as the next input,
    so step $n + 1$ cannot start before step $n$'s token is known.]),
  ([Between-session variation], [How much a measurement moves from one benchmark session to another — another
    time of day, another day — as opposed to the spread between rounds within one session. Chapter 0 found it larger
    than the within-session spread; the A/B sessions found it larger for some comparisons (`auto` on Llama-3-8B, whose
    session medians span 0.124) but not for others (end to end, 0.006).]),
  ([Capacity (`cap`)], [The number of token slots allocated in a KV buffer; the *length* (`offset`) is how many of
    them hold valid tokens. mlx-lm's `KVCache` grows its capacity in chunks of 256 slots.]),
  ([Ceiling (Amdahl)], [$1 \/ (1 - f)$: the largest speedup obtainable by improving only the fraction $f$.]),
  ([Effective bandwidth], [The bytes a computation must move divided by its measured time; compared with the read
    roof, it says how close to the memory limit the computation runs.]),
  ([Embedding], [The table that maps each input token id to a vector; the first operation of the model.]),
  ([End-to-end speedup], [The ratio of whole-program times (here: decode step times) before and after a change.]),
  ([Greedy decoding], [Choosing the most likely next token (the `argmax` of the logits) at each step.]),
  ([Idempotent], [Having the same effect when done twice as when done once, like `patch_mlx_lm`.]),
  ([Interleaved A/B ratio], [A comparison of two implementations in which each round times both back to back, in
    alternating order, and records $t_"ours" \/ t_"baseline"$; the median over rounds, repeated over several
    sessions, cancels slow drift common to both sides.]),
  ([Interleaved rounds], [Running every compared variant once per round, several rounds in a row, so that drift in
    the machine's state affects all variants alike.]),
  ([Kernel-level speedup], [The ratio of two kernels' times on the same input, measured in isolation.]),
  ([LM head], [The final matrix multiplication that turns the last hidden vector into one score (logit) per
    vocabulary entry.]),
  ([MLP], [The per-token feed-forward block of a transformer layer: two or three matrix multiplications with a
    non-linearity between them.]),
  ([Monkey-patching], [Replacing a function or attribute of an already-imported module at run time, so that
    existing code calls the replacement.]),
  ([Norm (RMSNorm)], [A per-token rescaling of the hidden vector applied before attention and before the MLP.]),
  ([Noise floor], [The smallest difference attributable to a change; here, the fp16 run's differences from stock
    (0.013% perplexity, 956/960 top-1), which come from summation order alone.]),
  ([Peak memory], [The largest amount of memory MLX had allocated at any moment of a measured interval; here, the
    decode steps.]),
  ([Prefill chunking], [Running the prompt through the model a fixed number of tokens at a time (2048 here) to
    bound the memory of intermediate activations.]),
  ([Prompt cache], [mlx-lm's name for the list of per-layer KV cache objects that a generation carries from step to
    step.]),
  ([Quantize-on-append], [Compressing each new key and value row once, when it is added to the cache, so the cache
    only ever holds the compressed form.]),
  ([Residual connection], [Adding a block's input to its output, so each layer refines the hidden vector rather
    than replacing it.]),
  ([Residual stream], [The hidden vector $h$ of a token as it passes from block to block, each block adding its
    corrections to it.]),
  ([RoPE], [Rotary position embedding: a rotation of pairs of coordinates of $q$ and $k$ by angles that depend on
    the token's position, applied before $k$ is cached.]),
  ([Round median], [The median of the samples taken in one round; the reported number is the median over
    rounds.]),
  ([Row-contiguous], [An array whose elements fill one unbroken range of memory in row-major order; our kernels
    require it, and MLX copies other inputs to make them so (`ensure_row_contiguous`).]),
  ([Step time], [The wall-clock time of one decode step, from submitting the token to having the next token on the
    CPU.]),
  ([Stride], [For one dimension of an array, how many elements apart in memory two neighbours along that dimension
    are.]),
  ([SwiGLU], [The MLP form used by Qwen2: $W_"down" ("SiLU"(W_"gate" h) dot.o W_"up" h)$.]),
  ([Tag (class attribute)], [An attribute that changes no behaviour and exists only so other code can recognize the
    object, like `metal_attention = True` on our caches.]),
  ([Timing-only variant], [A deliberately broken version of a program (here `no_attn`) used only to measure how long
    the rest of the program takes.]),
  ([Tokens per second (tok/s)], [Decode throughput, the reciprocal of the step time for one sequence.]),
  ([Transformer block], [One layer of the model: norm, attention, residual add, norm, MLP, residual add.]),
  ([View], [An array that shares another array's memory, with its own shape and strides; a basic slice such as
    `keys[..., :offset, :]` makes one without copying.]),
)

= Further reading <sec:e2e3-further-reading>

- G. M. Amdahl. "Validity of the single processor approach to achieving large scale computing capabilities."
  _AFIPS Spring Joint Computer Conference_, 1967. The short paper behind Amdahl's law. It argues in words, with
  estimates of the time real programs spend on sequential "housekeeping", that this unparallelizable fraction
  limits what many processors can achieve; the formula in @eq:e2e3-amdahl is the standard modern statement of that
  argument.
- R. E. Bryant and D. R. O'Hallaron. _Computer Systems: A Programmer's Perspective_, 3rd ed. Pearson, 2016.
  Chapter 1 presents Amdahl's law with worked examples in the same form as this chapter.
- MLX documentation, #link("https://ml-explore.github.io/mlx/build/html/index.html"). The array framework used
  throughout this book: lazy evaluation, `mx.eval`, `mx.fast.metal_kernel`, and memory functions such as
  `mx.get_peak_memory`.
- mlx-lm repository, #link("https://github.com/ml-explore/mlx-lm"). The language-model package we patched
  (version 0.32.2 in this project): model definitions, the KV caches, and the generation loop. Reading its
  `models/` directory is the natural next step after Exercise 10.

#appendix[
= Solutions to exercises <sec:e2e3-solutions>

#solution[
  (a) $S = 1 \/ (0.641 + 0.359 \/ 1.5) = 1 \/ (0.641 + 0.2393) = 1 \/ 0.8803 = 1.136$, a 13.6% faster model.

  (b) $1 \/ (1 - 0.359) = 1 \/ 0.641 = 1.560$.

  (c) The gains are $0.136$ and $0.560$, so $0.136 \/ 0.560 = 24%$. A 1.5× faster kernel already removes a third
  of the attention time ($1 - 1 \/ 1.5 = 0.333$) and captures 24% of the achievable gain; the remaining 76% would
  need the rest of attention's time to disappear. Diminishing returns are built into @eq:e2e3-amdahl: the term
  $f \/ s$ shrinks toward zero, but $1 - f$ never does.
]

#solution[
  (a) Chunk 1 (2048 tokens, empty cache): $ceil(2048 \/ 256) = 8$ chunks, capacity 2048, exactly full. Chunk 2:
  `offset` $= 2048$ is a multiple of 256, so nothing is trimmed and 8 more chunks are appended: 4096. Chunk 3
  (904 tokens): $ceil(904 \/ 256) = 4$ chunks, capacity 5120, `offset` $= 5000$. The first 120 decode tokens fit;
  the next one finds `offset` $= 5120$ (again a multiple of 256) and adds one chunk: 5376, which holds the final
  5300 tokens. Bytes: $5376 dot 28 thin 672 = 154 thin 140 thin 672$, exactly 147.0 MiB.

  (b) Rows: $28 dot 2 dot 2 dot 5376 = 602 thin 112$ (layers × K/V × heads × capacity). At 144 bytes each:
  $86 thin 704 thin 128$ bytes $= 82.69$ MiB. (`MetalQuantKVCache._grow` rounds the needed length up to a multiple
  of 256 — 2048, 4096, 5120, 5376 — so it reaches the same capacity.)

  (c) `MetalKVCache` is a subclass of mlx-lm's `KVCache` that adds only the class attribute `metal_attention`
  (lines 37–40 of `mlx_lm_patch.py`). Storage, growth rule and dtype are inherited unchanged, so the byte counts
  are identical; only the attention helper's routing differs.
]

#solution[
  (a) The buffer's strides are $(2 dot 768 dot 128, med 768 dot 128, med 128, med 1) = (196 thin 608, med 98 thin 304,
  med 128, med 1)$, so the element is at $1 dot 98 thin 304 + 5 dot 128 + 3 = 98 thin 947$.

  (b) A row-contiguous array of shape $(1, 2, 600, 128)$ has head stride $600 dot 128 = 76 thin 800$, so the kernel
  would look at $76 thin 800 + 643 = 77 thin 443$. In the buffer, $77 thin 443 = 605 dot 128 + 3$: head 0, row 605,
  element 3 — one of head 0's unused rows (600 to 767), holding zeros or stale data, not head 1's key.

  (c) The copy reads the 600 valid rows of K and V (1 KiB per token per layer) and writes them again:
  $2 dot 28 thin 672 dot 600 = 34 thin 406 thin 400$ B $approx 34.4$ MB per step for the 28 layers, at least
  $34.4 "MB" \/ 83.6 "GB/s" approx 0.41$ ms per step.
]

#solution[
  (a) $2 dot 16 dot 8 dot 64 dot 2 = 32 thin 768$ B $= 32$ KiB per token, a little more than Qwen's 28 KiB.

  (b) $700 times 10^6 \/ 32 thin 768 approx 21 thin 362$ tokens, against about 30 293 for Qwen: more cache bytes per
  token and fewer weight bytes both move the crossover earlier.

  (c) $8192 dot 32 thin 768 = 268 thin 435 thin 456$ B $approx 268.4$ MB, so the byte share is
  $268.4 \/ (268.4 + 700) approx 27.7%$.

  (d) Above 27.7%. For Qwen at 8192 tokens the byte share was 21.3% and the time share 35.9%. Two effects made
  attention's time larger than its bytes. First, a *fixed cost per call* (launching the work, the reductions and
  merges done once per call, too few keys to fill the GPU): at 512 tokens Qwen's attention took about 86 µs per
  layer against 6.3 µs for its bytes at the roof. Here it would be paid 16 times per step instead of 28. Second, at
  long context attention streamed its bytes more slowly than the weight matmuls did (about 54 GB/s against 78 GB/s
  at 16384 tokens). How large either effect is for this model would have to be measured.
]

#solution[
  (a) From $1 \/ S = (1 - f) + f \/ s$: subtract $(1 - f)$ to get $f \/ s = 1 \/ S - (1 - f)$, then invert:
  $s = f \/ (1 \/ S - (1 - f))$, valid when the denominator is positive.

  (b) $1 \/ 1.1 = 0.9091$. With $f = 0.090$: $1 - f = 0.910 > 0.9091$, so the denominator is negative and *no*
  kernel can do it. With $f = 0.244$: $s = 0.244 \/ (0.9091 - 0.756) = 0.244 \/ 0.153 = 1.59$.

  (c) The same question gets the answers "impossible" and "a kernel 1.6× faster" depending on which rounds we
  believe — a difference that would decide whether the project is worth starting. Because $f$ is a difference of
  two noisy times, its relative error is much larger than that of either time. The run was already on AC power on
  a quiet machine, so only more rounds (or interleaved A/B sessions, @sec:ab-sessions) can make $f$ at 512 tokens
  good enough for a decision. At 2048 and 8192 tokens, where the rounds agree within 0.2 ms, two rounds were
  enough.
]

#solution[
  (a) Slope: $(3.005 - 2.913) \/ (16384 - 512) = 0.092 \/ 15872$ ms per token $approx 6$ ns per token. Intercept:
  $2.913 - 512 dot 0.0000058 approx 2.91$ ms.

  (b) The line predicts $2.91 + 2048 dot 0.0000058 = 2.92$ ms at 2048 and $2.91 + 8192 dot 0.0000058 = 2.96$ ms at
  8192; the measurements are 2.31 and 2.85 ms, misfits of 0.6 and 0.1 ms. The two `k8v4` rounds at 512 tokens
  alone differ by $17.355 - 16.698 = 0.66$ ms, so even the larger misfit is about the size of the noise of a
  single point.

  (c) A two-point fit uses only the end points, so the noise of each lands fully in the slope and intercept; here
  the 512-token `k8v4` point itself is uncertain by 0.66 ms (and the 512-token `fp16` point it is subtracted from
  by another 0.16 ms). With more data, fit a least-squares line through all
  points (and all rounds), report the uncertainty of slope and intercept, and add more lengths — especially very
  short ones, which pin down the intercept.
]

#solution[
  (a) At 512 tokens, $r = 51.8 \/ 42.3 = 1.225$ (version 1) and $T' \/ T = 0.831 + 0.169 dot 1.225 = 0.831 + 0.207
  = 1.038$: 3.8% predicted against $-0.3%$ measured, an overshoot. At 8192 tokens, $r = 168.0 \/ 148.3 = 1.133$ and
  $T' \/ T = (1 - 0.359) + 0.359 dot 1.133 = 0.641 + 0.407 = 1.048$: 4.8% predicted against 9.8% measured, well
  short.

  (b) $16.954 + 28 dot (168.0 - 148.3) \/ 1000 = 16.954 + 0.552 = 17.51$ ms, i.e. $T' \/ T = 17.51 \/ 16.954 =
  1.033$, against Amdahl's 1.048. They would agree exactly if $T_"attn"$ were $28 t_"SDPA"$: Amdahl's prediction is
  $T_"stock" + T_"attn" (r - 1)$, and with that $T_"attn"$ it *is* the second formula. They differ because the
  Amdahl version takes $T_"attn"$ from the subtraction, 217.4 µs per layer, 47% more than Chapter 3's 148.3 µs, and
  applies the kernel's slowdown to all of it, including the part that is not kernel time.

  (c) The second method does not use $T_"no_attn"$ at all, so it is immune to that noise (but depends on the
  kernel timings transferring from Chapter 3's benchmark to the model). The Amdahl form needs $f$, and $f$ inherits
  the full noise of the subtraction.
]

#solution[
  (a) The gap between two logits changes by at most $2 dot 5.12 = 10.24$, so a lead of *more* than 10.24
  guarantees the same top-1 token (at exactly 10.24 a tie is possible).

  (b) Neither. The bound is a *sufficient* condition for agreement: it says nothing about positions where stock's
  lead is 10.24 or less, and 5.12 is the worst position — the mean difference is only 0.053 — so most positions
  move far less than the bound allows. What does follow is a lower bound on near-ties: each of the 28 disagreements
  needs a position where stock's lead was at most 10.24.

  (c) At least 4 positions had stock's two best logits within $2 dot 0.066 approx 0.133$ of each other, one for
  each disagreement. There may have been more near-ties that did not flip; the bound cannot count them.
]

#solution[
  (a) The new K holds 2 heads × 128 elements, and V the same. With groups of 32, one SIMD-group of 32 lanes
  handles exactly one group: lane $i$ owns element $i$ of the group. K has $2 "heads" dot 4 "groups" = 8$ groups and
  V another 8, 16 in all, so a grid of two threadgroups of 256 threads (8 SIMD-groups each) — one for K, one for V
  — gives every group its own SIMD-group, with no loop. (Any other split, such as one threadgroup whose
  SIMD-groups loop over two groups each, works too; the work is tiny either way.)

  (b) `simd_min` and `simd_max` over the 32 lanes give the group's minimum and maximum in registers, with no
  threadgroup memory and no barrier (the SIMD-level reductions of Chapter 1). Lane 0 then computes
  `scale = half((hi - lo) / 255)` and `zero = half(lo)` — rounding them to fp16 *first*, as `quantize` does (lines
  43–46 of `kv_cache/quant.py`), so that dequantization is consistent — and every lane computes its code with the
  stored values, guarding `scale == 0`.

  (c) Reads: $2 dot 2 dot 128 dot 2 = 1024$ bytes of fp16 (K and V). Writes: 2 × 2 heads × (128 code bytes + 4
  groups × 4 bytes of scale and zero) $= 4 dot 144 = 576$ bytes. That is negligible next to the attention kernel's
  reads at $L = 512$ — one layer's int8 cache holds 2 × 2 × 576 rows (during the run) of 144 bytes, about 330
  KB — so the kernel's cost is its launch latency, and the win is replacing many launches by one.

  (d) Inputs: the new `k` and `v`, the six pool arrays (data/scale/zero for K and V) as in-place outputs, and the
  write position `length` (and `cap`, to compute the row index $("kvh") dot "cap" + "length"$). In MLX a custom
  kernel's outputs are new arrays, so writing into existing pools needs care (for example MLX's input-output
  aliasing, if the installed version offers it — check the API, as bug \#1 taught); otherwise the kernel can
  produce the codes and the slice writes stay in Python, saving only the `quantize` operations.

  (e) Oracle: Chapter 5's `quantize` in Python. For random rows and real K/V rows of the model (with outlier
  channels), compare codes exactly and scales/zeros bitwise; then run `tests/test_integration.py`'s teacher-forced
  perplexity check with the new path and require the same perplexity as before.
]

#solution[
  (a) Add the module's name to `PATCHED_MODULES` (line 33 of `mlx_lm_patch.py`). `patch_mlx_lm` replaces the
  helper in every listed module; nothing else changes, because routing depends only on the cache type and the query
  length (line 102 of `mlx_lm_patch.py`).

  (b) (1) The head dimension: the optimized kernels assert $D$ is a multiple of 32 (`ops/attention.py` line 109),
  and kernels are compiled per $D$. (2) The grouping: $H_q$ must be a multiple of $H_"kv"$, and the head-chunking
  of version 6 assumes `MAX_HEADS_PER_THREADGROUP = 4`; check the group size against Chapter 3's register cliff.
  (3) Masks and extras: our decode kernels attend to all `offset` keys with no mask, so a model with a sliding
  window, a non-causal pattern, attention `sinks` (line 102 of `mlx_lm_patch.py` falls back to stock when `sinks` is given), soft-capping
  of logits, or a non-standard scale would be computed wrongly or must fall back. Also check the cache: if the model
  defines its own `make_cache` (rotating caches, for example), `make_cache` in our module must not hand it a plain
  `MetalKVCache`.

  (c) The same tests as for Qwen2 and Llama: greedy text identical to stock for a fixed prompt; teacher-forced
  logits close to stock (max absolute difference and top-1 agreement thresholds); `patch`/`unpatch` idempotence; and
  a decode at a length that is not a multiple of 256, to exercise `cap > length`.
]

#solution[
  One possible design. *Controls first:* run on AC power on a quiet machine (`require_ac_power` already waits for
  one), interleave all variants within each round, alternate their order, use at least five rounds and repeat in
  several sessions (@sec:ab-sessions), and keep the GPU hot (the prefill already heats it; add the harness's `gpu_heat()` before each
  round). Record round medians.

  *(i) CPU graph-building time.* Time the Python call `model(y[:, None], cache=cache)` *without* evaluating it
  (MLX is lazy, so this measures only graph construction), for `stock` and `fp16`. Hypothesis "Python overhead"
  predicts a difference of roughly constant size at all $L$. Since the unexplained remainder grows with $L$
  (about 0 at 2048 tokens, 1.11 ms at 8192, 1.59 ms at 16384), this can be at most a part of it.

  *(ii) GPU time of our kernels in context.* Replace our kernel call by a variant that launches the same kernels
  on a cache of length 1 but returns a correctly shaped result: the step then contains the same launches and Python
  as `fp16` but almost no attention bytes. The difference from `no_attn` is the fixed per-call cost (launches and
  Python); the difference from `fp16` is the $L$-dependent kernel time, which can be compared with Chapter 3's
  kernel timings at each $L$.

  *(iii) Everything else.* Whatever remains when (i) and (ii) are subtracted from $Delta T$. If it is still large
  and depends on $L$, suspect interactions — for example how the cache buffer's layout (the `cap` stride) affects
  the kernel, which a kernel-level benchmark with `cap > length` would test directly.

  Each hypothesis predicts a *shape* across $L$ (constant, growing, or neither); the experiment is decisive only if
  the predicted shapes differ by more than the round-to-round noise, which is what the extra rounds buy.
]

#solution[
  (a) Within one round, both sides are timed a fraction of a second apart, so both see nearly the same clock: the
  drift multiplies $t_"ours"$ and $t_"baseline"$ by almost the same factor and cancels in $rho$. Two separate runs
  of 15 rounds each would sit about 15 rounds of drift apart — roughly 15% at 1% per round — and their ratio would
  carry that difference in full, as a fake speedup or slowdown of the side that ran later.

  (b) In rounds where ours runs second, $rho approx 0.97 dot rho_"true"$; in rounds where the baseline runs second,
  $rho approx rho_"true" \/ 0.97 approx 1.03 dot rho_"true"$. With alternation, 8 rounds have one bias and 7 the
  other, and the median lands between the two groups, close to $rho_"true"$; the bias shows up as a wider spread of
  the rounds, not as a shift. Without alternation every round would carry the same 3% bias, and the median would
  report it as a 3% difference between the implementations.

  (c) A change of state that favours one implementation over the other — say a clock or memory state that helps a
  bandwidth-bound kernel more than an overhead-bound one — does not cancel, because it does not scale both times
  alike. Drift faster than one round does not cancel either, and neither does anything constant all day (the same
  machine, the same software). The spread of the five session medians shows whether something moved a result
  between sessions: it is 0.006 wide for the end-to-end comparison but 0.124 wide for `auto` on Llama-3-8B, whose
  sessions disagree even on the sign of the difference.
]
]
