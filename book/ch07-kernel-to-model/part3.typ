// part3.typ — Chapter 7, third part: results (three figures), Amdahl's law with our numbers, a retrospective of
// the whole project, what I'd do next, summary, exercises, glossary, further reading, appendix with solutions.
// Every number below comes from results/e2e.json, results/kv_quant_quality.json or results/decode_flash.json, or
// is arithmetic on those numbers shown in the text. Listings: `git show 8b8b894:<path>`, line ranges in captions.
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
take?* All numbers come from `results/e2e.json`, written by `bench/e2e.py`. They were measured on battery power,
as the aside in #_sec("Motivation") explains, so in this section we compare only numbers from the *same* run when
we can, quote the spread between rounds where rounds disagree, and treat comparisons with Chapter 3's AC-power
kernel timings as rough.

One more piece of provenance. The metadata of `results/e2e.json` records the working tree as `aac0e74-dirty`:
the run used uncommitted changes, which were committed together with the results file as `8b8b894`, the commit
this chapter's listings come from. Between `aac0e74` and `8b8b894`, `git diff` shows changes in only two source
files: `kernels/decode_quant.metal` (the vectorized code loads of bug \#21) and `ops/mla.py`. Neither touches the
`stock`, `fp16` or `no_attn` paths. Whether the `int8` and `k8v4` timings were taken with or without the vectorized
loads is not recorded; `PROGRESS.md` (bug \#21) records no measurable change from them on this model's shape.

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
    2 interleaved rounds of 64 steps. On battery power. Data: `results/e2e.json`.],
) <fig:e2e3-tokens>

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (right, right, right, right, right, right),
    table.header([$L$], [`stock`], [`fp16` (ours)], [`int8` (ours)], [`k8v4` (ours)], [`no_attn`]),
    [512], [13.56 / 73.8], [14.31 / 69.9], [16.32 / 61.3], [17.22 / 58.1], [12.69 / 78.8],
    [2048], [14.57 / 68.7], [14.92 / 67.0], [16.99 / 58.9], [17.66 / 56.6], [11.84 / 84.4],
    [8192], [16.42 / 60.9], [18.44 / 54.2], [20.97 / 47.7], [20.92 / 47.8], [12.60 / 79.4],
    [16384], [20.12 / 49.7], [21.74 / 46.0], [24.39 / 41.0], [24.96 / 40.1], [13.04 / 76.7],
  ),
  caption: [The data of @fig:e2e3-tokens: median step time in ms / tokens per second (tok/s), `results/e2e.json`.
    A step time $T$ in seconds gives $1 \/ T$ tok/s; for example the unrounded stock median at 512 tokens,
    0.013556 s, gives $1 \/ 0.013556 = 73.8$.],
) <tab:e2e3-tokens>

@fig:e2e3-tokens and @tab:e2e3-tokens hold four observations.

*1. Decode slows down as the context grows, for every kind that does attention.* Stock mlx-lm goes from 73.8 tok/s
at 512 tokens to 49.7 tok/s at 16384: the step time grows from 13.56 to 20.12 ms, by 6.56 ms. The `no_attn` line,
by contrast, is roughly flat (11.84–13.04 ms per step): without attention, nothing in a decode step depends on how
long the context is. The growth of every other line is the cost of reading a longer KV cache, which is the
roofline story of Chapter 2 seen from the outside.

*2. Our fp16 path is slower than stock at every length.* @tab:e2e3-gap computes the gap.

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (right, right, right, right, right, right),
    table.header([$L$], [$T_"fp16" \/ T_"stock"$], [tok/s lost], [$Delta T$ (ms)], [$Delta T$ range (ms)],
      [$Delta T \/ 28$ (µs)]),
    [512], [1.055], [5.2%], [0.75], [0.66–0.84], [26.8],
    [2048], [1.024], [2.4%], [0.35], [0.32–0.38], [12.6],
    [8192], [1.123], [11.0%], [2.02], [1.72–2.33], [72.2],
    [16384], [1.080], [7.4%], [1.61], [1.49–1.73], [57.6],
  ),
  caption: [Our fp16 path against stock mlx-lm. $Delta T = T_"fp16" - T_"stock"$ from the medians; the range
    pairs the two round medians of each kind in the most and least favourable way (smallest `fp16` minus largest
    `stock`, and the reverse). "tok/s lost" is $1 - T_"stock" \/ T_"fp16"$. Last column: per layer.],
) <tab:e2e3-gap>

Let us check one row by hand. At $L = 8192$: $T_"fp16" \/ T_"stock" = 18.442 \/ 16.419 = 1.123$, so a step takes
12.3% longer; in tokens per second, $54.22 \/ 60.90 = 0.890$, an 11.0% loss. (The two percentages differ because
$1 \/ 1.123 = 0.890$: "12.3% slower" in time is "11.0% fewer" in rate.) The round medians were 18.153 and 18.732 ms
for `fp16` and 16.436 and 16.403 ms for `stock`, so the gap lies between $18.153 - 16.436 = 1.72$ and
$18.732 - 16.403 = 2.33$ ms however we pair the rounds. Every range in @tab:e2e3-gap excludes zero: the fp16 path
is slower by 2.4–11.0% in tokens per second, and the noise between rounds does not explain it away.

*3. The quantized caches are slower still* — by 10.9–12.4% (`int8`) and 11.9–16.9% (`k8v4`) in tok/s relative to our own
fp16 path, at every length (@sec:e2e3-quant).

*4. Nothing beats `no_attn`.* That line is an upper bound on what any attention kernel could deliver in this
model: a kernel that took zero time would still leave an 11.8–13.0 ms step. We return to this bound in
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
    [512], [42.3], [v1], [51.8], [1.22], [0.27], [0.75], [35%],
    [2048], [65.0], [v6], [79.7], [1.23], [0.41], [0.35], [117%],
    [8192], [148.3], [v6], [168.0], [1.13], [0.55], [2.02], [27%],
    [16384], [260.9], [v6], [283.3], [1.09], [0.63], [1.61], [39%],
  ),
  caption: [Kernel-level timings on the Qwen2.5-1.5B shape (`results/decode_flash.json`, `qwen2.5-1.5b`, batched
    mode, median of 3 rounds; AC power) against the end-to-end gap of @tab:e2e3-gap. "ours" is the kernel the
    model runs at that length: the `auto` row at 512, 8192 and 16384 (version 1, 6 and 6) and the
    `v6_split_gqa_tg_vec` row at 2048. "$28 times$ diff" is $28 times ("ours" - "SDPA")$: what the slower kernel
    alone would add to a step of 28 layers.],
) <tab:e2e3-kernel>

The arithmetic for the first row: $51.8 - 42.3 = 9.5$ µs per call, $28 times 9.5 = 266$ µs $approx 0.27$ ms per
step, and $0.266 \/ 0.750 = 35%$ of the measured gap. At 2048 tokens, version 6's excess over SDPA,
$79.7 - 65.0 = 14.7$ µs per call, would add $28 times 14.7 = 0.41$ ms per step — *more* than the 0.35 ms measured
(range 0.32–0.38 ms): the kernel-level difference overshoots the end-to-end gap. Given that the two files were
measured on different days and power sources, the honest reading is that at 2048 tokens the kernel can account
for all of the gap, and the comparison is not precise enough to say more. At 512, 8192 and 16384 tokens it
accounts for only 27–39%.

#key-idea[
  *Kernel-level and end-to-end speed are different quantities.* A kernel-level ratio compares two kernels on the
  same input, alone, under the same timing protocol. An end-to-end ratio compares two whole programs, in which the
  kernel is one part among many and its *integration* — the Python wrapper, the extra launches, how its inputs are
  laid out — is also part of the cost. Measure both; the difference between them is information.
]

*Candidate 2: something outside the kernel costs us time.* At three of four lengths, between 61% and 73% of the
gap is not explained by kernel time as measured in Chapter 3. We have *not* measured where it goes, and we will not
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
- The unexplained part is not constant: from @tab:e2e3-kernel it is $0.75 - 0.27 = 0.48$ ms at 512 tokens,
  $0.35 - 0.41 = -0.06$ ms at 2048, $2.02 - 0.55 = 1.47$ ms at 8192 and $1.61 - 0.63 = 0.98$ ms at 16384. A pure
  per-call overhead cannot produce that shape, and two rounds per point on battery power cannot resolve it either.
- The kernel in `e2e.json` is not byte-for-byte the kernel of `decode_flash.json`: Milestone 7 added the `cap`
  stride (the cache is read inside a larger preallocated buffer, #_sec("How mlx-lm")), and the context length
  in the model grows from $L + 1$ to $L + 64$ during the 64 timed steps. Neither should change the time much, but
  neither was measured.

So our honest conclusion is: *the kernel-level gap explains part of the end-to-end gap — all of it, within the
precision of the comparison, at 2048 tokens, about a third elsewhere — and the rest is unattributed.* Exercise 11
asks you to design the experiment that would attribute it.

#pitfall[
  *Do not explain a gap with the first plausible story.* "Python overhead" is plausible and probably part of the
  answer, but it predicts a constant cost per step, and the data do not show one. A hypothesis must predict the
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
  T_"int8" - T_"fp16" = 2.02, thick 2.07, thick 2.53, thick 2.66 "ms" quad "at" L = 512, 2048, 8192, 16384.
$
Notice the shape: a large part that does not depend on $L$ and a small part that grows with it. Fitting a straight
line through the two end points by hand: the slope is $(2.660 - 2.019) \/ (16384 - 512) = 0.641 \/ 15872$ ms per
token $approx 40$ ns per token, and the intercept is $2.019 - 512 dot 0.0000404 approx 2.00$ ms. So roughly 2 ms per
step — 71 µs per layer — is spent on something whose cost does not depend on the context length.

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
  The `k8v4` step at 512 tokens (17.22 ms) is slower than `int8` (16.32 ms), yet `k8v4` stores fewer bytes. Using
  the two round medians of `k8v4` at 512 tokens (17.616 and 16.818 ms) and of `int8` (16.280 and 16.370 ms), is
  the difference larger than the noise between rounds? (Answer: the `k8v4` rounds differ by 0.80 ms, the
  difference of medians is 0.89 ms, and the smallest `k8v4` round minus the largest `int8` round is
  $16.818 - 16.370 = 0.45$ ms > 0; so yes, `k8v4` was slower in both rounds — but with only two rounds, the size
  of the gap is uncertain.)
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
    median step times of `results/e2e.json`. On battery power; see @tab:e2e3-f for the spread between rounds.],
) <fig:e2e3-share>

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (right, right, right, right, right, right),
    table.header([$L$], [$T_"no_attn"$ rounds (ms)], [$f_"stock"$], [$f_"stock"$ range], [$f_"fp16"$],
      [$T_"attn, stock" \/ 28$ (µs)]),
    [512], [12.72, 12.66], [6.4%], [6.2–6.6%], [11.3%], [31.0],
    [2048], [10.96, 12.72], [18.7%], [12.7–24.7%], [20.6%], [97.3],
    [8192], [12.73, 12.47], [23.3%], [22.5–24.0%], [31.7%], [136.4],
    [16384], [13.94, 12.14], [35.2%], [30.7–39.7%], [40.0%], [253.0],
  ),
  caption: [The attention share. "Range" recomputes $f_"stock"$ with each of the two `no_attn` round medians in
    place of their median. Last column: the attention time per layer implied by $T_"stock" - T_"no_attn"$.],
) <tab:e2e3-f>

A worked example at 16384 tokens: $T_"stock" = 20.123$ ms and $T_"no_attn" = 13.038$ ms, so
$T_"attn" = 7.085$ ms and $f = 7.085 \/ 20.123 = 0.352$. Attention is about a third of a step at 16384 tokens and
a sixteenth at 512. This is the number that #_sec("Motivation") used to motivate the chapter, now with its error
bars.

Two remarks on reliability. First, look at the `no_attn` rounds at 2048 and 16384 tokens: they differ by 1.76 and
1.79 ms. Since $f$ is computed from a *difference* of two step times, that noise lands in full on the numerator,
and at 2048 tokens the range of $f_"stock"$ is 12.7–24.7% — the median 18.7% should be read as "somewhere around a
fifth". This is the price of two rounds on battery. Second, a sanity check that the subtraction measures what we
think: the last column of @tab:e2e3-f divides $T_"attn"$ among the 28 layers. At 8192 and 16384 tokens this gives
136.4 and 253.0 µs per layer, close to the 148.3 and 260.9 µs that Chapter 3 measured for SDPA alone on this shape
(@tab:e2e3-kernel). Two different experiments, on different days and power sources, agree to within 10% at the long
lengths where attention is big enough to measure by subtraction. At 512 and 2048 tokens they do not agree well
(31.0 vs 42.3 µs; 97.3 vs 65.0 µs), which is what the noise in $T_"no_attn"$ leads us to expect.

== What a 2× faster attention kernel would buy <sec:e2e3-2x>

Take stock mlx-lm as the baseline and imagine replacing SDPA by a kernel twice as fast ($s = 2$). By
@eq:e2e3-amdahl, at 512 tokens with $f = 0.064$:
$
  S = 1 / (0.936 + 0.064 \/ 2) = 1 / (0.936 + 0.032) = 1 / 0.968 = 1.033.
$
At 16384 tokens with $f = 0.352$:
$
  S = 1 / (0.648 + 0.352 \/ 2) = 1 / (0.648 + 0.176) = 1 / 0.824 = 1.214.
$
The same kernel improvement is worth 3.3% of decode speed at 512 tokens and 21.4% at 16384 tokens.
@tab:e2e3-amdahl adds the other lengths, a 4× faster kernel, and the ceiling.

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (right, right, right, right, right, right),
    table.header([$L$], [$f_"stock"$], [$S(s = 2)$], [$S(s = 4)$], [ceiling $1 \/ (1 - f)$],
      [$s$ needed for $S = 1.1$]),
    [512], [0.064], [1.033], [1.050], [1.068], [impossible],
    [2048], [0.187], [1.103], [1.163], [1.230], [1.95],
    [8192], [0.233], [1.132], [1.211], [1.303], [1.64],
    [16384], [0.352], [1.214], [1.359], [1.543], [1.35],
  ),
  caption: [Amdahl's law, @eq:e2e3-amdahl and @eq:e2e3-inverse, with $f$ from @tab:e2e3-f (stock). Values use the
    unrounded $f$; at 2048 tokens the wide range of $f$ makes every entry of that row uncertain.],
) <tab:e2e3-amdahl>

Read the last column with @eq:e2e3-inverse. For a 10% faster model at 512 tokens we would need
$1 \/ 1.1 = 0.909 > 1 - f = 0.936$ — which is false, so no attention kernel can do it; even an infinitely fast one
gives only 6.8%. At 16384 tokens, $s = 0.352 \/ (0.909 - 0.648) = 0.352 \/ 0.261 = 1.35$: a kernel 35% faster than
SDPA would do.

#key-idea[
  *Optimize where the time is.* At short contexts, a decode step of this model is dominated by everything except
  attention — mostly reading the 4-bit weights for the matrix multiplications (#_sec("Anatomy")). Attention
  kernel work pays off in proportion to $f$, and $f$ grows with the context length. Before optimizing a part,
  measure its share; @eq:e2e3-ceiling then tells you, before you write a line of code, the most you can win.
]

== Kernel-level against end-to-end <sec:e2e3-k-vs-e2e>

Amdahl's law also runs backwards: it *predicts* the end-to-end effect of a kernel that is slower ($s < 1$). Write
$r = t_"ours" \/ t_"SDPA" = 1 \/ s$ for the kernel-level time ratio of @tab:e2e3-kernel. Then
$T' \/ T = (1 - f) + f r$. At 16384 tokens, $r = 283.3 \/ 260.9 = 1.086$ and $f = 0.352$:
$
  T' / T = 0.648 + 0.352 dot 1.086 = 0.648 + 0.382 = 1.030.
$
Amdahl predicts our fp16 path to take 3.0% longer per step than stock. It measured 8.0% (@tab:e2e3-gap). At 2048
tokens, with version 6's $r = 79.7 \/ 65.0 = 1.227$ and $f = 0.187$, the prediction is
$0.813 + 0.187 dot 1.227 = 1.042$, 4.2%, against a measured 2.4% — an overshoot, like the one in @tab:e2e3-kernel,
and not a certain one: with the range of $f$ at 2048 tokens (12.7–24.7%) the prediction spans 2.9–5.6%. At 512 and
8192 tokens (Exercise 7 asks you to compute them) the predictions fall well short of the measured 5.5% and 12.3%.
The law is not wrong; its assumption is. It assumes our integration changes *only* the time of the kernel. At 2048
tokens the data are consistent with that assumption; at the other three lengths, something else in our attention
path costs time — the same conclusion that @sec:e2e3-why reached by subtraction, reached here from the other side.

Keep the scale of all this in mind. Chapter 3's best result for this shape was version 6 at
$L = 32768$: 69.5 GB/s, 1.008 times SDPA's bandwidth (`decode_flash.json`, summary). Even if that 0.8% advantage
carried over to the model, @eq:e2e3-amdahl with $f approx 0.35$ would turn it into
$1 \/ (0.65 + 0.35 \/ 1.008) = 1.003$ — a 0.3% faster model. A kernel that ties a well-tuned library kernel buys
nothing end to end; the value of this project's kernels lies elsewhere — in what we learned building them, and in
the features SDPA does not have (paging, quantized caches, MLA).

#check[
  (a) Using @eq:e2e3-ceiling, what is the largest end-to-end speedup any attention kernel could give stock mlx-lm
  at 8192 tokens? (b) Our fp16 path's attention share at 8192 tokens is 31.7%, larger than stock's 23.3%. Does a
  larger $f$ mean our path has *more* to gain from a faster kernel, and is that good news? (Answers: (a)
  $1 \/ (1 - 0.233) = 1.30$. (b) Yes, more to gain, but only because our attention is slower: $f$ grew because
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
  [`int8` and `k8v4` were 10.9–16.9% slower in tokens per second than our own fp16 path at every measured length
   (@tab:e2e3-tokens), although their caches hold only 56.25% and 43.75% of the fp16 bytes.],
  [Two causes, separated by their shape in $L$ (@sec:e2e3-quant). The per-step gap of `int8` over `fp16` is
   2.02–2.66 ms, and a straight line through its end points has an intercept of about 2.00 ms that does not depend
   on $L$. Quantize-on-append (@lst:e2e3-append) runs about eight small MLX operations per layer per token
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
    [4. Paged KV cache], [Block tables, reference counts, copy-on-write; a cheap indirection in the kernel.],
    [5. Quantized cache], [Group-wise int8/int4 with fused dequantization; keys have outlier channels (layer 0: the
      largest channel's maximum is 71.9 times the median channel's for K, 3.8 times for V,
      `kv_quant_quality.json`), so 8-bit keys with 4-bit values.],
    [6. MLA], [Weight absorption turns a memory-bound operation compute-bound; the matrix unit (8×8 MMA).],
    [7. Integration], [Our kernels inside mlx-lm: same text, perplexity 22.596 vs 22.593, top-1 agreement 99.6%;
      2.4–11.0% fewer tokens per second than stock.],
  ),
  caption: [The project in one table. Numbers only where `results/decode_flash.json`,
    `results/kv_quant_quality.json` or `results/e2e.json` hold them.],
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

*Quantization did not speed things up.* The quantized caches save memory and keep quality (with 8-bit keys), but
they are slower, at kernel level (bug \#21) and end to end (bug \#22, @sec:e2e3-quant). The lesson of bug \#21 is
the most important "negative" result of the project: compressing data speeds up only a kernel that is actually
bandwidth-bound.

*Matching SDPA on this shape.* On the Qwen shape our kernels are slower than SDPA at every length the model ran,
512 to 16384 tokens (1.09–1.23 times in time, @tab:e2e3-kernel); `decode_flash.json` puts `auto` ahead of SDPA on
this shape only at 32768. At short $L$, version 1's fixed per-call costs dominate (a short decode attention is a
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
    [Measurement], [\#2, \#4, \#9, \#15], [A number is a measurement of a *situation*: launch latency (\#2), power
      and sleep state (\#4), GPU clock (\#9), other programs on the GPU (\#15). Record the situation with the
      number; interleave what you compare.],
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
  caption: [The 23 entries of `PROGRESS.md`'s "Bugs & lessons", grouped by theme. Each appears once.],
) <tab:e2e3-bugs>

If you remember one row, remember *measurement*. Four of the 23 entries are not bugs in the code at all; they are
bugs in the *experiment*. A kernel that is correct but measured in the wrong situation produces a wrong conclusion
just as surely as a kernel with an off-by-one error, and it is harder to notice, because nothing crashes.

== Honest limitations <sec:e2e3-limits>

- *Battery power in Chapters 5–7.* The benchmarks of these chapters ran on battery (owner-approved, recorded in
  every JSON's metadata). Chapters 0–4 ran on AC. Comparisons across that line, like @tab:e2e3-kernel, are rough.
- *Two rounds.* The end-to-end benchmark used two interleaved rounds per point; at some points the rounds
  disagree by over 1.7 ms (@tab:e2e3-f).
- *fp16 path slower than stock.* 2.4–11.0% fewer tok/s at every measured length (largest at 8192 tokens), and
  the cause is only partly attributed (@sec:e2e3-why).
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

= What I'd do next <sec:e2e3-next>

Each item below follows from a measurement in this book, and each says what result would show it worked.

*Amortize per-key work.* Bug \#21's diagnosis: on the Qwen and Llama-3.2-1B shapes, the fp16 kernel runs below the
roof because the per-key work — a `simd_sum` per head, an `exp`, a rescale — sets the time. Processing several keys
per SIMD-group iteration would pay for one reduction per several keys. Success would look like the fp16 kernel
moving toward the read roof at moderate $L$, and — because only a bandwidth-bound kernel profits from compression —
the quantized kernel finally beating it.

*Per-channel key quantization.* Bug \#20: keys have outlier *channels*, so grouping along the head dimension (one
group per token) stretches each group's range over the outlier. Grouping keys along the *token* axis, one scale per
channel, as some published KV-cache quantization methods do, gives each outlier channel its own range. The test
is ready-made: `kv_quant_quality.json` shows int4 keys alone (`fake_k_int4_g32`) at a perplexity of 3654 with
per-token groups; a per-channel scheme should bring int4 keys close to the 22.6 baseline.

*A fused quantize-on-append kernel.* @sec:e2e3-quant estimated roughly 2 ms per step of L-independent overhead in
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
  head in every layer; without attention it takes 11.8–13.0 ms per token whatever the context length. Attention's
  share of the step grows with context: about 6% at 512 tokens, about 35% at 16384 (stock mlx-lm).
- *Integration is an engineering problem of its own.* Monkey-patching the attention helper, routing only decode
  steps on our own caches to our kernels, and reading the preallocated cache buffer in place (the `cap`/`length`
  change) gave identical greedy text and a perplexity within 0.02% of stock.
- *Results.* Our fp16 path is 2.4–11.0% slower than stock end to end; Chapter 3's kernel-level timings of the
  kernel the model actually runs explain all of that gap at 2048 tokens (they slightly overshoot it) and only
  27–39% at the other lengths. Quantized caches cut KV memory to 56.25%
  (`int8`) or 43.75% (`k8v4`) of fp16, exactly as the storage formula predicts, but cost 11–17% of the fp16
  path's tokens per second, including a roughly constant 2 ms per step consistent with quantize-on-append.
- *Amdahl's law*, $S = 1 \/ ((1 - f) + f \/ s)$, turns one measured fraction into the value of any optimization:
  a 2× faster attention kernel would make this model 3.3% faster at 512 tokens and 21.4% faster at 16384, and no
  attention kernel can give more than 6.8% at 512.
- *Kernel-level and end-to-end speedups differ.* Use Amdahl to predict one from the other; when the prediction
  fails, the integration — not the kernel — is costing time.
- *Measurement is the hardest part.* Power source, GPU clock, contention and the number of rounds all move the
  numbers; record them, interleave, and quote ranges where results disagree.
- *The bug log is the real curriculum*: measurement, resource limits, bytes and the roofline, interfaces,
  numerics.

= Exercises <sec:e2e3-exercises>

Exercises marked *easy* need only this chapter's tables; *medium* ones combine several; *hard* ones ask you to
design or write code against the repository. Full solutions are in the appendix.

#exercise("easy")[
  *Amdahl by hand.* Using $f_"stock" = 0.233$ at $L = 8192$ (@tab:e2e3-f): (a) what end-to-end speedup would a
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
  $L = 8192$? (d) #_sec("Anatomy") found that for Qwen the byte share predicts the time share well at long contexts
  but not at $L = 512$. Which regime is your answer to (c) in, and what kind of cost would you expect to break the
  prediction at short $L$?
]

#exercise("medium")[
  *Inverse Amdahl.* (a) Derive @eq:e2e3-inverse from @eq:e2e3-amdahl. (b) For stock at $L = 2048$, using the two
  ends of the $f$ range in @tab:e2e3-f (12.7% and 24.7%), compute the kernel speedup $s$ needed for a 10% faster
  model. (c) What does the difference between the two answers tell you about how many rounds the benchmark should
  have run?
]

#exercise("medium")[
  *Separating fixed and growing costs.* (a) Repeat the hand fit of @sec:e2e3-quant for `k8v4 - fp16`
  ($T_"k8v4" - T_"fp16"$ = 2.91, 2.74, 2.48, 3.23 ms at the four lengths) using the end points 512 and 16384. (b)
  The middle points do not lie on your line. Using the round medians of `k8v4` at 512 tokens (17.616 and 16.818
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
  *Attribute the unexplained gap.* @sec:e2e3-why left 61–73% of the fp16-vs-stock gap unattributed at three
  lengths. Design an experiment, using only tools in this repository and MLX, that separates (i) CPU time spent
  building the graph for our attention calls, (ii) GPU time of our kernels in the model's context, and (iii)
  anything else. Say what you would measure, what each hypothesis predicts, and how you would control for battery
  power and the GPU clock. (You need not run it.)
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
  ([Capacity (`cap`)], [The number of token slots allocated in a KV buffer; the *length* (`offset`) is how many of
    them hold valid tokens. mlx-lm's `KVCache` grows its capacity in chunks of 256 slots.]),
  ([Ceiling (Amdahl)], [$1 \/ (1 - f)$: the largest speedup obtainable by improving only the fraction $f$.]),
  ([Effective bandwidth], [The bytes a computation must move divided by its measured time; compared with the read
    roof, it says how close to the memory limit the computation runs.]),
  ([Embedding], [The table that maps each input token id to a vector; the first operation of the model.]),
  ([End-to-end speedup], [The ratio of whole-program times (here: decode step times) before and after a change.]),
  ([Greedy decoding], [Choosing the most likely next token (the `argmax` of the logits) at each step.]),
  ([Idempotent], [Having the same effect when done twice as when done once, like `patch_mlx_lm`.]),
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
  (a) $S = 1 \/ (0.767 + 0.233 \/ 1.5) = 1 \/ (0.767 + 0.1553) = 1 \/ 0.9223 = 1.084$, an 8.4% faster model.

  (b) $1 \/ (1 - 0.233) = 1 \/ 0.767 = 1.304$.

  (c) The gains are $0.084$ and $0.304$, so $0.084 \/ 0.304 = 28%$. A 1.5× faster kernel already removes a third
  of the attention time ($1 - 1 \/ 1.5 = 0.333$) and captures 28% of the achievable gain; the remaining 72% would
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

  (d) It is in the long-context regime: for Qwen at 8192 tokens the byte share (21.3%) and the time share (23.3%)
  were close, so we would expect a time share near 28%, if this model's attention kernel reads its cache near the
  roof. At short $L$ the prediction breaks for the reason found for Qwen at 512 tokens: a *fixed cost per call*
  (launching the work, the reductions and merges done once per call, too few keys to fill the GPU), about 25 µs per
  layer above what the bytes alone would take for Qwen. Here it would be paid 16 times per step; its size for this
  model would have to be measured.
]

#solution[
  (a) From $1 \/ S = (1 - f) + f \/ s$: subtract $(1 - f)$ to get $f \/ s = 1 \/ S - (1 - f)$, then invert:
  $s = f \/ (1 \/ S - (1 - f))$, valid when the denominator is positive.

  (b) $1 \/ 1.1 = 0.9091$. With $f = 0.127$: $s = 0.127 \/ (0.9091 - 0.873) = 0.127 \/ 0.0361 = 3.5$. With
  $f = 0.247$: $s = 0.247 \/ (0.9091 - 0.753) = 0.247 \/ 0.1561 = 1.58$.

  (c) The same question gets the answers "a kernel 3.5× faster" and "a kernel 1.6× faster" depending on which of
  two rounds we believe — a difference that would decide whether the project is worth starting. Because $f$ is a
  difference of two noisy times, its relative error is much larger than that of either time; more rounds (and AC
  power) are needed before $f$ at 2048 tokens can support a decision. At 8192 tokens, where the `no_attn` rounds
  agree within 0.26 ms, two rounds were enough.
]

#solution[
  (a) Slope: $(3.225 - 2.911) \/ (16384 - 512) = 0.314 \/ 15872$ ms per token $approx 20$ ns per token. Intercept:
  $2.911 - 512 dot 0.0000198 approx 2.90$ ms.

  (b) The line predicts $2.90 + 2048 dot 0.0000198 = 2.94$ ms at 2048 and $2.90 + 8192 dot 0.0000198 = 3.06$ ms at
  8192; the measurements are 2.74 and 2.48 ms, misfits of 0.2 and 0.6 ms. The two `k8v4` rounds at 512 tokens
  alone differ by $17.616 - 16.818 = 0.80$ ms, so misfits of this size are within the noise of a single point.

  (c) A two-point fit uses only the end points, so the noise of each lands fully in the slope and intercept; here
  the 512-token `k8v4` point itself is uncertain by 0.8 ms. With more data, fit a least-squares line through all
  points (and all rounds), report the uncertainty of slope and intercept, and add more lengths — especially very
  short ones, which pin down the intercept.
]

#solution[
  (a) At 512 tokens, $r = 51.8 \/ 42.3 = 1.223$ (version 1) and $T' \/ T = 0.936 + 0.064 dot 1.223 = 0.936 + 0.078
  = 1.014$: 1.4% predicted against 5.5% measured. At 8192 tokens, $r = 168.0 \/ 148.3 = 1.133$ and
  $T' \/ T = (1 - 0.233) + 0.233 dot 1.133 = 0.767 + 0.264 = 1.031$: 3.1% predicted against 12.3% measured. Both
  predictions fall well short.

  (b) $16.419 + 28 dot (168.0 - 148.3) \/ 1000 = 16.419 + 0.552 = 16.97$ ms, i.e. $T' \/ T = 16.97 \/ 16.419 =
  1.034$. They agree closely, and they should: Amdahl's prediction is $T_"stock" + T_"attn" (r - 1)$, and with
  $T_"attn" = 28 t_"SDPA"$ it *is* the second formula. The small difference arises because the Amdahl version
  takes $T_"attn"$ from the subtraction (136.4 µs per layer), not from Chapter 3's 148.3 µs.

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
  One possible design. *Controls first:* run on AC power, interleave all variants within each round, use at least
  five rounds, and keep the GPU hot (the prefill already heats it; add the harness's `gpu_heat()` before each
  round). Record round medians.

  *(i) CPU graph-building time.* Time the Python call `model(y[:, None], cache=cache)` *without* evaluating it
  (MLX is lazy, so this measures only graph construction), for `stock` and `fp16`. Hypothesis "Python overhead"
  predicts a difference of roughly constant size at all $L$, of the same order as the unexplained remainder.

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
]
