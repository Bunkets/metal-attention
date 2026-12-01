// part1.typ — Chapter 7, first part: learning objectives, prerequisites, motivation (attention's share of a
// decode step grows with context), anatomy of a decode step (transformer block figure; 4-bit weights; the byte
// budget of one step: weights vs KV cache; predicted vs measured), and how mlx-lm runs attention (Attention
// module -> helper -> mx.fast SDPA; the prompt cache and prefill chunking; KVCache's step-256 growth; the slice
// it returns; why that slice would be copied for our kernels; the cap/length change; monkey-patching defined).
//
// Measured numbers: results/e2e.json only — the AC re-run of 2026-12-01 (rows: median_step_s, round_medians_s,
// tokens_per_s, kv_cache_bytes; metadata.power_source / battery_percent / low_power_mode / load_avg_* /
// user_idle_s). Provenance aside: results/battery-2026-11-26/e2e.json (the first, battery run) and
// results/battery-2026-11-26/comparison.json (bench/compare_battery.py). Stock / no_attn table: 14.16 / 11.76,
// 14.84 / 10.79, 16.95 / 10.87, 19.92 / 11.19 ms; attention share 16.9, 27.3, 35.9, 43.8%. Recalled, with source:
// results/bandwidth.json summary.peak_read_gbps (83.6 GB/s, Chapter 0, measured on AC power). Model shapes: the model's config.json
// (28 layers, hidden 1536, MLP 8960, vocab 151936, 12 query / 2 KV heads, head dim 128, 4-bit, group 64, tied
// embeddings) and the tensor shapes/dtypes in its model.safetensors header. Every other number is arithmetic
// shown in the text.
// Listings (verbatim, `git show 8b8b894:<path>`): bench/e2e.py 69–87; src/metal_attention/ops/attention.py 16–20
// and 88–104; src/metal_attention/kernels/decode_online.metal 38–53.
// mlx-lm 0.32.2 internals are DESCRIBED (checked against the installed package), never pasted.
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
#import "@preview/cetz:0.4.2"
#show "GB/s": it => box(it)
#show raw.where(block: true): set text(size: 7pt)

#let key-idea(body) = block(breakable: false, width: 100%, _key-idea(body))
#let pitfall(body) = block(breakable: false, width: 100%, _pitfall(body))
#let check(body) = block(breakable: false, width: 100%, _check(body))

#let _tbl(cols, align: auto, ..cells) = table(
  columns: cols,
  align: align,
  stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
  inset: (x: 6pt, y: 4pt),
  ..cells,
)

// Cross-reference to a level-1 section of this chapter by the start of its title (parts 2 and 3 choose their
// own labels, so we look the heading up instead of guessing a label).
#let _plain(c) = {
  if type(c) == str { c } else if c.has("text") { c.text } else if c.has("children") {
    c.children.map(_plain).sum(default: "")
  } else if c.has("body") { _plain(c.body) } else { " " }
}
#let _sec(title) = context {
  let hs = query(heading.where(level: 1)).filter(h => _plain(h.body).trim().starts-with(title))
  if hs.len() == 0 { [a later section] } else {
    let h = hs.first()
    link(h.location())[Section #numbering(h.numbering, ..counter(heading).at(h.location()))]
  }
}

#let _blue = rgb("#2a78d6")
#let _green = rgb("#1a7f55")
#let _orange = rgb("#c4561f")
#let _purple = rgb("#7a4fb5")
#let _ink = rgb("#52514e")
#let _grey = rgb("#f3f2ee")

= Learning objectives

#objectives(
  [Draw the *anatomy of one decode step* of a real language model — embedding, 28 transformer blocks (norms,
    attention, MLP, residual connections), LM head — and say which of those parts our kernels replace and which
    they do not touch.],
  [Count the bytes one decode step must read: the model's 4-bit *weights*, which do not depend on the context,
    and the *KV cache*, which grows by 28 KiB per token for our model, and use the count to predict at what
    context length attention starts to matter.],
  [Explain how mlx-lm computes attention — the `Attention` module, the helper it calls, the *prompt cache*, the
    `KVCache` that grows in steps of 256 tokens and the *slice* it returns — and why handing that slice to a
    custom Metal kernel would *copy* the cache on every step.],
  [Plug a custom kernel into a library you do not own by *monkey-patching* one function, route decode to it and
    everything else to the original, and avoid the traps that duck typing sets (bug \#19).],
  [Verify a kernel inside a model, not just against a reference: teacher-forced logits and perplexity, top-1
    agreement, and identical greedy text.],
  [Measure a model end to end — *tokens per second* and *peak memory* — and split the end-to-end gap between our
    path and stock into the part kernel-level timings explain and the part they do not.],
  [Use *Amdahl's law* with measured fractions to say what a faster attention kernel can and cannot buy, and
    tell an *end-to-end speedup* from a *kernel-level speedup*.],
)

= Prerequisites and where this fits <sec:k2m-prereq>

This is the last chapter, so it leans on almost everything before it. It re-teaches none of it; it points back.

From *Chapter 2* you need the *autoregressive loop* (Section 2.7.1): a language model produces text one token
at a time, and each new token is fed back in as the next input. You need the split into *prefill*, which
processes the whole prompt at once, and *decode*, which processes one new token per step (Section 2.7.2). You
need the *KV cache* (Section 2.7.4), its layout $(B, H_"kv", L, D)$ and its size of
$2 dot H_"kv" dot D dot "itemsize"$ bytes per token per layer (Section 2.7.4.2), grouped-query attention
(Section 2.6.2), and the argument that decode attention is memory-bound (Section 2.8). From *Chapter 3* you need
the kernels we will run inside the model: *version 1*, the single-pass online-softmax kernel (Section 3.7), and
*version 6*, the split-K kernel with GQA head chunks (Section 3.13), together with the `auto` dispatch that picks
version 1 up to $L = 2048$ and version 6 above (Section 3.14.5). From *Chapter 0* you need the roofline
(Section 0.7), our measured read bandwidth of 83.6 GB/s (`results/bandwidth.json`, Section 0.7.3), and the rules
for timing a GPU, especially that MLX is lazy (Section 0.8.2) and that a laptop's numbers are only as good as its
power and cooling (Section 0.8.7). *Chapter 5*'s quantized caches appear in this chapter as two more cache
kinds, `int8` and `k8v4` (8-bit keys, 4-bit values); we recall their quality results, not their design.
Chapters 4 (paging) and 6 (multi-head latent attention) are not used here: the model we run has one sequence and
uses ordinary GQA.

You need no machine-learning background beyond Chapter 2. Every part of a transformer that is not attention is
introduced in @sec:k2m-anatomy, at the level of "what does it compute and how many bytes does it read", which is
all a performance engineer needs.

*Where this fits.* M0 measured the machine: how fast it reads memory and how fast it computes. M1 taught the
mechanics of Metal kernels: grids, threadgroups, SIMD-groups, reductions. M2 defined attention exactly and wrote
a correct but slow decode kernel. M3 made decode fast; version 6 reads the KV cache near the bandwidth roof and
matches MLX's built-in attention at long contexts. M4 paged the cache, so that a batch of sequences of very
different lengths wastes no memory. M5 compressed the cache to 8 and 4 bits and discovered that keys and values
tolerate compression very differently. M6 implemented the latent attention of DeepSeek-V2. Every one of those
kernels was timed *in isolation*, on random inputs of a fixed shape. *M7 (this chapter)* puts them in a real
model, generating real text, and asks the only question a user cares about: is the model faster? The honest
answer turns out to be "no": part of the reason is measured, part is still open, and telling the two apart is the
most useful lesson of the project.

= Motivation <sec:k2m-motivation>

Chapters 3 to 5 measured kernels in *microseconds per call*. A person using a language model measures something
else: how fast the words appear. The standard measure is *decode throughput in tokens per second*: for one
sequence ($B = 1$), the number of decode steps the model completes per second, which is $1 \/ T_"step"$ where
$T_"step"$ is the wall-clock time of one step. (Throughout the chapter, capital $T$ is the time of a whole decode
step, as in $T_"stock"$ for the stock run's step, and lowercase $t$ is the time of one attention call.) It excludes prefill, which is paid once per prompt. A speedup
measured on the whole model in this way is an *end-to-end speedup*; a speedup measured on the kernel alone, as
in Chapters 3–5, is a *kernel-level speedup*. The two are different numbers, and this chapter is largely about
the gap between them.

Our model is `mlx-community/Qwen2.5-1.5B-Instruct-4bit`: Qwen2.5 with about 1.5 billion parameters, stored in 4
bits, run by Apple's *mlx-lm* library (version 0.32.2) on MLX 0.32.4. The benchmark `bench/e2e.py` fills the KV
cache with a prompt of $L$ tokens and then times 64 greedy decode steps. Among the variants it times, two answer
the question "how much of a step is attention?":

- *`stock`*: mlx-lm's own KV cache and MLX's built-in attention `mx.fast.scaled_dot_product_attention` (the
  "SDPA" baseline of Chapters 2–4), reached through our patched helper's fallback, which adds only a Python-level
  check (#_sec("Integrating")).
- *`no_attn`*: a *timing-only* variant in which decode attention is replaced by an array of zeros of the right
  shape. Everything else — the weights, the norms, the MLP, writing the new keys and values into the cache —
  runs as usual. Its output is garbage, but its time is the time of *everything except decode attention*.

The difference $T_"stock" - T_"no_attn"$ is then the time decode attention costs inside a real step.

#aside("A first run on battery, and the re-run on AC")[
  The benchmarks of this chapter (and of Chapters 5 and 6) were first run with the laptop on battery: the charger
  was not delivering power, and the owner approved the runs as an exception. They were later re-run on AC power
  on a quiet machine — the harness now refuses to start until nobody has touched the keyboard or mouse for
  5 minutes and the 1-minute load average is at most 4.0 — and the re-run is the data this chapter cites. Its
  metadata (`results/e2e.json`, written 2026-12-01 05:51 UTC) records `power_source: "AC"`, 80% charge,
  `low_power_mode: false`, a 1-minute load average of 3.01 and 807 s without user input at the end of the run.
  The battery files are kept in `results/battery-2026-11-26/`, and `bench/compare_battery.py` compares them row
  by row (`comparison.json` there). For `e2e.json`'s 20 rows the median speed ratio (battery time ÷ AC time) is
  0.998, the range 0.96–1.17, and 90% of the rows agree within ±10%. The two that do not are instructive: they
  are `no_attn` at 8192 and 16384 tokens, and all four `no_attn` rows ran 8–17% slower on battery while every
  other row stayed within 0.96–1.02. Because the attention share below is a *difference* involving `no_attn`, the
  battery run understated it — 35.2% instead of 43.8% at 16384 tokens — and an explanation that an earlier draft
  of this chapter built on it ("the byte share predicts the time share") did not survive the re-run. Each value
  below is the median of two interleaved rounds; each round's value is the median of its 64 decode steps.
]

#figure(
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (right, right, right, right, right, right),
    table.header([*$L$*], [*stock step*], [*no_attn step*], [*attention*], [*attention share*],
      [*stock tokens/s*]),
    [512], [14.16 ms], [11.76 ms], [2.40 ms], [16.9%], [70.6],
    [2048], [14.84 ms], [10.79 ms], [4.04 ms], [27.3%], [67.4],
    [8192], [16.95 ms], [10.87 ms], [6.09 ms], [35.9%], [59.0],
    [16384], [19.92 ms], [11.19 ms], [8.73 ms], [43.8%], [50.2],
  ),
  caption: [One decode step of Qwen2.5-1.5B-Instruct-4bit with $L$ tokens already in the KV cache
  (`results/e2e.json`, rows `stock` and `no_attn`, field `median_step_s`; tokens/s is `tokens_per_s`
  $= 1 \/ T_"step"$). "Attention" is $T_"stock" - T_"no_attn"$ and "share" is that difference divided by
  $T_"stock"$.],
) <fig:k2m-share-table>

Read the table column by column. The `no_attn` column barely moves: 10.79 to 11.76 ms at every context length,
85.0 to 92.6 tokens/s. Whatever the model does besides attention, it does not care how long the conversation is.
The attention column grows from 2.40 ms to 8.73 ms, and with it attention's share of a step, from 16.9% at 512
tokens to 43.8% at 16384. Over the same range stock throughput falls from 70.6 to 50.2 tokens per second, and
*all* of that fall is attention.

Three values deserve a warning. At $L = 512$ the two `no_attn` rounds measured 12.57 and 10.96 ms and the two
`stock` rounds 13.82 and 14.50 ms; at $L = 16384$ the `stock` rounds measured 18.81 and 21.03 ms
(`round_medians_s`). Pairing the rounds in the most and least favourable ways, the attention share at 512 lies
anywhere between 9.0% and 24.4%, and at 16384 between 40.4% and 46.9%. At 2048 and 8192 tokens the rounds agree
to within 0.2 ms and the share to within 1.5 percentage points. The trend does not depend on that noise; the
second digit, at the two ends, does.

The table already contains this chapter's central lesson, in rough form. Suppose we had an infinitely fast
attention kernel. At $L = 512$ the step would shrink from 14.16 to 11.76 ms: a speedup of
$14.16 \/ 11.76 = 1.20$, *twenty percent*, however brilliant the kernel. At $L = 16384$ the same miracle would buy
$19.92 \/ 11.19 = 1.78$. Chapter 3 spent fifty pages making attention fast; whether that work shows up in the
user's tokens per second depends almost entirely on how long the context is. Later in the chapter
(#_sec("Amdahl")) we turn this observation into a law and apply it to our own kernels' numbers.

#key-idea[
  A kernel's speedup reaches the user only in proportion to the share of the step that kernel occupies. For a
  1.5B-parameter 4-bit model, decode attention is about a sixth of a step at 512 tokens of context and over
  two fifths at 16384. Before optimizing a kernel, measure its share of the real workload.
]

The next two sections explain *why* the table looks like this — where the other 11 ms go
(@sec:k2m-anatomy) — and how attention is actually invoked inside mlx-lm, which decides what our kernel must
accept to be usable at all (@sec:k2m-mlxlm). After the mathematics of @sec:e2e3-amdahl, #_sec("Integrating") to
#_sec("examples") plug our kernels in and prove that the model's output does not change; #_sec("Results") measures the result.

= Anatomy of a decode step <sec:k2m-anatomy>

== The model in numbers <sec:k2m-config>

A model checkpoint comes with a small configuration file, `config.json`, that fixes its shape. Here are the
entries we need, copied from the one shipped with our model:

#figure(
  _tbl(
    (auto, auto, auto),
    align: (left, right, left),
    table.header([*`config.json` key*], [*value*], [*meaning*]),
    [`num_hidden_layers`], [28], [transformer blocks, applied one after another],
    [`hidden_size`], [1536], [length $d$ of the vector that represents a token between blocks],
    [`num_attention_heads`], [12], [query heads $H_q$],
    [`num_key_value_heads`], [2], [KV heads $H_"kv"$; group size $G = 6$],
    [(derived)], [128], [head dimension $D = 1536 \/ 12$],
    [`intermediate_size`], [8960], [width of the MLP's hidden layer],
    [`vocab_size`], [151936], [number of distinct tokens],
    [`tie_word_embeddings`], [true], [the output layer reuses the embedding table],
    [`quantization`], [4 bits, group 64], [weight storage format (@sec:k2m-4bit)],
    [`rms_norm_eps`], [$10^(-6)$], [the $epsilon$ of RMSNorm],
  ),
  caption: [The shape of Qwen2.5-1.5B-Instruct-4bit, from its `config.json`. The attention shape
  ($H_q = 12$, $H_"kv" = 2$, $D = 128$) is Chapter 2’s `qwen2.5-1.5b` benchmark shape (Section 2.6.4).],
) <fig:k2m-config>

== One step, top to bottom

@fig:k2m-block shows everything that happens between "the model is given token $x_t$" and "the model has chosen
token $x_(t+1)$". We define each piece as we meet it, top to bottom.

#let _block-fig = cetz.canvas(length: 1cm, {
  import cetz.draw: *
  let bw = 5.6
  let bh = 0.52
  let cx = bw / 2
  let gap = 0.8
  let node(y, body, fill: white, col: _ink) = {
    rect((0, y - bh / 2), (bw, y + bh / 2), fill: fill, stroke: 0.6pt + col, radius: 0.07)
    content((cx, y), text(size: 7.3pt, body))
  }
  let plus(y) = {
    circle((cx, y), radius: 0.19, fill: white, stroke: 0.6pt + _ink)
    content((cx, y), text(size: 8pt, weight: "bold")[+])
  }
  let arr(a, b) = line(a, b, stroke: 0.6pt + _ink, mark: (end: ">", fill: _ink, scale: 0.6))
  let note(y, body, col: _ink) = content((bw + 0.3, y), anchor: "west", text(size: 6.8pt, fill: col, body))

  let ys = (0, -0.85, -1.95, -2.75, -3.55, -4.35, -5.15, -5.9, -6.65, -7.45, -8.25, -9.05, -9.8, -10.85,
    -11.65, -12.45, -13.25)
  // 0 token, 1 embed, 2 norm1, 3 qkv, 4 rope+append, 5 attention, 6 o_proj, 7 plus1, 8 norm2, 9 gate/up,
  // 10 silu*, 11 down, 12 plus2, 13 final norm, 14 lm head, 15 argmax, 16 next token
  // the repeated block
  rect((-0.75, ys.at(2) + 0.55), (bw + 0.12, ys.at(12) - 0.38), stroke: (paint: _blue, thickness: 0.7pt,
    dash: "dashed"), radius: 0.12)
  content((-1.05, (ys.at(2) + ys.at(12)) / 2), angle: 90deg,
    text(size: 7.5pt, weight: "bold", fill: _blue)[× 28 transformer blocks])

  node(ys.at(0), [token $x_t$ (one integer)], fill: _grey)
  node(ys.at(1), [embedding lookup: row $x_t$ of the table])
  node(ys.at(2), [RMSNorm])
  node(ys.at(3), [$q, k, v$ projections (4-bit matmuls)])
  node(ys.at(4), [RoPE on $q, k$; append $k, v$ to the KV cache])
  node(ys.at(5), text(weight: "bold", fill: _orange)[decode attention (our kernel)], fill: _orange.lighten(85%),
    col: _orange)
  node(ys.at(6), [output projection $W_o$ (4-bit matmul)])
  plus(ys.at(7))
  node(ys.at(8), [RMSNorm])
  node(ys.at(9), [gate and up projections (4-bit matmuls)])
  node(ys.at(10), [$"SiLU"("gate") dot.o "up"$])
  node(ys.at(11), [down projection (4-bit matmul)])
  plus(ys.at(12))
  node(ys.at(13), [final RMSNorm])
  node(ys.at(14), [LM head = embedding table, transposed (4-bit)])
  node(ys.at(15), [151936 logits $arrow$ argmax])
  node(ys.at(16), [token $x_(t+1)$], fill: _grey)

  // main arrows
  for i in range(16) {
    let a = ys.at(i)
    let b = ys.at(i + 1)
    let a-off = if i == 7 or i == 12 { 0.19 } else { bh / 2 }
    let b-off = if i + 1 == 7 or i + 1 == 12 { 0.19 } else { bh / 2 }
    arr((cx, a - a-off), (cx, b + b-off))
  }
  // residual connections
  let xr = -0.45
  let r1 = (ys.at(1) + ys.at(2)) / 2 - 0.05
  line((cx, r1), (xr, r1), (xr, ys.at(7)), stroke: 0.6pt + _green)
  arr((xr, ys.at(7)), (cx - 0.19, ys.at(7)))
  let r2 = (ys.at(7) + ys.at(8)) / 2
  line((cx, r2), (xr, r2), (xr, ys.at(12)), stroke: 0.6pt + _green)
  arr((xr, ys.at(12)), (cx - 0.19, ys.at(12)))
  content((xr - 0.16, (r1 + ys.at(7)) / 2), angle: 90deg, text(size: 6pt, fill: _green)[residual])
  content((xr - 0.16, (r2 + ys.at(12)) / 2), angle: 90deg, text(size: 6pt, fill: _green)[residual])
  // loop back
  let xl = -1.55
  line((0, ys.at(16)), (xl, ys.at(16)), (xl, ys.at(0)), stroke: 0.6pt + _ink)
  arr((xl, ys.at(0)), (0, ys.at(0)))
  content((xl - 0.1, (ys.at(14))), anchor: "east", text(size: 6.3pt, fill: _ink)[next step])

  // byte annotations (per step)
  note(ys.at(1), [reads one row: 864 B])
  note(ys.at(3), [$W_q, W_k, W_v$: 1.69 MiB per layer])
  note(ys.at(6), [$W_o$: 1.27 MiB per layer])
  note(ys.at(4), [writes 1 KiB per layer (new $k$, $v$)])
  note(ys.at(5), [reads $L times 1$ KiB per layer], col: _orange)
  note(ys.at(9), [$W_"gate", W_"up"$: 14.77 MiB per layer])
  note(ys.at(11), [$W_"down"$: 7.38 MiB per layer])
  note(ys.at(14), [reads the whole table: 125.19 MiB])
  note(ys.at(2), [reads 3 KiB of weights], col: _ink.lighten(25%))
  note(ys.at(8), [reads 3 KiB of weights], col: _ink.lighten(25%))
})

#figure(
  _block-fig,
  placement: auto,
  caption: [One decode step of Qwen2.5-1.5B (mlx-lm's `qwen2` model). The dashed box runs 28 times, each time
  with its own weights and its own KV cache. Green lines are residual connections: the block's input is added
  to the output of its attention half and of its MLP half. Only the orange box is ours; everything else is
  mlx-lm and MLX. Right: the bytes each part reads or writes per step, derived in @sec:k2m-bytes (MiB =
  $2^20$ bytes).],
) <fig:k2m-block>

*Embedding.* A token is an integer between 0 and 151935, an index into the model's vocabulary. The *embedding*
turns it into a vector: it is a table of 151936 rows of 1536 numbers, and token $x_t$ becomes row $x_t$. From now
on the token is that vector $h in RR^1536$, often called the *residual stream* because of what happens to it next.

*Transformer block.* A *transformer block* updates $h$ in two halves, each of the form $h <- h + f("norm"(h))$:
first an attention half, then an MLP half. The "$h +$" is a *residual connection*: each half computes a
*correction* to $h$ rather than a replacement, which is what lets 28 blocks be stacked and trained. The model
applies 28 blocks in sequence, each with its own weights.

*RMSNorm.* Before each half, the vector is normalized. *RMSNorm* ("root-mean-square normalization") divides
$h$ by its root-mean-square value and multiplies elementwise by a learned weight vector $w$:
$ "RMSNorm"(h)_i = w_i dot h_i / sqrt(1/d sum_(j=1)^d h_j^2 + epsilon), quad d = 1536, quad epsilon = 10^(-6). $
It keeps the numbers in a predictable range. For us it is cheap: 1536 weights, 3 KiB.

*The attention half.* This is the part Chapters 2 and 3 were about, but now we see where its inputs come from.
Three matrices turn the normalized vector into a query, a key and a value: $q = W_q h + b_q$ ($1536 times 1536$,
giving 12 heads of 128), $k = W_k h + b_k$ and $v = W_v h + b_v$ ($256 times 1536$ each, 2 KV heads of 128; Qwen2
adds a bias $b$ to these three). *RoPE* ("rotary position embedding") then rotates pairs of coordinates of $q$ and
$k$ by angles that depend on the token's position, which is how the model knows word order; the only thing we
need about it is that it happens *before* $k$ is stored, so the cache holds rotated keys and our kernel never
has to know RoPE exists. The new $k$ and $v$ are appended to this layer's KV cache. Then comes *decode attention*
— one query token against all $L$ cached keys and values, exactly the computation of Chapter 2 — producing 12
heads of 128 numbers, which an *output projection* $W_o$ ($1536 times 1536$) maps back to a vector of 1536.

*The MLP half.* The *MLP* ("multi-layer perceptron") is where most of the parameters live. Qwen2 uses the
*SwiGLU* form: two matrices $W_"gate"$ and $W_"up"$ (each $8960 times 1536$) map $h$ up to 8960 numbers each,
the gate passes through $"SiLU"(z) = z dot sigma(z)$ (with $sigma$ the logistic function), the two are multiplied
elementwise ($dot.o$), and $W_"down"$ ($1536 times 8960$) maps the result back to 1536. In one line,
$"MLP"(h) = W_"down" (op("SiLU")(W_"gate" h) dot.o W_"up" h)$.

*LM head.* After the last block and a final RMSNorm, the *LM head* (language-model head) turns $h$ into one
score per vocabulary entry, the *logits*: $"logits" = E h$, where $E$ is the $151936 times 1536$ embedding table
itself (`tie_word_embeddings: true`: the same matrix is used to read tokens in and to score them out). A
probability distribution over the next token would be the softmax of the logits; *greedy decoding*, which our
benchmark uses, skips the softmax and simply takes the token with the largest logit.

That token is $x_(t+1)$; it goes back to the top, and the loop of Section 2.7.1 continues.

== The loop, in our benchmark's code

Here is that loop as `bench/e2e.py` runs it. Each call `model(tokens, cache=cache)` is one pass through
@fig:k2m-block for every token in `tokens`.

#block(breakable: false)[#code-listing("bench/e2e.py", lines: "69–87")[
#numbered(69)[
```python
def run_one(model, ids, kind):
    cache = make_cache(model, "fp16" if kind == "no_attn" else kind)
    x = mx.array(ids)[None]
    for s in range(0, len(ids), PREFILL_CHUNK):
        logits = model(x[:, s:s + PREFILL_CHUNK], cache=cache)
        mx.eval([c.state for c in cache])
    y = mx.argmax(logits[:, -1, :], -1)
    mx.eval(y)
    mx.reset_peak_memory()
    steps = []
    for _ in range(DECODE_STEPS):
        t0 = time.perf_counter()
        y = mx.argmax(model(y[:, None], cache=cache)[:, -1, :], -1)
        y.item()
        steps.append(time.perf_counter() - t0)
    info = {"kv_cache_bytes": cache_nbytes(cache), "peak_memory_bytes": mx.get_peak_memory()}
    del cache
    mx.clear_cache()
    return statistics.median(steps), info
```
]] <lst:k2m-run-one>]

*Line 70* builds one cache per layer (the *prompt cache*, @sec:k2m-prompt-cache); note that `no_attn` uses our
fp16 cache, so it differs from our `fp16` run only in the attention call. *Lines 72–74* are the prefill, fed to
the model in chunks of `PREFILL_CHUNK = 2048` tokens (*prefill chunking*, again @sec:k2m-prompt-cache). Because
MLX is lazy (Section 0.8.2), nothing would actually run without line 74’s `mx.eval`, which forces each chunk's
cache contents to be computed. *Line 75* takes the logits of the last prompt position and picks the first new
token. *Line 77* resets MLX's *peak memory* counter: `mx.get_peak_memory()` (line 84) returns the largest amount
of memory MLX had allocated at any moment since the reset, so the figure reported covers the weights, the cache
and the decode steps' temporary arrays, but not the prefill's.

*Lines 79–83* are the decode loop. Line 81 is one step of @fig:k2m-block with a single token
(`y[:, None]` has shape $(1, 1)$). Line 82, `y.item()`, copies the chosen token id to Python; that forces the
whole step to finish on the GPU and is exactly what a real chat program must do anyway, because it needs the
token to print it and to check whether it is the end-of-text token. So each timed step is a real, synchronized
decode step. Each run reports the median of its 64 steps; the file keeps the median over the two interleaved
rounds, and tokens/s is $1 \/$ that value.

== 4-bit weights and the quantized matmul <sec:k2m-4bit>

Every box in @fig:k2m-block marked "4-bit matmul" multiplies the vector $h$ by a weight matrix stored in a
compressed format. The model file shows exactly how. Its header (the `safetensors` format begins with a small
JSON table of tensor names, shapes and types) lists for layer 0’s query projection:

#align(center, _tbl(
  (auto, auto, auto),
  align: (left, left, left),
  table.header([*tensor*], [*type*], [*shape*]),
  [`self_attn.q_proj.weight`], [uint32], [$(1536, 192)$],
  [`self_attn.q_proj.scales`], [float16], [$(1536, 24)$],
  [`self_attn.q_proj.biases`], [float16], [$(1536, 24)$],
))

The weight matrix is $1536 times 1536$, yet the stored row has only 192 entries. Each entry is a 32-bit word
holding eight 4-bit codes: $192 times 8 = 1536$ codes per row. The codes are integers $c in {0, dots, 15}$, and
each run of 64 consecutive weights in a row (a *group*; $1536 \/ 64 = 24$ groups per row, hence the 24) has its
own 16-bit scale $s$ and offset $beta$ (MLX calls it a "bias"). The weight is recovered as
$ w approx s dot c + beta. $ <eq:k2m-affine>
For example, with $s = 0.01$ and $beta = -0.08$, code $c = 11$ stands for $0.01 dot 11 - 0.08 = 0.03$, and the 16
codes of the group can only represent the 16 values $-0.08, -0.07, dots, 0.07$. This is the same *group-wise
asymmetric* quantization that Chapter 5 applied to the KV cache, now applied to the weights; MLX's
`quantized_matmul` decodes the codes on the fly inside the matrix multiply, so the full-precision matrix never
exists in memory.

The storage cost per weight is 4 bits for the code plus $(16 + 16) \/ 64 = 0.5$ bit for its share of the group's
scale and offset:
$ 4 + 0.5 = 4.5 "bits" = 0.5625 "bytes per weight". $ <eq:k2m-bpw>

Now the decisive fact. In decode the model processes *one* token, so each of these multiplications is a
matrix–*vector* product $y = W h$: every weight is loaded, multiplied by one element of $h$, added to one element
of $y$, and never used again. That is 2 FLOPs per weight, against 0.5625 bytes per weight, an arithmetic
intensity of $2 \/ 0.5625 approx 3.6$ FLOP/byte. Chapter 2 placed the ridge point of our machine near 38 FLOP/byte
(Section 2.8.4); at 3.6 we are far to its left. *The weight matmuls of a decode step are memory-bound, just like
decode attention.* Their time is set by how many bytes they read, so counting bytes is the right way to predict
the step.

#check[
  Prefill processes $n$ tokens at once, so each weight multiplies an $n$-column matrix instead of one vector.
  What is the intensity of a 4-bit weight matmul in prefill with $n = 2048$, and which side of the ridge is it
  on? _Answer:_ each weight now takes part in $2n$ FLOPs for the same 0.5625 bytes:
  $2 dot 2048 \/ 0.5625 approx 7282$ FLOP/byte, far to the right of the ridge. Prefill is compute-bound and
  decode is memory-bound, with the same weights: the difference is entirely how many tokens share each load.
]

== Counting the bytes of one step <sec:k2m-bytes>

Let us count what one decode step must read from memory, part by part, using @fig:k2m-config and
@eq:k2m-bpw.

*Weights of one block.* The four attention matrices hold
$1536 dot 1536 + 256 dot 1536 + 256 dot 1536 + 1536 dot 1536 = 5 thin 505 thin 024$ weights, and the three MLP matrices
$3 dot 8960 dot 1536 = 41 thin 287 thin 680$. At 0.5625 bytes each:
$ "attention projections:" quad 5 thin 505 thin 024 times 0.5625 = 3 thin 096 thin 576 "B" = 2.95 "MiB", $
$ "MLP:" quad 41 thin 287 thin 680 times 0.5625 = 23 thin 224 thin 320 "B" = 22.15 "MiB". $
(Per matrix group, as in @fig:k2m-block: 1.69 MiB for $W_q, W_k, W_v$ and 1.27 MiB for $W_o$; 14.77 MiB for
$W_"gate", W_"up"$ and 7.38 MiB for $W_"down"$.) Nearly 90% of a block's weight bytes are in the MLP. A whole block reads $26 thin 320 thin 896$ B, and 28 blocks read
$736 thin 985 thin 088$ B.

*Embedding and LM head.* The table has $151936 dot 1536 = 233 thin 373 thin 696$ weights, also stored in 4 bits:
$131 thin 272 thin 704$ B $= 125.19$ MiB. The embedding lookup reads only one row of it (1536 weights, 864 B), but the LM
head multiplies $h$ by the *whole* table, so the table is read once per step.

*Small tensors.* The 57 RMSNorm weight vectors ($2 dot 28 + 1$, each 1536 fp16 numbers) and the $q, k, v$ biases
($28 dot (1536 + 256 + 256)$ fp16 numbers) add $289 thin 792$ B, under 0.04% of the total.

*Total.* Summing,
$ W = 736 thin 985 thin 088 + 131 thin 272 thin 704 + 289 thin 792 = 868 thin 547 thin 584 "B" approx 868.5 "MB". $ <eq:k2m-weights>
(As a cross-check, this is exactly the sum of the tensor sizes listed in the model file's header, and the weight
count, $28 dot 46 thin 792 thin 704 + 233 thin 373 thin 696 approx 1.54 times 10^9$, is the "1.5B" of the model's name.) Every decode
step reads all of $W$ — at any context length.

*The KV cache.* Per token and per layer the cache stores one key and one value vector for each KV head, in fp16
(the activations' dtype in this model):
$ 2 dot H_"kv" dot D dot 2 "B" = 2 dot 2 dot 128 dot 2 = 1024 "B" = 1 "KiB per token per layer", $
and over the 28 layers
$ 2 dot 28 dot 2 dot 128 dot 2 = 28 thin 672 "B" = 28 "KiB per token." $ <eq:k2m-kv-per-token>
Decode attention reads the whole cache once per step, so with $L$ tokens of context it reads $28 thin 672 dot L$
bytes. (The step also *writes* the new token's 28 KiB, which is negligible.)

#figure(
  _tbl(
    (auto, auto, auto, auto),
    align: (right, right, right, right),
    table.header([*$L$*], [*KV bytes read*], [*weights read*], [*KV share of bytes*]),
    [512], [14.0 MiB], [828.3 MiB], [1.7%],
    [2048], [56.0 MiB], [828.3 MiB], [6.3%],
    [8192], [224.0 MiB], [828.3 MiB], [21.3%],
    [16384], [448.0 MiB], [828.3 MiB], [35.1%],
  ),
  caption: [Bytes one decode step must read, from @eq:k2m-weights and @eq:k2m-kv-per-token
  ($868 thin 547 thin 584$ B $= 828.3$ MiB of weights). KV share $= "KV" \/ ("KV" + "weights")$. During the 64 timed
  steps the context grows from $L$ to $L + 64$ tokens, which changes the KV column by at most 12.5% (at
  $L = 512$) and the share by less than a quarter of a percentage point.],
) <fig:k2m-bytes>

The two quantities cross where $28 thin 672 dot L = 868 thin 547 thin 584$, at $L approx 30 thin 293$ tokens. Below that, *the
weights are the larger part of every step's memory traffic*; at 512 tokens they are 98% of it. That is why the
`no_attn` column of @fig:k2m-share-table is flat: it is dominated by $W$, which does not depend on $L$.

#key-idea[
  A decode step reads every weight once and the whole KV cache once. For our model that is 868.5 MB of weights,
  fixed, plus 28 KiB per token of context. Short contexts are weight-bound; attention becomes the larger part of
  the traffic only past about 30 000 tokens. More weight bytes move that crossover
  later; more cache bytes per token (more layers, more KV heads, a larger head dimension) move it earlier.
]

== Predicting the step time, and checking the prediction <sec:k2m-predict>

If the whole step is memory-bound, its time cannot be less than its bytes divided by the bandwidth. With
Chapter 0’s measured read roof of 83.6 GB/s (measured on AC power, like this chapter's data):
$ T_"weights" >= (868 thin 547 thin 584 "B") / (83.6 times 10^9 "B/s") = 10.39 "ms". $
The `no_attn` medians, which read the weights and almost nothing else, are 10.79 to 11.76 ms. So everything that
is not attention runs at an *effective bandwidth* of $868.5 "MB" \/ 11.76 "ms" = 73.8$ GB/s to
$868.5 "MB" \/ 10.79 "ms" = 80.5$ GB/s: 88–96% of the roof. MLX's quantized matmuls, norms and the rest of the
step are close to the hardware limit; there is little to gain there without reading fewer bytes.

Now compare *time* share with *byte* share:

#figure(
  _tbl(
    (auto, auto, auto, auto, auto),
    align: (right, right, right, right, right),
    table.header([*$L$*], [*KV share of bytes*], [*time share (stock)*], [*attention per layer*],
      [*KV read per layer*]),
    [512], [1.7%], [16.9% (9.0–24.4%)], [86 µs], [0.5 MiB],
    [2048], [6.3%], [27.3%], [144 µs], [2 MiB],
    [8192], [21.3%], [35.9%], [217 µs], [8 MiB],
    [16384], [35.1%], [43.8% (40.4–46.9%)], [312 µs], [16 MiB],
  ),
  caption: [Predicted (bytes, @fig:k2m-bytes) versus measured (time, @fig:k2m-share-table) share of decode
  attention, for mlx-lm's stock attention. "Attention per layer" is $(T_"stock" - T_"no_attn") \/ 28$. Ranges
  in parentheses pair the individual `stock` and `no_attn` rounds in the most and least favourable ways; at 2048
  and 8192 tokens that range is narrower than 1.5 percentage points and is omitted.],
) <fig:k2m-predict>

The byte count underpredicts the time at every length: attention's share of the time is larger than its share of
the bytes, by 15.3, 20.9, 14.6 and 8.7 percentage points. The gap narrows at long context — 35.1% of the bytes
against 43.8% of the time at 16384 — but it does not close, so attention is *not* simply a stream of bytes read
as efficiently as the weights. Two effects are visible in the last two columns. At short context, a *fixed cost
per call* dominates. At $L = 512$ each layer's attention reads 0.5 MiB, which at 83.6 GB/s takes
$524 thin 288 "B" \/ 83.6 "GB/s" = 6.3$ µs, but it costs about 86 µs: launching the work, the reductions and merges
that happen once per call whatever the length, too few keys to keep the GPU busy. Chapter 3 found the same thing
for our own kernels in isolation (Section 3.14.5) — at short $L$ decode attention is overhead-bound, not
bandwidth-bound — and here it is paid 28 times per token, once per layer. At long context the bytes dominate, but
they are read more slowly than the weights are: 16 MiB per layer in 312 µs at 16384 tokens is
$16 thin 777 thin 216 "B" \/ 312 "µs" approx 54$ GB/s, against 78 GB/s for the rest of the step at the same
length. #_sec("Results") returns to both effects when it compares our kernels with stock.

#check[
  A hypothetical model has 32 layers, 8 KV heads and $D = 128$, with an fp16 cache. How many bytes of KV cache
  does it store per token, and at what context length would its cache traffic equal 4.0 GB of weights?
  _Answer:_ $2 dot 32 dot 8 dot 128 dot 2 = 131 thin 072$ B $= 128$ KiB per token, 4.6 times our model's 28 KiB.
  The crossover is at $4.0 times 10^9 \/ 131 thin 072 approx 30 thin 518$ tokens.
]

= How mlx-lm runs attention <sec:k2m-mlxlm>

To replace the orange box of @fig:k2m-block we must know exactly how mlx-lm calls it: with which arguments, on
which arrays, laid out how. This section describes mlx-lm 0.32.2, the version installed in the project, as the
docstring of our integration module records it (`src/metal_attention/integration/mlx_lm_patch.py`, lines 3–8)
and as we checked against the installed package. We describe it rather than quote it, because it is not our code;
if you want to follow along, the files are `mlx_lm/models/qwen2.py`, `mlx_lm/models/base.py` and
`mlx_lm/models/cache.py` in your installation.

== Three layers of code <sec:k2m-three-layers>

*The `Attention` module* (in `mlx_lm/models/qwen2.py`) is the attention half of @fig:k2m-block. Given the
normalized input and the layer's cache, it

+ applies the three projections and reshapes the results to mlx-lm's attention layout
  $(B, H, n, D)$ — batch, head, token, head dimension — with $n$ the number of tokens in this call ($n = 1$ in
  decode);
+ applies RoPE to the queries and keys, at positions starting from `cache.offset`, the number of tokens already
  in the cache;
+ calls `cache.update_and_fetch(keys, values)`, which appends the new keys and values to the cache and returns
  arrays holding *all* cached keys and values;
+ calls the helper `scaled_dot_product_attention(queries, keys, values, cache=cache, scale=..., mask=...)`
  with those arrays, where `scale` is $1 \/ sqrt(D)$ and `mask` is the causal mask of Section 2.7.3 (for
  $n = 1$ no mask is needed: every cached key lies in the past);
+ transposes the result back and applies $W_o$.

*The helper* `scaled_dot_product_attention` is defined in `mlx_lm/models/base.py` and *imported by name* into
each model's module, so inside `qwen2.py` it is a module-level global. It does one test: if the cache object has
an attribute named `bits`, it treats the cache as mlx-lm's own quantized cache and calls mlx-lm's quantized
attention; otherwise it calls `mx.fast.scaled_dot_product_attention`. (Keep that `hasattr(cache, "bits")` in mind;
it caused bug \#19, #_sec("Integrating").)

*`mx.fast.scaled_dot_product_attention`* is MLX's built-in fused attention, the "SDPA" we have compared against
since Chapter 2. It accepts any number of query tokens, so the same call serves prefill and decode.

Two consequences shape our design. First, the helper is the narrowest place where *all* attention of the model
passes, and it receives the `cache` object, so it can tell a decode call ($n = 1$) from a prefill call and one
kind of cache from another. Second, it is looked up by name in the model's module *at call time*, so it can be
replaced from outside without editing mlx-lm (@sec:k2m-monkey).

== The prompt cache and prefill chunking <sec:k2m-prompt-cache>

The model's call takes a `cache` argument: a Python list with *one cache object per layer*, 28 here. mlx-lm calls
this list the *prompt cache* (its constructor is `make_prompt_cache`); it carries everything the model remembers
about the conversation, so keeping it is what lets a chat continue without re-reading the history. The model hands
layer $i$ the object `cache[i]`. Nothing else in the model holds state, so *the choice of cache objects is the
only thing we control from outside*: our `make_cache(model, kind)` (#_sec("Integrating")) builds the list from our own classes,
and the code that runs attention can recognize them.

When a prompt is long, mlx-lm does not prefill it in one call. Its generation loop processes the prompt in
pieces of at most 2048 tokens (the default `prefill_step_size` of its `generate_step` function), each piece a
normal call that attends to everything already in the cache and appends its own keys and values. This is
*prefill chunking*. It gives the same result as one big call — causal attention lets each piece see exactly the
tokens before it — but bounds the size of the temporary arrays, which grow with the number of tokens processed
at once. Our benchmark does the same (`PREFILL_CHUNK = 2048`, @lst:k2m-run-one, lines 72–74), so the cache it decodes from
is built as a real chat would build it.

== `KVCache`: a buffer that grows in steps of 256 <sec:k2m-kvcache>

mlx-lm's standard per-layer cache, `KVCache`, keeps three things: a key buffer and a value buffer, each of shape
$(B, H_"kv", "capacity", D)$, and an integer `offset`, the number of tokens actually stored. Its
`update_and_fetch(keys, values)` works like a growable array (Python's `list`, Java's `ArrayList`):

+ If the new tokens do not fit, it grows the buffers by whole chunks of `step = 256` token slots —
  $ceil(n \/ 256)$ chunks for $n$ new tokens: it allocates zero-filled chunks and *concatenates* them to the old
  buffers, which copies the old contents. (If the old buffer is not a whole number of chunks full, it is first
  trimmed to its `offset` valid rows, so the capacity becomes `offset` plus a multiple of 256. In every run of
  this chapter — prefill chunks of 2048 tokens, then one token per step — the capacity stays a multiple of 256.)
+ It writes the new keys and values into rows `offset` to `offset + n - 1` and advances `offset` by $n$.
+ It returns the keys and values of the first `offset` rows — a *slice* `keys[..., :offset, :]` of the buffer
  (or the buffer itself in the special case that it is exactly full).

Growing by a fixed step is a compromise. Reallocating for every token would copy the whole cache at every step;
growing in 256-token chunks copies it once every 256 tokens, which at $L = 16384$ amortizes to
$2 dot 28 thin 672 dot 16384 \/ 256 approx 3.7$ MB per step (read plus write), under 0.3% of the roughly 1.34 GB a step
reads. The price is up to 255 allocated but unused slots.

We can watch this happen in our measurements. `bench/e2e.py` reports `kv_cache_bytes`, the size of the 28 layers'
buffers after the 64 decode steps. Dividing by 28 672 B per token slot (@eq:k2m-kv-per-token):

#figure(
  _tbl(
    (auto, auto, auto, auto, auto),
    align: (right, right, right, right, right),
    table.header([*$L$*], [*tokens stored ($L + 64$)*], [*`kv_cache_bytes`*], [*÷ 28 672 = capacity*],
      [*$= 256 times$*]),
    [512], [576], [22 020 096], [768], [3],
    [2048], [2112], [66 060 288], [2304], [9],
    [8192], [8256], [242 221 056], [8448], [33],
    [16384], [16448], [477 102 080], [16640], [65],
  ),
  caption: [Cache capacity after prefill and 64 decode steps, from `kv_cache_bytes` in `results/e2e.json`
  (rows `stock`; the `fp16` rows are identical, since our fp16 cache keeps mlx-lm's storage). Each capacity is
  the smallest multiple of 256 that holds the tokens stored.],
) <fig:k2m-capacity>

Take $L = 512$ by hand. The prefill appends 512 tokens to an empty cache: two chunks of 256, capacity 512, exactly
full. The first decode token does not fit, so one more chunk is added: capacity 768. The remaining 63 decode
tokens fit (576 ≤ 768). Final size $768 dot 28 thin 672 = 22 thin 020 thin 096$ B, exactly the measured value. At the end of the
run a quarter of the buffer ($(768 - 576) \/ 768$) is empty; at $L = 16384$ only 1.2% is.

== The slice it returns <sec:k2m-slice>

Step 3 above returns a *slice*, and the slice is where our kernels run into trouble. In MLX, as in NumPy, a basic
slice such as `keys[..., :offset, :]` does not copy anything: it is a *view*, a new array object that points into
the same memory as the buffer, with its own shape and its own *strides*. The *stride* of a dimension is how many
elements apart in memory two neighbors along that dimension are. An array is *row-contiguous* (row-major with no
gaps) when the last dimension has stride 1 and each other dimension's stride equals the product of the sizes of
all dimensions after it — that is, when its elements fill one unbroken range of memory in row-major order.

The buffer itself is row-contiguous: with shape $(B, H_"kv", "cap", D)$ its strides are
$(H_"kv" dot "cap" dot D, med "cap" dot D, med D, med 1)$. The view of the first $L$ rows has shape
$(B, H_"kv", L, D)$ but *keeps the buffer's strides*. A row-contiguous array of that shape would need stride
$L dot D$ for the head dimension; the view has $"cap" dot D$. Unless $L = "cap"$ (or there is only one head and
one sequence), the view is *not* row-contiguous: between the last valid row of head 0 and the first row of head 1
sit the $"cap" - L$ unused rows of head 0.

#let _slice-fig = cetz.canvas(length: 1cm, {
  import cetz.draw: *
  let w = 0.82
  let h = 0.56
  // buffer: B = 1, Hkv = 2, cap = 4, D = 2 -> 16 elements, address a = head*8 + row*2 + d
  let cell(x, y, head, row, d, valid, addr) = {
    let col = if head == 0 { _blue } else { _green }
    rect((x, y - h / 2), (x + w, y + h / 2),
      fill: if valid { col.lighten(75%) } else { _grey },
      stroke: 0.4pt + if valid { col } else { _ink.lighten(40%) })
    if valid {
      content((x + w / 2, y + 0.1), text(size: 6pt, fill: col.darken(25%))[h#head r#row])
      content((x + w / 2, y - 0.14), text(size: 6pt, fill: _ink)[d#d])
    } else {
      content((x + w / 2, y), text(size: 6pt, fill: _ink)[unused])
    }
    if addr != none {
      content((x + w / 2, y - h / 2 - 0.2), text(size: 6pt, fill: _ink)[#addr])
    }
  }
  content((-0.2, 0), anchor: "east", text(size: 7pt, weight: "bold")[buffer])
  for a in range(16) {
    let head = calc.quo(a, 8)
    let row = calc.quo(calc.rem(a, 8), 2)
    cell(a * w, 0, head, row, calc.rem(a, 2), row < 3, a)
  }
  content((-0.2, -h / 2 - 0.2), anchor: "east", text(size: 6pt, fill: _ink)[address])
  // braces for heads
  for hd in range(2) {
    let x0 = hd * 8 * w
    line((x0 + 0.04, h / 2 + 0.12), (x0 + 8 * w - 0.04, h / 2 + 0.12), stroke: 0.6pt + _ink)
    content((x0 + 4 * w, h / 2 + 0.33), text(size: 6.3pt)[head #hd: rows 0–3 (cap = 4)])
  }
  // the view: the same addresses, unused slots left out
  let y2 = -1.5
  content((-0.2, y2), anchor: "east", text(size: 7pt, weight: "bold")[view])
  for a in range(16) {
    let head = calc.quo(a, 8)
    let row = calc.quo(calc.rem(a, 8), 2)
    if row < 3 {
      line((a * w + w / 2, -h / 2 - 0.34), (a * w + w / 2, y2 + h / 2 + 0.03), stroke: 0.35pt + _ink.lighten(30%),
        mark: (end: ">", fill: _ink, scale: 0.4))
      cell(a * w, y2, head, row, calc.rem(a, 2), true, none)
    }
  }
  content((8 * w, y2 - h / 2 - 0.25), text(size: 6.5pt)[`keys[..., :3, :]`: shape $(1, 2, 3, 2)$, strides
    $(16, 8, 2, 1)$; elements at addresses 0–5 and 8–13, with a gap at 6–7])
  // a row-contiguous copy
  let y3 = -2.85
  content((-0.2, y3), anchor: "east", text(size: 7pt, weight: "bold")[copy])
  for i in range(12) {
    let head = calc.quo(i, 6)
    let row = calc.quo(calc.rem(i, 6), 2)
    cell(i * w, y3, head, row, calc.rem(i, 2), true, i)
  }
  content((12 * w + 0.15, y3), anchor: "west", text(size: 6.3pt)[row-contiguous: \ strides $(12, 6, 2, 1)$])
})

#figure(
  _slice-fig,
  caption: [A toy KV buffer with $B = 1$, $H_"kv" = 2$, capacity 4 and $D = 2$, holding $L = 3$ tokens.
  Top: the buffer in memory (16 elements, with their addresses; "h1 r2 / d0" is head 1, row 2, element 0).
  Middle: the view that `update_and_fetch` returns selects 12 of them, in two separate runs, at their buffer
  addresses. Bottom: the row-contiguous copy that MLX makes before running a custom kernel that requires one, with
  its own addresses 0–11.],
) <fig:k2m-slice>

Work through @fig:k2m-slice by hand. Element $(h, r, d)$ of the buffer lives at address
$h dot 8 + r dot 2 + d$ (strides 8, 2, 1 for the last three dimensions). The view has the same strides, so its
element $(1, 0, 0)$ — head 1, row 0 — is at address 8. A row-contiguous array of the view's shape $(1, 2, 3, 2)$
would put that element at $1 dot 6 = 6$. A kernel that computes addresses the row-contiguous way would read
address 6 — an unused slot of head 0 — and believe it to be head 1’s first key.

== Why the slice would be copied for our kernels <sec:k2m-copy>

Our kernels compute addresses exactly the row-contiguous way. Chapter 3’s version 1 found the start of its KV
head as `(b * Hkv + kvh) * L * D` (Section 3.7.1): it *assumes* that consecutive heads are $L dot D$ elements
apart. MLX knows that custom kernels make such assumptions. Its `mx.fast.metal_kernel` takes an argument
`ensure_row_contiguous`, whose default is `True` (MLX 0.32.4), and with it set, MLX copies every input that is
not row-contiguous into a fresh row-contiguous array before the kernel runs. Our kernel loader uses the default:

#code-listing("src/metal_attention/ops/attention.py", lines: "16–20")[
#numbered(16)[
```python
def _kernel(name: str, inputs: list[str], outputs: list[str]):
    header, body = load_kernel_source(name)
    return mx.fast.metal_kernel(
        name=name, input_names=inputs, output_names=outputs, source=body, header=header
    )
```
]]

So handing our kernels the slice that mlx-lm passes to the helper would be *correct* — MLX would make the copy at
the bottom of @fig:k2m-slice, and the kernel would read the right numbers — but it would be *slow*, and in a way
that grows with the context. Every step, every layer, the copy reads the $L$ valid rows and writes them again;
then the kernel reads the copy. For the whole model that is $2 dot 28 thin 672 dot L$ extra bytes per step, on top of
the $28 thin 672 dot L$ the attention itself needs: *three times* the cache traffic. At $L = 16384$:
$ 2 dot 28 thin 672 dot 16384 = 939 thin 524 thin 096 "B" approx 940 "MB of copying per step," $
more than all the weights of the model (868.5 MB). At the 83.6 GB/s roof that is at least 11.2 ms per step —
more than half of the entire measured stock step of 19.9 ms. At $L = 512$ the copy is 29.4 MB, about 0.35 ms per
step. We never built this slow path, so these are estimates by arithmetic, not measurements; but the arithmetic is
enough to rule it out.

#pitfall[
  In array libraries a slice is usually free, so it is easy to forget that it is a *view* with gaps. The cost
  appears later and somewhere else: when the view reaches code that needs contiguous memory — a custom kernel, a
  foreign library, a file write — and is silently copied. When a kernel that was fast in isolation is slow inside
  a program, check whether its inputs arrive as views.
]

There are two ways out. One is to tell MLX not to copy (`ensure_row_contiguous=False`) and teach the kernel to
use the view's strides. The other is to stop asking for the view: hand the kernel the *whole buffer*, which is
row-contiguous, plus the number of valid rows. We chose the second; it needs one extra integer and one changed
line per kernel.

== The fix: `cap` and `length` <sec:k2m-cap>

The kernels learn to distinguish two lengths. `cap` is the buffer's capacity, the third dimension of the array
they are given, which fixes where each head starts; `L` is the number of valid rows, which fixes how far they
read. Here is version 1 after the change:

#code-listing("src/metal_attention/kernels/decode_online.metal", lines: "38–53")[
#numbered(38)[
```cpp
uint kv_base = (b * Hkv + kvh) * uint(cap) * D + lane * E;
float m = -INFINITY, z = 0.0f, acc[E];
for (int e = 0; e < E; ++e) acc[e] = 0.0f;

for (uint l = sg; l < uint(L); l += n_sg) {
    uint off = kv_base + l * D;
    float part = 0.0f;
    for (int e = 0; e < E; ++e) part += qv[e] * float(k[off + e]);
    float s = simd_sum(part);              // full dot product, in every lane
    float m_new = metal::max(m, s);
    float c = rescale(m, m_new);
    float p = metal::exp(s - m_new);
    z = z * c + p;
    for (int e = 0; e < E; ++e) acc[e] = acc[e] * c + p * float(v[off + e]);
    m = m_new;
}
```
]]

The only difference from the kernel of Section 3.7 is line 38: where it used to multiply by `uint(L)`, it now
multiplies by `uint(cap)`. The head's rows start `cap * D` elements apart, the buffer's real stride; the loop on
line 42 still stops at `L`, so rows $L$ to $"cap" - 1$ — zeros, or stale data, it does not matter — are never
read. Check it on @fig:k2m-slice: with $"cap" = 4$, $D = 2$, head 1 starts at $1 dot 4 dot 2 = 8$, the right
address. When the buffer is exactly full, $"cap" = L$ and the kernel is the old one. Version 6
(`decode_split_gqa_tg.metal`) got the same one-line change on its line 60 (`bkv * uint(cap) * D`); its splits
were already bounded by `L` (line 45, `l_end = metal::min(uint(L), l_begin + uint(chunk))`). Both kernels take
`cap` as one more integer input.

The Python wrapper exposes the change as an optional `length` argument:

#code-listing("src/metal_attention/ops/attention.py", lines: "88–104")[
#numbered(88)[
```python
def decode_attention(q: mx.array, k: mx.array, v: mx.array, scale: float | None = None,
                     variant: str = "auto", threadgroup: int = 256,
                     n_splits: int | None = None, length: int | None = None) -> mx.array:
    """Decode attention with the chosen kernel variant (see DECODE_VARIANTS, or "auto").

    ``length``: attend only to the first ``length`` rows of k/v, which may be a
    larger preallocated buffer (B, Hkv, capacity, D). Supported by "online",
    "split_gqa_tg", "split_gqa_tg_vec" and "auto"; avoids slicing (= copying)
    the cache on every decode step (Ch. 7).
    """
    cap = k.shape[2]
    L_valid = cap if length is None else length
    assert 1 <= L_valid <= cap
    if variant == "auto":
        variant = "online" if L_valid <= AUTO_SINGLE_KERNEL_MAX_L else "split_gqa_tg_vec"
    if L_valid != cap and variant not in ("online", "split_gqa_tg", "split_gqa_tg_vec"):
        k, v, cap = k[:, :, :L_valid], v[:, :, :L_valid], L_valid   # other variants: slice (copies)
```
]]

*Lines 98–100*: the capacity is read from the array itself, the valid length defaults to all of it, so every
earlier caller — which passed exactly-sized arrays and no `length` — gets the old behavior unchanged. *Line 102*:
`auto` now decides on the *valid* length, not the buffer size, so a nearly empty large buffer still gets the
single-kernel version 1. In our benchmark that means version 1 for the $L = 512$ runs (576 or fewer tokens) and
version 6 for the others, whose decode steps all have more than 2048 valid tokens. *Lines 103–104* are the honest
fallback: the older experimental variants (version 0 and versions 2–4) were not given a `cap` input, so for them
the wrapper slices — and that slice is copied, as the comment says. The model never uses them.

The patched helper (#_sec("Integrating")) calls this function with `cache.keys` and `cache.values` — the whole buffers that
`KVCache` keeps, not the slice that `update_and_fetch` returned — and `length=cache.offset`. The slice that
mlx-lm computes for the helper is still created, but no one reads it on the decode path, and since a view costs
nothing until something reads it, nothing is copied.

#check[
  Our cache holds $L = 1000$ tokens in a buffer of capacity 1024, with $H_"kv" = 2$ and $D = 128$. At which
  element offset does head 1’s key row 0 start in the buffer, and at which offset would a kernel without `cap`
  look for it? How many bytes per layer would the row-contiguous copy move? _Answer:_ at $1 dot 1024 dot 128 =
  131 thin 072$; the old kernel would look at $1 dot 1000 dot 128 = 128 thin 000$, which is head 0’s unused row 1000. The
  copy reads the 1000 valid rows of K and V, $1000 dot 1024 = 1 thin 024 thin 000$ B per layer (1 KiB per token for
  K and V together), and writes them again, so it moves about 2 MB per layer per step (57 MB for the 28 layers).
]

== Monkey-patching, in one paragraph <sec:k2m-monkey>

We now know *what* to give our kernel (the whole buffer and its offset) and *where* to intercept (the helper).
The remaining question is how to make mlx-lm call our code without editing mlx-lm. Python looks up a module-level
name such as `scaled_dot_product_attention` in the module's namespace *each time* the function runs, and that
namespace is an ordinary, writable dictionary. So if, after importing `mlx_lm.models.qwen2`, we assign a new
function to the attribute `mlx_lm.models.qwen2.scaled_dot_product_attention`, every `Attention` module of every
Qwen2 model from then on calls ours. Replacing a function or attribute of someone else's module at run time like
this is called *monkey-patching*. It is powerful and fragile in equal measure: it needs no fork of the library,
but it depends on details the library never promised to keep — the helper's name, its signature, the fact that
it is imported by name rather than called through `base.` — so it must be pinned to a library version
(mlx-lm 0.32.2 here), undone cleanly, and tested. #_sec("Integrating") shows our patch: what the replacement
helper does, how it tells decode from prefill and our caches from mlx-lm's, and the bug its first version had.

= Amdahl's law <sec:e2e3-amdahl>

Before we plug our kernels in, one piece of mathematics tells us what we may hope for. Suppose you could make the
attention kernel twice as fast. How much faster would the *model* be? The question sounds like it needs a new
experiment. It does not: it needs one measurement, the fraction of the step spent in attention, which
@fig:k2m-share-table already gave us, and a three-line derivation that Gene Amdahl made famous in 1967.
#_sec("Results") applies it to our measured numbers.

== The derivation <sec:e2e3-amdahl-derive>

Split the time of one decode step into the part we improve and the part we leave alone:
$
  T = T_"rest" + T_"attn".
$
Define the *attention share* $f = T_"attn" \/ T$, the fraction of the step spent in the part we improve, so that
$T_"attn" = f T$ and $T_"rest" = (1 - f) T$. Now speed up the attention part by a factor $s$ (it takes
$T_"attn" \/ s$) and leave the rest unchanged. The new step time is
$
  T' = (1 - f) T + (f T) / s.
$
The *end-to-end speedup* is the old time over the new time; $T$ cancels:
$
  S(f, s) = T / T' = 1 / ((1 - f) + f \/ s).
$ <eq:e2e3-amdahl>
This is *Amdahl's law*. Two consequences follow immediately.

*The ceiling.* However fast the improved part becomes, $f \/ s -> 0$ as $s -> infinity$, so
$
  S < 1 / (1 - f).
$ <eq:e2e3-ceiling>
The part you did not touch bounds the speedup. If attention is 10% of the step, no attention kernel, however
brilliant, can make the step more than $1 \/ 0.9 = 1.11$ times faster.

*The inverse question.* To reach a target end-to-end speedup $S$, solve @eq:e2e3-amdahl for $s$:
$
  1 / S = (1 - f) + f / s quad ==> quad s = f / (1 \/ S - (1 - f)),
$ <eq:e2e3-inverse>
which has a positive solution only when $1 \/ S > 1 - f$, i.e. when $S < 1 \/ (1 - f)$ — the ceiling again.

The law generalizes to any number of parts: if part $i$ takes the fraction $f_i$ of the time (with
$sum_i f_i = 1$) and is sped up by $s_i$ (with $s_i = 1$ for untouched parts), then $S = 1 \/ sum_i (f_i \/ s_i)$.
Nothing in the derivation is specific to computers; it is the arithmetic of a sum.
