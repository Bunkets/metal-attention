// part3.typ — Chapter 2, third part: the naive decode kernel line by line, its wrapper, testing, results
// (three figures, hot vs cold GPU), bugs & lessons, summary, exercises, glossary, further reading, and the
// appendix with full solutions.
// Every number below comes from results/decode_naive.json (measured on the working tree that became commit
// 7abc061), results/bandwidth.json summary.peak_read_gbps (83.6 GB/s), results/compute.json
// summary.matmul_best_tflops_fp16 (3.16 TFLOP/s), or is arithmetic on those numbers shown in the text. The
// hot-vs-cold numbers: results/gpu_clock.json (bench/gpu_clock.py); first-run anomaly quoted from PROGRESS.md bug #9.
// Listings: `git show 7abc061:<path>`, line ranges stated in each caption.
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
#import "@preview/cetz:0.4.2"

// Keep short callouts on one page (a callout split after its title reads badly).
#let key-idea(body) = block(breakable: false, width: 100%, _key-idea(body))
#let pitfall(body) = block(breakable: false, width: 100%, _pitfall(body))
#let check(body) = block(breakable: false, width: 100%, _check(body))

// A compact "bug report" block: symptom -> diagnosis -> fix -> lesson (same layout as Chapters 0 and 1).
#let bug(title, symptom, diagnosis, fix, lesson) = block(
  width: 100%,
  breakable: false,
  above: 1.1em,
  below: 0.9em,
  [
    #set par(justify: false)
    #text(font: sans-font, weight: "bold", size: 9.5pt)[#title]
    #v(-2pt)
    #grid(
      columns: (5.6em, 1fr),
      column-gutter: 8pt,
      row-gutter: 6pt,
      text(font: sans-font, size: 8pt, weight: "bold", fill: warn)[SYMPTOM], symptom,
      text(font: sans-font, size: 8pt, weight: "bold", fill: ink-2)[DIAGNOSIS], diagnosis,
      text(font: sans-font, size: 8pt, weight: "bold", fill: accent)[FIX], fix,
      text(font: sans-font, size: 8pt, weight: "bold", fill: ok)[LESSON], lesson,
    )
  ],
)

// Simple table style shared by the tables in this part.
#let _tbl(cols, align: auto, ..cells) = table(
  columns: cols,
  align: align,
  stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
  inset: (x: 6pt, y: 4pt),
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

= A first decode kernel <sec:dn-kernel>

We now have everything needed to write attention for the GPU. #_sec("Generating text") showed that during
*decode* each new token contributes exactly one query vector per query head, and that this query must be
compared against all $L$ keys of the *KV cache* and must average all $L$ values. #_sec("Why decode") showed that
this is a memory-bound job: for every query head we do $4 L D$ floating-point operations but must read $4 L D$
bytes of fp16 key and value data per *KV* head, so the whole computation is limited by how fast we can stream the
cache from DRAM. And #_sec("The reference") gave us a float64 NumPy implementation that defines the right
answer.

This section builds the simplest kernel that computes that answer on the GPU, `decode_naive.metal`. The word
"naive" is a promise, not an apology: the kernel is *correct* as far as testing can show (@sec:dn-testing checks
it against the reference in 90 cases: 30 shapes in three dtypes) and deliberately *unoptimized*. It reuses only tools from Chapter 1 — one threadgroup per
independent problem, a strided loop, `threadgroup_reduce`, and the max-subtracted softmax — so that every line is
familiar. Its slowness, which @sec:dn-results measures and dissects, is the specification for Chapter 3.

== The problem the kernel solves

Recall the decode computation in the shapes of our code. In the kernel we write $ell$ for the key index ($j$
earlier), "kvh" for the KV head $h_"kv"$, and $lambda$ for the scale, matching the names in the code. The query is
`q` of shape $(B, H_q, D)$; the cache is `k` and `v`, each of shape $(B, H_"kv", L, D)$, stored row-major
(@sec:ch2-kv-cache). For every batch
index $b$ and query head $h$, with $"kvh" = floor(h \/ G)$ the KV head it shares under grouped-query attention
($G = H_q \/ H_"kv"$ is the group size),

$ s_ell = lambda dot sum_(d=0)^(D-1) q[b, h, d] dot k[b, "kvh", ell, d], quad ell = 0, dots, L - 1, $ <eq:dn-scores>

$ m = max_ell s_ell, quad Z = sum_(ell=0)^(L-1) e^(s_ell - m), quad
  "out"[b, h, d] = 1 / Z sum_(ell=0)^(L-1) e^(s_ell - m) dot v[b, "kvh", ell, d], $ <eq:dn-out>

where $lambda$ is the scale, $1 \/ sqrt(D)$ by default. @eq:dn-out is the stable softmax of Chapter 1
(Section 1.12.3) followed by a weighted average of value rows; subtracting $m$ changes nothing mathematically and
keeps every exponent $<= 0$.

The $B dot H_q$ pairs $(b, h)$ are completely independent of each other, and each one is a small "reduce
$L$ things, then reduce $L$ things again" problem — exactly the shape of the softmax rows of Chapter 1. So we
make the same choice the threadgroup-per-row softmax made: *one threadgroup per $(b, h)$ pair*. The comment at
the top of the file says so, and lists the kernel's known weaknesses up front (@lst:dn-header).

#code-listing("src/metal_attention/kernels/decode_naive.metal", lines: "1–29")[
#numbered(1)[#show raw.where(block: true): set text(size: 7pt)
```cpp
// decode_naive.metal — a straightforward decode-attention kernel.
//
// Decode = ONE new query token per sequence attends to the whole KV cache:
//   out[b, h, :] = sum_l p_l * V[b, kvh, l, :],
//   p = softmax_l( scale * q[b, h, :] · K[b, kvh, l, :] ),   kvh = h / (Hq / Hkv)
//
// One threadgroup computes one (batch, query-head) pair in three phases:
//   1. scores:  thread t computes the full D-long dot product for keys
//               l = t, t + T, t + 2T, ... and writes it to a scratch buffer
//               in DEVICE memory (it may be longer than threadgroup memory).
//   2. softmax: max and sum over the L scores (threadgroup reductions).
//   3. output:  thread d (< D) walks all L values accumulating p_l * V[l, d].
//
// This is correct and simple, and deliberately NOT optimized. Chapter 2
// explains why it is slow:
//   * phase 1 is uncoalesced: adjacent threads read keys D elements apart;
//   * the scores make a round trip through device memory;
//   * only B * Hq threadgroups exist (32 for one 32-head sequence), far too
//     few to keep a 10-core GPU's memory system busy at long L;
//   * phase 3 uses only D of the threadgroup's threads.
//
// Template: T (q/k/v dtype), D (head dim), GROUP (Hq / Hkv).
// Inputs:  q (B, Hq, D), k (B, Hkv, L, D), v (B, Hkv, L, D), Hq (int), L (int), scale (float)
// Outputs: out (B, Hq, D) of T;  scores (B, Hq, L) float32 scratch.

// @@header
// @@include reduce_common

// @@body
```]
] <lst:dn-header>

*Lines 7–12* name the three phases, which @fig:dn-phases draws. *Lines 26–29* are the loader markers of
Chapter 1 (Section 1.4.1): the header pulls in `reduce_common.metal`, whose `threadgroup_reduce` (Section 1.9)
we use twice, and everything after `// @@body` becomes the body of the kernel function that MLX generates.
*Lines 22–24* document the interface; we will meet each name again in the wrapper (@sec:dn-wrapper). Note the
second output, `scores`: it is not part of the answer. It is *scratch* space — temporary memory the kernel needs
while it runs — and line 10 says why it lives in device memory: one score per key, $L$ of them, can be far more
than a threadgroup's small on-chip threadgroup memory can be relied on to hold. (At $L = 32768$ it is
$32768 times 4 "B" = 128$ KiB per query head.)

#figure(
  kind: image,
  placement: top,
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let small(s, body) = text(size: s, font: sans-font, body)
    // phase boxes
    let ph(x0, x1, title, body) = {
      rect((x0, 2.2), (x1, 4.6), fill: accent-soft, stroke: 0.6pt + accent, radius: 2pt)
      content(((x0 + x1) / 2, 4.32), small(7.5pt, strong(title)))
      content(((x0 + x1) / 2, 3.45), box(width: (x1 - x0 - 0.2) * 1cm,
        { set par(justify: false); align(center, text(size: 6.6pt, body)) }))
    }
    let red(x0, x1, title, sub) = {
      rect((x0, 3.0), (x1, 3.8), fill: rgb("#f3f2ee"), stroke: 0.5pt + ink-2, radius: 2pt)
      content(((x0 + x1) / 2, 3.53), small(6pt, strong(title)))
      content(((x0 + x1) / 2, 3.22), small(5.6pt, text(fill: ink-2, sub)))
    }
    // activity bar inside a phase box: fraction `f` busy
    let bar(x0, x1, f, label-busy, label-idle) = {
      let w = x1 - x0 - 0.3
      rect((x0 + 0.15, 2.35), (x0 + 0.15 + w * f, 2.62), fill: accent, stroke: none)
      content((x0 + 0.15 + w * f / 2, 2.485), small(5.6pt, text(fill: white, label-busy)))
      if f < 1 {
        rect((x0 + 0.15 + w * f, 2.35), (x1 - 0.15, 2.62), fill: rgb("#d4d3ce"), stroke: none)
        content((x0 + 0.15 + w * (1 + f) / 2, 2.485), small(5.6pt, label-idle))
      }
    }
    ph(0, 3.4, [Phase 1 · scores],
      [thread $t$: keys #box[$ell = t, t + T, dots$]; #box[$s_ell = lambda thin q dot k_ell$]
       ($D$-long dot product); writes $s_ell$, keeps a local max])
    bar(0, 3.4, 1, [all $T$ threads], [])
    red(3.65, 4.75, [max → $m$], [reduce])
    ph(5.0, 8.0, [Phase 2 · denominator],
      [every thread re-reads *its own* $s_ell$; local $sum e^(s_ell - m)$])
    bar(5.0, 8.0, 1, [all $T$ threads], [])
    red(8.25, 9.35, [sum → $Z$], [reduce])
    // barrier
    line((9.65, 2.0), (9.65, 4.9), stroke: (paint: warn, thickness: 1pt, dash: "dashed"))
    content((9.65, 4.95), anchor: "south", small(7pt, text(fill: warn)[`threadgroup_barrier(mem_device)`]))
    ph(9.95, 14.6, [Phase 3 · output],
      [only threads $d < D$: thread $d$ walks *all* $L$ keys,
       #box[$"acc" = sum_ell e^(s_ell - m) v_(ell, d)$] (recomputing each #box[$e^(s_ell - m)$]);
       #box[$"out"_d = "acc" slash Z$]])
    bar(9.95, 14.6, 0.5, [threads $0..D-1$ busy], [idle])
    // arrows between phases
    let harrow(a, b) = line((a, 3.4), (b, 3.4), stroke: 0.6pt + ink-2, mark: (end: ">", size: 0.15))
    harrow(3.4, 3.65)
    harrow(4.75, 5.0)
    harrow(8.0, 8.25)
    harrow(9.35, 9.95)
    // memory row
    let mem(x0, x1, name, sub) = {
      rect((x0, 0), (x1, 0.85), fill: rgb("#f7f7f5"), stroke: 0.5pt + ink-2)
      content(((x0 + x1) / 2, 0.58), small(6.8pt, strong(name)))
      content(((x0 + x1) / 2, 0.25), small(5.8pt, sub))
    }
    mem(0, 1.4, [`q`], [$(B, H_q, D)$])
    mem(1.7, 3.4, [`k`], [$(B, H_"kv", L, D)$])
    mem(4.4, 8.8, [`scores` (scratch)], [$(B, H_q, L)$ float32, device memory])
    mem(10.4, 12.0, [`v`], [$(B, H_"kv", L, D)$])
    mem(12.9, 14.6, [`out`], [$(B, H_q, D)$])
    content((7.3, -0.3), small(6pt, text(fill: ink-2)[device memory (DRAM)]))
    let varrow(a, b, lbl: none) = {
      line(a, b, stroke: 0.6pt + ink-2, mark: (end: ">", size: 0.15))
    }
    varrow((0.7, 0.85), (0.7, 2.2))
    varrow((2.55, 0.85), (2.55, 2.2))
    varrow((3.1, 2.2), (5.0, 0.85))
    content((4.45, 1.75), small(5.8pt)[write $s_ell$])
    varrow((6.5, 0.85), (6.5, 2.2))
    content((6.95, 1.5), small(5.8pt)[read own])
    varrow((8.3, 0.85), (10.4, 2.2))
    content((8.75, 1.75), small(5.8pt)[read all $L$])
    varrow((11.2, 0.85), (11.2, 2.2))
    varrow((13.75, 2.2), (13.75, 0.85))
  }),
  caption: [The three phases of `decode_naive.metal` for *one* threadgroup, i.e. one $(b, h)$ pair, with
    $T = 256$ threads per threadgroup (the wrapper's default) and $D = 128$. Blue bars show which threads
    work in each phase: all of them in phases 1–2, only the first $D$ in phase 3. The two grey "reduce" boxes are
    calls to `threadgroup_reduce`. Arrows show device-memory
    traffic: the scores make a round trip through DRAM-backed scratch, and the `mem_device` barrier is what makes
    phase 1's writes by *other* threads safe to read in phase 3.],
) <fig:dn-phases>

== Setup: who am I, and where is my data? <sec:dn-setup>

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_naive.metal", lines: "30–43")[
#numbered(30)[
```cpp
uint bh = threadgroup_position_in_grid.x;        // = b * Hq + h
uint t = thread_position_in_threadgroup.x;
uint T_ = threads_per_threadgroup.x;
// Recover b, h, and the KV head this query head shares (GQA).
uint n_heads_q = uint(Hq);
uint b = bh / n_heads_q;
uint h = bh % n_heads_q;
uint kvh = h / uint(GROUP);
uint n_heads_kv = n_heads_q / uint(GROUP);

uint q_off = bh * uint(D);
uint kv_off = (b * n_heads_kv + kvh) * uint(L) * uint(D);
uint s_off = bh * uint(L);
threadgroup float buf[32];
```]
] <lst:dn-setup>]

*Line 30.* The grid is one-dimensional and holds exactly $B dot H_q$ threadgroups (the wrapper arranges this), so
the threadgroup's index *is* the flattened pair $"bh" = b dot H_q + h$. *Lines 31–32* are the thread's index
inside its threadgroup and the threadgroup size; the latter is called `T_` because `T` is already taken by the
dtype template parameter. MLX adds the corresponding `[[...]]` attributes to the generated signature only because
the body uses these names (Chapter 1, Section 1.4.3).

*Lines 34–38* undo the flattening: integer division and remainder by $H_q$ give $b$ and $h$, and *line 37* is
the GQA index map of #_sec("Many heads"): $"kvh" = floor(h \/ G)$, with the group size $G$ = `GROUP` a
compile-time constant. With the Llama-3-8B shape ($H_q = 32$, $H_"kv" = 8$, $G = 4$), threadgroups 0–3 all read
KV head 0, threadgroups 4–7 read KV head 1, and so on.

*Lines 40–42* turn indices into element offsets in the row-major buffers. The query row of pair `bh` starts at
`bh * D` because `q` is $(B, H_q, D)$ and $b dot H_q + h = "bh"$. The KV slice of $(b, "kvh")$ starts at
$(b dot H_"kv" + "kvh") dot L dot D$: skip $b$ whole batches of $H_"kv"$ heads, then `kvh` heads, each an
$L times D$ matrix. The pair's row of scores starts at `bh * L`. All offsets are 32-bit `uint`s, so every
tensor must have fewer than $2^32$ elements; our largest, `k` at Llama-3-8B shape with $L = 32768$, has
$8 dot 32768 dot 128 = "33,554,432" = 2^25$.

*Line 43* reserves the 32 floats of threadgroup memory that `threadgroup_reduce` needs for its per-SIMD-group
partial results (one slot per SIMD-group; a 1024-thread threadgroup has 32 of them).

#check[
  With $B = 1$, $H_q = 12$, $H_"kv" = 2$ (the Qwen2.5-1.5B shape, $G = 6$), which threadgroups share KV head 1?
  What is `kv_off` for them when $L = 512$ and $D = 128$?
  #text(size: 8.5pt, fill: ink-2)[(Answer: threadgroups 6–11, since $floor(h \/ 6) = 1$ for $h = 6, dots, 11$;
  `kv_off` $= (0 dot 2 + 1) dot 512 dot 128 = "65,536"$ elements.)]
]

== Phase 1: scores, one whole key per thread <sec:dn-phase1>

#code-listing("src/metal_attention/kernels/decode_naive.metal", lines: "45–57")[
#numbered(45)[#show raw.where(block: true): set text(size: 7pt)
```cpp
// Phase 1: scores. Each thread owns whole keys (strided over l).
float local_max = -INFINITY;
for (uint l = t; l < uint(L); l += T_) {
    float dot = 0.0f;
    for (uint d = 0; d < uint(D); ++d) {
        dot += float(q[q_off + d]) * float(k[kv_off + l * uint(D) + d]);
    }
    dot *= scale;
    scores[s_off + l] = dot;
    local_max = metal::max(local_max, dot);
}
float m = threadgroup_reduce<OP_MAX>(local_max, buf, t, thread_index_in_simdgroup,
                                     simdgroup_index_in_threadgroup, simdgroups_per_threadgroup);
```]
] <lst:dn-phase1>

*Line 47* is the strided loop of Chapter 1: thread $t$ handles keys $ell = t, t + T, t + 2T, dots$ while
$ell < L$. With $T = 256$ and $L = 600$, thread 5 handles keys 5, 261 and 517; thread 250 handles 250
and 506. A thread whose first $ell$ is already $>= L$ (possible when $L < T$, e.g. the tests' $L = 1$ and
$L = 7$) never enters the loop and keeps `local_max` $= -infinity$, the identity of `max` — so it cannot
disturb the reduction.

*Lines 48–51* compute one full $D$-long dot product (@eq:dn-scores) for key $ell$. Each operand is converted to
`float` before multiplying, so the accumulation happens in float32 even for fp16 or bf16 data — the
"precision lives in float32 inside" rule of Chapter 1 (Section 1.12.5). *Line 52* applies the scale $lambda$,
*line 53* stores the score in the scratch buffer, and *line 54* updates the thread's running maximum. *Line 56*
combines the per-thread maxima into the row maximum $m$, returned to *every* thread — the same helper and the same
call shape as Chapter 1's softmax.

*The access pattern.* The loop at line 47 looks just like the coalesced strided loops of Chapter 1, but it is
not, because the stride is in units of *keys*, and a key is $D$ elements long. Think about one load instruction at
line 50, executed by the 32 lanes of a SIMD-group in lockstep. In the first iteration of the outer loop, lane $t$
holds $ell = t$, and all lanes are at the same $d$ (the inner loop has the same trip count $D$ for everyone). So
lane $t$ reads element

$ "kv_off" + t dot D + d, $

and adjacent lanes are $D$ elements — $2D$ bytes in fp16 — apart:

#align(center, _tbl(
  (auto, auto, auto, auto),
  align: (left, right, right, right),
  table.header([*head dim*], [*bytes between lanes*], [*span of one load (32 lanes)*], [*useful bytes*]),
  [$D = 64$], [$2 dot 64 = 128$ B], [$32 dot 128 = 4096$ B], [$32 dot 2 = 64$ B],
  [$D = 128$], [$2 dot 128 = 256$ B], [$32 dot 256 = 8192$ B], [$32 dot 2 = 64$ B],
))

A coalesced load (Chapter 0, Section 0.6.4) would have the 32 lanes read 64 *contiguous* bytes. Here one load
instruction asks for 32 scattered 2-byte pieces spread over 4–8 KiB, each in a different 128–256-byte region,
instead of one contiguous 64-byte run; how many memory transactions that becomes on the M2 we have not
measured. Panel (a) of @fig:dn-access draws this. Two things soften the blow, and it is worth being
precise about them. First, over the inner loop each lane walks *its own* key contiguously ($d = 0, 1, dots$), so
if the chunks fetched for $d = 0$ survive in a cache until $d = 1, 2, dots$ use them, little DRAM traffic is
wasted. Second, `q[q_off + d]` is the same address for every lane — a *broadcast*, which is cheap. Whether the
key chunks really survive on the M2 is something we have not measured; what is certain is that each load
instruction asks for 32 scattered pieces where a better kernel would ask for one contiguous run.

#figure(
  kind: image,
  placement: auto,
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let small(s, body) = text(size: s, font: sans-font, body)
    let w = 0.42
    let strip(y, hl, hl-fill) = {
      for i in range(32) {
        let f = if hl.contains(i) { hl-fill } else if calc.rem(calc.div-euclid(i, 8), 2) == 0 {
          rgb("#f7f7f5") } else { rgb("#ecebe6") }
        rect((i * w, y), ((i + 1) * w, y + 0.42), fill: f, stroke: 0.3pt + rule-c)
        content((i * w + w / 2, y + 0.21), small(5pt, text(fill: if hl.contains(i) { white } else { ink-2 },
          str(calc.rem(i, 8)))))
      }
      for r in range(4) {
        line((r * 8 * w, y - 0.08), (r * 8 * w, y + 0.5), stroke: 1pt + ink-2)
        content((r * 8 * w + 4 * w, y - 0.28), small(6pt)[row $ell = #r$])
      }
      line((32 * w, y - 0.08), (32 * w, y + 0.5), stroke: 1pt + ink-2)
    }
    // (a) phase 1, step d = 2
    content((0, 3.95), small(7pt, strong[(a) Phase 1, inner step $d = 2$: lane $t$ reads element $t D + 2$ of `k`]),
      anchor: "west")
    strip(2.3, (2, 10, 18, 26), accent)
    for t in range(4) {
      let x = (t * 8 + 2) * w + w / 2
      content((x, 3.45), small(6pt)[lane #t])
      line((x, 3.3), (x, 2.75), stroke: 0.6pt + accent, mark: (end: ">", size: 0.12))
    }
    // gap annotation between lane 0 and lane 1
    let xa = 2 * w + w / 2
    let xb = 10 * w + w / 2
    line((xa, 3.05), (xb, 3.05), stroke: 0.5pt + warn, mark: (start: "|", end: "|", size: 0.12))
    content(((xa + xb) / 2 + 0.05, 3.17), small(5.8pt, text(fill: warn)[$D$ elements = $2D$ bytes]))
    content((13.8, 2.51), small(6pt, text(fill: ink-2)[`k`, one KV head]), anchor: "west")
    // (b) phase 3, step l = 1
    content((0, 1.4), small(7pt, strong[(b) Phase 3, step $ell = 1$: lane $d$ reads element $1 dot D + d$ of `v`]),
      anchor: "west")
    strip(-0.25, range(8, 16), ok)
    line((8 * w + 0.05, 0.9), (16 * w - 0.05, 0.9), stroke: 0.6pt + ok, mark: (start: "|", end: "|", size: 0.12))
    content((12 * w, 1.07), small(5.8pt, text(fill: ok)[lanes $0, dots, D - 1$: one contiguous run]))
    line((12 * w, 0.85), (12 * w, 0.2), stroke: 0.6pt + ok, mark: (end: ">", size: 0.12))
    content((13.8, -0.04), small(6pt, text(fill: ink-2)[`v`, one KV head]), anchor: "west")
  }),
  caption: [Address patterns of the two loops that touch the cache, drawn with $D = 8$ so that four rows
    fit; each cell is one fp16 element, labelled with its column $d$, and rows are stored one after another
    (row-major). (a) In phase 1, lane $t$ owns key row $ell = t$, so one load instruction touches one element
    from each of 32 different rows: neighbouring lanes are $2D$ bytes apart (256 B for $D = 128$), *uncoalesced*.
    (b) In phase 3, lane $d$ owns column $d$, so one load instruction reads consecutive elements of a single row:
    *coalesced*.],
) <fig:dn-access>

== Phase 2: the softmax denominator <sec:dn-phase2>

#code-listing("src/metal_attention/kernels/decode_naive.metal", lines: "59–66")[
#numbered(59)[#show raw.where(block: true): set text(size: 7pt)
```cpp
// Phase 2: softmax denominator. Each thread re-reads only the scores IT
// wrote, so no cross-thread visibility is needed yet.
float local_sum = 0.0f;
for (uint l = t; l < uint(L); l += T_) {
    local_sum += metal::exp(scores[s_off + l] - m);
}
float denom = threadgroup_reduce<OP_SUM>(local_sum, buf, t, thread_index_in_simdgroup,
                                         simdgroup_index_in_threadgroup, simdgroups_per_threadgroup);
```]
] <lst:dn-phase2>

*Line 62* is the *same* loop as line 47, so thread $t$ visits exactly the keys it scored in phase 1 and reads back
only scores *it* wrote. Within one thread, memory operations to the same address happen in program order, so no
barrier is needed for this read — the point of the comment on lines 59–60. *Line 63* accumulates
$e^(s_ell - m)$; because $m$ is the true maximum over all keys, every exponent is $<= 0$ and nothing can
overflow. *Line 65* sums the per-thread partial sums into $Z$, again returned to every thread. (The leading
barrier inside `threadgroup_reduce`, Section 1.9.1, is what makes it safe to reuse `buf` for this second call.)

Notice that phase 2 reads the scores from device memory although they could have been kept: a thread scores at
most $ceil(L \/ T)$ keys, which is 128 at $L = 32768$ and grows without limit as $L$ grows — too many to keep in
registers for every $L$, so this kernel stores them and reads them back. Chapter 3 removes it with a different algorithm, not with more
registers.

== The barrier and phase 3: the weighted sum of values <sec:dn-phase3>

#code-listing("src/metal_attention/kernels/decode_naive.metal", lines: "68–78")[
#numbered(68)[
```cpp
// Phase 3 reads scores written by OTHER threads: make device-memory writes
// from phase 1 visible to the whole threadgroup first.
threadgroup_barrier(mem_flags::mem_device);
for (uint d = t; d < uint(D); d += T_) {
    float acc = 0.0f;
    for (uint l = 0; l < uint(L); ++l) {
        float p = metal::exp(scores[s_off + l] - m);
        acc += p * float(v[kv_off + l * uint(D) + d]);
    }
    out[q_off + d] = static_cast<T>(acc / denom);
}
```]
] <lst:dn-phase3>

*Line 70.* Phase 3 changes the division of labour: thread $d$ computes output component $d$, and for that it needs
*all* $L$ scores, almost all of which were written by other threads. In Chapter 1 (Section 1.7.1) the barrier
flag was `mem_threadgroup`, because the threads communicated through threadgroup memory. Here they communicate
through *device* memory, so the barrier must order device-memory writes: `mem_flags::mem_device` guarantees that
every device-memory write made before the barrier by any thread of the threadgroup is visible to every thread of
the threadgroup after it. The barriers inside the two `threadgroup_reduce` calls (two per call) do not help here: they
use `mem_threadgroup`, which says nothing about device memory.

#pitfall[
  *A barrier orders only the memory you name.* `threadgroup_barrier(mem_flags::mem_threadgroup)` makes all
  threads wait, but it does not promise that *device*-memory writes are visible afterwards. A kernel that
  communicates through a device buffer and uses the wrong flag can pass every test on one day and return a stale
  score on another. Exercise 7 asks you to reason through this.
]

*Line 71* is a strided loop over output components. With the default $T = 256$ and $D in {64, 128}$, thread
$d < D$ gets exactly one component and threads $D, dots, 255$ skip the loop entirely: they are idle for the whole
of phase 3, which has the longest serial loop: $L$ steps per active thread, against $ceil(L \/ T) dot D$
multiply-adds per thread in phase 1 ($L \/ 2$ for $T = 256$, $D = 128$). With a small threadgroup, $T < D$ (the tests use
$T = 32$ with $D = 128$), each thread takes components $d, d + T, dots$, so the kernel stays correct for any $T$.

*Lines 73–76* walk *every* key in order. In each iteration all active lanes read the same `scores[s_off + l]`
(a broadcast) and lane $d$ reads `v[kv_off + l * D + d]` — consecutive elements of value row $ell$, a coalesced
access (@fig:dn-access, panel b). *Line 74* recomputes $e^(s_ell - m)$, already computed once in phase 2, in
*each* of the $D$ active threads: per threadgroup that is $D dot L$ exponentials in phase 3 plus $L$ in phase 2,
where $L$ would suffice. *Line 77* divides by $Z$ once at the end — the normalization of @eq:dn-out — and converts
back to the output dtype `T`.

== A hand trace <sec:dn-trace>

Let us run the kernel by hand on a problem small enough to follow every thread. Take one threadgroup of $T = 2$
threads, $D = 2$, scale $lambda = 1$ (the wrapper accepts any scale), $L = 5$, and

$ q = (1, 1), quad K = mat(1, 1; 0, 1; 1, 0; 0, 0; 2, 0), quad V = mat(1, 0; 0, 1; 1, 1; 0, 0; 2, 2), $

where row $ell$ of $K$ and $V$ is key $ell$ and value $ell$.

*Phase 1.* The scores are $s_ell = q dot k_ell = (2, 1, 1, 0, 2)$. Thread 0 handles $ell = 0, 2, 4$, computes
$2, 1, 2$ and keeps local max 2; thread 1 handles $ell = 1, 3$, computes $1, 0$ and keeps local max 1. The
reduction gives $m = 2$ to both.

*Phase 2.* Thread 0 sums $e^(0) + e^(-1) + e^(0) = 1 + 0.36788 + 1 = 2.36788$; thread 1 sums
$e^(-1) + e^(-2) = 0.36788 + 0.13534 = 0.50321$. The reduction gives $Z = 2.87109$.

*Phase 3.* Both threads are active because $D = T = 2$. Thread $d$ walks all five keys with weights
$e^(s_ell - m) = (1, 0.36788, 0.36788, 0.13534, 1)$:

$ "acc"_0 &= 1 dot 1 + 0.36788 dot 0 + 0.36788 dot 1 + 0.13534 dot 0 + 1 dot 2 = 3.36788, \
  "acc"_1 &= 1 dot 0 + 0.36788 dot 1 + 0.36788 dot 1 + 0.13534 dot 0 + 1 dot 2 = 2.73576, $

so $"out" = (3.36788, 2.73576) \/ 2.87109 = (1.17303, 0.95286)$. (We checked these numbers with NumPy.) Notice
the bookkeeping: phase 2 computed five exponentials, and phase 3 computed each of them *again* in each of the two
threads — ten more. With $D = 128$ the ratio is 128 to 1.

== The wrapper: `ops/attention.py` <sec:dn-wrapper>

#code-listing("src/metal_attention/ops/attention.py", lines: "16–54")[
#numbered(16)[#show raw.where(block: true): set text(size: 7pt)
```python
def _kernel(name: str, inputs: list[str], outputs: list[str]):
    header, body = load_kernel_source(name)
    return mx.fast.metal_kernel(
        name=name, input_names=inputs, output_names=outputs, source=body, header=header
    )


_naive = _kernel("decode_naive", ["q", "k", "v", "Hq", "L", "scale"], ["out", "scores"])


def _check(q: mx.array, k: mx.array, v: mx.array) -> tuple[mx.array, tuple, int, int, int, int, int]:
    q_shape = q.shape
    if q.ndim == 4:
        assert q.shape[2] == 1, "decode attention takes exactly one query token"
        q = q.reshape(q.shape[0], q.shape[1], q.shape[3])
    B, Hq, D = q.shape
    Bk, Hkv, L, Dk = k.shape
    assert k.shape == v.shape and Bk == B and Dk == D, (q.shape, k.shape, v.shape)
    assert Hq % Hkv == 0, "query heads must be a multiple of KV heads"
    assert q.dtype == k.dtype == v.dtype
    assert L >= 1
    return q, q_shape, B, Hq, Hkv, L, D


def decode_attention_naive(q: mx.array, k: mx.array, v: mx.array, scale: float | None = None,
                           threadgroup: int = 256) -> mx.array:
    """softmax(scale * q k^T) v for one query token; the unoptimized baseline kernel."""
    q, q_shape, B, Hq, Hkv, L, D = _check(q, k, v)
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    out, _scores = _naive(
        inputs=[q, k, v, Hq, L, scale],
        template=[("T", q.dtype), ("D", D), ("GROUP", Hq // Hkv)],
        grid=(B * Hq * threadgroup, 1, 1),
        threadgroup=(threadgroup, 1, 1),
        output_shapes=[(B, Hq, D), (B, Hq, L)],
        output_dtypes=[q.dtype, mx.float32],
    )
    return out.reshape(q_shape)
```]
] <lst:dn-wrapper>

*Lines 16–23* build the kernel object once, at import time, exactly as in Chapter 1: the loader splits the
`.metal` file into header and body, and `mx.fast.metal_kernel` is told the names of the six inputs and two
outputs. These names are the identifiers the kernel body uses (`q`, `k`, `v`, `Hq`, `L`, `scale`, `out`,
`scores`).

*`_check` (lines 26–37)* accepts the query either as $(B, H_q, D)$ or as $(B, H_q, 1, D)$ — the four-dimensional
form is what mlx-lm passes during decode, with a query-length axis of 1 — and flattens the latter. It then asserts
everything the kernel silently relies on: `k` and `v` have the same shape, batch and head dimension match the
query, $H_q$ is a multiple of $H_"kv"$ (otherwise the index map of line 37 of the kernel would be meaningless),
all three tensors share one dtype (there is only one `T`), and the cache is not empty. A kernel cannot raise an
exception; the wrapper is where wrong inputs must be caught.

*Lines 44–45* default the scale to $1 \/ sqrt(D)$, the choice derived in #_sec("Scaled dot-product").

*Lines 46–53* launch the kernel. Four details deserve attention.

- *What is a template and what is an input.* `T`, `D` and `GROUP` are *template* arguments (line 48): MLX
  compiles a separate kernel for each combination it sees, with these values baked in as compile-time constants.
  For `D` that lets the compiler know the inner loop's exact trip count; for `GROUP` it turns the division at
  line 37 of the kernel into a division by a constant. `Hq`, `L` and `scale` are runtime *inputs* (line 47), so
  one compiled kernel serves every context length — important, because $L$ grows by one with every generated
  token. Our three benchmark shapes need three compiled kernels: (fp16, 64, 4), (fp16, 128, 6) and (fp16, 128, 4).
- *Grid and threadgroup (lines 49–50).* As in Chapter 1, the MLX grid counts *threads*, so
  `B * Hq * threadgroup` threads in threadgroups of `threadgroup` threads make exactly $B dot H_q$ threadgroups —
  one per $(b, h)$ pair, as line 30 of the kernel assumes.
- *Two outputs (lines 51–52).* The kernel interface hands a kernel only its inputs and outputs, so the scratch
  buffer is declared as a second output of shape $(B, H_q, L)$ and dtype float32. MLX allocates it on every call;
  the wrapper binds it to `_scores` and drops it. At the Llama-3-8B shape and $L = 32768$ it is
  $32 dot 32768 dot 4 = "4,194,304"$ bytes (4 MiB) per call.
- *Shape restored (line 54).* The result is reshaped to the query's original shape, so callers get back what
  they passed in.

#key-idea[
  *Template what shapes the code; pass what changes per call.* Values that change the structure of the work
  (`D`, `GROUP`, the dtype) are template arguments, compiled once per value. Values that change every step of
  generation ($L$) must be runtime inputs, or every new token would trigger a recompilation.
]

= Testing it <sec:dn-testing>

A kernel without a test is a hypothesis. `tests/test_attention.py` pins the naive kernel to the float64
reference of #_sec("The reference") on a sweep of shapes, and then cross-checks it against MLX's own fused
attention, SDPA.

#code-listing("tests/test_attention.py", lines: "12–21, 53–63")[
#numbered(12)[
```python
DTYPES = [mx.float32, mx.float16, mx.bfloat16]
ATOL = {mx.float32: 2e-5, mx.float16: 2e-3, mx.bfloat16: 1.6e-2}


def make(B, Hq, Hkv, L, D, dtype, seed=0):
    mx.random.seed(seed)
    q = mx.random.normal((B, Hq, D)).astype(dtype)
    k = mx.random.normal((B, Hkv, L, D)).astype(dtype)
    v = mx.random.normal((B, Hkv, L, D)).astype(dtype)
    return q, k, v
```]
#v(-2pt)
#text(size: 7pt, fill: ink-2)[#h(2.5em)⋯ lines 22–52 omitted (the four reference tests) ⋯]
#v(-2pt)
#numbered(53)[#show raw.where(block: true): set text(size: 7pt)
```python
# ----------------------------------------------------------------- naive kernel (spec sweep)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("L", [1, 7, 128, 1000, 4096])
@pytest.mark.parametrize("group", [1, 4, 8])
@pytest.mark.parametrize("D", [64, 128])
def test_decode_naive_sweep(D, group, L, dtype):
    Hkv = 2
    q, k, v = make(1, Hkv * group, Hkv, L, D, dtype, seed=L + D + group)
    got = np.asarray(att.decode_attention_naive(q, k, v).astype(mx.float32))
    want = ref.decode_attention(q, k, v)
    assert np.abs(got - want).max() <= ATOL[dtype], np.abs(got - want).max()
```]
] <lst:dn-tests>

== The sweep

The four stacked `parametrize` decorators make pytest run the test body once for every combination:
$2 "head dims" times 3 "group sizes" times 5 "lengths" times 3 "dtypes" = 90$ cases. Each axis is there to
exercise a specific part of the kernel.

- *$D in {64, 128}$* — the two head dimensions of our model shapes, and two different template instantiations.
- *group $G in {1, 4, 8}$* with $H_"kv" = 2$, so $H_q in {2, 8, 16}$. $G = 1$ is plain multi-head attention, in
  which line 37 of the kernel must be the identity map; $G = 4$ and $G = 8$ test the GQA sharing.
- *$L in {1, 7, 128, 1000, 4096}$.* $L = 1$: a single key, so the output must equal that key's value row
  exactly, and 255 of 256 threads score nothing in phase 1. $L = 7$: fewer keys than lanes in one SIMD-group.
  $L = 128$: fewer keys than threads. $L = 1000$: not a multiple of 256, so threads get unequal numbers of keys
  (Exercise 6 counts how many get each number). $L = 4096$: 16 keys per thread.
- *dtype* — float32, float16 and bfloat16 inputs.

Each case gets its own seed (`L + D + group`), so the inputs differ between cases but are reproducible: a
failure can be rerun exactly.

The rest of the file adds nine more kernel tests and four tests of the reference itself. The kernel is compared
with MLX's SDPA on a Llama-3-8B-like problem ($B = 2$, $H_q = 32$, $H_"kv" = 8$, $L = 777$, $D = 128$) in all
three dtypes; the 4-D query form and $B = 3$ are checked; a test with scale $= 50$ produces huge scores (often called *logits*: the inputs to a softmax) and
checks that the max subtraction keeps the output finite and correct; threadgroups of 32, 128 and 1024 threads are
checked (32 is smaller than $D = 128$, exercising the strided loop of line 71); and a shape with $H_q = 6$,
$H_"kv" = 4$ must be rejected by `_check`. Together with the 90 sweep cases that makes the 103 tests of commit
`7abc061`.

== Why these tolerances?

The test compares the maximum absolute difference with `ATOL[dtype]`: $2 times 10^(-5)$ for float32,
$2 times 10^(-3)$ for float16 and $1.6 times 10^(-2)$ for bfloat16. Where do the last two come from?

First observe what the comparison does *not* include: input rounding. `make` rounds the random inputs to `dtype`
*before* either side sees them, and the reference converts those already-rounded values to float64 exactly. So
both sides start from identical numbers. The differences come from two sources: the kernel computes in float32
instead of float64, and it rounds its result to `dtype` at line 77.

The second source dominates for the 16-bit types. Rounding a number $x$ to a floating-point format with $p$
significand bits makes a relative error of at most the *unit roundoff* $u = 2^(-p)$: $u = 2^(-11) approx 4.9
times 10^(-4)$ for fp16 (11 significand bits counting the implicit one) and $u = 2^(-8) approx 3.9 times 10^(-3)$
for bf16 (8 bits). The absolute error is therefore at most $u dot |x|$. How large can an output be? Each output
component is a weighted average of value components, $"out"_d = sum_ell p_ell v_(ell, d)$ with $p_ell >= 0$
and $sum_ell p_ell = 1$, so

$ |"out"_d| <= max_ell |v_(ell, d)|. $

The values are standard-normal samples, which rarely exceed 4 in magnitude, and averaging over many keys makes
outputs far smaller than that in practice. Both tolerances equal about $4u$: $2 times 10^(-3) \/ 2^(-11) =
4.096$ and $1.6 times 10^(-2) \/ 2^(-8) = 4.096$. In words: *the test allows one output rounding of a number up
to about 4 in size*, and nothing more. The float32 tolerance is not set by output rounding (float32's
$u = 2^(-24)$ is tiny) but by the float32 arithmetic inside the kernel — sums of up to 4096 terms and the GPU's
`exp` — compared with float64 arithmetic in the reference.

The SDPA comparison allows twice the tolerance, because there *both* sides round their outputs to `dtype`.

#check[
  Why would it be wrong to compute the reference from the original float32 random numbers instead of the
  rounded ones, for the bfloat16 cases?
  #text(size: 8.5pt, fill: ink-2)[(Answer: the inputs themselves would then differ by up to $2^(-8)$ relative,
  and that error propagates through $D$-term dot products and the exponential; the test would be measuring the
  input format, not the kernel, and would need a much looser, harder-to-justify tolerance.)]
]

= Results <sec:dn-results>

All numbers in this section come from `results/decode_naive.json`, written by `bench/decode_naive.py` on the
working tree that became commit `7abc061` (the file's metadata records `37915b9-dirty`: the benchmark ran
just before the commit that added it). The machine is our Apple M2 MacBook Air on AC power, with MLX 0.32.4 and
macOS 15.6. For each of the three model shapes of #_sec("Many heads") and each $L$ from 128 to 32768, the
benchmark times two implementations on the same fp16 inputs with $B = 1$:

- *ours: naive* — `decode_attention_naive`, this chapter's kernel;
- *mx.fast SDPA* — MLX's built-in attention, which serves as the yardstick we want to reach.

Each is timed in two modes (Chapter 0, Section 0.8): *single*, one call per `mx.eval`, which includes the fixed
round trip from Python to the GPU and back; and *batched*, eight independent calls per `mx.eval`, which spreads
that round trip over eight calls (one eighth of it remains in each per-call time) and measures throughput when
the GPU's queue is kept full. The figures use batched timing. "Effective bandwidth" is the
compulsory KV bytes, $2 dot H_"kv" dot L dot D dot 2$, divided by the median time; it ignores the query, the
output and the scratch buffer, which are tiny in comparison (#_sec("Why decode")).

Before the numbers, a story about how we almost got them wrong.

== Hot and cold: the GPU clock is a hidden variable <sec:dn-hotcold>

The first time we ran this benchmark, the naive kernel on the Llama-3-8B shape took *279 µs at $L = 512$ but
141 µs at $L = 1024$*: twice the data in half the time. MLX's SDPA took 60 µs at $L = 128$ even in batched mode,
which seemed far too slow for a quarter-megabyte cache.#footnote[Unlike every other number in this chapter, the
first-run numbers in this paragraph are not from a results file: they are observations recorded in the project's
lab log (bug \#9 in `PROGRESS.md`), and the run that produced them was discarded because it was wrong. The
hot/cold comparison that follows is from `results/gpu_clock.json`.]

A time that *falls* as the work doubles cannot be explained by the work. It suggested something outside the
kernel that changed between measurements, and the prime suspect was the GPU's clock. Modern chips use *dynamic
voltage and frequency scaling* (DVFS): when a processor has been idle, its power manager lowers its clock
frequency (and voltage) to save energy, and raises it again only after load has persisted for a while. A
benchmark that idles for a moment, then runs a kernel lasting a fraction of a millisecond, may time the kernel on
a GPU that has not yet "woken up". Large kernels hide this, because they run long enough to drive the clock up by
themselves.

The hypothesis makes a testable prediction: the same short kernel should be faster on a GPU that has just been
kept busy. We first ran that test by hand (bug \#9), then turned it into a script, `bench/gpu_clock.py`, so the
numbers below come from `results/gpu_clock.json`. Each case alternates five times between "cold" (time it after
2 s idle) and "hot" (time it after 1 s of 64 MiB copies, re-heating 10 ms before every sample); the table shows
the medians; the attention rows use the Llama-3-8B shape with batched timing ($k = 8$).

#align(center, _tbl(
  (auto, auto, auto, auto),
  align: (left, right, right, right),
  table.header([*kernel*], [*cold*], [*hot*], [*cold / hot*]),
  [SDPA, $L = 128$], [99.5 µs], [46.3 µs], [2.15],
  [SDPA, $L = 512$], [142.1 µs], [61.3 µs], [2.32],
  [naive, $L = 128$], [108.1 µs], [56.1 µs], [1.93],
  [naive, $L = 512$], [202.5 µs], [85.7 µs], [2.36],
  [4 KiB copy, single dispatch], [303.5 µs], [209.8 µs], [1.45],
  [256 MiB read, $k = 4$], [2947.3 µs], [2972.3 µs], [0.99],
))

The short kernels ran about two to two-and-a-half times as fast hot as cold (the single-dispatch 4 KiB copy
about 1.5 times). The long 256 MiB read did not change, exactly as the hypothesis predicts: it runs long enough to heat the GPU
itself. We have not read the GPU's clock frequency directly, so "DVFS" is the explanation that fits
every observation rather than a measured fact — but it is the explanation that the test was designed to refute,
and it survived.

The fix is in the benchmark harness, not in the kernel: time short kernels on a GPU that is kept as busy as it
would be in production, where a model runs hundreds of kernels back to back. @lst:dn-heat shows the two pieces.

#code-listing("bench/harness.py", lines: "51–68, 135–146")[
#numbered(51)[
```python
def gpu_heat(seconds: float) -> None:
    """Keep the GPU busy with a memory-bound load for ``seconds``.

    Apple GPUs scale their clock with load. After even ~2 s idle, a short
    kernel runs 2-3x slower than the same kernel on a busy GPU (PROGRESS.md
    bug #9). A real decode loop keeps the GPU busy, so we time kernels on a
    "hot" GPU: heat first, then measure.
    """
    global _HEAT_BUF
    if seconds <= 0:
        return
    if _HEAT_BUF is None:
        _HEAT_BUF = mx.zeros((16 * 2**20,), dtype=mx.float32)  # 64 MiB
        mx.eval(_HEAT_BUF)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        mx.eval([_HEAT_BUF * 1.0 for _ in range(2)])
    mx.synchronize()
```]
#v(-2pt)
#text(size: 7pt, fill: ink-2)[#h(2.5em)⋯ lines 69–134 omitted (`Timing`, `percentile`, `summarize`, and the start of `time_fn`) ⋯]
#v(-2pt)
#numbered(135)[
```python
    gpu_heat(heat_s)
    for _ in range(warmup):
        run()

    samples: list[float] = []
    start = time.perf_counter()
    while len(samples) < iters or (time.perf_counter() - start) < min_time_s:
        if rewarm_s > 0:
            gpu_heat(rewarm_s)
        t0 = time.perf_counter()
        run()
        samples.append((time.perf_counter() - t0) / inner)
```]
] <lst:dn-heat>

`gpu_heat` (lines 51–68) keeps the GPU streaming through a 64 MiB buffer for the requested time. `time_fn` now
heats for `heat_s` = 1 s before the warmup calls (line 135) and for `rewarm_s` = 10 ms before *every* sample
(lines 142–143); the heating happens before `t0` is read, so it is never part of a timed sample. With this
protocol two repeated runs agreed within about 2% (again from the lab log, bug \#9), and the non-monotonic times
disappeared: in the final
data the Llama-3-8B naive kernel takes 94.6 µs at $L = 512$ and 157.7 µs at $L = 1024$.

#pitfall[
  *A cold GPU makes short kernels look slow, and makes them look slow inconsistently.* Before you trust a
  timing of anything that runs for less than about a millisecond, ask what the GPU was doing just before. This
  also means that some small-size numbers of Chapters 0 and 1, which were measured before this fix, were partly
  cold; `PROGRESS.md` records this as a to-do (re-run them with the hot protocol). The large-transfer numbers,
  including the 83.6 GB/s memory roof, are unaffected: those kernels heat the GPU themselves.
]

== Latency versus context length

#figure(
  placement: auto,
  image("../../results/plots/m2_decode_time.svg", width: 92%),
  caption: [Time per decode step for one layer's attention, fp16, $B = 1$, batched timing (median of 30
    samples, each the mean of 8 calls). Solid: our naive kernel; dashed: MLX's SDPA. Colours are the three
    model shapes. Both axes are logarithmic. From `results/decode_naive.json`.],
) <fig:dn-time>

@fig:dn-time is the headline. Three regimes are visible.

*Short contexts ($L <= 512$): everything costs tens of microseconds.* At $L = 128$ the batched times are
46.0–52.5 µs for the naive kernel and 37.0–44.8 µs for SDPA across the three shapes, although the KV caches are
only 0.125–0.5 MiB. Their lower bounds $Q_"KV" \/ beta$ (@sec:ch2-lower-bounds) are 3.1, 1.6 and 6.3 µs for
the Llama-3.2-1B, Qwen and Llama-3-8B shapes (half a mebibyte takes $"524,288" "B" \/ 83.6 "GB/s" approx 6.3$ µs
to read), so the measured times are roughly 7 to 29 times the bound. Here time is dominated by fixed per-kernel
costs, not by bytes: this is the latency-bound regime of Chapter 1, where the time barely changes while the bytes
grow. The two implementations are within a factor of 1.17–1.28 of each other. (These small caches are also re-read by eight back-to-back calls in batched mode, so
part of them may come from on-chip caches; Chapter 0's warning about cache-inflated batched numbers applies.)

*Long contexts: time grows roughly in proportion to $L$.* The naive Llama curves have slope close to 1 on the
log–log plot from $L = 2048$ on: doubling $L$ doubles the time. The SDPA curves and the naive Qwen curve approach
slope 1 only near $L = 16384$–32768, because their fixed costs are still being amortized (that is why SDPA's
bandwidth keeps climbing in @fig:dn-bw below). And the naive lines lie well above the SDPA lines. At
$L = 32768$:

#figure(
  _tbl(
    (auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    table.header([*shape*], [*KV bytes*], [*lower bound*], [*naive*], [*SDPA*], [*naive / SDPA*],
      [*naive / bound*]),
    [Llama-3.2-1B], [64 MiB], [802.7 µs], [3662.4 µs], [834.2 µs], [4.39], [4.56],
    [Qwen2.5-1.5B], [32 MiB], [401.4 µs], [1284.5 µs], [482.1 µs], [2.66], [3.20],
    [Llama-3-8B], [128 MiB], [1605.5 µs], [6709.4 µs], [1594.2 µs], [4.21], [4.18],
  ),
  caption: [Batched median time per call at $L = 32768$, fp16. "Lower bound" is KV bytes $\/$ 83.6 GB/s (the
    measured read roof of Chapter 0), the fastest any kernel that reads the cache once could be. From
    `results/decode_naive.json` and `results/bandwidth.json`.],
) <tab:dn-32k>

SDPA is at its lower bound for the Llama shapes (834.2 vs 802.7 µs; 1594.2 vs 1605.5 µs — slightly *below* the
bound, which we discuss in a moment) and 1.20 times above it for Qwen. The naive kernel is 3.2–4.6 times above.
At this context length, one layer's attention for one generated token costs 6.7 ms with our kernel at the
Llama-3-8B shape and 1.6 ms with SDPA, and a model pays this once per layer.

*The naive Llama-3-8B curve bends upward at the last point.* From $L = 16384$ to $L = 32768$ its time grows
from 2090.4 µs to 6709.4 µs, a factor of 3.21 for twice the data. We return to this below.

== Effective bandwidth

#figure(
  image("../../results/plots/m2_decode_bandwidth.svg", width: 100%),
  caption: [Effective bandwidth (compulsory KV bytes $\/$ median time, batched) against $L$, one panel per shape.
    The dotted line is the measured read roof, 83.6 GB/s. From `results/decode_naive.json`.],
) <fig:dn-bw>

@fig:dn-bw shows the same data as bandwidth. SDPA climbs steadily with $L$ — the longer the cache, the better
the fixed costs are amortized — and reaches 80.44, 69.60 and 84.19 GB/s at $L = 32768$ for the three shapes,
or 96.2%, 83.2% and 100.7% of the measured roof. The naive kernel climbs at first and then goes *flat*, at a level
that depends on the shape: about 18.3–19.1 GB/s for Llama-3.2-1B from $L = 2048$ on, rising slowly from 21.6 to 26.1 GB/s for Qwen from
$L = 4096$ on, and 31.7–32.9 GB/s for Llama-3-8B from $L = 2048$ to $L = 16384$ — before dropping to 20.0 GB/s at
$L = 32768$.

A plateau far below the roof is the signature of a kernel limited by something *other* than DRAM bandwidth.
Something sets a fixed rate of work, and adding bytes only adds time in proportion.

*The SDPA point above the roof.* 84.19 GB/s is 100.7% of 83.6 GB/s. This does not mean SDPA beat the memory
system. The roof is itself a *measurement* — the median over five rounds of our read kernel in Chapter 0 — not a
hard physical limit, and two medians taken at different times differ by more than 0.7% on this laptop (Chapter
0's discussion of run-to-run noise, and Chapter 1, Section 1.15.6, on numbers above the roof). The honest
reading is "SDPA runs at the measured roof", not "above it".

== On the roofline

#figure(
  image("../../results/plots/m2_decode_roofline.svg", width: 88%),
  caption: [Decode attention at $L = 32768$ on the measured roofline of our M2: memory roof 83.6 GB/s, compute
    roof 3.16 TFLOP/s (best fp16 matmul, `results/compute.json`), ridge at $3164 \/ 83.6 approx 38$ FLOP/byte.
    Circles: naive kernel; squares: SDPA. The x-coordinate is $H_q \/ H_"kv"$: 4 for both Llama shapes (whose
    markers overlap), 6 for Qwen. From `results/decode_naive.json`.],
) <fig:dn-roof>

#_sec("Why decode") derived the arithmetic intensity of decode: $4 H_q L D$ FLOPs over $4 H_"kv" L D$ bytes,
i.e. $H_q \/ H_"kv"$ FLOP per byte for an fp16 cache. Our shapes sit at 4 and 6 FLOP/byte, an order of magnitude
left of the ridge at about 38. At intensity 4, the roof allows $4 times 83.6 = 334.4$ GFLOP/s; at intensity 6,
$6 times 83.6 = 501.6$ GFLOP/s. The measured points:

#align(center, _tbl(
  (auto, auto, auto, auto),
  align: (left, right, right, right),
  table.header([*shape*], [*roof at its intensity*], [*naive*], [*SDPA*]),
  [Llama-3.2-1B], [334.4 GFLOP/s], [73.3 GFLOP/s], [321.8 GFLOP/s],
  [Qwen2.5-1.5B], [501.6 GFLOP/s], [156.7 GFLOP/s], [417.6 GFLOP/s],
  [Llama-3-8B], [334.4 GFLOP/s], [80.0 GFLOP/s], [336.8 GFLOP/s],
))

(Each GFLOP/s value is $4 H_q L D \/ t$; for example Llama-3-8B naive: $4 dot 32 dot 32768 dot 128 =
"536,870,912"$ FLOP in 6709.4 µs is 80.0 GFLOP/s.) The roofline tells us *where we are not*: we are nowhere near
the compute roof (3164 GFLOP/s), and nothing we do to the arithmetic will matter; the job is to move the KV bytes
at full speed. SDPA shows it can be done on this machine. At this context length the naive kernel reaches 22–31% of the
memory roof.

== Why is the naive kernel slow? <sec:dn-why>

The kernel's header comment (@lst:dn-header) listed four suspects. We can now weigh each against the data.

*1. Too few threadgroups.* The grid has $B dot H_q$ threadgroups: 32 for the two Llama shapes, 12 for Qwen. Our
M2's GPU has 10 cores (Chapter 0). The grid fixes how many threadgroups, and so at most how many GPU cores, can
work on the problem. Tuning inside a threadgroup can add loads in flight, but it cannot spread one $(b, h)$ pair
over more cores. Chapter 0's Little's-law example (Sections 0.6.2–0.6.3) estimated, with an illustrative latency,
that about 41.8 KB must be in flight to reach the roof, and its read kernel got there with somewhere between
4,096 and 16,384 threads, each loading 16 bytes at a time. Our kernel's lanes load 2-byte fp16 elements, so the
same bytes in flight would take roughly 8 times as many outstanding loads. Yet it launches only
$32 dot 256 = 8192$ threads (Llama) or $12 dot 256 = 3072$ (Qwen), and in phase 3 only $D$ of every 256 are
active. A longer cache makes each threadgroup's work longer, not wider. This is a hypothesis, and the
measurement below complicates it.

*2. Uncoalesced key reads.* Phase 1 reads keys with 128–256 bytes between neighbouring lanes (@fig:dn-access).

*3. The scratch round trip.* Scores are written to device memory in phase 1, read back in phase 2, and read by
every active thread in phase 3, with a device-memory barrier in between. In bytes this is small — per key, the $G$ query heads sharing a KV head write $4 G$ bytes of scores, while that
key's K and V rows hold $4 D$ bytes, a ratio of $G \/ D$ ($4 \/ 128 = 1 \/ 32$ for Llama-3-8B) — but it adds
dependent memory round trips to every threadgroup's critical path.

*4. Idle threads and redundant work in phase 3.* Half ($D = 128$) or three quarters ($D = 64$) of the threads idle,
while each active thread computes $L$ exponentials that phase 2 already computed.

There is also a fifth inefficiency the comment does not list: each of the $G$ threadgroups that share a KV head
reads that head's K and V *independently*. The kernel therefore issues loads for $G$ times the compulsory KV
bytes, and only on-chip caches stand between that and $G$ times the DRAM traffic.

*A measured regularity.* Chapter 1's time-per-item test (Section 1.15.5) says: change the bytes per item and
watch the time. Our shapes give us exactly that experiment, because Llama-3.2-1B ($D = 64$) and Llama-3-8B
($D = 128$) have the same head counts but twice as many bytes per key in the second. Divide each time by the
number of $("threadgroup", "key")$ pairs, $H_q dot L$:

#figure(
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.header([*shape*], [$L = 2048$], [4096], [8192], [16384], [32768]),
    [Llama-3.2-1B ($H_q = 32$, $D = 64$)], [3.34], [3.35], [3.41], [3.45], [3.49],
    [Qwen2.5-1.5B ($H_q = 12$, $D = 128$)], [4.64], [3.94], [3.45], [3.33], [3.27],
    [Llama-3-8B ($H_q = 32$, $D = 128$)], [4.04], [3.96], [3.89], [3.99], [*6.40*],
  ),
  caption: [Naive kernel: batched median time divided by $H_q dot L$, in nanoseconds per (threadgroup, key)
    pair. For example $2090.4 "µs" \/ (32 dot 16384) = 3.99$ ns. Derived from `results/decode_naive.json`.],
) <tab:dn-perkey>

Apart from one outlier, every entry for $L >= 4096$ lies between 3.27 and 3.99 ns, *whether a key is 128 bytes
($D = 64$) or 256 bytes ($D = 128$) and whether the grid has 12 or 32 threadgroups*. Doubling the bytes per key
changed the time per key by about 15% (3.45 vs 3.99 ns at $L = 16384$), not 100%. By Chapter 1's test, the naive
kernel is *not bandwidth-bound*; its time is set by the number of (threadgroup, key) steps it performs. This
explains the plateaus in @fig:dn-bw: at a roughly fixed cost $c$ per (threadgroup, key), the effective bandwidth is
$4 D H_"kv" L \/ (c H_q L) = 4 D H_"kv" \/ (c H_q)$: proportional to the bytes per key and to $H_"kv" \/ H_q$.
That is why Llama-3-8B, with twice the bytes per key of Llama-3.2-1B and the same head counts, plateaus at
roughly twice the level (32.1 vs 18.6 GB/s at $L = 16384$).

Note what this table says about suspect 1. Going from 12 to 32 threadgroups (Qwen to Llama-3-8B, both $D = 128$)
multiplied the time by 3.0–3.2 at $L = 8192$–16384, a little more than $32 \/ 12 approx 2.7$. In batched mode,
extra threadgroups were not free: what we measure is a per-step cost, not idle cores waiting for work. The
single-mode numbers point the other way: at $L = 16384$ one call alone takes 2.4 times as long as a call in a
batch of eight (Hypothesis B below), so a single call does leave the GPU underused. Both effects may be real;
Chapter 3 changes both.

What sets the cost per key, we do not yet know. It cannot be DRAM bandwidth (bytes doubled, time did not), and it
cannot simply be the number of exponentials (phase 3 computes $D dot L$ of them, which also doubles with $D$).
Candidates include the long serial loop of phase 3 — each active thread performs $L$ dependent
load–exp–multiply–add steps — and the uncoalesced phase-1 loads. Separating them would need either kernel
variants that change one thing at a time, or GPU performance counters, which this book has not used yet. Chapter
3 changes all of them at once.

*The Llama-3-8B drop at $L = 32768$.* One entry of @tab:dn-perkey breaks the pattern: 6.40 ns, 1.6 times its
neighbours, which is the 20.0 GB/s point of @fig:dn-bw. We report it without a confirmed cause. Here is what the
data say, followed by hypotheses that are clearly *untested*:

- The drop appears only in *batched* mode. In single mode, the same kernel takes 5003.9 µs at $L = 16384$ and
  9780.1 µs at $L = 32768$, a factor of 1.95 for twice the data — normal scaling (13.41 and 13.72 GB/s).
- The batched sample spread at this point is wider than elsewhere (p10 6601.7 µs, p90 7417.8 µs), but the p10
  alone is already far above twice the $L = 16384$ median.
- Qwen at $L = 32768$ has the same per-KV-head slice size as Llama-3-8B (16 MiB of K and V per KV head) and does
  not drop; Llama-3-8B's whole cache, 128 MiB, is the largest in the benchmark.

_Hypothesis A (cache reuse breaks down)._ The four threadgroups sharing a KV head read the same 16 MiB of K and
V. If on-chip caches stop catching those repeated reads once the total working set is large enough, DRAM traffic
grows towards $4 times 128 = 512$ MiB per call. Arithmetic is suggestive: $"536,870,912" "B" \/ 6709.4 "µs" =
80.0$ GB/s, which is close to the roof. But the same arithmetic at $L = 16384$ gives 128.4 GB/s — above the
roof, so there most re-reads must indeed have hit in cache — and single mode shows no drop, which this hypothesis
does not explain on its own.

_Hypothesis B (overlap between batched calls)._ Single-mode times are 2.4 times the batched times at
$L = 16384$ (5003.9 vs 2090.4 µs), a gap that grows with $L$ and so is far too large to be the fixed per-`eval`
overhead. One possible reason is that eight *independent* calls in one `eval` can overlap on the GPU, filling cores
that a single 32-threadgroup call leaves idle. If so, the drop could mean that this overlap stops paying off at
the largest size. We have not verified whether MLX actually overlaps independent kernels.

Exercise 12 asks you to design the experiments that would decide between these. Hypothesis B also carries a
methodological warning: in a real model, consecutive layers depend on each other and cannot overlap, so for a
kernel that fills only part of the GPU, batched timing may be optimistic.

== How close to the hardware limit, and what Chapter 3 will fix

At $L = 32768$, SDPA runs at 83–101% of the measured roof; our kernel runs at 22–31% (23.9% at the Llama-3-8B
point), and even on its plateaus it never reaches 40%. Since decode attention is memory-bound for every shape we care about, the target for any
kernel is simple to state: *read every KV byte once, at the roof*. For the Llama-3-8B shape at $L = 32768$ that is
1605.5 µs, a 4.2 times speed-up over the naive kernel, and SDPA proves it is reachable.

The diagnosis tells Chapter 3 what to change:

- *More parallelism.* Split each $(b, h)$ pair's $L$ keys into chunks and give each chunk its own threadgroup, so
  the grid has many more threadgroups than the GPU has cores, at every $L$. Each threadgroup then produces a
  *partial* result for its chunk, and a small second step combines them.
- *Coalesced reads.* Let the lanes of a SIMD-group cooperate on a key (lanes split $d$), so that a load reads one
  contiguous run, as phase 3 already does for values.
- *No scratch round trip and no recomputed exponentials.* Combining partial softmax results requires the
  rescaling trick of the online softmax (Milakov and Gimelshein, Chapter 1's further reading), which keeps a
  running maximum and running sum in registers and rescales when the maximum changes.

This is the *flash-decoding* design. We will measure it against the same three shapes, the same $L$ sweep and the
same two baselines, using the hot-GPU protocol from the start.

= Bugs and lessons <sec:dn-bugs>

The bug numbers are those of the log in `PROGRESS.md`. Milestone 2 produced one bug, \#9, and it was a
measurement bug rather than a kernel bug: no kernel bug was recorded in `PROGRESS.md`. The lesson it teaches
outlives this chapter.

#bug(
  [Bug 9: short kernels timed on a cold GPU],
  [The naive kernel on the Llama-3-8B shape took 279 µs at $L = 512$ but 141 µs at $L = 1024$ (non-monotonic in
    the work); SDPA took 60 µs at $L = 128$ even in batched mode.],
  [Hypothesis: the GPU's clock drops (DVFS) during the short idle gaps between benchmark samples. Test: the same
    kernel after 2 s idle versus after 1 s of sustained 64 MiB copies — SDPA $L = 128$: 99.5 → 46.3 µs; $L = 512$:
    142.1 → 61.3 µs (`results/gpu_clock.json`); a 256 MiB read was unchanged, because it heats the GPU itself.],
  [`gpu_heat()` in the harness; `time_fn` heats for 1 s before warmup and re-heats for 10 ms before every
    sample, by default (@lst:dn-heat). Two repeats then agreed within about 2%.],
  [A GPU's clock is a hidden variable. Time short kernels on a GPU kept as busy as it would be in production,
    and distrust any measurement in which more work takes less time. Consequence: earlier small-size measurements
    (Chapter 0's dispatch overhead, Chapter 1's small inputs) were partly cold and are scheduled to be re-run.],
)

#aside("A note recorded for later")[
  `PROGRESS.md` also records a design note for Milestone 7, not a bug: mlx-lm keeps its KV cache as a slice of a
  larger, preallocated buffer, and `mx.fast.metal_kernel`'s default `ensure_row_contiguous=True` (our wrapper does
  not override it) would copy such a slice on every decode step. Our benchmarks pass freshly allocated,
  contiguous caches, so they do not pay this copy; integration will have to handle strides.
]

#aside("The pattern behind this chapter's lessons")[
  Two of the most useful results of this chapter were not speed-ups but *diagnoses* made by checking numbers
  against expectations. A time that fell as work doubled exposed the cold GPU. A time per key that did not change
  when the bytes per key doubled showed the naive kernel is not bandwidth-bound. Both times the method was
  Chapter 0's: predict, measure, and treat a discrepancy as something to explain.
]

= Summary <sec:dn-summary>

- *Attention is a soft dictionary lookup.* A query is compared with every key by a scaled dot product; a softmax
  turns the scores into weights; the output is the weighted average of the values. In matrix form,
  $"softmax"(Q K^top \/ sqrt(D)) V$. The $1 \/ sqrt(D)$ keeps the scores' variance at 1 when the query and key
  components have unit variance, so the softmax does not saturate.
- *Heads.* Multi-head attention runs $H_q$ independent attentions. Grouped-query attention lets $G = H_q \/ H_"kv"$
  query heads share one KV head ($"kvh" = floor(h \/ G)$); multi-query attention is the extreme $H_"kv" = 1$.
- *Decode.* Generating one token needs one query per head against the whole *KV cache* of $L$ past tokens, laid
  out as $(B, H_"kv", L, D)$. The cache grows by $2 H_"kv" D dot "itemsize"$ bytes per token per layer.
- *Decode is memory-bound.* It does $4 H_q L D$ FLOPs on $4 H_"kv" L D$ bytes of fp16 cache: an intensity of
  $H_q \/ H_"kv"$ FLOP/byte (4–6 for our shapes), far below the M2's ridge at about 38. The time to beat is KV
  bytes $\/$ 83.6 GB/s.
- *The naive kernel* uses one threadgroup per $(b, h)$ and three phases (scores with strided whole-key dot
  products, softmax reductions, a weighted sum by $D$ threads). It passes 99 kernel tests against a float64
  reference and MLX's SDPA (103 with the reference's own tests), with tolerances that allow one final rounding of
  an output up to about 4 in magnitude (about $4u$), and it is slow.
- *Measured:* at long contexts it plateaus at 18–33 GB/s while SDPA reaches 80–84 GB/s at $L = 32768$ for the
  Llama shapes; at the Llama-3-8B shape and $L = 32768$, 6709.4 µs versus 1594.2 µs per layer per token.
- *Suspected causes:* too few threadgroups (32 or 12 for ten GPU cores), uncoalesced key loads, a device-memory
  scratch round trip, idle threads and recomputed exponentials in phase 3. What is measured: its time per
  (threadgroup, key) is nearly independent of the bytes per key, so it is not bandwidth-bound. The Llama-3-8B point at $L = 32768$ drops to
  20.0 GB/s for reasons we have not confirmed.
- *Methodology:* a GPU's clock rises and falls with load (bug \#9). Short kernels must be timed on a hot GPU, and
  a measurement in which more work takes less time is a measurement error until proven otherwise.
- *Next:* Chapter 3 splits each head's keys across many threadgroups, coalesces the key reads, and uses the
  online softmax to remove the scratch round trip — flash-decoding.

= Exercises <sec:dn-exercises>

Exercises marked *easy* check that you can apply a definition; *medium* ones need a short derivation or a careful
reading of the code; *hard* ones ask you to design, code or measure something. Full solutions are in Appendix A.

#exercise("easy")[
  *Attention by hand.* One query $q = (1, 1)$, three keys $k_0 = (1, 1)$, $k_1 = (1, -1)$, $k_2 = (0, 0)$ and
  values $v_0 = (1, 0)$, $v_1 = (0, 1)$, $v_2 = (0, -1)$, with $D = 2$. (a) Compute the scaled scores, the
  attention weights (three decimals) and the output. (b) Repeat without the $1 \/ sqrt(D)$ scale. Which weights
  are more concentrated, and why does that matter for large $D$?
]

#exercise("easy")[
  *Sizing a KV cache.* A made-up model has 28 layers, $H_"kv" = 4$ KV heads per layer, head dimension $D = 128$,
  and stores its cache in fp16. (a) How many bytes does one token add to the cache of one layer? Of the whole
  model? (b) How large is the whole cache at $L = 8192$, $B = 1$, in MiB? (c) Our project keeps working sets below
  about 1.5 GiB on the 8 GB M2. How many tokens of context fit in 1.5 GiB of cache for this model?
]

#exercise("easy")[
  *Intensity for MHA, GQA and MQA.* Take $H_q = 64$, $D = 128$, an fp16 cache and $L = 32768$. (a) Give the
  arithmetic intensity of decode for MHA ($H_"kv" = 64$), GQA ($H_"kv" = 8$) and MQA ($H_"kv" = 1$). (b) Give
  the memory-bound lower bound $Q_"KV" \/ beta$ on the time of each, using 83.6 GB/s. (c) Which of the three is
  compute-bound on our M2 (ridge $approx 37.8$ FLOP/byte)? For that one, which bound is the real floor, and what
  is it, using $pi = 3.16$ TFLOP/s? (d) Repeat (a) and (b) for a cache stored in an 8-bit format
  (itemsize $= 1$); does anything change sides of the ridge?
]

#exercise("easy")[
  *Causal mask indices.* In `reference.attention` with `causal=True`, $L_q = 3$ queries attend to $L_k = 7$ keys,
  and the queries are the *last* three positions. (a) For each query $i = 0, 1, 2$, list the keys it may attend.
  (b) How many (query, key) pairs are allowed out of 21? (c) Under the "top-left" convention $j <= i$ (the
  pitfall of @sec:ch2-causal), which keys would each query see, and how many pairs would be allowed? Which keys
  would the newest token miss?
]

#exercise("medium")[
  *The scale, revisited.* Suppose the components of $q$ and $k$ are independent with mean 0, but variance
  $sigma_q^2$ for the query components and $sigma_k^2$ for the key components. (a) Compute $"Var"(q dot k)$ for
  head dimension $D$, justifying each step. (b) What scale factor makes the scaled score have variance 1? (c) What
  does your answer reduce to when $sigma_q = sigma_k = 1$?
]

#exercise("medium")[
  *Reading the index arithmetic.* Run `decode_naive.metal` with $B = 2$, $H_q = 12$, $H_"kv" = 2$, $D = 128$,
  $L = 1000$ and $T = 256$. (a) For threadgroup `bh` $= 19$, give `b`, `h`, `kvh`, `n_heads_kv`, `q_off`,
  `kv_off` and `s_off`. (b) Which keys does thread 5 score in phase 1? (c) How many threads score four keys and
  how many score three? Check that the total is $L$. (d) In the first iteration of phase 1 at $d = 0$, how many
  bytes apart in `k` are the elements read by threads 5 and 6?
]

#exercise("medium")[
  *The device barrier.* (a) Why does phase 2 (lines 61–64) need no barrier before reading `scores`, while phase 3
  does? (b) Suppose line 70 used `mem_flags::mem_threadgroup` instead of `mem_flags::mem_device`. What could go
  wrong, and would the test sweep be guaranteed to catch it? (c) The two `threadgroup_reduce` calls between phase
  1 and phase 3 already contain barriers. Why do they not make line 70 unnecessary?
]

#exercise("medium")[
  *Counting waste.* For the Llama-3-8B shape ($H_q = 32$, $H_"kv" = 8$, $D = 128$, $B = 1$) at $L = 4096$ and
  $T = 256$: (a) How many calls to `exp` does one kernel launch make, and how many would suffice? (b) How many
  bytes of scratch does phase 1 write and phase 2 read? Compare with the compulsory KV bytes. (c) Across all
  threadgroups, how many bytes of K and V loads does the kernel *issue*? If no on-chip cache caught a single
  repeated read and DRAM delivered every issued byte at 83.6 GB/s, what effective bandwidth (compulsory bytes
  $\/$ time) would the benchmark report? Compare with the measured 519.6 µs (`results/decode_naive.json`): what
  do you conclude?
]

#exercise("medium")[
  *Tolerances.* (a) Compute the unit roundoff $u$ of fp32 and the ratio of the fp32 tolerance to it. How large
  would an output have to be for one fp32 output rounding to reach the tolerance, and what, therefore, is the
  fp32 tolerance actually budgeting for?
  (b) Prove that every output component lies between the minimum and maximum of the corresponding value
  components. (c) Suppose a future test used values drawn from a normal distribution with standard deviation 10.
  How should the fp16 tolerance change, and why?
]

#exercise("medium")[
  *Predict before you measure.* Using @tab:dn-perkey, predict the batched time of the naive kernel for a shape
  with $H_q = 16$, $H_"kv" = 4$, $D = 128$, $L = 8192$, $B = 1$, as a range. Compute the memory-bound lower
  bound for the same shape, and the effective bandwidth your prediction implies. What assumption does your
  prediction rest on, and which measured point warns you that it can fail?
]

#exercise("hard")[
  *Sliding-window attention in the reference.* Some models let each query attend only to the most recent $w$
  keys. Add an optional argument `window: int | None = None` to `reference.attention`, independent of `causal`:
  when set, query position $p$ may attend key position $j$ only if $j > p - w$ (keys older than $w$ positions are
  masked). Combined with `causal=True` this gives the usual causal sliding window. (a) Write the code. (b) Make
  `decode_attention` accept and forward `window`. (c) Write two tests: one showing that a window of at least $L_k$
  changes nothing, and one showing that decode with window $w$ equals decode on the cache sliced to its last $w$
  positions. (d) What would the naive kernel have to change to support a window?
]

#exercise("hard")[
  *Explain the drop.* Design (do not run unless your GPU is free) a set of experiments to decide between
  Hypotheses A and B for the Llama-3-8B drop at $L = 32768$ (@sec:dn-why). For each experiment say what it
  changes, what each hypothesis predicts, and what result would refute it. Use only the repository's existing
  tools (`bench/harness.py`, `decode_attention_naive`, `mx.repeat`).
]

= Glossary <sec:dn-glossary>

#glossary(
  ([Arithmetic intensity of decode], [FLOPs per byte of KV cache read: $4 H_q L D \/ (2 dot H_"kv" L D dot
    "itemsize")$, i.e. $H_q \/ H_"kv"$ for fp16. Far below the ridge of current GPUs, so decode is
    memory-bound.]),
  ([Attention weights], [The softmax of a query's scaled scores over all keys: non-negative, summing to 1. The
    output is the weights' average of the value vectors.]),
  ([Autoregressive generation], [Producing text one token at a time, each new token computed from all previous
    ones and then appended to the input.]),
  ([Batch $B$], [The number of independent sequences processed together. All our benchmarks use $B = 1$.]),
  ([Causal mask], [The rule that a query at position $p$ may attend only keys at positions $<= p$; implemented
    by setting forbidden scores to $-infinity$ before the softmax.]),
  ([Compulsory traffic], [The bytes any implementation must move between DRAM and the GPU: for decode, every
    key and value of the cache once, $Q_"KV" = 2 dot H_"kv" dot L dot D dot "itemsize"$ per layer.]),
  ([Context length $L$], [The number of tokens in the KV cache, i.e. the number of keys a decode query attends
    to.]),
  ([Decode], [The generation phase in which one new token per sequence is processed, attending to the KV cache
    of all previous tokens.]),
  ([Dot-product similarity], [$q dot k = sum_d q_d k_d$: large when two vectors point the same way. Attention's
    score function.]),
  ([DVFS], [Dynamic voltage and frequency scaling: the power manager lowers a processor's clock (and voltage)
    when idle and raises it under sustained load. Makes short GPU kernels slower on a "cold" GPU.]),
  ([Effective bandwidth], [Compulsory bytes divided by measured time. It can exceed the bytes actually moved
    per second when caches serve repeated reads, and it ignores extra traffic such as scratch buffers.]),
  ([Embedding], [The vector that replaces a token at the model's input.]),
  ([Grouped-query attention (GQA)], [$H_q$ query heads share $H_"kv" < H_q$ KV heads; query head $h$ uses KV head
    $floor(h \/ G)$. Shrinks the KV cache by a factor $G$.]),
  ([Group size $G$], [$H_q \/ H_"kv"$: the number of query heads sharing one KV head. `GROUP` in the kernel.]),
  ([Head], [One independent attention computation inside a layer, with its own projections.]),
  ([Head dimension $D$], [The length of each query, key and value vector within a head (64 or 128 in our
    shapes).]),
  ([Hidden vector $bold(x)_j$], [A token's current vector at a given layer; its length is the model width
    $d_"model"$.]),
  ([Hot / cold GPU], [A GPU that has (hot) or has not (cold) been kept busy just before a measurement; with DVFS,
    short kernels run up to about twice as fast hot (bug \#9).]),
  ([KV cache], [The stored keys and values of all previous tokens, one $(B, H_"kv", L, D)$ tensor each for K and
    V per layer, so decode does not recompute them.]),
  ([Lower-right alignment], [The causal-mask convention for $L_q < L_k$: the queries are the *last* $L_q$
    positions, so query $i$ may attend key $j$ iff $j <= i + L_k - L_q$. Used by our reference and by MLX.]),
  ([Memory-bound decode], [Decode attention's time is set by reading the KV cache from DRAM; its lower bound is
    KV bytes $\/$ memory bandwidth.]),
  ([Multi-head attention (MHA)], [$H_q = H_"kv"$: every query head has its own keys and values.]),
  ([Multi-query attention (MQA)], [$H_"kv" = 1$: all query heads share one KV head.]),
  ([Prefill], [The phase that processes the whole prompt at once, filling the KV cache; many queries, causal
    mask.]),
  ([Projection matrices], [$W_Q$, $W_K$, $W_V$: learned matrices that map a token's hidden vector to its query,
    key and value for one head.]),
  ([Query, key, value], [The three vectors attention computes per token and head: the query asks, keys are
    matched against it, values are averaged.]),
  ([Scale $1 \/ sqrt(D)$], [Multiplies scores so that their variance is 1 when query and key components have unit
    variance; prevents softmax saturation at large $D$.]),
  ([Scaled dot-product attention], [$"softmax"(Q K^top \/ sqrt(D)) V$, row by row.]),
  ([Scratch buffer], [Temporary device memory a kernel needs while it runs; in MLX custom kernels, declared as
    an extra output (`scores` here).]),
  ([Token], [The unit of text a language model works with — a word or piece of a word, identified by an integer.]),
  ([Transformer layer], [One repeated block of a language model; it contains an attention step and other steps.
    Each layer has its own KV cache.]),
  ([Uncoalesced access], [A SIMD-group load whose 32 lanes read addresses far apart (here $2D$ bytes), so the
    memory system cannot merge them into a few wide transfers (Chapter 0).]),
)

= Further reading <sec:dn-further-reading>

- A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin. "Attention Is
  All You Need." _NeurIPS_ 2017. arXiv:1706.03762. The paper that introduced the transformer, scaled dot-product
  attention with the $1 \/ sqrt(D)$ scale, and multi-head attention.
- N. Shazeer. "Fast Transformer Decoding: One Write-Head is All You Need." 2019. arXiv:1911.02150. Introduces
  multi-query attention and makes the memory-bandwidth argument for decode that this chapter's roofline
  reproduces.
- J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebrón, S. Sanghai. "GQA: Training Generalized
  Multi-Query Transformer Models from Multi-Head Checkpoints." 2023. arXiv:2305.13245. Introduces grouped-query
  attention, the interpolation between MHA and MQA used by all three of our model shapes.
- M. Milakov, N. Gimelshein. "Online normalizer calculation for softmax." arXiv:1805.02867, 2018 (already in
  Chapter 1's further reading). The single-pass softmax that Chapter 3 builds on.

#appendix[
= Solutions to exercises <sec:dn-solutions>

#solution[
  (a) Scores: $q dot k = (2, 0, 0)$, scaled by $1 \/ sqrt(2)$: $(1.41421, 0, 0)$. Exponentials:
  $(4.11325, 1, 1)$, sum $6.11325$. Weights: $(0.673, 0.164, 0.164)$. Output:
  $0.673 dot (1, 0) + 0.164 dot (0, 1) + 0.164 dot (0, -1) = (0.673, 0)$; the contributions of $v_1$ and $v_2$
  cancel because they have equal weight.

  (b) Unscaled scores $(2, 0, 0)$: exponentials $(7.38906, 1, 1)$, sum $9.38906$, weights
  $(0.787, 0.107, 0.107)$, output $(0.787, 0)$. Without the scale the weights are more concentrated on the
  best-matching key. With $D = 2$ the difference is modest, but the unscaled scores' standard deviation grows
  like $sqrt(D)$; at $D = 128$ it would be about 11 times larger than the scaled one, the softmax would put
  almost all weight on one key, and its gradients would vanish during training (#_sec("Scaled dot-product")).
]

#solution[
  (a) Per layer per token: $2 dot H_"kv" dot D dot 2 = 2 dot 4 dot 128 dot 2 = 2048$ bytes (K and V, 2 bytes per
  fp16 element). Whole model: $28 dot 2048 = "57,344"$ bytes (56 KiB).

  (b) $8192 dot "57,344" = "469,762,048"$ bytes $= 448$ MiB.

  (c) $1.5 dot 2^30 \/ "57,344" = "28,086".9$, so 28,086 tokens. (The model's weights would need room too;
  this counts the cache alone.)
]

#solution[
  (a) Intensity is $H_q \/ H_"kv"$: MHA 1 FLOP/byte, GQA 8, MQA 64.

  (b) Bytes $= 2 dot H_"kv" dot L dot D dot 2$. MHA: $2 dot 64 dot 32768 dot 128 dot 2 = "1,073,741,824"$ B
  (1 GiB), $approx 12843.8$ µs at 83.6 GB/s. GQA: $"134,217,728"$ B (128 MiB), $approx 1605.5$ µs. MQA:
  $"16,777,216"$ B (16 MiB), $approx 200.7$ µs.

  (c) MQA: 64 FLOP/byte is right of the ridge, $3.16 times 10^12 \/ (83.6 times 10^9) approx 37.8$ FLOP/byte.
  Its arithmetic is $W = 4 dot 64 dot 32768 dot 128 = "1,073,741,824"$ FLOPs, and $W \/ pi approx 339.8$ µs,
  which exceeds the memory bound of 200.7 µs. The floor is the larger of the two bounds, 339.8 µs. (The compute
  roof is our best fp16 matrix multiply, so this floor is optimistic.)

  (d) With 1-byte elements the bytes halve and the intensity doubles, to $2 H_q \/ H_"kv"$: 2, 16 and 128
  FLOP/byte. The memory bounds halve: $approx 6421.9$, 802.7 and 100.3 µs. MHA and GQA stay memory-bound
  (16 < 37.8); MQA moves further into the compute-bound region, where its floor is still $W \/ pi approx
  339.8$ µs (the arithmetic is unchanged).
]

#solution[
  (a) Query $i$ sits at position $L_k - L_q + i = 4 + i$ and may attend keys $0, dots, 4 + i$: query 0 keys
  0–4, query 1 keys 0–5, query 2 keys 0–6.

  (b) $5 + 6 + 7 = 18$ of 21.

  (c) Top-left alignment ignores the offset $L_k - L_q = 4$: query 0 sees key 0, query 1 keys 0–1, query 2 keys
  0–2, so $1 + 2 + 3 = 6$ of 21 pairs are allowed. The newest token (query 2, at absolute position 6) would miss
  keys 3–6, including its own key: the answer has the right shape and is silently wrong.
]

#solution[
  (a) $q dot k = sum_(i=1)^D q_i k_i$. The terms are independent (different $i$ involve different, independent
  variables), so variances add: $"Var"(q dot k) = sum_i "Var"(q_i k_i)$. For one term, $bb(E)[q_i k_i] = bb(E)[q_i]
  bb(E)[k_i] = 0$ by independence, so $"Var"(q_i k_i) = bb(E)[q_i^2 k_i^2] = bb(E)[q_i^2] bb(E)[k_i^2] = sigma_q^2 sigma_k^2$
  (independence again, and $bb(E)[x^2] = "Var"(x)$ for a zero-mean $x$). Hence $"Var"(q dot k) = D sigma_q^2
  sigma_k^2$.

  (b) $"Var"(c X) = c^2 "Var"(X)$, so we need $c^2 D sigma_q^2 sigma_k^2 = 1$: $c = 1 \/ (sigma_q sigma_k
  sqrt(D))$.

  (c) $c = 1 \/ sqrt(D)$, the standard scale.
]

#solution[
  (a) `b` $= 19 div 12 = 1$, `h` $= 19 mod 12 = 7$, `GROUP` $= 6$, `kvh` $= 7 div 6 = 1$, `n_heads_kv`
  $= 12 div 6 = 2$, `q_off` $= 19 dot 128 = 2432$, `kv_off` $= (1 dot 2 + 1) dot 1000 dot 128 = "384,000"$,
  `s_off` $= 19 dot 1000 = "19,000"$.

  (b) $ell = 5, 261, 517, 773$ (the next, 1029, is $>= 1000$).

  (c) Thread $t$ scores a fourth key iff $t + 3 dot 256 = t + 768 <= 999$, i.e. $t <= 231$: 232 threads score
  four keys, the other 24 score three. $232 dot 4 + 24 dot 3 = 928 + 72 = 1000$. ✓

  (d) Thread 5 reads element `kv_off` $+ 5 dot 128$ and thread 6 reads `kv_off` $+ 6 dot 128$: 128 elements, or
  256 bytes, apart.
]

#solution[
  (a) In phase 2 each thread reads only scores it wrote itself (the loop of line 62 visits the same $ell$ as the
  loop of line 47), and a thread always observes its own earlier writes to the same address in program order.
  Phase 3 reads scores written by other threads, which requires a barrier that orders device memory.

  (b) With `mem_threadgroup`, all threads would still wait at the barrier, but device-memory writes from phase 1
  would not be guaranteed visible to other threads afterwards. A thread in phase 3 could read a stale score
  (whatever the freshly allocated buffer happened to contain), giving a wrong weight. Such races depend on timing
  and hardware details, so the test sweep might pass anyway — tests can show a race exists, never that it does
  not. Correctness here must come from reasoning about the memory model, not from passing tests.

  (c) Their barriers use `mem_flags::mem_threadgroup`, which orders only threadgroup memory (`buf`). They
  synchronize execution but make no promise about the device-memory `scores`.
]

#solution[
  (a) Phase 2 computes one exponential per key: $L$ per threadgroup. Phase 3 computes one per key in each of the
  $D$ active threads: $D L$. Total: $H_q L (1 + D) = 32 dot 4096 dot 129 = "16,908,288"$. One per (head, key)
  would suffice: $H_q L = "131,072"$, so the kernel computes 129 times more exponentials than necessary.

  (b) Phase 1 writes $H_q L dot 4 = 32 dot 4096 dot 4 = "524,288"$ bytes; phase 2 reads the same 524,288 bytes.
  Together 1 MiB, compared with the compulsory KV bytes $2 dot 8 dot 4096 dot 128 dot 2 = "16,777,216"$
  (16 MiB): about 6%. (Phase 3 reads each score once per active SIMD-group on top of that.) The scratch is cheap in
  bytes; its cost is the extra dependent round trips.

  (c) Each of the $H_q = 32$ threadgroups reads all of its KV head's K and V: $32 dot 2 dot 4096 dot 128 dot 2 =
  "67,108,864"$ bytes (64 MiB) of loads issued, $G = 4$ times the compulsory 16 MiB. Streaming 64 MiB at
  83.6 GB/s takes $"67,108,864" \/ (83.6 times 10^9) approx 802.7$ µs, and the benchmark would report
  $"16,777,216" "B" \/ 802.7 "µs" approx 20.9$ GB/s, a quarter of the roof. The measured time, 519.6 µs, is
  faster than that, so 64 MiB were *not* all fetched from DRAM at the roof: at least some of the repeated reads
  must have been served by on-chip caches (64 MiB in 519.6 µs would be 129 GB/s, above the roof).
]

#solution[
  (a) fp32 has 24 significand bits, so $u = 2^(-24) approx 5.96 times 10^(-8)$, and $2 times 10^(-5) \/ u approx
  335.5$. One output rounding reaches the tolerance only for an output of magnitude about 335, far beyond any
  $|"out"_d| <= max_ell |v_(ell, d)|$ of a few units. For outputs up to about 4, output rounding uses at most
  $4u approx 2.4 times 10^(-7)$, about 1/84 of the tolerance. The rest budgets for the float32 arithmetic inside
  the kernel (sums of up to 4096 terms, the GPU's `exp`) compared with the float64 reference.

  (b) $"out"_d = sum_ell p_ell v_(ell, d)$ with $p_ell >= 0$ and $sum_ell p_ell = 1$. Then
  $sum_ell p_ell v_(ell, d) <= sum_ell p_ell max_j v_(j, d) = max_j v_(j, d)$, and symmetrically for the
  minimum. So $"out"_d$ is a convex combination of the $v_(ell, d)$ and lies between their extremes.

  (c) Outputs could now be about 10 times larger, so one output rounding could make an absolute error 10 times
  larger. An absolute tolerance should grow by the same factor, to about $2 times 10^(-2)$ — or, better, the
  test should compare relative to the scale of the values.
]

#solution[
  For $L >= 4096$ the measured cost was 3.27–3.99 ns per (threadgroup, key). The new shape has $H_q dot L = 16
  dot 8192 = "131,072"$ pairs, so the prediction is $"131,072" dot 3.3 "ns" approx 433$ µs to $"131,072" dot
  4.0 "ns" approx 524$ µs. The KV bytes are $2 dot 4 dot 8192 dot 128 dot 2 = "16,777,216"$ (16 MiB), so the
  lower bound is $"16,777,216" "B" \/ 83.6 "GB/s" approx 200.7$ µs, and the prediction implies $"16,777,216" "B"
  \/ 433$–$524$ µs $approx 32$–$39$ GB/s.

  The prediction assumes the time per (threadgroup, key) stays in the same band for a grid of 16 threadgroups and
  this $D$ — an empirical regularity, not a law. The Llama-3-8B point at $L = 32768$ (6.40 ns) shows the band can
  be left without warning.
]

#solution[
  (a), (b) One possible implementation (new code, not from the repository):

  #block(width: 100%, fill: rgb("#f7f7f5"), stroke: 0.5pt + rule-c, inset: 8pt, radius: 2pt)[
  ```python
  def attention(q, k, v, scale=None, causal=False, window=None):
      ...  # unchanged up to and including the scores line
      if causal or window is not None:
          qpos = np.arange(Lq)[:, None] + (Lk - Lq)
          kpos = np.arange(Lk)[None, :]
          allowed = np.ones((Lq, Lk), dtype=bool)
          if causal:
              allowed &= kpos <= qpos
          if window is not None:
              allowed &= kpos > qpos - window
          scores = np.where(allowed, scores, -np.inf)
      p = softmax(scores, axis=-1)
      return np.einsum("bhqk,bhkd->bhqd", p, v)

  def decode_attention(q, k, v, scale=None, window=None):
      q = _np(q)
      return attention(q[:, :, None, :], k, v, scale=scale, window=window)[:, :, 0, :]
  ```
  ]

  Every query keeps at least its own position when `causal=True` and $w >= 1$, so no row is all $-infinity$.
  (Without `causal`, a window still keeps the newest key for the last query; a caller should require $w >= 1$.)

  (c) Tests:

  #block(width: 100%, fill: rgb("#f7f7f5"), stroke: 0.5pt + rule-c, inset: 8pt, radius: 2pt)[
  ```python
  def test_window_at_least_lk_is_a_noop():
      q, k, v = make(1, 4, 2, 9, 16, mx.float32)
      assert np.allclose(ref.decode_attention(q, k, v, window=9),
                         ref.decode_attention(q, k, v))

  def test_decode_window_equals_sliced_cache():
      q, k, v = make(1, 4, 2, 20, 16, mx.float32)
      assert np.allclose(ref.decode_attention(q, k, v, window=5),
                         ref.decode_attention(q, k[:, :, -5:, :], v[:, :, -5:, :]))
  ```
  ]

  The second holds because the decode query is at position $L_k - 1$, so keys $j > L_k - 1 - w$ are exactly the
  last $w$.

  (d) For decode, nothing inside the kernel: pass the last $w$ rows of the cache (a slice) and $L = w$. The kernel
  would only need a change if it had to read the window out of a longer, non-sliced cache: an extra start offset
  added to `kv_off`.
]

#solution[
  One possible plan; each experiment changes one thing.

  + *Reproduce.* Re-run only the Llama-3-8B $L = 16384$ and $32768$ points several times, interleaved, with the
    hot protocol. If the drop is not reproducible, it was noise and neither hypothesis is needed.
  + *Vary the batch.* Time $L = 32768$ with `inner` $= 1, 2, 4, 8$. Hypothesis B (overlap) predicts that the
    per-call time falls as `inner` grows up to some point, and that the drop at $L = 32768$ shows up only once
    `inner` is large enough. Hypothesis A predicts the drop at every `inner` — and single mode (`inner` $= 1$)
    already shows no drop, which counts against A unless single mode hides it behind another limit.
  + *Remove the shared reads.* Make an MHA version of the same problem with `mx.repeat(k, 4, axis=1)` and
    `mx.repeat(v, 4, axis=1)` ($H_"kv" = 32$, $G = 1$). The kernel then issues the same loads, but from four
    *different* copies, so caches can no longer serve repeats. Hypothesis A predicts that at $L = 16384$ this
    version becomes much slower (its re-reads now must come from DRAM: 256 MiB per call), and that at $L =
    32768$ it is about as slow as the GQA version already is. If the MHA version at $L = 16384$ is no slower,
    cache reuse was not doing much, and A is refuted.
  + *Find the threshold.* Sweep $L$ between 16384 and 32768 in small steps for both Llama-3-8B and an artificial
    shape with fewer KV heads but the same per-head size. A threshold that follows the *total* cache size supports
    A; one that follows nothing obvious points elsewhere.

  Keep working sets under about 1.5 GB: the repeated MHA cache at $L = 32768$ is 256 MiB for K plus 256 MiB for V.
  Batched timing re-uses the same inputs, so this is affordable once; do not create several copies.
]
]
