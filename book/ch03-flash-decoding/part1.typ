// part1.typ — Chapter 3, first part: learning objectives, prerequisites, motivation, the online softmax
// (derivation, worked example on scores [2, 1, 3]), the proof that it is exact, and the merge rule
// (proof, associativity and commutativity, identity element, numerical stability).
// Measured numbers: results/decode_flash.json (summary.<shape>.gbps_at_Lmax and the batched L = 32768 rows),
// results/bandwidth.json summary.peak_read_gbps (83.6 GB/s), results/decode_naive.json (recall only).
// Every other number is arithmetic shown in the text. The worked examples were checked in Python (float64).
// Listings: `git show a0b60be:<path>`, line ranges stated in each caption.
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
#import "@preview/cetz:0.4.2"
// Keep the unit "GB/s" on one line (a line may otherwise break after the slash).
#show "GB/s": it => box(it)

// Keep short callouts on one page (a callout split after its title reads badly).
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

= Learning objectives

#objectives(
  [Derive the *online softmax* — a one-pass recurrence that keeps a *running maximum* $m$, a *running sum*
    $z$ and an unnormalized output $"acc"$ — from the definition of softmax, and run it by hand on a few
    scores.],
  [Prove by induction that the online softmax computes *exactly* the same attention output as the two-pass
    definition, and say precisely what "exactly" means in floating point.],
  [State the *merge rule* for two *partial states* $(m, z, "acc")$ over disjoint sets of keys, prove it, and
    prove that it is associative and commutative with identity $(-infinity, 0, 0)$ — a *monoid* — so that the
    keys may be split among threads and threadgroups in any way at all.],
  [Read a one-pass decode kernel in which the 32 lanes of a SIMD-group split each key row, so that one row is
    one coalesced read, and explain how *split-K* (*flash decoding*) raises the number of threadgroups and why
    it needs a second, merge kernel.],
  [Compute the bytes a kernel *really* moves, including the redundant traffic grouped-query attention can
    cause, and use that arithmetic to explain a measured slowdown.],
  [Explain a *register-pressure* cliff, why register arrays need compile-time indices, and how loop bounds
    decide whether a loop is unrolled — and say which parts of that explanation we measured and which we
    inferred.],
  [Read the chapter's optimization log and bandwidth figures: place each kernel version as a percentage of
    the 83.6 GB/s roof, compare it with MLX's built-in kernel, and explain why short contexts are bound by
    fixed overheads rather than bandwidth.],
)

= Prerequisites and where this fits <sec:ch3-prereq>

This chapter leans on all three earlier ones; it re-teaches none of them, but it points back to the exact
section whenever it uses something.

From *Chapter 0* you need the Metal execution model — threads, threadgroups and 32-lane SIMD-groups
(Section 0.5) — coalescing and Little's law (Sections 0.6.2–0.6.4), the roofline (Section 0.7), and the rules
for timing GPU code, in particular *batched* versus *single-dispatch* timings (Section 0.8.5). From
*Chapter 1* you need reductions and the two algebraic facts that make them parallel: *associativity*, the
license to regroup (Section 1.6.2), and the *identity element*, the value a reduction starts from
(Section 1.6.3); the warning that floating-point addition is only approximately associative
(Section 1.6.4); `simd_sum` (Section 1.9); and above all *softmax*: its definition, why we subtract the
maximum (*shift invariance*, Section 1.12.3) and its worked example (Section 1.12.4). From *Chapter 2* you
need decode attention itself: one query per head attends to all $L$ keys and values of the *KV cache*
(Section 2.7), the cache layout (Section 2.7.4), grouped-query attention, in which $G = H_q \/ H_"kv"$
query heads share one KV head (Section 2.6), the argument that decode is memory-bound (Section 2.8), and
the naive kernel with its diagnosis (Sections 2.10 and 2.12.5). We also keep Chapter 2's *hot-GPU* timing
protocol (Section 2.12.1).

From mathematics you need only the rules of exponents — $e^(a + b) = e^a e^b$ and $e^(-a) = 1 \/ e^a$ — sums,
and proof by induction, which you have met in any discrete-mathematics course.

*Where this fits.* M0 measured the machine: our M2 reads memory at a median of 83.6 GB/s
(`results/bandwidth.json`, `summary.peak_read_gbps`). M1 built the toolbox: elementwise kernels, reductions,
softmax. M2 defined attention, wrote a float64 reference, and wrote a naive decode kernel that is correct
but slow. *M3 (this chapter)* makes decode attention fast. It does so in six measured steps, versions v1 to
v6, each a benchmarked variant in the repository, and it tells the story of the bugs and rejected
hypotheses we met on the way (entries \#10–\#15 of the project's lab notebook, `PROGRESS.md`). Everything rests on one piece of mathematics, the online softmax and
its merge rule, which this first part of the chapter develops in full. M4 will store the cache in pages,
M5 will compress it, M6 implements multi-head latent attention and M7 runs our kernels in a real model; each
of them reuses the kernels and the algebra of this chapter.

#key-idea[
  Chapter 2 ended with three things to fix: too few threadgroups, uncoalesced key reads, and a round trip of
  the scores through device memory. All three fixes depend on being able to compute a softmax-weighted sum
  *in pieces* — one key at a time, or one chunk of keys per threadgroup — and to combine the pieces later.
  The online softmax and its merge rule are what make that possible, and *exactly* possible, not
  approximately.
]

= Motivation <sec:ch3-motivation>

Chapter 2's naive kernel was correct and slow. In this chapter's benchmark run (`results/decode_flash.json`,
batched timings, $B = 1$, float16, every implementation interleaved over three rounds; the protocol is
described with the results), at the longest context we measure, $L = 32768$, it reached

#align(center, _tbl(
  (auto, auto, auto, auto),
  align: (left, right, right, right),
  table.header([*shape*], [*naive kernel (v0)*], [*MLX SDPA*], [*v0 as % of the roof*]),
  [`llama3.2-1b`], [18.3 GB/s], [76.9 GB/s], [21.8%],
  [`qwen2.5-1.5b`], [26.0 GB/s], [68.9 GB/s], [31.1%],
  [`llama3-8b`], [19.2 GB/s], [81.6 GB/s], [23.0%],
))

where "SDPA" is MLX's built-in `mx.fast.scaled_dot_product_attention`, our reference point for "what this
machine can do", and the roof is the 83.6 GB/s measured read bandwidth. (These differ by a few percent from
the numbers Chapter 2 reported from `results/decode_naive.json` — for example 19.2 rather than 20.0 GB/s for
the naive kernel on `llama3-8b` — because they come from a separate run; Chapter 0 measured run-to-run noise
of the same order.)

Take the largest shape. Its float16 KV cache at $L = 32768$ is $2 times 8 times 32768 times 128 times
2 = "134,217,728"$ bytes (Section 2.7.4). Reading those bytes once at the roof takes
$"134,217,728" thin\/thin (83.6 times 10^9) "s" approx 1605.5$ µs. The naive kernel took a median of 6975 µs, SDPA
1646 µs: SDPA is within 3% of the bound, and the naive kernel is $6975 \/ 1646 approx 4.2$ times slower than
it. Since decode is memory-bound for every shape we care about (Section 2.8), the goal is simple to state and
hard to reach:

#align(center)[*read every byte of the KV cache once, at 83.6 GB/s.*]

By the end of the chapter our kernels get there. The dispatcher we call `auto` reaches 81.2, 69.7 and
86.2 GB/s on the three shapes at $L = 32768$, between 1.01 and 1.06 times SDPA's bandwidth on the same run.
(The last number is above the 83.6 GB/s roof; the results section explains how a measured "effective"
bandwidth can do that.) The path there is not a straight line. The first idea that sounds obviously right,
splitting the work across more threadgroups, at first made the kernel *slower*, and one of the fastest
intermediate versions fell off a cliff when the group size went from 5 to 6. Each of those surprises is a
lesson about GPUs, and each is told in the order we met it.

The path starts, though, with a piece of mathematics. Recall how the naive kernel computed one head's output
(Section 2.10.1, @fig:ch3-three-passes-why below): phase 1 computed and stored all $L$ scores; phase 2 found
their maximum and the softmax denominator; phase 3 walked the keys again to form the weighted sum of
values. Three phases, two barriers, a scratch buffer — and none of it optional, *as long as we compute the
softmax the way Chapter 1 defined it*, because the output needs the denominator and the denominator needs the
maximum. The *online softmax* removes that dependency: it computes the same output in *one* pass over the
keys, holding only a few numbers per head. Its *merge rule* then lets many threads, and many threadgroups,
each process a different part of the keys and combine their results afterwards. Together these are the core of
the *flash-decoding* design. This part of the chapter derives both, proves them exact, and checks them by
hand; parts two and three turn them into kernels.

= Online softmax <sec:ch3-online>

== Why the textbook softmax needs several passes

Fix one batch index and one query head. The kernel has the query $bold(q)$ and must look at keys
$bold(k)_1, dots, bold(k)_L$ and values $bold(v)_1, dots, bold(v)_L$, each a vector of length $D$. In this
part we number keys from 1, as mathematicians do; the code numbers them from 0. Write
$s_i = lambda thin bold(q) dot bold(k)_i$ for the *score* of key $i$, already multiplied by the scale
$lambda$ (by default $1 \/ sqrt(D)$, Section 2.5.2). Decode attention is the softmax-weighted average of the
values,

$ bold(o) = sum_(i=1)^L p_i bold(v)_i, quad quad p_i = e^(s_i - M) / Z, quad quad
  M = max_(1 <= i <= L) s_i, quad quad Z = sum_(i=1)^L e^(s_i - M), $ <eq:ch3-two-pass>

the max-subtracted form of Chapter 1 (Section 1.12.3): subtracting the maximum $M$ changes nothing
mathematically and makes every exponent $s_i - M <= 0$, so nothing overflows.

Read @eq:ch3-two-pass as a recipe and count the dependencies. Every weight $p_i$ needs $Z$, and $Z$ needs
$M$, and $M$ is a maximum over *all* $L$ scores. So the computation cannot produce a single weight until it
has seen every key once (to find $M$); it cannot finish $Z$ until it has seen every key a second time; and it
can only then form $bold(o)$, which needs every value. That is exactly the shape of the naive kernel: a pass
for the maximum (folded into phase 1, which computes the scores), a pass for $Z$ (phase 2), a pass for
$bold(o)$ (phase 3), and the scores parked in device memory between them, because there are too many to keep
on chip.

#figure(
  kind: image,
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let small(s, body) = text(size: s, font: sans-font, body)
    let pass(x0, x1, y, title, body, fill, stroke) = {
      rect((x0, y), (x1, y + 1.1), fill: fill, stroke: 0.6pt + stroke, radius: 2pt)
      content(((x0 + x1) / 2, y + 0.8), small(7pt, strong(title)))
      content(((x0 + x1) / 2, y + 0.35), small(6.4pt, body))
    }
    let arr(a, b) = line(a, b, stroke: 0.6pt + ink-2, mark: (end: ">", size: 0.15))
    // two-pass (naive) row
    content((-0.1, 2.75), anchor: "east", small(7pt, [two-pass\ (Ch. 2)]))
    pass(0, 3.3, 2.2, [pass 1: all scores], [$s_i$ for $i = 1..L$; then $M$], rgb("#f3f2ee"), ink-2)
    arr((3.3, 2.75), (3.7, 2.75))
    pass(3.7, 7.0, 2.2, [pass 2: denominator], [$Z = sum e^(s_i - M)$ (needs $M$)], rgb("#f3f2ee"), ink-2)
    arr((7.0, 2.75), (7.4, 2.75))
    pass(7.4, 10.7, 2.2, [pass 3: output], [$bold(o) = sum e^(s_i - M) bold(v)_i \/ Z$], rgb("#f3f2ee"), ink-2)
    rect((0, 1.55), (10.7, 1.95), fill: warn-soft, stroke: 0.5pt + warn)
    content((5.35, 1.75), small(6.4pt, text(fill: warn)[scores $s_1, dots, s_L$ stored in device memory between passes]))
    // online row
    content((-0.1, 0.55), anchor: "east", small(7pt, [online\ (this chapter)]))
    pass(0, 10.7, 0, [one pass: for $i = 1, dots, L$ read $bold(k)_i$, $bold(v)_i$ once],
      [update a running state $(m, z, "acc")$ held in registers; at the end $bold(o) = "acc" thin\/thin z$], accent-soft, accent)
  }),
  caption: [The textbook softmax needs the maximum before the denominator and the denominator before the
    output, so a direct implementation makes three passes over the keys and stores the scores in between
    (the naive kernel of Section 2.10). The online softmax makes one pass and keeps only a running state.],
) <fig:ch3-three-passes-why>

The way out is to stop insisting that we know the true maximum before we start. We will *guess* a
maximum — the largest score seen so far — use it, and repair our sums whenever the guess turns out to be
wrong. The repair is cheap because of one identity.

== The rescaling identity

Suppose we have accumulated a sum of exponentials relative to some reference value $m$,

$ z = sum_(i in S) e^(s_i - m), $

over a set $S$ of keys, and we now want the same sum relative to a different reference $m'$. Since
$e^(s_i - m') = e^((s_i - m) + (m - m')) = e^(s_i - m) dot e^(m - m')$ for every $i$, the factor $e^(m - m')$
is the same for every term, and it comes out of the sum:

$ sum_(i in S) e^(s_i - m') = e^(m - m') dot sum_(i in S) e^(s_i - m) = e^(m - m') dot z. $ <eq:ch3-rescale>

Changing the reference from $m$ to $m'$ is *one multiplication* of the old sum, not a recomputation of its
terms. We call this *rescaling* and $c = e^(m - m')$ the *rescale factor*. The same holds, coordinate by
coordinate, for a weighted sum of vectors $sum_(i in S) e^(s_i - m) bold(v)_i$: multiply the whole vector by
the same $c$. This is shift invariance (Section 1.12.3) seen from the other side: Chapter 1 used it to say the
reference does not matter for the *final* answer; here we use it to *change* the reference of a partial sum in
the middle of a computation.

== The recurrence

Process the keys in order, $i = 1, 2, dots, L$, and after key $j$ keep three quantities, the *running state*:

- $m_j$, the *running maximum*: the largest score among the keys seen so far;
- $z_j$, the *running sum*: the sum of $e^(s_i - m_j)$ over the keys seen so far — the softmax denominator of
  the keys seen so far, relative to the current maximum;
- $"acc"_j$, the *accumulator*: the sum of $e^(s_i - m_j) bold(v)_i$ over the keys seen so far, a vector of
  length $D$. It is the output *before* the division by the denominator, so we call it *unnormalized*.

Before any key has been seen, the maximum of an empty set of scores is $-infinity$ — the identity element of
$max$ (Section 1.6.3) — and the two sums are empty, so they are $0$, the identity of $+$:

$ m_0 = -infinity, quad quad z_0 = 0, quad quad "acc"_0 = bold(0). $ <eq:ch3-init>

When key $j$ arrives with score $s_j$ and value $bold(v)_j$, the maximum may grow. Compute the new maximum
first, then rescale the old sums to it with @eq:ch3-rescale, and add the new key's own term, which relative to
the new maximum is $e^(s_j - m_j)$:

$ m_j &= max(m_(j-1), s_j), \
  c_j &= e^(m_(j-1) - m_j), \
  z_j &= c_j dot z_(j-1) + e^(s_j - m_j), \
  "acc"_j &= c_j dot "acc"_(j-1) + e^(s_j - m_j) dot bold(v)_j . $ <eq:ch3-update>

After the last key, divide once:

$ bold(o) = "acc"_L \/ z_L. $ <eq:ch3-final>

That is the whole *online softmax*: @eq:ch3-init, then @eq:ch3-update once per key, then @eq:ch3-final.
"Online" is the algorithms term for a method that consumes its input one item at a time and never needs to
look back: each key and each value is read exactly once, used immediately, and can then be forgotten. No
scores are stored. The state is two numbers plus one $D$-vector per query head, independent of $L$.

Two cases in @eq:ch3-update are worth seeing separately.

- *The maximum does not change* ($s_j <= m_(j-1)$). Then $m_j = m_(j-1)$, $c_j = e^0 = 1$, and the update
  just adds the new term $e^(s_j - m_j)$, a number in $(0, 1]$. This is the common case.
- *The maximum changes* ($s_j > m_(j-1)$). Then $m_j = s_j$, the new key's own term is $e^0 = 1$, and
  $c_j = e^(m_(j-1) - s_j) < 1$ shrinks everything accumulated so far, because every old term was measured
  against a maximum that was too small.

The first update, $j = 1$, is a special case of the second: $m_0 = -infinity$ and $c_1 = e^(-infinity) = 0$,
which multiplies the (zero) old sums by zero. We return to this corner — it hides a trap — in the proof.

#aside("How often does the maximum change?")[
  Only when a key's score beats every earlier one: a *record*. If the scores were distinct and arrived in a
  random order, key $j$ would be a record with probability $1 \/ j$ (each of the first $j$ keys is equally
  likely to be the largest of them), so the expected number of records among $L$ keys is
  $1 + 1\/2 + dots + 1\/L approx ln L + 0.577$, about 11 for $L = 32768$. Real scores are not in random order,
  but the point stands: rescaling is usually by $c = 1$. Our kernels do not branch on it; they multiply by
  $c$ every time, which costs one multiplication per accumulator element and keeps all 32 lanes of a
  SIMD-group on the same path.
]

== A worked example by hand <sec:ch3-worked>

Take $L = 3$ keys with scores and (scalar, $D = 1$) values

$ (s_1, s_2, s_3) = (2, 1, 3), quad quad (v_1, v_2, v_3) = (10, 20, 30). $

We need two exponentials, $e^(-1) approx 0.367879$ and $e^(-2) approx 0.135335$; we carry six decimal places
for the weights and sums and four for the accumulator.

*Two passes, by the definition.* The maximum is $M = 3$. The shifted scores are $(-1, -2, 0)$, so the
exponentials are $(0.367879, 0.135335, 1)$ and

$ Z = 0.367879 + 0.135335 + 1 = 1.503214, quad quad
  (p_1, p_2, p_3) = (0.244728, 0.090031, 0.665241), $

$ o = 0.244728 dot 10 + 0.090031 dot 20 + 0.665241 dot 30 = 2.44728 + 1.80061 + 19.95723 approx 24.2051. $

(You have seen this denominator before, rounded to $1.50321$: it is the denominator of Chapter 1's example $(100, 99, 98)$, because
both rows have the same differences from their maximum — shift invariance again.)

*One pass, online.* Start from $(m_0, z_0, "acc"_0) = (-infinity, 0, 0)$ and apply @eq:ch3-update three
times. @tab:ch3-worked records every intermediate value.

- *Key 1* ($s_1 = 2$, $v_1 = 10$). $m_1 = max(-infinity, 2) = 2$. The rescale factor is
  $c_1 = e^(-infinity) = 0$, the new term is $e^(2 - 2) = 1$, so $z_1 = 0 dot 0 + 1 = 1$ and
  $"acc"_1 = 0 dot 0 + 1 dot 10 = 10$. After one key the state says: "the best score is 2; relative to it, the
  weights sum to 1 and the weighted values to 10". Indeed $"acc"_1 \/ z_1 = 10 = v_1$: with one key, attention
  returns that key's value.
- *Key 2* ($s_2 = 1$, $v_2 = 20$). The maximum stays $m_2 = 2$, so $c_2 = e^0 = 1$. The new term is
  $e^(1 - 2) = 0.367879$:
  $z_2 = 1 + 0.367879 = 1.367879$ and $"acc"_2 = 10 + 0.367879 dot 20 = 10 + 7.3576 = 17.3576$.
- *Key 3* ($s_3 = 3$, $v_3 = 30$). A new maximum: $m_3 = 3$, $c_3 = e^(2 - 3) = 0.367879$, and the new term is
  $e^(3 - 3) = 1$. Rescale and add:
  $z_3 = 1.367879 dot 0.367879 + 1 = 0.503214 + 1 = 1.503214$ and
  $"acc"_3 = 17.3576 dot 0.367879 + 1 dot 30 = 6.3855 + 30 = 36.3855$.

*Finish.* $o = "acc"_3 \/ z_3 = 36.3855 \/ 1.503214 approx 24.2051$ — the same as the two-pass answer. And not
only the output agrees: $m_3 = 3 = M$ and $z_3 = 1.503214 = Z$. The running state after the last key *is* the
two-pass maximum and denominator.

#figure(
  _tbl(
    (auto, auto, auto, auto, auto, auto, auto, auto),
    align: (center, center, center, right, right, right, right, right),
    table.header([*step*], [$s_j$], [$v_j$], [$m_j$], [$c_j$], [$e^(s_j - m_j)$], [$z_j$], [$"acc"_j$]),
    [start], [], [], [$-infinity$], [], [], [0], [0],
    [$j = 1$], [2], [10], [2], [0], [1], [1], [10],
    [$j = 2$], [1], [20], [2], [1], [0.367879], [1.367879], [17.3576],
    [$j = 3$], [3], [30], [3], [0.367879], [1], [1.503214], [36.3855],
    [end], [], [], [], [], [], [$o = "acc"_3 \/ z_3$], [24.2051],
  ),
  caption: [The online softmax on scores $(2, 1, 3)$ with values $(10, 20, 30)$, rounded as in the text.
    The final state matches the two-pass maximum $M = 3$, denominator $Z = 1.503214$ and output
    $o approx 24.2051$. A float64 Python run of @eq:ch3-update gives $z_3 = 1.503215$,
    $"acc"_3 = 36.38550$ and $o = 24.20512$.],
) <tab:ch3-worked>

Look at what key 3 did to the earlier work. Before it arrived, $z_2 = 1.367879$ was a perfectly good
denominator for keys 1 and 2 *relative to the maximum 2*. Key 3 raised the maximum to 3, which makes every
earlier term $e^1$ times too big relative to the new reference; multiplying by $c_3 = e^(-1)$ corrects all of
them at once. That single multiplication is the entire trick.

#check[
  Run the online softmax on the same three keys in the order $3, 1, 2$, that is, scores $(3, 2, 1)$ with values
  $(30, 10, 20)$. How many times does the maximum change? What is the state after each key? (Answer: the
  maximum is set once, by the first key, and never changes; the states are $(3, 1, 30)$, then
  $(3, 1.367879, 33.6788)$, then $(3, 1.503214, 36.3855)$ — the same final state as in @tab:ch3-worked.)
]

== In the code

The optimized kernels all share one file of helpers, `decode_common.metal`. Its header comment states the
recurrence in the same names we use — @lst:ch3-common-online is @eq:ch3-update with the indices dropped, since
the code overwrites the state in place.

#block(breakable: false)[
#code-listing("src/metal_attention/kernels/decode_common.metal", lines: "1–12")[
#numbered(1)[```cpp
// decode_common.metal — helpers shared by the optimized decode kernels (Ch. 3).
//
// ONLINE SOFTMAX. To compute  out = sum_l p_l v_l  with  p_l = e^{s_l - M} / Z
// (M = max_l s_l, Z = sum_l e^{s_l - M}) in ONE pass over the keys, keep a
// running state (m, z, acc) over the keys seen so far:
//   m   = max score so far
//   z   = sum of e^{s - m} so far
//   acc = sum of e^{s - m} v so far          (a D-vector, unnormalized)
// When a new score s arrives with value row v:
//   m' = max(m, s);  c = e^{m - m'}  (rescales old terms to the new max)
//   z' = z c + e^{s - m'};   acc' = acc c + e^{s - m'} v
// At the end, out = acc / z. Chapter 3 proves this equals softmax exactly.
```]
] <lst:ch3-common-online>
]

*Lines 3–4* restate @eq:ch3-two-pass (the code writes $l$ for the key index). *Lines 6–8* define the state.
*Lines 10–11* are @eq:ch3-update: `m'`, `c`, `z'` and `acc'` are $m_j$, $c_j$, $z_j$ and $"acc"_j$. *Line 12* is
@eq:ch3-final, and its promise is the subject of the next section. All three state variables are kept in
float32 even when the cache is float16, following Chapter 1's rule "float32 inside, `T` outside"
(Section 1.12.5). The kernels that use this recurrence, starting with version 1, are walked through line by
line in #_sec("Version 1").

#pitfall[
  The rescale factor must multiply *both* running sums. A kernel that rescales $z$ but forgets $"acc"$ (or the
  other way round) still produces finite, plausible-looking numbers; it is simply wrong whenever the maximum
  changes after the first key. In @tab:ch3-worked, forgetting to rescale $"acc"$ at key 3 gives
  $(17.3576 + 30) \/ 1.503214 approx 31.50$ instead of $24.2051$. Only a test against a reference catches it —
  and only if the test's scores are not sorted in decreasing order, because then the maximum never changes
  after the first key and the bug is invisible.
]

= Proof that it is exact <sec:ch3-exact>

A worked example convinces; a proof is what lets us build five more kernel versions on this recurrence
without worrying about it again. We prove that for every $L >= 1$ and every finite scores $s_1, dots, s_L$
(true in decode attention, which has no mask; see Section 2.7.3), the online softmax returns exactly the
output of @eq:ch3-two-pass. "Exactly" means *in real arithmetic*; we discuss floating point afterwards.

== The invariant

The proof is a *loop invariant*: a statement about the state that holds before the loop starts and that
each iteration preserves. For $j = 0, 1, dots, L$ let $I(j)$ be the statement

$ m_j = max_(1 <= i <= j) s_i, quad quad
  z_j = sum_(i=1)^j e^(s_i - m_j), quad quad
  "acc"_j = sum_(i=1)^j e^(s_i - m_j) bold(v)_i, $ <eq:ch3-invariant>

with the conventions that the maximum of no numbers is $-infinity$ and a sum of no terms is zero. In words:
at every moment, the state holds exactly the maximum, the denominator and the unnormalized output of the
keys seen so far, all relative to their own maximum. We prove $I(j)$ for all $j$ by induction on $j$.

== Base case and the $-infinity$ start

For $j = 0$ the right-hand sides of @eq:ch3-invariant are $-infinity$, $0$ and $bold(0)$ by the conventions,
and those are exactly the initial values @eq:ch3-init. So $I(0)$ holds. (The sums are empty, so the
expression $e^(s_i - m_0) = e^(s_i + infinity)$ never actually has to be evaluated.)

== Inductive step

Assume $I(j - 1)$ for some $j >= 1$; we show $I(j)$.

*The maximum.* By the update, $m_j = max(m_(j-1), s_j) = max(max_(i <= j-1) s_i, s_j) = max_(i <= j) s_i$.
(For $j = 1$ this reads $max(-infinity, s_1) = s_1$, which is right.) Note that $m_j$ is finite for every
$j >= 1$, since the scores are.

*The running sum.* There are two cases.

_Case $j >= 2$._ Then $m_(j-1)$ is finite and $c_j = e^(m_(j-1) - m_j)$ is an ordinary positive number. Using
the hypothesis for $z_(j-1)$ and the rescaling identity @eq:ch3-rescale with $m = m_(j-1)$, $m' = m_j$:

$ z_j &= c_j dot z_(j-1) + e^(s_j - m_j)
      = e^(m_(j-1) - m_j) sum_(i=1)^(j-1) e^(s_i - m_(j-1)) + e^(s_j - m_j) \
      &= sum_(i=1)^(j-1) e^(s_i - m_j) + e^(s_j - m_j)
      = sum_(i=1)^j e^(s_i - m_j). $

_Case $j = 1$._ Then $z_0 = 0$, so whatever finite value $c_1$ has, $c_1 dot z_0 = 0$ and
$z_1 = e^(s_1 - m_1) = sum_(i=1)^1 e^(s_i - m_1)$. With the convention $e^(-infinity) = 0$, $c_1 = 0$, which is
finite, so the case is covered — *provided the machine really produces a finite $c_1$*. We come back to this
in a moment.

*The accumulator.* Word for word the same, with $e^(s_i - m) bold(v)_i$ in place of $e^(s_i - m)$: the factor
$c_j$ multiplies a vector, coordinate by coordinate, and the identity holds in each coordinate.

So $I(j - 1)$ implies $I(j)$, and by induction $I(L)$ holds.

== The final division

$I(L)$ says $m_L = M$, $z_L = Z$ and $"acc"_L = sum_(i=1)^L e^(s_i - M) bold(v)_i$, with $M$ and $Z$ exactly as
in @eq:ch3-two-pass. The division is safe: the key $i^*$ that attains the maximum contributes
$e^(s_(i^*) - M) = e^0 = 1$ to $z_L$ and every other term is positive, so $z_L >= 1$. Therefore

$ "acc"_L / z_L = sum_(i=1)^L e^(s_i - M) / Z thin bold(v)_i = sum_(i=1)^L p_i bold(v)_i = bold(o). quad square $

#key-idea[
  The online softmax is not an approximation. After every key, the state $(m_j, z_j, "acc"_j)$ is *exactly*
  the maximum, softmax denominator and unnormalized output of the keys seen so far (@eq:ch3-invariant). The
  final division therefore produces exactly @eq:ch3-two-pass. All the method changes is the *order* of the
  arithmetic.
]

== Any reference point would do; the maximum makes it safe

Look back at the inductive step: it never used the fact that $m_j$ is the *maximum*. The rescaling identity
@eq:ch3-rescale holds for any two finite reference values, so the invariant "$z_j$ and $"acc"_j$ are the sums
relative to $m_j$" would survive *any* rule for choosing $m_j$, and the final division would still give
$bold(o)$, by shift invariance. Choosing the running maximum is what makes the method *numerically* safe:

- every new term $e^(s_j - m_j)$ has exponent $<= 0$, so it lies in $(0, 1]$ and cannot overflow;
- every rescale factor $c_j = e^(m_(j-1) - m_j)$ has exponent $<= 0$, so multiplying by it never makes a
  number bigger;
- one term in $z_j$ is exactly 1 (the current maximum's own term), so $z_j >= 1$ throughout and the final
  division never divides by something tiny.

Without a reference — the "naive" softmax of Chapter 1 — a single score above about $88.7$ makes $e^(s)$
overflow float32 (Section 1.12.2). With the running maximum, the size of the scores no longer matters, only
their differences.

== What "exact" means in floating point

The proof is about real numbers. A GPU computes with rounded float32 arithmetic, and Chapter 1 showed that
rounding makes even addition order-dependent (Section 1.6.4). The online softmax adds the same terms as the
two-pass method, but in a different order and with extra multiplications by $c_j$, so the two results will
usually differ in the last few bits. Neither is "the" correct one; both are within rounding error of the
real-number answer. This is why our tests compare every kernel against the float64 reference of Chapter 2
with a tolerance, not for equality: `tests/test_decode_flash.py` uses (its line 13) an absolute tolerance of
`2e-5` for float32 outputs, `2e-3` for float16 and `1.6e-2` for bfloat16, the same reasoning as Chapter 2's
tolerances (Section 2.11.2).

== The `rescale` helper: avoiding $(-infinity) - (-infinity)$

The case $j = 1$ of the proof needed $c_1 = e^(m_0 - m_1) = e^(-infinity - s_1)$ to come out as a finite number
(it should be 0). In IEEE floating point, $-infinity - s_1 = -infinity$ for finite $s_1$, and
$e^(-infinity) = 0$, so a direct computation works. But there is a neighbouring case where it does not.
The rule we prove next, the merge rule, combines *two* states, and either of them may have seen no keys at
all; then it computes $e^(m - m')$ with $m = -infinity$ and, if the other state is empty too, $m' = -infinity$.
IEEE arithmetic defines $(-infinity) - (-infinity)$ as *NaN* ("not a number"), $e^"NaN"$ is NaN, and
$0 dot "NaN"$ is NaN, not 0 — and NaN spreads through every later operation it touches. One empty partial
state would poison the whole output.

The code therefore never computes $e^(m_"old" - m_"new")$ directly. It calls a helper:

#code-listing("src/metal_attention/kernels/decode_common.metal", lines: "24–29")[
#numbered(24)[```cpp
// Rescale factor e^{m_old - m_new}; written so the very first update
// (m_old = -inf, m_new finite) gives exactly 0 rather than relying on
// e^{-inf} — and never computes (-inf) - (-inf) = NaN.
inline float rescale(float m_old, float m_new) {
    return m_old == -INFINITY ? 0.0f : metal::exp(m_old - m_new);
}
```]
] <lst:ch3-rescale>

*Line 28* tests the one dangerous input explicitly. If the old maximum is $-infinity$, the old state saw no
keys, its sums are 0, and the right factor is 0 — returned without any arithmetic on infinities. Otherwise
$m_"old"$ is finite, $m_"new" >= m_"old"$ is finite too (it is a maximum that includes $m_"old"$), and the
exponent $m_"old" - m_"new" <= 0$ is an ordinary number. The helper implements precisely the convention the
proof assumed, $0 dot e^(-infinity) = 0$, and it does not depend on how a particular `exp` implementation
treats an infinite argument. In the update the *new* term is computed directly as `exp(s - m_new)`, which is
safe because a score $s$ is always finite in our kernels.

#check[
  In the proof's base case, why was it important that $z_0 = 0$ rather than, say, $z_0 = 1$ with
  $m_0 = 0$? Would the online softmax still be exact if we started from $(m_0, z_0, "acc"_0) = (0, 0, bold(0))$?
  (Answer: $z_0 = 0$ and $"acc"_0 = bold(0)$ say "no keys yet"; $z_0 = 1$ would describe a phantom key with score
  $m_0$ and value $bold(0)$, which would take part in the softmax and make the result wrong. Starting from
  $(0, 0, bold(0))$ is still *exact* — the reference value is arbitrary — but not *safe*: the running maximum
  then never drops below 0, so if every score is far below zero, say below $-104$, every term
  $e^(s_i - 0)$ underflows to 0 in float32 and the final division is $0 \/ 0$.)
]

= Merging partial results <sec:ch3-merge>

The online softmax lets *one* worker process all the keys in one pass. A GPU has thousands of threads, and
Chapter 2 diagnosed that one threadgroup per head is far too few (Section 2.12.5). We want to give different
keys to different SIMD-groups, and different *chunks* of keys to different threadgroups, let each run the
recurrence on its own keys, and combine their states at the end. This section proves that we may.

== The state of a set of keys

The invariant @eq:ch3-invariant suggests a definition that no longer mentions an order. For any finite set
$A$ of keys (any subset of ${1, dots, L}$), define its *partial state*

$ phi(A) = (m_A, z_A, "acc"_A), quad
  m_A = max_(i in A) s_i, quad
  z_A = sum_(i in A) e^(s_i - m_A), quad
  "acc"_A = sum_(i in A) e^(s_i - m_A) bold(v)_i, $ <eq:ch3-state>

again with $phi(emptyset) = (-infinity, 0, bold(0))$ for the empty set. In this notation the invariant says that
the online softmax's state after $j$ keys is $phi({1, dots, j})$, and the answer is
$bold(o) = "acc"_A \/ z_A$ for $A$ = all keys. A partial state is a *summary* of a set of keys: $2 + D$ numbers
that, as we now show, contain everything needed to combine that set with any other set.

== The merge rule

Given the states of two sets of keys, define their *merge*

$ (m_1, z_1, "acc"_1) plus.o (m_2, z_2, "acc"_2) = (m, z, "acc"), quad "where" quad
  m &= max(m_1, m_2), \
  z &= e^(m_1 - m) z_1 + e^(m_2 - m) z_2, \
  "acc" &= e^(m_1 - m) "acc"_1 + e^(m_2 - m) "acc"_2, $ <eq:ch3-merge>

with the same convention as before for an empty state: if $m_k = -infinity$, its factor $e^(m_k - m)$ is taken
to be $0$ (this is `rescale(m_k, m)`). Each side is rescaled to the common maximum and the sums are added.

*Theorem (merge).* If $A$ and $B$ are *disjoint* sets of keys ($A inter B = emptyset$), then
$phi(A) plus.o phi(B) = phi(A union B)$.

*Proof.* If either set is empty, say $B$, then $phi(B) = (-infinity, 0, bold(0))$ contributes factor $0$ and
the merge returns $phi(A) = phi(A union B)$. Otherwise all maxima are finite. The maximum component is
$max(m_A, m_B) = max_(i in A union B) s_i = m_(A union B)$. For the running sum, write $m = m_(A union B)$
and use the rescaling identity @eq:ch3-rescale on each part:

$ e^(m_A - m) z_A + e^(m_B - m) z_B
  = sum_(i in A) e^(s_i - m) + sum_(i in B) e^(s_i - m)
  = sum_(i in A union B) e^(s_i - m) = z_(A union B). $

The middle step — splitting one sum over $A union B$ into a sum over $A$ plus a sum over $B$ — is where
disjointness is used: every key of $A union B$ lies in exactly one of the two sets, so it is counted exactly
once. The accumulator is identical with $bold(v)_i$ attached to each term. $square$

#pitfall[
  The merge rule is correct only for *disjoint* key sets. If two workers both process key $i$, the merged
  state counts its term twice, in $z$ *and* in $"acc"$; the output is then a softmax in which key $i$ has
  twice its proper weight — finite, plausible, and wrong. When we split keys among SIMD-groups and
  threadgroups, the index arithmetic must give every key to exactly one worker. For the same reason every key
  must be given to *some* worker: a skipped key is silently dropped from the softmax.
]

== A key is a state: the update is a merge

A single key $j$ is a set with one element, and by @eq:ch3-state its state is
$phi({j}) = (s_j, e^0, e^0 bold(v)_j) = (s_j, 1, bold(v)_j)$. Merge it into the running state:

$ (m_(j-1), z_(j-1), "acc"_(j-1)) plus.o (s_j, 1, bold(v)_j) = (m, z, "acc"), quad "where" quad
  m &= max(m_(j-1), s_j) = m_j, \
  z &= e^(m_(j-1) - m_j) z_(j-1) + e^(s_j - m_j) dot 1, \
  "acc" &= e^(m_(j-1) - m_j) "acc"_(j-1) + e^(s_j - m_j) bold(v)_j, $

which is @eq:ch3-update, term for term. The online softmax is nothing but *folding the merge over the keys
one at a time*:

$ phi({1, dots, L}) = (dots((phi(emptyset) plus.o phi({1})) plus.o phi({2})) plus.o dots) plus.o phi({L}). $

So the merge theorem contains the exactness proof of the previous section as a special case. We kept the
separate proof because it is the one that matches the code of the update loop line by line.

== Associativity, commutativity, identity: a monoid

Chapter 1 explained why a parallel reduction needs an *associative* operator with an *identity element*
(Sections 1.6.2–1.6.3): associativity is the license to regroup a chain of operations into a tree, and the
identity is what a worker with nothing to do contributes. The merge has both — and it is also commutative.

*Associativity:* $(x plus.o y) plus.o w = x plus.o (y plus.o w)$ for any three states. We prove it
directly, for *arbitrary* states, not only those that come from disjoint key sets. Let the states be
$(m_x, z_x, "acc"_x)$, $(m_y, z_y, "acc"_y)$, $(m_w, z_w, "acc"_w)$, write $M = max(m_x, m_y, m_w)$, and
assume first that all three maxima are finite. The maximum component is $max$ of three numbers, which is
associative. For the left side, $x plus.o y$ has maximum $m_(x y) = max(m_x, m_y)$ and sum
$e^(m_x - m_(x y)) z_x + e^(m_y - m_(x y)) z_y$; merging with $w$ rescales that sum by $e^(m_(x y) - M)$:

$ e^(m_(x y) - M) (e^(m_x - m_(x y)) z_x + e^(m_y - m_(x y)) z_y) + e^(m_w - M) z_w
  = e^(m_x - M) z_x + e^(m_y - M) z_y + e^(m_w - M) z_w, $ <eq:ch3-assoc>

because $e^(m_(x y) - M) e^(m_x - m_(x y)) = e^(m_x - M)$, and likewise for $y$. The intermediate maximum
$m_(x y)$ has cancelled completely. The right side, $x plus.o (y plus.o w)$, expands in the same way to the
same symmetric expression @eq:ch3-assoc, with $m_(y w)$ cancelling instead. The accumulator components work
identically. If some maxima are $-infinity$, those states have factor 0 on both sides and drop out of both
(and if all three are $-infinity$, both sides are $(-infinity, 0, bold(0))$). $square$

*Commutativity:* $x plus.o y = y plus.o x$, because @eq:ch3-merge is symmetric in its two arguments ($max$ and
$+$ are commutative).

*Identity element:* $e = (-infinity, 0, bold(0))$ satisfies $e plus.o x = x plus.o e = x$ for every state $x$.
If $m_x$ is finite: the maximum is $max(-infinity, m_x) = m_x$, $e$'s factor is 0 by the convention, and $x$'s
factor is $e^(m_x - m_x) = 1$, so the result is $x$. If $x = e$ as well, `rescale` returns 0 for both and the
result is $(-infinity, 0, bold(0)) = e$ — precisely the case that would have produced NaN without the helper.

A set with an associative binary operation and an identity element is called a *monoid*; with
commutativity, a *commutative monoid*. You know many: integers under $+$ with identity 0, under $max$ with
identity $-infinity$, strings under concatenation with identity the empty string `""` (associative but not commutative). Softmax
states under $plus.o$ are one more, and that single fact is the theoretical foundation of every kernel in this
chapter. (If you have used OCaml's or Java's `fold`/`reduce`, a monoid is exactly what makes a *parallel* fold
safe.)

#key-idea[
  Partial states $(m, z, "acc")$ under the merge $plus.o$ form a commutative monoid with identity
  $(-infinity, 0, bold(0))$, and $phi(A) plus.o phi(B) = phi(A union B)$ for disjoint $A$, $B$. Consequently,
  *however* the keys are divided into disjoint groups, *whatever* order each group is processed in, and
  *however* the groups' states are combined — a chain, a tree, all at once — the result is the state of all
  the keys, and $"acc" thin\/thin z$ is exactly the attention output.
]

== Any split tree works

@fig:ch3-split-trees shows three ways of dividing eight keys that the kernels of this chapter actually use.

#figure(
  kind: image,
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let small(s, body) = text(size: s, font: sans-font, body)
    let colA = (accent-soft, accent)
    let colB = (warn-soft, warn)
    let colN = (rgb("#f3f2ee"), ink-2)
    let keyx(ox, i) = ox + i * 0.58
    let keys(ox, which) = {
      for i in range(8) {
        let c = which(i)
        rect((keyx(ox, i), 3.0), (keyx(ox, i) + 0.48, 3.48), fill: c.at(0), stroke: 0.5pt + c.at(1), radius: 1pt)
        content((keyx(ox, i) + 0.24, 3.24), small(6.5pt, str(i + 1)))
      }
    }
    let sbox(x0, x1, y, c, body) = {
      rect((x0, y), (x1, y + 0.55), fill: c.at(0), stroke: 0.6pt + c.at(1), radius: 2pt)
      content(((x0 + x1) / 2, y + 0.275), small(6.5pt, body))
    }
    let link(a, b) = line(a, b, stroke: 0.35pt + ink-2)
    let arr(a, b) = line(a, b, stroke: 0.6pt + ink-2, mark: (end: ">", size: 0.13))
    // panel titles
    let title(ox, t) = content((ox + 2.27, 4.0), small(7pt, strong(t)))

    // (a) sequential
    let ox = 0
    title(ox, [(a) one sequential pass])
    keys(ox, i => colN)
    sbox(ox + 0.3, ox + 4.25, 1.6, colN, [fold: $x arrow.l x plus.o (s_i, 1, bold(v)_i)$])
    for i in range(8) { link((keyx(ox, i) + 0.24, 3.0), (ox + 2.27, 2.15)) }
    arr((ox + 2.27, 1.6), (ox + 2.27, 0.75))
    sbox(ox + 0.3, ox + 4.25, 0.2, colN, [$phi({1, dots, 8})$])

    // (b) contiguous chunks
    let ox = 5.4
    title(ox, [(b) contiguous chunks])
    keys(ox, i => if i < 4 { colA } else { colB })
    sbox(ox + 0.0, ox + 2.1, 1.6, colA, [$phi({1, dots, 4})$])
    sbox(ox + 2.45, ox + 4.55, 1.6, colB, [$phi({5, dots, 8})$])
    for i in range(4) { link((keyx(ox, i) + 0.24, 3.0), (ox + 1.05, 2.15)) }
    for i in range(4, 8) { link((keyx(ox, i) + 0.24, 3.0), (ox + 3.5, 2.15)) }
    arr((ox + 1.05, 1.6), (ox + 2.0, 0.75))
    arr((ox + 3.5, 1.6), (ox + 2.55, 0.75))
    content((ox + 2.27, 1.18), small(8pt, $plus.o$))
    sbox(ox + 0.3, ox + 4.25, 0.2, colN, [$phi({1, dots, 8})$])

    // (c) interleaved
    let ox = 10.8
    title(ox, [(c) interleaved (strided)])
    keys(ox, i => if calc.rem(i, 2) == 0 { colA } else { colB })
    sbox(ox + 0.0, ox + 2.1, 1.6, colA, [$phi({1, 3, 5, 7})$])
    sbox(ox + 2.45, ox + 4.55, 1.6, colB, [$phi({2, 4, 6, 8})$])
    for i in range(8) {
      let tx = if calc.rem(i, 2) == 0 { ox + 1.05 } else { ox + 3.5 }
      link((keyx(ox, i) + 0.24, 3.0), (tx, 2.15))
    }
    arr((ox + 1.05, 1.6), (ox + 2.0, 0.75))
    arr((ox + 3.5, 1.6), (ox + 2.55, 0.75))
    content((ox + 2.27, 1.18), small(8pt, $plus.o$))
    sbox(ox + 0.3, ox + 4.25, 0.2, colN, [$phi({1, dots, 8})$])
  }),
  caption: [Three ways to divide eight keys (colours mark which worker owns a key). (a) One worker folds the
    merge over the keys one by one: the online softmax. (b) Contiguous chunks, each folded by its own
    worker, then merged: how the split-K kernels divide keys among threadgroups. (c) Interleaved keys, as when
    SIMD-group $g$ of a threadgroup takes keys $g, g + n, g + 2n, dots$: the sets are disjoint but not
    contiguous, and commutativity makes that harmless. All three end in the same state.],
) <fig:ch3-split-trees>

Panel (b) is the idea behind *split-K*, the technique at the heart of *flash decoding*: cut one head's key
sequence (the "K" in the name is the dimension being reduced over — here, the keys) into $S$ contiguous
chunks called *splits*, give each split to its own threadgroup, which writes its partial state to memory, and
merge the $S$ states in a second, small kernel. Panel (c) is how the first optimized kernel divides keys
among the SIMD-groups *within* one threadgroup. Both are just different bracketings and orderings of the same
monoid fold, so the theorem covers both. Why split-K pays off on a GPU, and why it at first did not, is the
subject of the second part of this chapter.

*Merging many states at once.* When there are $n$ states to combine — the $n$ SIMD-groups of a threadgroup, or
the $S$ splits of a head — the kernels do not merge them pairwise. They first find the overall maximum and
then rescale every state to it in one sweep:

$ M = max_(1 <= g <= n) m_g, quad quad
  Z = sum_(g=1)^n e^(m_g - M) z_g, quad quad
  "Acc" = sum_(g=1)^n e^(m_g - M) "acc"_g . $ <eq:ch3-nway>

This is the $n$-fold merge $x_1 plus.o x_2 plus.o dots plus.o x_n$ written out: by the associativity
computation @eq:ch3-assoc, every intermediate maximum cancels, and only the factors $e^(m_g - M)$ against the
global maximum remain. It costs one pass over the states for $M$ and one for the sums. The header of
`decode_common.metal` records the merge rule and the identity element next to the recurrence:

#code-listing("src/metal_attention/kernels/decode_common.metal", lines: "14–17")[
#numbered(14)[#show raw.where(block: true): set text(size: 7pt)
```cpp
// MERGE. Two states over DISJOINT key sets combine the same way:
//   m = max(m1, m2); z = z1 e^{m1-m} + z2 e^{m2-m}; acc = acc1 e^{m1-m} + acc2 e^{m2-m}
// A state that saw no keys is (−inf, 0, 0), and e^{−inf − m} = 0 makes it a
// no-op — provided at least one state saw a key (m finite).
```]
] <lst:ch3-common-merge>

*Line 14* states the disjointness condition, *line 15* is @eq:ch3-merge, and *lines 16–17* the identity
element and its proviso. The proviso is the only condition under which the final division could fail: if
*no* state saw a key, $Z = 0$ and $"Acc" thin\/thin Z$ is $0 \/ 0$. That cannot happen for a decode call with $L >= 1$,
since some worker owns key 1. Empty states do occur, though. In the first optimized kernel a threadgroup has
several SIMD-groups striding over the keys, and with $L = 1$ (a case in the test sweep) every SIMD-group but
the first sees no key at all and contributes the identity. (For splits, the Python wrapper goes one step
further and drops any split that would be empty before launching, so the merge kernel only meets the
identity if it is called by hand.)

== Numerical stability of the merge

The arguments that made the online update safe carry over to @eq:ch3-merge and @eq:ch3-nway unchanged.

- *No overflow.* Every factor $e^(m_g - M)$ has exponent $<= 0$, so it lies in $[0, 1]$; rescaling never
  enlarges anything. Each $z_g$ is a sum of terms in $(0, 1]$, so a state over $n_A$ keys has
  $1 <= z <= n_A$, and every coordinate of its $"acc"$ is at most $n_A$ times the largest value in absolute
  value. For $L = 32768$ that is a factor of $32768 = 2^15$ — nowhere near float32's limit of about
  $3.4 times 10^38$.
- *No tiny denominator.* The state whose maximum equals $M$ gets factor $e^0 = 1$ and has $z_g >= 1$, so
  $Z >= 1$ in exact arithmetic. The final division is by a number of moderate size.
- *Underflow is harmless.* A factor $e^(m_g - M)$ underflows when the gap $M - m_g$ is large: the smallest
  normal float32 is $2^(-126) approx 1.18 times 10^(-38)$, and $ln(1.18 times 10^(-38)) approx -87.3$, so
  once the gap exceeds about 87 the factor becomes subnormal and then 0. But then *every* key of that state has
  a weight below $e^(-87)$ relative to the maximum key's weight of 1, while float32 keeps only 24 significant
  bits, so anything smaller than $2^(-24) approx 6 times 10^(-8)$ relative to the total is lost in rounding
  anyway. Dropping such a state changes the result by less than rounding already does.

The test `test_large_logits_stay_finite` in `tests/test_decode_flash.py` exercises exactly this: it runs every
optimized kernel with the scale set to 40 instead of $1 \/ sqrt(64) = 0.125$. With standard-normal $D = 64$
query and key vectors, a raw dot product has variance $D = 64$, standard deviation 8 (the argument of
Section 2.5.2), so the scaled scores are typically in the hundreds — far beyond the $88.7$ at which a
reference-free $e^s$ overflows. The test asserts that every output is finite and within $10^(-4)$ of the
float64 reference.

== Checking the merge by hand

Return to the three keys of @tab:ch3-worked and split them two different ways.

*Split $A = {1, 2}$, $B = {3}$.* The state of $A$ is the online state after two keys,
$phi(A) = (2, 1.367879, 17.3576)$, and $phi(B) = (3, 1, 30)$. Merge: $m = 3$, the factor for $A$ is
$e^(2 - 3) = 0.367879$ and for $B$ is $e^0 = 1$, so

$ z = 0.367879 dot 1.367879 + 1 = 1.503214, quad quad
  "acc" = 0.367879 dot 17.3576 + 30 = 36.3855, $

the same final state as before — unsurprisingly, since this split *is* the online pass's last step.

*Split $A' = {1}$, $B' = {2, 3}$.* Now $phi(A') = (2, 1, 10)$, and for $B'$ the maximum is 3, so
$z_(B') = e^(1 - 3) + e^0 = 1.135335$ and $"acc"_(B') = 0.135335 dot 20 + 30 = 32.7067$. Merge: $m = 3$, the factor
for $A'$ is $e^(-1) = 0.367879$, for $B'$ it is 1:

$ z &= 0.367879 dot 1 + 1.135335 = 1.503214, \
  "acc" &= 0.367879 dot 10 + 32.7067 = 3.6788 + 32.7067 = 36.3855. $

Again $o = 36.3855 \/ 1.503214 approx 24.2051$. In exact arithmetic the two splits produce identical states;
in rounded arithmetic they can differ in the last digit, because the same terms are rounded and added in a
different order (Section 1.6.4). Carry only five decimal places (so $e^(-1) approx 0.36788$, $e^(-2) approx 0.13534$) and you will see exactly that happen to $"acc"$: $36.38551$ one way, $36.38560$ the other. ($z$ happens to come out as $1.50322$ both ways.)

#check[
  (a) Verify by hand that merging in the order $phi({3}) plus.o (phi({1}) plus.o phi({2}))$ gives the same
  state. (b) A colleague proposes to merge two states by averaging their outputs,
  $bold(o) = (bold(o)_A + bold(o)_B) \/ 2$ with $bold(o)_A = "acc"_A \/ z_A$. Show with $A = {1, 2}$, $B = {3}$ that
  this is wrong. (Answer: (a) $phi({1}) plus.o phi({2}) = (2, 1.367879, 17.3576)$, then merging with
  $(3, 1, 30)$ is the computation above. (b) $o_A = 17.3576 \/ 1.367879 approx 12.689$ and $o_B = 30$; their
  average is $21.34$, not $24.2051$. A plain average ignores how much softmax mass each part carries. To
  combine normalized outputs correctly you would need each part's $m$ and $z$ anyway — which is why the
  kernels keep partial states unnormalized and divide exactly once, at the very end.)
]

With the online softmax and the merge rule proven, we have the mathematical license for everything that
follows: one pass over the cache instead of three, keys divided among the lanes, SIMD-groups and threadgroups
of the GPU in whatever way performs best, and a small final merge. The rest of the chapter is about which
division actually performs best on our M2 — and about measuring carefully enough to find out.
