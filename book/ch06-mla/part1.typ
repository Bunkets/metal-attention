// part1.typ — Chapter 6, first part: learning objectives, prerequisites, motivation (KV bytes per token),
// low-rank compression of the KV cache (with a worked example by hand), RoPE (relative-position proof) and why
// it blocks absorption, decoupled RoPE, and the weight-absorption derivation.
// Measured numbers: results/decode_mla.json ("models" and "memory" entries; metadata.memory_size_bytes,
// metadata.max_recommended_working_set_bytes). Every other number is arithmetic shown in the text.
// Listings (verbatim, commit 8b8b894): src/metal_attention/reference.py lines 90–100, 103–115, 118–131,
// 134–137, 140–156; tests/test_mla.py lines 26–34, 51–56.
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
#import "@preview/cetz:0.4.2"
// Keep the unit "GB/s" on one line.
#show "GB/s": it => box(it)
// One code size for every listing of the chapter.
#show raw.where(block: true): set text(size: 7pt)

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

#let _blue = rgb("#2a78d6")
#let _green = rgb("#1a7f55")
#let _orange = rgb("#c4561f")
#let _purple = rgb("#7a4fb5")
#let _ink = rgb("#52514e")
#let _grey = rgb("#f3f2ee")

// Shorthands for the chapter's symbols.
#let WDKV = $W_"DKV"$
#let WUK = $W_"UK"$
#let WUV = $W_"UV"$
#let WKR = $W_"KR"$
#let dc = $d_c$
#let dr = $d_r$
#let dn = $d_n$
#let dv = $d_v$

= Learning objectives

#objectives(
  [Explain how multi-head latent attention (MLA) stores one short *latent vector* per token instead of every
    head's keys and values, and compute its KV-cache size for a given model by hand (1152 bytes per token per
    layer for DeepSeek-V2-Lite, against 10240 bytes without MLA).],
  [Define a *low-rank projection*, name the *down-projection* $WDKV$ and the *up-projections* $WUK$, $WUV$, and
    prove that every head's keys and values are determined by the latent vector — the rank argument.],
  [Define the *rotary position embedding* (RoPE), prove its relative-position property, and explain why it
    blocks the latent trick and how *decoupled RoPE* — a small extra key, shared by all heads — fixes it.],
  [Derive *weight absorption* from associativity and linearity, verify it by hand and in code, and describe the
    multi-query-shaped computation that remains: $H$ query heads over one 576-wide row per token.],
  [Derive the arithmetic intensity of absorbed MLA decode (about $1.89 H$ FLOP per byte), place it on our
    roofline, and explain why decode becomes *compute-bound*.],
  [Read a threadgroup-memory-staged kernel and a `simdgroup_matrix` (MMA) kernel line by line, and say which
    SIMD-group owns which $8 times 8$ tile.],
  [Recognise per-pipeline launch limits (threads per threadgroup, 32 KiB of threadgroup memory) from Metal's
    error messages, and size tiles in bytes.],
  [Interpret the measured results — MMA versus staged, MLA versus MHA and GQA, and how far each kernel is from
    its roof — separating measured causes from inferred ones.],
)

= Prerequisites and where this fits <sec:ch6p1-prereq>

This chapter re-teaches nothing from the earlier ones; it points back to the exact section whenever it leans on
something.

From *Chapter 2* you need where queries, keys and values come from — projections of each token's hidden vector
(Section 2.4.3) — and scaled dot-product attention with its $1 \/ sqrt(D)$ scale (Sections 2.5 and 2.5.2). You
need the three ways of sharing keys and values between heads, MHA, GQA and MQA (Section 2.6.2), the KV cache
and its size in bytes (Section 2.7.4), and the argument that the arithmetic intensity of decode equals the
group size $G = H_q \/ H_"kv"$ (Section 2.8.3). From *Chapter 3* you need online softmax (Section 3.4), the
merge of partial states (Section 3.6), split-K (Section 3.9), the register cliff (Section 3.12) and version 6
(Section 3.13). From *Chapter 0* you need the roofline and its ridge point (Section 0.7).

From linear algebra you need matrix–vector products, the transpose and the rule $(A B)^top = B^top A^top$,
associativity of matrix products, the *rank* of a matrix (the dimension of the space spanned by its columns,
equivalently by its rows), and the sine and cosine of a sum of two angles. We recall each one when we use it.

*Where this fits.* M0 measured the machine. M1 built elementwise kernels, reductions and softmax. M2 defined
attention and wrote a first decode kernel; M3 made decode fast (version 6 reads the KV cache close to the
bandwidth roof); M4 stored the cache in pages so that many sequences of different lengths can share memory;
M5 stores the cache in fewer bits. All of them took the *model* as given and attacked the cost of reading its
cache. *M6 (this chapter)* looks at a model that was designed to have a small cache in the first place —
DeepSeek-V2's *multi-head latent attention* — and builds the decode kernels it needs. We will find that MLA does
more than shrink the cache: it changes which roof decode attention runs into. M7 runs our kernels inside a real
model.

= Motivation <sec:ch6p1-motivation>

Chapter 2 showed that the KV cache of a standard model costs $2 dot H_"kv" dot D dot "itemsize"$ bytes per token
per layer (Section 2.7.4), and that decode time is mostly the time to read it. GQA (Section 2.6.2) shrinks the
cache by letting several query heads share each key/value head. Multi-head latent attention (MLA), introduced in
the DeepSeek-V2 model, takes a different road: every head keeps its own keys and values, but none of them is
stored. The cache holds one short vector per token from which all of them can be recomputed.

Here is what that is worth for the two model shapes this chapter uses, DeepSeek-V2-Lite (16 attention heads,
27 layers) and DeepSeek-V2 (128 heads, 60 layers). The shapes are recorded in `results/decode_mla.json`
(`"models"`, with the URLs of the published configuration files they were read from), and the byte counts in
the same file (`"memory"`):

#figure(
  image("../../results/plots/m6_kv_bytes.svg", width: 88%),
  caption: [KV-cache bytes per token per layer at fp16 for DeepSeek-V2-Lite's head count (16 heads),
  from `results/decode_mla.json` (`memory`). Top: MLA's cache, 512 latent numbers plus a 64-number RoPE key
  (both defined in this chapter). Second: the same model with an ordinary per-head cache — 16 heads, each with
  a 192-number key and a 128-number value. The last two bars are the ordinary-attention shapes we benchmark
  against in #_sec("Results"): MHA with 16 heads of $D = 128$, and GQA with 2 KV heads of $D = 128$.],
) <fig:ch6p1-kv-bytes>

MLA stores 1152 bytes per token per layer. The same model with an ordinary cache would store 10240 bytes,
$10240 \/ 1152 = 8.9$ times as much. For DeepSeek-V2, with 128 heads, the ordinary cache would be 81920 bytes
and MLA's is still 1152 — a factor of $81920 \/ 1152 = 71.1$. MLA's cache does not depend on the number of heads
at all; we will see why in @sec:ch6p1-lowrank.

Per layer, these are small numbers. Multiply by the layers and by a long context and they decide whether a
model fits on our machine. DeepSeek-V2-Lite has 27 layers, so one token costs $1152 times 27 = 31104$ bytes with
MLA and $10240 times 27 = 276480$ bytes without. A context of $L = 32768$ tokens, the longest in our benchmarks,
then needs

$ 31104 times 32768 = 1.02 times 10^9 "bytes" approx 0.95 "GiB" quad "with MLA," $
$ 276480 times 32768 = 9.06 times 10^9 "bytes" approx 8.44 "GiB" quad "without." $

Our M2 has $8589934592$ bytes $= 8$ GiB of memory in total, of which Metal recommends that the GPU's working set stay
below $5726633984$ bytes $approx 5.33$ GiB (`metadata.memory_size_bytes` and
`metadata.max_recommended_working_set_bytes` in the same file). Without MLA, the cache of a single 32K-token
conversation would not fit in the whole machine, let alone next to the model's weights; with MLA it takes less
than a gigabyte.

And the smaller cache is not only a matter of fitting. In our measurements (`results/decode_mla.json`, $H = 16$,
$L = 32768$, fp16, one layer), ordinary multi-head attention with our Chapter 3 kernel takes 3593.0 µs per decode
step, while the MLA kernel of @sec:mla3-mma takes 1413.7 µs. As we will see, GQA is faster still (605.7 µs), and our
first MLA kernel was slower than MHA (4055.3 µs).

There is a catch, and it is what this chapter is really about. A cache that holds "something from which the keys
can be recomputed" is useless if decode has to recompute them: that would be millions of extra multiplications
per token of context, at every step. The trick that makes MLA practical is an exact algebraic rearrangement
called *weight absorption*, which lets attention run directly on the stored vectors without ever building a
key. Absorption has a price: the same stored row is now used by every head, so each byte read does many more
arithmetic operations. Decode attention, memory-bound in every chapter so far, moves toward the *compute* roof
— and the kernels of Chapter 3, built to stream bytes, are the wrong tool. @sec:mla2-intensity to
@sec:mla3-results build the right one.

The next three sections develop the mathematics: low-rank compression (@sec:ch6p1-lowrank), the position encoding that
gets in its way and the fix (@sec:ch6p1-rope), and absorption itself (@sec:ch6p1-absorb). Apart from the four measured
times quoted above, their numbers are byte and operation counts derived from the model shapes, not timings; the timing results, and the conditions under
which they were measured, are in #_sec("Results").

= Low-rank compression of the KV cache <sec:ch6p1-lowrank>

== Notation <sec:ch6p1-notation>

Chapter 2 wrote vectors as *rows* and projections as $bold(x)_j W_K$. In this chapter we follow the DeepSeek-V2
paper and our reference code, and write vectors as *columns* with the matrix on the left: $W bold(h)_j$. The two
conventions describe the same computation, with every matrix transposed ($bold(x) W = (W^top bold(x)^top)^top$);
nothing else changes. We call token $j$'s hidden vector $bold(h)_j$ (Chapter 2's $bold(x)_j$), a column of
length $d_"model"$.

#figure(
  _tbl(
    (auto, auto, auto, auto, 1fr),
    align: (left, left, right, right, left),
    table.header([*symbol*], [*config name*], [*V2-Lite*], [*V2*], [*meaning*]),
    [$H$], [`num_attention_heads`], [16], [128], [number of attention heads],
    [$dc$], [`kv_lora_rank`], [512], [512], [length of the latent vector $bold(c)_j$],
    [$dn$], [`qk_nope_head_dim`], [128], [128], [per-head key/query part without position],
    [$dr$], [`qk_rope_head_dim`], [64], [64], [per-head key/query part with RoPE],
    [$dv$], [`v_head_dim`], [128], [128], [per-head value length],
    [—], [`num_hidden_layers`], [27], [60], [layers (each with its own cache)],
  ),
  caption: [The model shapes used in this chapter, from `results/decode_mla.json` (`models`; the JSON uses the
  short names `H`, `d_c`, `d_r`, `d_n`, `d_v`, `layers`). The config names are those of the models' published
  configuration files, whose URLs the JSON records. The terms "latent", "RoPE" and "nope" (no position
  embedding) are defined in this chapter.],
) <tab:ch6p1-shapes>

Heads are indexed by $i = 1, dots, H$, cached tokens by $j = 0, dots, L - 1$, and the token being decoded
(the query's position) is $m$. A superscript $(i)$ marks a matrix that belongs to head $i$.

== The down- and up-projections <sec:ch6p1-projections>

In ordinary multi-head attention, head $i$'s key and value for token $j$ are $W_K^((i)) bold(h)_j$ and
$W_V^((i)) bold(h)_j$, and the cache stores all $2 H$ of these vectors. MLA inserts a *bottleneck*. First, one
matrix shared by all heads, the *down-projection* $WDKV$ of shape $dc times d_"model"$, maps the hidden vector to
a short vector:

$ bold(c)_j = WDKV bold(h)_j quad in RR^(dc). $ <eq:ch6p1-down>

We call $bold(c)_j$ token $j$'s *latent vector* ("latent" means hidden: it is not a key or a value, only the
material keys and values are made from). Then each head has two *up-projections*, $WUK^((i))$ of shape
$dn times dc$ and $WUV^((i))$ of shape $dv times dc$, that turn the latent vector into that head's key and value:

$ bold(k)_(i j) = WUK^((i)) bold(c)_j quad in RR^(dn), quad quad
  bold(v)_(i j) = WUV^((i)) bold(c)_j quad in RR^(dv). $ <eq:ch6p1-up>

(The names follow the paper: D for down, U for up, K and V for key and value.) The cache stores $bold(c)_j$ and
nothing else from this path: $dc = 512$ numbers per token, whatever the number of heads. The keys and values of
@eq:ch6p1-up are defined, but — this is the point — they are never stored. All three matrices are learned when
the model is trained; for us they are given.

Two remarks before the mathematics. First, @eq:ch6p1-down is computed *once per token*, when the token is
appended to the cache, exactly like the key and value projections of an ordinary model (Section 2.7.4). The
hidden vector $bold(h)_j$ itself is not stored. Second, this section ignores position information; real keys
also carry a 64-number positional part, which @sec:ch6p1-rope adds. That is why @fig:ch6p1-kv-bytes counts
$512 + 64$ numbers.

== Why it is called low-rank <sec:ch6p1-rank>

Collect the keys of head $i$ for all $L$ cached tokens as the rows of an $L times dn$ matrix $K^((i))$, and the
latent vectors as the rows of an $L times dc$ matrix $C$. Row $j$ of $K^((i))$ is
$bold(k)_(i j)^top = bold(c)_j^top WUK^((i) top)$, so

$ K^((i)) = C thin WUK^((i) top), quad quad V^((i)) = C thin WUV^((i) top). $ <eq:ch6p1-factor>

Now recall what rank means. The *rank* of a matrix is the dimension of the space its rows span. Every row of
$K^((i))$ is a linear combination of the $dc$ rows of $WUK^((i) top)$ — row $j$ of $C$ supplies the
coefficients — so all rows of $K^((i))$ live in a space of dimension at most $dc$:

$ "rank"(K^((i))) <= dc, quad quad "rank"(V^((i))) <= dc. $

The same holds for all heads together. Stack every head's key and value of token $j$ into one tall vector of
length $H(dn + dv)$ — this is exactly what an ordinary cache would store for token $j$. It equals $W_"UP" bold(c)_j$,
where $W_"UP"$ stacks all $2H$ up-projections vertically into one $H(dn + dv) times dc$ matrix. So the
$L times H(dn + dv)$ matrix of everything an ordinary cache would hold has rank at most $dc$. For
DeepSeek-V2-Lite that is a matrix with $16 times (128 + 128) = 4096$ columns and rank at most 512.

Conversely, this is the general definition of the idea. A matrix $M$ of shape $n times p$ and rank $r$ can always
be written as a product $M = A B$ with $A$ of shape $n times r$ and $B$ of shape $r times p$ (take for $B$'s rows
any basis of $M$'s row space; $A$ holds each row's coefficients in that basis). Storing $A$ instead of $M$ costs
$r$ numbers per row instead of $p$. A *low-rank projection* is a map through such a narrow middle: $bold(h) |->
WDKV bold(h)$ goes down to $r = dc$ dimensions, and the up-projections come back. MLA stores the narrow middle,
$C$, and keeps $B$ — the up-projections — as weights, which are stored once for all tokens.

#key-idea[
  MLA's cache stores one latent vector $bold(c)_j$ of $dc = 512$ numbers per token. Every head's key and value
  are linear functions of it, $bold(k)_(i j) = WUK^((i)) bold(c)_j$ and $bold(v)_(i j) = WUV^((i)) bold(c)_j$,
  so the matrix of all keys and values has rank at most $dc$ — and $dc$ numbers per row are all one needs to
  store it.
]

#pitfall[
  "Rank at most $dc$" is a statement about a model *trained* with this bottleneck: its keys and values are
  low-rank by construction, and the latent loses nothing that the model uses. It does not say that the cache of
  an ordinary MHA model can be squeezed to 512 numbers without loss. An ordinary model's keys and values were
  never forced into a 512-dimensional space, and cutting them down to one would change its outputs. Whether a
  bottleneck costs model quality is a question about training, which this chapter does not measure.
]

== A worked example by hand <sec:ch6p1-hand>

Take a toy model small enough for pencil and paper: hidden vectors of length $d_"model" = 4$, a latent of length
$dc = 2$, and $H = 2$ heads with $dn = dv = 2$. The down-projection adds coordinates in pairs:

$ WDKV = mat(1, 0, 1, 0; 0, 1, 0, 1). $

Two tokens arrive, $bold(h)_0 = (1, 2, 0, 1)^top$ and $bold(h)_1 = (2, 0, 1, 1)^top$. Their latent vectors are

$ bold(c)_0 = WDKV bold(h)_0 = (1 + 0, thin 2 + 1)^top = (1, 3)^top, quad quad
  bold(c)_1 = WDKV bold(h)_1 = (2 + 1, thin 0 + 1)^top = (3, 1)^top. $

This is all the cache holds: 2 numbers per token. Head 1 has up-projections

$ WUK^((1)) = mat(1, 0; 1, 1), quad quad WUV^((1)) = mat(1, 1; 0, 1), $

so its keys and values are

$ bold(k)_(1 0) = WUK^((1)) bold(c)_0 = (1, thin 1 + 3)^top = (1, 4)^top, quad
  bold(k)_(1 1) = (3, thin 3 + 1)^top = (3, 4)^top, $
$ bold(v)_(1 0) = WUV^((1)) bold(c)_0 = (1 + 3, thin 3)^top = (4, 3)^top, quad
  bold(v)_(1 1) = (3 + 1, thin 1)^top = (4, 1)^top. $

Head 2 has its own up-projections, $WUK^((2)) = mat(0, 1; 2, 0)$ and $WUV^((2)) = mat(2, 0; 1, -1)$, and
therefore its own, different keys and values from the *same* two latent vectors.

An ordinary cache for this toy model would store, per token, two keys and two values of 2 numbers each — 8
numbers. The latent cache stores 2. In the language of @sec:ch6p1-rank, the $2 times 8$ matrix of everything an
ordinary cache would hold has rank at most 2, and we store exactly 2 numbers per row.

Now decode one step with head 1. Its query is $bold(q) = (1, -1)^top$; to keep the arithmetic clean we take
the attention scale to be 1 here (it multiplies every score by the same constant and plays no part in the
argument). The direct way is to rebuild the keys and take dot products:

$ s_0 = bold(q) dot bold(k)_(1 0) = 1 dot 1 + (-1) dot 4 = -3, quad quad
  s_1 = bold(q) dot bold(k)_(1 1) = 3 - 4 = -1. $

The softmax of $(-3, -1)$ is $p_0 = 1 \/ (1 + e^2) = 0.1192$ and $p_1 = e^2 \/ (1 + e^2) = 0.8808$, and the output
is the weighted sum of the rebuilt values:

$ bold(o) = 0.1192 dot (4, 3)^top + 0.8808 dot (4, 1)^top = (4, thin 0.3576 + 0.8808)^top = (4, 1.2384)^top. $

We will come back to these numbers in @sec:ch6p1-absorb-hand and get the same output *without building a single
key or value*.

#check[
  Compute head 2's keys and values for the two tokens. _Answer:_ $bold(k)_(2 0) = WUK^((2)) (1, 3)^top =
  (3, 2)^top$, $bold(k)_(2 1) = WUK^((2)) (3, 1)^top = (1, 6)^top$, $bold(v)_(2 0) = WUV^((2)) (1, 3)^top =
  (2, -2)^top$, $bold(v)_(2 1) = WUV^((2)) (3, 1)^top = (6, 2)^top$. Two heads, four different vectors per head,
  all from the same 2 stored numbers per token.
]

== The obvious way to decode is too expensive <sec:ch6p1-expensive>

The direct computation of the hand example is a legitimate decode algorithm: at every step, rebuild every head's
keys and values from the latent cache, then run ordinary attention. Let us count what it costs for
DeepSeek-V2-Lite. Rebuilding one key is a $dn times dc$ matrix–vector product, $2 dn dc$ floating-point
operations (FLOPs; a multiply and an add each count as one, as in Section 0.7.1); a value costs $2 dv dc$. Per
head and per cached token that is

$ 2 dn dc + 2 dv dc = 2 dot 128 dot 512 + 2 dot 128 dot 512 = 262144 "FLOPs", $

against $2 (dn + dr) + 2 dv = 2 dot 192 + 2 dot 128 = 640$ FLOPs for the attention itself (one dot product with a
192-number key and one multiply-add with a 128-number value per token). Rebuilding costs about 400 times more
than attending, and it has to be redone at every step, because nothing is kept. For 16 heads and $L = 32768$
it is $16 times 32768 times 262144 = 1.37 times 10^11$ FLOPs per layer per decoded token — at the 3.16 TFLOP/s
our GPU reaches in a large fp16 matrix multiply (`results/compute.json`, `summary.matmul_best_tflops_fp16`), about
43 ms per layer, for a model with 27 layers.

The other obvious option is to rebuild each key and value once, when its token arrives, and cache the results.
That is ordinary MHA with 10240 bytes per token, and we are back where we started. MLA is only useful if
attention can run on the latent vectors themselves. @sec:ch6p1-absorb will show that it can — but first we have
to deal with position information, which gets in the way.

= RoPE and why it breaks compression <sec:ch6p1-rope>

== Attention has no sense of order <sec:ch6p1-order>

Look again at decode attention as Chapter 2 defined it: score $s_j = bold(q) dot bold(k)_j \/ sqrt(D)$, weights
$p = "softmax"(s)$, output $sum_j p_j bold(v)_j$. Nothing in it mentions the position $j$. If we shuffled the
cached tokens — swapped tokens 3 and 7, say — the scores would be shuffled the same way, the softmax would assign
the same weight to each token as before, and the sum, which does not care about the order of its terms, would be
exactly the same. Attention on its own sees a *set* of tokens, not a sequence: "dog bites man" and "man bites
dog" would look alike.

Language models therefore inject position information somewhere. Many current models, DeepSeek-V2 among them,
use the *rotary position embedding* (RoPE), introduced by Su et al. in the RoFormer paper: before the dot
product, rotate the query and the key by angles proportional to their positions. We build it from rotations in
the plane.

== Rotations in the plane <sec:ch6p1-rotations>

The matrix

$ R(alpha) = mat(cos alpha, -sin alpha; sin alpha, cos alpha) $ <eq:ch6p1-rot>

rotates a vector of the plane counterclockwise by the angle $alpha$ (in radians). For example,
$R(pi \/ 2) (1, 0)^top = (0, 1)^top$: a quarter turn takes the $x$ axis to the $y$ axis. We need three facts about
it, each a line of trigonometry.

+ *$R(0) = I$*, since $cos 0 = 1$ and $sin 0 = 0$.
+ *Rotations add:* $R(alpha) R(beta) = R(alpha + beta)$. Multiply out the top-left entry:
  $cos alpha cos beta - sin alpha sin beta = cos(alpha + beta)$, and the bottom-left entry:
  $sin alpha cos beta + cos alpha sin beta = sin(alpha + beta)$; the right column is the same with
  $beta + pi \/ 2$ in place of $beta$. These are the angle-addition formulas.
+ *The transpose undoes a rotation:* $R(alpha)^top = R(-alpha)$, because transposing swaps the two off-diagonal
  entries, and $cos$ is even while $sin$ is odd. Together with fact 2, $R(alpha)^top R(alpha) = R(0) = I$: a
  rotation is *orthogonal*, and it preserves lengths and dot products.

From facts 2 and 3 follows the one identity the rest of this section rests on:

$ R(alpha)^top R(beta) = R(-alpha) R(beta) = R(beta - alpha). $ <eq:ch6p1-rot-rel>

== Rotary position embedding <sec:ch6p1-rope-def>

A vector $bold(x)$ of even length $d$ is split into $d \/ 2$ pairs of coordinates, $(x_(2t), x_(2t + 1))$ for
$t = 0, dots, d \/ 2 - 1$, and each pair is treated as a point in its own plane. RoPE at position $m$ rotates pair
$t$ by the angle $m theta_t$, where the *frequencies*

$ theta_t = b^(-2t \/ d), quad t = 0, 1, dots, d \/ 2 - 1, $ <eq:ch6p1-freq>

fall geometrically from $theta_0 = 1$ radian per position down to almost zero. The *base* $b$ is a constant of
the model; our reference code defaults to $b = 10000$, the RoFormer paper's choice. As a matrix, RoPE at position
$m$ is block-diagonal, with one $2 times 2$ rotation per pair on the diagonal and zeros elsewhere:

$ R_m = "diag"(R(m theta_0), R(m theta_1), dots, R(m theta_(d\/2 - 1))), quad quad
  "rope"(bold(x), m) = R_m bold(x). $ <eq:ch6p1-rope>

Different pairs turn at different speeds. With $d = 64$ (DeepSeek's $dr$) and $b = 10000$, the fastest pair turns
by 1 radian per position and completes a full turn every $2 pi approx 6.3$ positions; the slowest turns by
$theta_31 = 10000^(-62 \/ 64) = 1.33 times 10^(-4)$ radians per position and needs about 47000 positions for one
turn. Fast pairs distinguish neighbouring tokens; slow pairs distinguish tokens thousands of positions apart.

Here is the reference implementation, a direct transcription of @eq:ch6p1-rope:

#code-listing("src/metal_attention/reference.py", lines: "103–115")[#numbered(103)[
````python
def rope(x, positions, base: float = 10000.0) -> np.ndarray:
    """Rotary position embedding on the last axis (pairs (2t, 2t+1) rotated by pos * base^(-2t/d))."""
    x = _np(x)
    d = x.shape[-1]
    assert d % 2 == 0
    inv = base ** (-np.arange(0, d, 2) / d)                       # (d/2,)
    ang = np.asarray(positions, dtype=np.float64)[..., None] * inv  # (..., d/2)
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out
````
]] <lst:ch6p1-rope>

Line 108 computes the $d \/ 2$ frequencies of @eq:ch6p1-freq (`np.arange(0, d, 2)` is $2t$). Line 109 multiplies
each position by each frequency, giving one angle per (position, pair). Line 111 splits the vector into the even
coordinates `x1` $= x_(2t)$ and the odd coordinates `x2` $= x_(2t+1)$, and lines 113–114 apply @eq:ch6p1-rot to
every pair at once: the new first coordinate is $x_(2t) cos - x_(2t+1) sin$, the new second
$x_(2t) sin + x_(2t+1) cos$.

#pitfall[
  Pairing adjacent coordinates $(2t, 2t + 1)$, as our code does, is one convention. Some implementations
  instead pair coordinate $t$ with coordinate $t + d \/ 2$. Both are rotations and everything proved below holds
  for either, but they are not interchangeable: a model's weights were trained with one of them, and the code
  that runs the model must use the same one.
]

== The relative-position property <sec:ch6p1-relative>

Rotate the query by its position $m$ and the key by its position $n$. What is their dot product?

#block(breakable: false)[
*Theorem (relative position).* For any vectors $bold(q), bold(k)$ of even length $d$ and any positions $m, n$,
$ (R_m bold(q)) dot (R_n bold(k)) = bold(q) dot (R_(n - m) bold(k)). $ <eq:ch6p1-relative>
In particular the score depends on the two positions only through their difference $n - m$.
]

_Proof._ Write the dot product as a matrix product: $(R_m bold(q)) dot (R_n bold(k)) = (R_m bold(q))^top R_n bold(k)
= bold(q)^top R_m^top R_n bold(k)$, using $(A B)^top = B^top A^top$. The transpose of a block-diagonal matrix is
block-diagonal with the blocks transposed, and the product of two block-diagonal matrices with the same block
sizes is block-diagonal with the blocks multiplied. So block $t$ of $R_m^top R_n$ is
$R(m theta_t)^top R(n theta_t) = R(n theta_t - m theta_t) = R((n - m) theta_t)$ by @eq:ch6p1-rot-rel. That is
block $t$ of $R_(n - m)$, so $R_m^top R_n = R_(n - m)$ and the dot product is $bold(q)^top R_(n - m) bold(k)$. $square$

Why is this the property we want? A model should be able to say "the token two positions back" in the same way
whether it is reading position 10 or position 10000. With RoPE, a query and a key that are $n - m$ positions
apart produce the same score wherever they sit in the sequence. And because each $R_m$ is orthogonal, RoPE
never changes a vector's length — it only turns it.

*By hand.* Take $d = 2$ and, for this example only, a toy angle of a quarter turn per position,
$theta_0 = pi \/ 2$ (the real code would use 1 radian). Query $bold(q) = (1, 0)^top$ at position $m = 1$, key
$bold(k) = (1, 1)^top$ at position $n = 3$:

$ R_1 bold(q) = R(pi \/ 2) (1, 0)^top = (0, 1)^top, quad
  R_3 bold(k) = R(3 pi \/ 2) (1, 1)^top = (1, -1)^top, $

and their dot product is $(0, 1) dot (1, -1) = -1$.

Shift both by one position, $m = 2$ and $n = 4$: $R_2 bold(q) = R(pi) (1, 0)^top = (-1, 0)^top$ and
$R_4 bold(k) = R(2 pi) (1, 1)^top = (1, 1)^top$, with dot product $-1$ again. And the right-hand side of
@eq:ch6p1-relative: $R_2 bold(k) = R(pi)(1, 1)^top = (-1, -1)^top$, and $(1, 0) dot (-1, -1) = -1$. All three
agree, as the theorem says they must.

The test file pins the same three properties on random 8-dimensional vectors with the real frequencies:
positions 7 and 3 give the same score as positions 104 and 100 (line 54), RoPE preserves length (line 55), and
position 0 is the identity (line 56):

#code-listing("tests/test_mla.py", lines: "51–56")[#numbered(51)[
````python
def test_rope_properties():
    rng = np.random.default_rng(0)
    q, k = rng.normal(size=8), rng.normal(size=8)
    assert np.isclose(ref.rope(q, 7) @ ref.rope(k, 3), ref.rope(q, 104) @ ref.rope(k, 100))   # relative position
    assert np.isclose(np.linalg.norm(ref.rope(q, 5)), np.linalg.norm(q))                       # rotation
    assert np.allclose(ref.rope(q, 0), q)
````
]] <lst:ch6p1-rope-test>

== Why RoPE blocks absorption <sec:ch6p1-rope-blocks>

We have not derived absorption yet, but we can already see what it needs. In @sec:ch6p1-expensive the expensive
step was rebuilding every key $WUK^((i)) bold(c)_j$. Without RoPE, a score is

$ bold(q)_i dot (WUK^((i)) bold(c)_j) = bold(q)_i^top WUK^((i)) bold(c)_j, $

and the product $bold(q)_i^top WUK^((i))$ can be formed *once per head per step* — it does not involve $j$ —
and then dotted with every stored $bold(c)_j$. @sec:ch6p1-absorb makes this precise. Everything rests on one
fact: between the query and the latent there is only a fixed matrix, the same for every key.

Now put RoPE on the per-head keys the ordinary way: rotate head $i$'s key of token $j$ by its position $j$, and
the query by its position $m$. By @eq:ch6p1-relative the score becomes

$ (R_m bold(q)_i) dot (R_j WUK^((i)) bold(c)_j) = bold(q)_i^top R_(j - m) WUK^((i)) bold(c)_j. $ <eq:ch6p1-blocked>

The matrix between the query and the latent is now $R_(j - m) WUK^((i))$, and it is different for every cached
token $j$. We can still group it as $(bold(q)_i^top R_(j - m) WUK^((i))) bold(c)_j$, but the vector in
parentheses now has to be computed separately for each $j$: one $dn times dc$ product per key, which is exactly
the cost of rebuilding the key that we were trying to avoid. It cannot be precomputed either, because $m$ grows
by one at every decode step and every $R_(j - m)$ changes with it. Matrix multiplication is associative but not
commutative, so there is no way to move the position-dependent rotation out from between $bold(q)_i$ and
$WUK^((i))$. The rotation acts on the 128-dimensional key, after the up-projection; the latent cannot be
rotated instead, because the up-projection sits in between. RoPE and the latent trick, applied to the same
vector, are incompatible.

#key-idea[
  Absorption needs the matrix between query and latent to be the same for every key. RoPE puts a rotation that
  depends on the key's position into exactly that place, so a RoPE'd key cannot be produced from the latent
  without a per-key matrix product.
]

== Decoupled RoPE <sec:ch6p1-decoupled>

DeepSeek-V2's fix is to keep the two jobs in separate coordinates. Each head's query and key are split into two
parts that are simply concatenated:

- a *no-position part* (the config's "nope") of length $dn = 128$: the key part is $WUK^((i)) bold(c)_j$ from the
  latent, *with no rotation*, and the query part $bold(q)^"n"_i$ is not rotated either;
- a *RoPE part* of length $dr = 64$ that carries all the position information: the query part $bold(q)^"r"_i$ is
  rotated by the query's position $m$, and the key part is a separate vector
  $ bold(k)^"r"_j = R_j WKR bold(h)_j quad in RR^(dr), $ <eq:ch6p1-kr>
  computed from the hidden vector by its own projection $WKR$ (of shape $dr times d_"model"$) and rotated by the
  token's position $j$.

This is *decoupled RoPE*: position is handled in a few extra coordinates that are decoupled from the latent.
The RoPE key $bold(k)^"r"_j$ has two further properties. It is *shared by all heads* — one per token, not one
per head, in the same way that MQA shares one key between all query heads (Section 2.6.2) — and it is stored in
the cache *already rotated*, at the moment token $j$ is appended. The full key of head $i$ for token $j$ is the
concatenation $[WUK^((i)) bold(c)_j ; bold(k)^"r"_j]$ of length $dn + dr = 192$, and the score is the sum of the
two parts' dot products:

$ s_(i j) = (bold(q)^"n"_i dot WUK^((i)) bold(c)_j + bold(q)^"r"_i dot bold(k)^"r"_j) dot "scale",
  quad quad "scale" = 1 / sqrt(dn + dr) = 1 / sqrt(192). $ <eq:ch6p1-score>

Check that both jobs are done. The first term has a fixed matrix between query and latent, so it can be
absorbed (@sec:ch6p1-absorb). The second term is a dot product of two rotated vectors, so by
@eq:ch6p1-relative it depends on the positions only through $j - m$; it needs no up-projection at all, because
$bold(k)^"r"_j$ is stored as it is. (How the query parts $bold(q)^"n"_i$ and $bold(q)^"r"_i$ are computed from
the new token does not affect the cache; the DeepSeek-V2 paper also compresses the query through a latent, to
save memory during training. Our code takes both query parts as inputs.)

The cost in cache is the 64 numbers of $bold(k)^"r"_j$, once per token. So each token's cache row is

$ hat(bold(c))_j = [bold(c)_j ; bold(k)^"r"_j] quad in RR^(dc + dr) = RR^576, $ <eq:ch6p1-row>

$576 times 2 = 1152$ bytes at fp16 — the top bar of @fig:ch6p1-kv-bytes. Had each head kept its own RoPE key,
the row would grow by $H dr = 16 times 64 = 1024$ numbers for DeepSeek-V2-Lite (and $128 times 64 = 8192$ for
DeepSeek-V2), more than the latent itself; sharing it keeps the cache independent of $H$. And
the "same model without MLA" bar is now easy to recompute: 16 heads, each with a key of 192 and a value of 128
numbers, at 2 bytes: $16 times (192 + 128) times 2 = 10240$ bytes.

The reference module summarises the design in its header comment. Its names are the ones the rest of the
chapter's code uses: `qn` and `qr` for $bold(q)^"n"_i$ and $bold(q)^"r"_i$, `c` for $bold(c)_j$, `kr` for
$bold(k)^"r"_j$:

#code-listing("src/metal_attention/reference.py", lines: "90–100")[#numbered(90)[
````python
# --------------------------------------------------------------------------
# Multi-head Latent Attention (Milestone 6), following DeepSeek-V2's notation.
#
# Per token j the cache holds only
#   c_j   (d_c)   — the compressed KV latent,  c_j = W_DKV h_j
#   kr_j  (d_r)   — the decoupled RoPE key, shared by all heads, already rotated
# Per head i the query is split into a "no-position" part qn_i (d_n) and a
# RoPE part qr_i (d_r). With up-projections W_UK[i] (d_n x d_c), W_UV[i] (d_v x d_c):
#   key_ij   = [W_UK[i] c_j ; kr_j]      value_ij = W_UV[i] c_j
#   score_ij = (qn_i . W_UK[i] c_j + qr_i . kr_j) * scale,  scale = 1/sqrt(d_n + d_r)
# --------------------------------------------------------------------------
````
]] <lst:ch6p1-header>

#let _cell(x, y, w, col, label, h: 0.62) = {
  import cetz.draw: *
  rect((x, y), (x + w, y + h), fill: col, stroke: 0.5pt + _ink)
  content((x + w / 2, y + h / 2), text(size: 7.5pt, label))
}

#figure(
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let arrow = (paint: _ink, thickness: 0.6pt)
    // hidden vector (not stored)
    _cell(0, 3.2, 1.4, white, $bold(h)_j$)
    content((0.7, 2.95), text(size: 7pt, fill: _ink)[hidden vector])
    // down-projection to the latent
    line((1.4, 3.4), (3.2, 2.45), mark: (end: ">"), stroke: arrow)
    content((2.55, 3.25), text(size: 7.5pt)[$WDKV$])
    _cell(3.2, 2.0, 6.4, _blue.lighten(75%), [$bold(c)_j$: latent, 512 numbers, no position])
    // RoPE key path, routed above the latent
    line((0.7, 3.82), (0.7, 4.3), (10.6, 4.3), (10.6, 2.62), mark: (end: ">"), stroke: arrow)
    content((5.6, 4.55), text(size: 7.5pt)[$WKR$, then RoPE at position $j$ ($R_j$)])
    _cell(10.2, 2.0, 0.8, _orange.lighten(70%), [$bold(k)^"r"_j$])
    content((11.2, 2.31), anchor: "west", text(size: 7pt, fill: _ink)[64 numbers, rotated,\ shared by all heads])
    // the stored row
    _cell(3.2, 0, 6.4, _blue.lighten(75%), [entries 0–511: $bold(c)_j$])
    _cell(9.6, 0, 0.8, _orange.lighten(70%), [$bold(k)^"r"_j$])
    line((6.4, 2.0), (6.4, 0.62), mark: (end: ">"), stroke: (paint: _blue, thickness: 0.6pt, dash: "dashed"))
    line((10.6, 2.0), (10.0, 0.62), mark: (end: ">"), stroke: (paint: _orange, thickness: 0.6pt, dash: "dashed"))
    content((3.0, 0.31), anchor: "east", text(size: 7.5pt)[*cache row* $hat(bold(c))_j$:\ 576 numbers $=$ 1152 B])
    // per-head keys and values: defined, never stored
    _cell(3.6, -1.6, 3.0, white, [$bold(k)_(i j) = WUK^((i)) bold(c)_j$])
    _cell(7.0, -1.6, 3.0, white, [$bold(v)_(i j) = WUV^((i)) bold(c)_j$])
    line((5.1, 0), (5.1, -0.98), mark: (end: ">"), stroke: (paint: _ink, thickness: 0.5pt, dash: "dotted"))
    line((8.5, 0), (8.5, -0.98), mark: (end: ">"), stroke: (paint: _ink, thickness: 0.5pt, dash: "dotted"))
    content((10.2, -1.29), anchor: "west", text(size: 7pt, fill: _ink)[per head $i$: defined,\ never stored])
  }),
  caption: [What MLA stores for token $j$. The down-projection $WDKV$ produces the latent $bold(c)_j$; a separate
  projection $WKR$ followed by RoPE at position $j$ produces the RoPE key $bold(k)^"r"_j$. The cache row is their
  concatenation, 576 numbers. The per-head keys and values at the bottom are defined by the up-projections but
  never stored, and after absorption (@sec:ch6p1-absorb) never computed either.],
) <fig:ch6p1-row>

#check[
  DeepSeek-V2 has 128 heads. How many bytes per token per layer would its cache need (a) without MLA,
  (b) with MLA but a separate RoPE key per head, (c) with MLA as designed? _Answer:_ (a)
  $128 times (192 + 128) times 2 = 81920$, the value in `results/decode_mla.json`; (b)
  $(512 + 128 times 64) times 2 = 17408$; (c) $(512 + 64) times 2 = 1152$.
]

= Weight absorption <sec:ch6p1-absorb>

We now show that attention can be computed from the cache rows $hat(bold(c))_j$ alone, without rebuilding any
key or value. The derivation has two halves — one for the scores, one for the output — and each uses a single
law of algebra. Fix one head $i$ and one decode step; the query parts are $bold(q)^"n"_i$ and $bold(q)^"r"_i$,
and the cache holds $hat(bold(c))_j = [bold(c)_j ; bold(k)^"r"_j]$ for $j = 0, dots, L - 1$.

== The scores: associativity <sec:ch6p1-absorb-score>

Take the no-position term of @eq:ch6p1-score and write the dot product as a matrix product:

$ bold(q)^"n"_i dot (WUK^((i)) bold(c)_j)
  &= (bold(q)^"n"_i)^top (WUK^((i)) bold(c)_j) && #h(2em) "(a dot product is a row times a column)" \
  &= ((bold(q)^"n"_i)^top WUK^((i))) bold(c)_j && #h(2em) "(associativity of matrix products)" \
  &= (WUK^((i) top) bold(q)^"n"_i)^top bold(c)_j && #h(2em) "(by" (A B)^top = B^top A^top ")" \
  &= (WUK^((i) top) bold(q)^"n"_i) dot bold(c)_j. $ <eq:ch6p1-assoc>

The vector $WUK^((i) top) bold(q)^"n"_i$ has length $dc = 512$, and it does not depend on $j$: it is computed
once per head per decode step, a single $dc times dn$ matrix–vector product. Now glue the RoPE part back on.
Define the *absorbed query* of head $i$ as the concatenation

$ tilde(bold(q))_i = [WUK^((i) top) bold(q)^"n"_i ; bold(q)^"r"_i] quad in RR^(dc + dr) = RR^576. $ <eq:ch6p1-qtilde>

Then, because the dot product of two concatenations is the sum of the parts' dot products,

$ tilde(bold(q))_i dot hat(bold(c))_j = (WUK^((i) top) bold(q)^"n"_i) dot bold(c)_j + bold(q)^"r"_i dot bold(k)^"r"_j
  = bold(q)^"n"_i dot (WUK^((i)) bold(c)_j) + bold(q)^"r"_i dot bold(k)^"r"_j, $

which is exactly the bracket of @eq:ch6p1-score. So

$ s_(i j) = "scale" dot tilde(bold(q))_i dot hat(bold(c))_j. $ <eq:ch6p1-score-absorbed>

The up-projection $WUK^((i))$ has been *absorbed* into the query: instead of mapping every cached latent up to a
128-number key, we map the one query down into latent space. This rewriting is *weight absorption*. The
DeepSeek-V2 paper points out that $WUK$ can even be folded into the query's own projection matrix ahead of time
(and $WUV$, below, into the output projection). Our code keeps the steps separate: it computes
$tilde(bold(q))_i$ at every decode step from given $bold(q)^"n"_i$, so that the attention kernel can be tested
and timed on its own.

#pitfall[
  The scale in @eq:ch6p1-score-absorbed is still $1 \/ sqrt(dn + dr) = 1 \/ sqrt(192) approx 0.0722$, the scale
  of the model's real 192-number keys. It is *not* $1 \/ sqrt(576)$, although the vectors being multiplied now
  have 576 entries. Absorption is an exact rewriting of the same scores; it must not change them. A kernel that
  derives the scale from the width of its inputs (as Chapter 2's $1 \/ sqrt(D)$ habit suggests) computes wrong
  attention weights — and they look plausible, because only the "temperature" of the softmax is off.
]

== The output: linearity <sec:ch6p1-absorb-out>

The weights $p_(i j)$ are the softmax of the scores over $j$, exactly as before; absorption has not touched
them. The output of head $i$ is the weighted sum of its values:

$ bold(o)_i = sum_(j=0)^(L-1) p_(i j) bold(v)_(i j)
  = sum_(j=0)^(L-1) p_(i j) WUV^((i)) bold(c)_j
  = WUV^((i)) (sum_(j=0)^(L-1) p_(i j) bold(c)_j). $ <eq:ch6p1-linear>

The last step is *linearity*: a matrix times a sum is the sum of the matrix times each term, and a scalar
$p_(i j)$ can be moved through a matrix product, $p A bold(x) = A (p bold(x))$. Define the *latent output*

$ bold(u)_i = sum_(j=0)^(L-1) p_(i j) bold(c)_j quad in RR^(dc), quad quad bold(o)_i = WUV^((i)) bold(u)_i. $ <eq:ch6p1-latent-out>

The weighted sum runs over the stored latent vectors — the first 512 entries of each cache row — and the
up-projection $WUV^((i))$ is applied *once*, to the 512-number result, instead of $L$ times.

== The absorbed algorithm <sec:ch6p1-absorb-alg>

Putting the halves together, one decode step for head $i$ is:

+ *Absorb the query:* $tilde(bold(q))_i = [WUK^((i) top) bold(q)^"n"_i ; bold(q)^"r"_i]$ (once per step;
  $2 dn dc$ FLOPs).
+ *Latent attention:* for every cached row, $s_(i j) = "scale" dot tilde(bold(q))_i dot hat(bold(c))_j$;
  $p_(i dot) = "softmax"(s_(i dot))$; $bold(u)_i = sum_j p_(i j) hat(bold(c))_j [0 : dc]$ (per token:
  $2(dc + dr)$ FLOPs for the score and $2 dc$ for the sum).
+ *Up-project the result:* $bold(o)_i = WUV^((i)) bold(u)_i$ (once per step; $2 dv dc$ FLOPs).

Step 2 is the only one whose cost grows with $L$, and it is the one the decode kernels of this chapter compute.
It is ordinary attention: dot products, a softmax, a weighted sum. Everything Chapter 3 built for it —
online softmax, split-K and the merge of partial states — applies unchanged, because these never cared what the
vectors meant.

Compare the cost per head per cached token with @sec:ch6p1-expensive: absorbed, $2(dc + dr) + 2 dc =
2 dot 576 + 2 dot 512 = 2176$ FLOPs; rebuilding, $262144 + 640 = 262784$ FLOPs. Absorption removes a factor of
$262784 \/ 2176 approx 121$, and reads the same 1152-byte rows. For 16 heads and $L = 32768$, step 2 is
$16 times 32768 times 2176 = 1.14 times 10^9$ FLOPs per layer per decoded token — the figure our benchmark
records as the work of one step (`flops` in the `decode_mla.json` rows is $2 H L (dc + dr + dc)$; at $L = 1024$ it
is 35651584).

#key-idea[
  Weight absorption is two lines of algebra. Associativity moves $WUK^((i))$ from every key onto the one query:
  $bold(q) dot (WUK bold(c)_j) = (WUK^top bold(q)) dot bold(c)_j$. Linearity moves $WUV^((i))$ out of the sum
  over tokens: $sum_j p_j WUV bold(c)_j = WUV sum_j p_j bold(c)_j$. Decoupled RoPE keeps a position-dependent
  matrix from getting in between.
]

== Checking it by hand <sec:ch6p1-absorb-hand>

Return to the toy model of @sec:ch6p1-hand: head 1, query $bold(q) = (1, -1)^top$, latents $bold(c)_0 =
(1, 3)^top$ and $bold(c)_1 = (3, 1)^top$, scale 1, no RoPE part. Step 1 absorbs the query:

$ WUK^((1) top) bold(q) = mat(1, 1; 0, 1) (1, -1)^top = (1 - 1, thin -1)^top = (0, -1)^top. $

Step 2 dots it with the latents: $(0, -1) dot (1, 3) = -3$ and $(0, -1) dot (3, 1) = -1$ — the same scores as the
direct computation, so the same weights $p = (0.1192, 0.8808)$. The latent output is

$ bold(u) &= 0.1192 dot (1, 3)^top + 0.8808 dot (3, 1)^top \
  &= (0.1192 + 2.6424, thin 0.3576 + 0.8808)^top = (2.7616, 1.2384)^top, $

and step 3 up-projects it:

$ WUV^((1)) bold(u) = mat(1, 1; 0, 1) (2.7616, 1.2384)^top = (4.0000, 1.2384)^top, $

the output we got by rebuilding every key and value. On the way we multiplied one $2 times 2$ matrix by the query
and one by the result; the direct way multiplied one by each of the two latents, twice (once for keys, once for
values). With $L$ tokens the direct way does $2L$ such products, the absorbed way 2.

#check[
  Repeat the check for head 2 with query $(2, 1)^top$, using the keys and values from the previous check.
  _Answer:_ direct scores $(2, 1) dot (3, 2) = 8$ and $(2, 1) dot (1, 6) = 8$, so $p = (0.5, 0.5)$ and
  $bold(o) = 0.5 (2, -2)^top + 0.5 (6, 2)^top = (4, 0)^top$. Absorbed: $WUK^((2) top) (2, 1)^top =
  mat(0, 2; 1, 0) (2, 1)^top = (2, 2)^top$; scores $(2, 2) dot (1, 3) = 8$ and $(2, 2) dot (3, 1) = 8$;
  $bold(u) = (2, 2)^top$; $WUV^((2)) bold(u) = (4, 0)^top$. The same.
]

== Checking it in code <sec:ch6p1-absorb-code>

The reference module implements both algorithms in float64 NumPy. The direct one materialises every head's keys
and values, as in @sec:ch6p1-expensive:

#code-listing("src/metal_attention/reference.py", lines: "118–131")[#numbered(118)[
````python
def mla_decode_naive(qn, qr, c, kr, W_UK, W_UV, scale: float | None = None) -> np.ndarray:
    """MLA decode WITHOUT absorption: materialize every head's keys and values.

    qn (B, H, d_n), qr (B, H, d_r), c (B, L, d_c), kr (B, L, d_r),
    W_UK (H, d_n, d_c), W_UV (H, d_v, d_c)  ->  out (B, H, d_v)
    """
    qn, qr, c, kr, W_UK, W_UV = map(_np, (qn, qr, c, kr, W_UK, W_UV))
    if scale is None:
        scale = 1.0 / np.sqrt(qn.shape[-1] + qr.shape[-1])
    k_nope = np.einsum("hnc,blc->bhln", W_UK, c)            # (B, H, L, d_n): per-head keys
    v = np.einsum("hvc,blc->bhlv", W_UV, c)                 # (B, H, L, d_v): per-head values
    s = (np.einsum("bhn,bhln->bhl", qn, k_nope) + np.einsum("bhr,blr->bhl", qr, kr)) * scale
    p = softmax(s, axis=-1)
    return np.einsum("bhl,bhlv->bhv", p, v)
````
]] <lst:ch6p1-naive>

`np.einsum` writes a sum of products by naming the indices: line 127, `"hnc,blc->bhln"`, multiplies
$WUK^((h))$ (indices $n, c$) by every latent $bold(c)_l$ (index $c$) and sums over $c$, giving one $dn$-vector per
batch, head and token — all the keys of all heads. Line 128 does the same with $WUV$. Line 129 is
@eq:ch6p1-score: the no-position dot products with the rebuilt keys plus the RoPE dot products with the shared
`kr` (note `"blr"`: the RoPE key has no head index), times the scale of line 126, $1 \/ sqrt(dn + dr)$.

The absorbed version is the three steps of @sec:ch6p1-absorb-alg:

#code-listing("src/metal_attention/reference.py", lines: "134–156")[#numbered(134)[
````python
def mla_absorb_query(qn, qr, W_UK) -> np.ndarray:
    """q~_i = [W_UK[i]^T qn_i ; qr_i]  (B, H, d_c + d_r): the query that attends to [c_j ; kr_j] directly."""
    qn, qr, W_UK = _np(qn), _np(qr), _np(W_UK)
    return np.concatenate([np.einsum("hnc,bhn->bhc", W_UK, qn), qr], axis=-1)


def mla_decode_absorbed(qn, qr, c, kr, W_UK, W_UV, scale: float | None = None) -> np.ndarray:
    """MLA decode WITH weight absorption — mathematically identical to mla_decode_naive.

    score_ij = qn_i . (W_UK[i] c_j) = (W_UK[i]^T qn_i) . c_j          (associativity)
    out_i    = sum_j p_ij W_UV[i] c_j = W_UV[i] (sum_j p_ij c_j)        (linearity)
    So attention runs on the LATENT cache: keys [c_j ; kr_j], values c_j, one
    "KV head" shared by all H query heads; W_UV is applied once at the end.
    """
    c, kr, W_UV = _np(c), _np(kr), _np(W_UV)
    if scale is None:
        scale = 1.0 / np.sqrt(_np(qn).shape[-1] + _np(qr).shape[-1])
    qa = mla_absorb_query(qn, qr, W_UK)                       # (B, H, d_c + d_r)
    keys = np.concatenate([c, kr], axis=-1)                   # (B, L, d_c + d_r)
    s = np.einsum("bhk,blk->bhl", qa, keys) * scale
    p = softmax(s, axis=-1)
    latent_out = np.einsum("bhl,blc->bhc", p, c)              # (B, H, d_c)
    return np.einsum("hvc,bhc->bhv", W_UV, latent_out)
````
]] <lst:ch6p1-absorbed>

`mla_absorb_query` (lines 134–137) is @eq:ch6p1-qtilde: `"hnc,bhn->bhc"` multiplies each head's query by
$WUK^((h) top)$ (the sum is over $n$, the row index of $WUK$, which is what multiplying by the transpose means),
and the RoPE part is appended unchanged. In `mla_decode_absorbed`, line 151 is step 1; line 152 builds the cache
rows $hat(bold(c))_j$ of @eq:ch6p1-row; lines 153–155 are step 2 — scores against the 576-wide rows, the
softmax, and the weighted sum over the first $dc$ entries only (`c`, not `keys`), @eq:ch6p1-latent-out; line 156
is step 3. The scale on line 150 is computed from the *original* query widths, $dn + dr$, as the pitfall above
demands.

A test asserts that the two functions agree:

#code-listing("tests/test_mla.py", lines: "26–34")[#numbered(26)[
````python
@pytest.mark.parametrize("H,L", [(1, 1), (4, 37), (16, 200)])
def test_absorption_is_exact(H, L):
    rng = np.random.default_rng(H + L)
    qn, qr = rng.normal(size=(2, H, 32)), rng.normal(size=(2, H, 16))
    c, kr = rng.normal(size=(2, L, 64)), rng.normal(size=(2, L, 16))
    W_UK, W_UV = rng.normal(size=(H, 32, 64)) / 8, rng.normal(size=(H, 24, 64)) / 8
    a = ref.mla_decode_naive(qn, qr, c, kr, W_UK, W_UV)
    b = ref.mla_decode_absorbed(qn, qr, c, kr, W_UK, W_UV)
    assert np.abs(a - b).max() < 1e-12
````
]] <lst:ch6p1-test-absorb>

The test uses small random shapes ($dn = 32$, $dr = 16$, $dc = 64$, $dv = 24$) for three combinations of heads
and tokens, including the edge case of one head and one token, and demands agreement to $10^(-12)$. In exact
arithmetic the two are equal; in float64 they differ only by rounding, because they group the same
arithmetic differently (our progress log, `PROGRESS.md`, records agreement to about $10^(-16)$, the size of float64's
rounding unit $2^(-53) approx 1.1 times 10^(-16)$). The GPU kernels of @sec:mla2-staged and @sec:mla3-mma work in fp16 and fp32 and
are tested against `mla_decode_naive` with looser tolerances, for the same reason as in Section 2.11.2.

== What the decode kernel now looks like <sec:ch6p1-kernel-shape>

After absorption, step 2 is attention with an unusual shape. Compare it with the vocabulary of Section 2.6.2:

- *One KV head.* Every query head $i$ attends to the same rows $hat(bold(c))_j$: there is a single "key/value
  head" shared by all $H$ query heads. That is multi-query attention (MQA), with group size $G = H$ — 16 for
  DeepSeek-V2-Lite and 128 for DeepSeek-V2, against at most 6 in the model shapes of Chapters 2–4 (Section 2.6.4;
  Chapter 3's kernels were also run at $G = 8$, and this chapter's GQA comparison uses $G = 8$).
- *Wide keys.* The key is the whole 576-number row; the absorbed queries $tilde(bold(q))_i$ are 576 numbers too.
  Chapter 3's kernels assumed $D = 64$ or 128.
- *The value is part of the key.* The value of token $j$ is $bold(c)_j$, the first 512 entries of the same row.
  Key width and value width differ (576 and 512), and the kernel should read each row from memory once and use
  it twice: for the dot product, and for the weighted sum.
- *Outputs in latent space.* Each head's output $bold(u)_i$ has 512 entries; the up-projection by $WUV^((i))$
  happens after the kernel.

The memory layout follows: the cache is one array `ckv` of shape $(B, L, 576)$ — batch, tokens, row — with
$bold(c)_j$ in entries 0–511 and $bold(k)^"r"_j$ in entries 512–575, and the absorbed queries an array of shape
$(B, H, 576)$.

The first bullet is the one that changes everything. In Section 2.8.3 we found that the arithmetic intensity of
decode is the group size $G$: every key byte read from memory is used by $G$ query heads. With $G = 16$ or
$G = 128$ and wide rows, MLA decode does far more arithmetic per byte than any shape we have met.
#_sec("Arithmetic intensity") computes how much more and places it on the roofline; the answer is that MLA decode
sits near or beyond the ridge point, so it is limited by arithmetic, not bandwidth — and needs a different kind of
kernel.

#check[
  In the Chapter 3 shapes, which one is the closest to MLA's after absorption, and why is it still far off?
  _Answer:_ `qwen2.5-1.5b`, with the largest group, $G = 6$ (12 query heads on 2 KV heads of width 128). MLA has
  $G = 16$ or 128, rows of 576, and a value that is a prefix of the key. Recall too what large $G$ did to
  version 3 in Section 3.12: per-thread state grew with the number of heads until it no longer fit in
  registers. MLA's kernels will meet the same cliff, much harder.
]
