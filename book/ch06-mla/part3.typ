// part3.typ — Chapter 6, third part: the simdgroup_matrix (MMA) kernel, results, bugs & lessons, summary,
// exercises, glossary, further reading, and the appendix with full solutions.
// Every measured number below comes from results/decode_mla.json (rows, memory, models, metadata), from
// results/bandwidth.json summary.peak_read_gbps (83.6 GB/s) or results/compute.json
// summary.matmul_best_tflops_fp16 (3.16 TFLOP/s), from results/battery-2026-11-26/decode_mla.json (rows; the
// first, battery run, cited as history only) and results/battery-2026-11-26/comparison.json (files.decode_mla),
// from results/ab_summary.json (v6_vs_sdpa/*/L32768, Exercise 9 solution), or is arithmetic on those numbers
// shown in the text.
// Listings: `git show 8b8b894:<path>`, line ranges stated in each caption.
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
#import "@preview/cetz:0.4.2"
// Keep units on one line.
#show "GB/s": it => box(it)
#show "TFLOP/s": it => box(it)
#show "GFLOP/s": it => box(it)
// One code size for every listing of the chapter (as in parts 1 and 2).
#show raw.where(block: true): set text(size: 7pt)

// Keep short callouts on one page (a callout split after its title reads badly).
#let key-idea(body) = block(breakable: false, width: 100%, _key-idea(body))
#let pitfall(body) = block(breakable: false, width: 100%, _pitfall(body))
#let check(body) = block(breakable: false, width: 100%, _check(body))

// A bug story: symptom → diagnosis → fix → lesson.
#let bug(title, symptom, diagnosis, fix, lesson) = block(
  width: 100%,
  above: 1.1em,
  below: 1em,
  breakable: true,
  [
    #text(font: sans-font, weight: "bold", size: 9.5pt)[#title]
    #v(-2pt)
    #set par(justify: true)
    #grid(
      columns: (5.6em, 1fr),
      column-gutter: 8pt,
      row-gutter: 6pt,
      text(font: sans-font, size: 8pt, weight: "bold", fill: warn)[SYMPTOM], symptom,
      text(font: sans-font, size: 8pt, weight: "bold", fill: accent)[DIAGNOSIS], diagnosis,
      text(font: sans-font, size: 8pt, weight: "bold", fill: ok)[FIX], fix,
      text(font: sans-font, size: 8pt, weight: "bold", fill: ink-2)[LESSON], lesson,
    )
  ],
)

// Simple table style shared by the tables in this part.
#let _tbl(cols, align: auto, ..cells) = table(
  columns: cols,
  align: align,
  stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
  inset: (x: 5pt, y: 3.5pt),
  ..cells,
)
// A median with its round range in small print.
#let _mr(m, lo, hi) = [#m #text(size: 6.8pt, fill: ink-2)[(#lo–#hi)]]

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

// Colours of the eight SIMD-groups in the tile-ownership figure.
#let _sgc = (
  rgb("#2a78d6"), rgb("#1a7f55"), rgb("#c4561f"), rgb("#7a4fc0"),
  rgb("#b8860b"), rgb("#c0397a"), rgb("#2f8f9d"), rgb("#6b6b2a"),
)

= Kernel 2: the matrix unit <sec:mla3-mma>

#_sec("Why it is slow") ended with a diagnosis: after absorption, every one of the $H$ query heads reads every
latent row, so MLA decode does about $1.9 H$ floating-point operations per byte of cache — 30 at $H = 16$ and 240
at $H = 128$ — and the staged kernel, written in the style of Chapters 1–4 with one dot product at a time per
SIMD-group, could not deliver those operations fast enough. When an operation is *compute-bound*, the question
is no longer "how few bytes can I move?" but "how many multiply-adds can I issue per cycle?". On a GPU, the
answer to the second question is: use the instructions built for matrix products.

This section builds the second MLA kernel, `decode_mla_mma.metal`, around Metal's *SIMD-group matrix*
instructions. We first say what those instructions do (@sec:mla3-simdmat), then rewrite one tile of MLA decode
as two small matrix products (@sec:mla3-two-gemms), assign the pieces of those products to the eight SIMD-groups
of a threadgroup (@sec:mla3-ownership), and walk through the kernel step by step. The file is 119 lines; we show
every non-blank line except the three loader markers on lines 28, 29 and 31 (Chapter 0, Section 0.9.1).

== Matrix multiply-accumulate on a SIMD-group <sec:mla3-simdmat>

Recall from Chapter 1 that a *SIMD-group* is 32 threads (*lanes*) that execute one instruction stream together,
and that SIMD-group intrinsics such as `simd_sum` let the lanes combine values held in each other's registers
without going through memory. The Metal Shading Language extends this idea from vectors to small matrices.

A *`simdgroup_matrix<T, 8, 8>`* is an $8 times 8$ matrix of element type `T` (here `half` or `float`) that is
held *collectively* by the 32 lanes of a SIMD-group: its $64$ elements are spread over $32$ lanes, so each lane
holds $64 \/ 32 = 2$ of them in its registers. Which lane holds which element is the compiler's business; our
code never looks at individual elements. It only works on whole matrices, with four operations:

- `simdgroup_load(M, ptr, stride, origin, transpose)` reads an $8 times 8$ block from memory (device or
  threadgroup) into `M`. Row $r$ of the block starts at `ptr + r * stride`: `stride` is the *leading
  dimension*, the number of elements between consecutive rows of the big matrix the block is cut from. With
  `transpose = true` the block is transposed on the way in.
- `simdgroup_store(M, ptr, stride)` writes `M` back the same way.
- `simdgroup_multiply_accumulate(D, A, B, C)` computes $D = A B + C$ for $8 times 8$ matrices.
- `simdgroup_multiply(D, A, B)` computes $D = A B$.

We call $D = A B + C$ a *matrix multiply-accumulate*, or *MMA*. One $8 times 8 times 8$ MMA performs $8 dot 8 dot
8 = 512$ multiply-adds, i.e. $1024$ floating-point operations (FLOPs) with the convention of Chapter 0 that a
multiply-add counts as two. That is $1024 \/ 32 = 32$ FLOPs per lane for a single instruction sequence, against
two for one scalar fused multiply-add — and, just as important, moving operands between lanes is part of the
operation, not something our code must arrange with `simd_shuffle` or threadgroup memory.

#pitfall[
  It is tempting to say "the M2 has a matrix unit" and stop there. We do not know how Apple implements
  `simdgroup_matrix` operations in the M2's GPU — nothing in this repository measures it, and we will not guess.
  In this chapter "the matrix unit" is shorthand for *whatever hardware path executes these instructions*. What
  we *have* measured is the ceiling: MLX's best fp16 matrix multiplication reached 3.16 TFLOP/s in Chapter 0
  (`results/compute.json`). That number is our compute roof.
]

Four details of the API matter below. First, all three operands of an MMA are $8 times 8$; bigger products are
built by looping over $8 times 8$ blocks, exactly like a blocked matrix multiplication on a CPU. Second, the
inputs $A, B$ may be `half` while the accumulator $C, D$ is `float`: the kernel multiplies in the cache's
precision and accumulates in 32-bit floating point, the same "narrow storage, wide accumulator" rule as every
kernel since Chapter 2. Third, a load needs only the leading dimension, so a block can be cut out of a row of the
KV cache in place — no copy into a special layout. Fourth, a matrix's elements live in registers, so an array of
$n$ accumulator matrices costs $2n$ registers per lane — a budget we will count carefully.

== Decode as two small matrix products <sec:mla3-two-gemms>

#_sec("Weight absorption") turned MLA decode into attention with $H$ query heads and a single shared "KV head": the
absorbed query of head $h$ is a row $tilde(bold(q))_h in RR^(576)$, cache row $j$ is $[bold(c)_j; bold(k)^"r"_j]
in RR^(576)$, and the value of row $j$ is its first $512$ entries, $bold(c)_j$. (From here on we index heads by $h$
instead of $i$, because $i$ will index the accumulator tiles `O[i]`.) Fix a group of $H_g = 16$ heads (the
kernel's `HG`, *heads per threadgroup*) and a *tile* of $T = 32$ consecutive cache rows starting at row $t_0$ (the
kernel's `KT`). Do not confuse $H_g$ with the group size $G = H$ of @sec:ch6p1-kernel-shape: all $H$ heads share
one KV row, and $H_g$ only says how many of them one threadgroup serves. Stack the 16 queries into a matrix and the
32 rows into another:

$ tilde(Q) &= mat(tilde(bold(q))_(h_0)^top; dots.v; tilde(bold(q))_(h_0+15)^top) in RR^(16 times 576), quad
  K = mat([bold(c)_(t_0); bold(k)^"r"_(t_0)]^top; dots.v; [bold(c)_(t_0+31); bold(k)^"r"_(t_0+31)]^top) in
  RR^(32 times 576), \
  C &= K_(:, 0:512) in RR^(32 times 512). $

Then the online-softmax step of Chapter 3 (Section 3.4) for all 16 heads and all 32 keys of the tile is

$ S &= tilde(Q) K^top in RR^(16 times 32) && "(all scores of the tile)" \
  bold(m)' &= max(bold(m), "rowmax"(sigma S)), quad bold(gamma) = e^(bold(m) - bold(m)') && "(per head)" \
  P &= exp(sigma S - bold(m)' bold(1)^top) in RR^(16 times 32) && "(unnormalized probabilities)" \
  bold(z)' &= bold(gamma) dot.o bold(z) + P bold(1) && "(running denominators)" \
  O' &= "diag"(bold(gamma)) thin O + P C in RR^(16 times 512) && "(running numerators)" $ <eq:mla3-tile>

where $sigma = 1 \/ sqrt(192)$ is the softmax scale (called "scale" in @eq:ch6p1-score and `scale` in the code;
the head dimension of the *unabsorbed* model, $128 + 64$), $bold(gamma) in RR^(16)$ holds the heads' correction
factors (the code's `corr`), $bold(m), bold(z) in RR^(16)$ are the running maxima and denominators of the 16 heads,
$dot.o$ is elementwise
product, $bold(1)$ is a vector of ones, and $"diag"(bold(v))$ is the diagonal matrix with $bold(v)$ on its
diagonal. Every line is the per-head update of Chapter 3 written for 16 heads at once; nothing new happens
mathematically. What is new is the *shape*: the first and last lines are genuine matrix products, and they hold
all the arithmetic.

*Where the FLOPs are.* Per tile, $S = tilde(Q) K^top$ costs $2 dot 16 dot 32 dot 576 = 589 thin 824$ FLOPs and
$P C$ costs $2 dot 16 dot 32 dot 512 = 524 thin 288$; together $1 thin 114 thin 112 = 2 H_g T (576 + 512)$. The
softmax line costs about $16 dot 32$ exponentials — a few hundred operations. So over $99%$ of the work is in the
two products, which is precisely what MMA instructions do well.

*Why a diagonal matrix?* The rescale "multiply row $r$ of $O$ by $gamma_r$" is not a matrix product in the
everyday sense, but it *is* $"diag"(bold(gamma)) O$: left-multiplying by a diagonal matrix scales rows. The
kernel uses this identity because $O$ lives in `simdgroup_matrix` accumulators whose elements it cannot address
individually; an MMA with a diagonal matrix is a way to scale rows of a matrix it cannot see into.

#key-idea[
  After absorption, one tile of MLA decode is two small dense matrix products —
  $(16 times 576) dot (576 times 32)$ and $(16 times 32) dot (32 times 512)$ — glued by an online-softmax step
  on a $16 times 32$ score block. A compute-bound problem written as matrix products can use the matrix
  instructions; a compute-bound problem written as many independent dot products cannot.
]

=== A tile update by hand <sec:mla3-hand>

Shrink everything: $H_g = 2$ heads, $T = 2$ keys, latent width 2, and pretend the scores are already scaled
($sigma = 1$). Suppose after earlier tiles the state is
$ bold(m) = (1, 0), quad bold(z) = (3, 2), quad O = mat(2, 4; 1, 1), $
and the new tile has scores and latent rows
$ S = mat(3, 1; 0, 0), quad C = mat(1, 0; 0, 2) quad ("row" j "of" C "is" bold(c)_j). $

*Head 0:* $m' = max(1, 3, 1) = 3$, $gamma_0 = e^(1 - 3) = e^(-2) approx 0.1353$, and
$P_(0,:) = (e^(3-3), e^(1-3)) = (1, 0.1353)$. *Head 1:* $m' = max(0, 0, 0) = 0$, $gamma_1 = e^0 = 1$, and
$P_(1,:) = (1, 1)$. Hence
$ "diag"(bold(gamma)) O &= mat(0.1353, 0; 0, 1) mat(2, 4; 1, 1) = mat(0.2707, 0.5413; 1, 1), \
  P C &= mat(1, 0.1353; 1, 1) mat(1, 0; 0, 2) = mat(1, 0.2707; 1, 2), $
so $O' = "diag"(bold(gamma)) O + P C = mat(1.2707, 0.8120; 2, 3)$ and $bold(z)' = (3 dot 0.1353 + 1.1353, thin 2 dot 1 + 2) = (1.5413, 4)$.
Head 0's old numerator shrank by $e^(-2)$ because its maximum rose by 2; head 1's maximum did not move, so its
row was multiplied by exactly 1. Both heads are handled by the same two matrix products.

#check[
  Continue the example: a third tile arrives with scores $S = mat(0, 0; 5, 0)$ and $C = mat(1, 1; 0, 0)$. Which
  head's row of $O$ gets rescaled, by what factor, and what are the new $bold(m)$ and $bold(z)$?
  #text(size: 8.5pt, fill: ink-2)[(Answer: head 0 keeps $m = 3$, factor 1; head 1's maximum becomes 5, factor
  $e^(-5) approx 0.0067$; $bold(z) = (1.5413 + 2e^(-3), thin 4e^(-5) + 1 + e^(-5)) approx (1.6409, 1.0337)$.)]
]

== The threadgroup and who owns which tile <sec:mla3-ownership>

The kernel's header states the whole plan; read it before the code.

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_mla_mma.metal", lines: "1–26")[
#numbered(1)[````cpp
// decode_mla_mma.metal — MLA decode with SIMD-group MATRIX instructions.
//
// After absorption, MLA decode for one sequence is two small matrix products
// per tile of KT cached rows (Ch. 6):
//     S = Q~ K^T          (HG heads x KT keys;   inner dimension DC + DR = 576)
//     O = O * diag(corr) + P C     (HG x DC;     inner dimension KT)
// with an online-softmax step in between (P = exp(S * scale - m)). Every head
// reuses every row, so the arithmetic per byte grows with the head count:
// this is compute work, and the GPU's matrix unit is the tool for it.
//
// simdgroup_matrix<T, 8, 8> is an 8 x 8 tile held collectively by the 32
// lanes of a SIMD-group (2 elements per lane); simdgroup_multiply_accumulate
// computes D = A B + C on such tiles in one instruction sequence. Inputs are
// T (half/float); accumulators are float.
//
// One threadgroup = 8 SIMD-groups = one (batch, group of HG = 16 heads, split).
//   scores: SIMD-group s computes S tile (rows 8*(s/4).., keys 8*(s%4)..)
//   softmax: thread h < HG updates head h's running (m, z), writes P and corr
//   output: SIMD-group s owns O rows 8*(s%2).., columns 8*16*(s/2) .. +128
//           (16 accumulator tiles = 32 floats per lane)
// The cache must have at least ceil(L / KT) * KT rows (zero padding is fine):
// tiles never read outside the buffer; keys >= L are masked to -inf.
//
// Template: T, DC, DR, HG (= 16), KT (= 32).
// Inputs:  qa (B, H, DC+DR); ckv (B, Lcap, DC+DR); H, L, Lcap, chunk (int); scale (float)
// Outputs: part_m, part_z (B*H, S); part_acc (B*H, S, DC) float32
````]
] <lst:mla3-header>]

A threadgroup is *256 threads = 8 SIMD-groups* and serves one sequence `b`, one group of $H_g = 16$ query heads,
and one *split* of the keys (split-K, Chapter 3, Section 3.8). With DeepSeek-V2-Lite's 16 heads there is one
head group; with DeepSeek-V2's 128 heads there are 8, and each is a separate threadgroup that reads the same
latent rows. Within a threadgroup, work is divided twice, differently for the two products (@fig:mla3-own):

- *Scores.* $S$ is $16 times 32$, i.e. $2 times 4 = 8$ tiles of $8 times 8$ — one per SIMD-group. SIMD-group $s$
  takes row block $r_b = floor(s \/ 4)$ (heads $8 r_b, dots, 8 r_b + 7$ of the group) and column block
  $c_b = s mod 4$ (keys $t_0 + 8 c_b, dots, t_0 + 8 c_b + 7$). Each tile needs $576 \/ 8 = 72$ MMAs along the
  inner dimension.
- *Output.* $O$ is $16 times 512$, i.e. $2 times 64 = 128$ tiles — sixteen per SIMD-group. SIMD-group $s$ owns
  row block $s mod 2$ and the 16 consecutive column tiles starting at tile $16 floor(s \/ 2)$, i.e. latent
  columns $128 floor(s \/ 2)$ to $128 floor(s \/ 2) + 127$. Its 16 accumulators `O[0..15]` stay in registers for
  the whole split: $16 dot 2 = 32$ floats per lane, as the header says.
- *Softmax.* Between the two products, only threads $0, dots, 15$ work: thread $h$ owns head $h$'s row of the
  score block, its running $m$ and $z$, and its diagonal entry.

#let _own-fig = cetz.canvas(length: 1cm, {
  import cetz.draw: *
  let small(body) = text(size: 6.5pt, body)
  // ---- (a) score tile S: 16 heads x 32 keys, 2 x 4 blocks of 8 x 8
  let bw = 1.55
  let bh = 0.62
  let ax = 2.2
  let ay = 0.0
  content((ax + 2 * bw, ay + 0.95), text(size: 7.5pt, weight: "bold")[(a) Step 1: $S = tilde(Q) K^top$, $16 times 32$])
  for s in range(8) {
    let rb = calc.quo(s, 4)
    let cb = calc.rem(s, 4)
    let x = ax + cb * bw
    let y = ay - rb * bh
    let col = _sgc.at(s)
    rect((x, y - bh), (x + bw, y), fill: col.lighten(75%), stroke: 0.6pt + col)
    content((x + bw / 2, y - bh / 2), text(size: 7pt, weight: "bold", fill: col.darken(25%))[SG #s])
  }
  for cb in range(4) {
    content((ax + cb * bw + bw / 2, ay + 0.3), small[keys #(8 * cb)–#(8 * cb + 7)])
  }
  content((ax - 0.1, ay - bh / 2), anchor: "east", small[heads 0–7])
  content((ax - 0.1, ay - 1.5 * bh), anchor: "east", small[heads 8–15])
  // softmax note on the right
  let rx = ax + 4 * bw + 0.35
  line((rx, ay), (rx, ay - 2 * bh), stroke: 0.6pt + ink-2, mark: (start: "|", end: "|"))
  content((rx + 0.15, ay - 0.35), anchor: "west", small[Step 2: thread $h < 16$ rescans])
  content((rx + 0.15, ay - 0.7), anchor: "west", small[row $h$ of `Ssh` (scores → $P$),])
  content((rx + 0.15, ay - 1.05), anchor: "west", small[updates $m_h, z_h$, writes $gamma_h$])
  // ---- (b) output O: 16 heads x 512 latent columns, 2 x 64 tiles
  let tw = 0.19
  let gx = 1.3
  let gy = -2.85
  content((gx + 32 * tw, gy + 0.95), text(size: 7.5pt, weight: "bold")[(b) Step 3: $O <- "diag"(bold(gamma)) O + P C$, $16 times 512$ accumulators])
  for g in range(4) {
    for orb in range(2) {
      let s = 2 * g + orb
      let col = _sgc.at(s)
      let x = gx + g * 16 * tw
      let y = gy - orb * bh
      rect((x, y - bh), (x + 16 * tw, y), fill: col.lighten(75%), stroke: 0.6pt + col)
      for i in range(1, 16) {
        line((x + i * tw, y - bh), (x + i * tw, y), stroke: 0.25pt + col.lighten(35%))
      }
      content((x + 8 * tw, y - bh / 2), box(fill: col.lighten(75%), inset: 1.5pt,
        text(size: 7pt, weight: "bold", fill: col.darken(25%))[SG #s: `O[0..15]`]))
    }
    content((gx + g * 16 * tw + 8 * tw, gy + 0.3), small[columns #(128 * g)–#(128 * g + 127)])
  }
  content((gx - 0.1, gy - bh / 2), anchor: "east", small[heads 0–7])
  content((gx - 0.1, gy - 1.5 * bh), anchor: "east", small[heads 8–15])
  content((gx + 32 * tw, gy - 2 * bh - 0.3), small[each thin cell = one $8 times 8$ accumulator tile; 128 tiles, 16 per SIMD-group, 32 floats per lane])
})

#figure(
  _own-fig,
  caption: [Who computes what in one threadgroup of `decode_mla_mma.metal` (8 SIMD-groups, $H_g = 16$ heads,
  $T = 32$ keys per tile, $d_c = 512$). (a) In step 1 SIMD-group $s$ computes the $8 times 8$ score tile at row
  block $floor(s\/4)$, column block $s mod 4$ (lines 62–70 of @lst:mla3-scores). (b) In step 3 SIMD-group $s$
  owns row block $s mod 2$ and latent columns $128 floor(s\/2)$ to $128 floor(s\/2)+127$ (lines 52–53 of
  @lst:mla3-setup). The same colour is the same SIMD-group: SG 1 works on heads 0–7 in step 1 but on heads 8–15
  in step 3, which is why the score block must go through threadgroup memory.],
) <fig:mla3-own>

The two partitions are different on purpose. For the scores, the natural unit is an $8 times 8$ block of $S$, and
there are exactly eight. For the output, there are 128 tiles to share, and they must stay put in registers from
one key tile to the next. Splitting by columns gives each SIMD-group a fixed slice of the latent row to read in
step 3 (128 consecutive values, 256 bytes in fp16), and splitting the two head blocks between neighbouring
SIMD-groups keeps both row blocks busy. The price of using two different partitions is that step 3 needs scores
computed by *other* SIMD-groups — so $S$ (then $P$) is passed through threadgroup memory, with a barrier.

#check[
  Which SIMD-group computes the score of head 11 for key $t_0 + 20$? Which SIMD-group, and which of its
  accumulators `O[i]`, holds the output of head 11 at latent column 300?
  #text(size: 8.5pt, fill: ink-2)[(Answer: row block 1, column block 2, so $s = 4 dot 1 + 2 = 6$. Column 300 is
  in column tile $floor(300\/8) = 37$, in group $floor(37\/16) = 2$; row block 1; so $s = 2 dot 2 + 1 = 5$ and
  $i = 37 - 32 = 5$.)]
]

== Setup <sec:mla3-setup>

#code-listing("src/metal_attention/kernels/decode_mla_mma.metal", lines: "32–57")[
#numbered(32)[````cpp
constexpr int DK = DC + DR;
constexpr int OCOLS = DC / 8 / 4;             // accumulator tiles per SIMD-group (16 for DC = 512)
uint n_hg = uint(H) / HG;
uint b = threadgroup_position_in_grid.x / n_hg;
uint h0 = (threadgroup_position_in_grid.x % n_hg) * HG;
uint split = threadgroup_position_in_grid.y;
uint S_ = threadgroups_per_grid.y;
uint sg = simdgroup_index_in_threadgroup;
uint tid = thread_position_in_threadgroup.x;

uint l_begin = split * uint(chunk);
uint l_end = metal::min(uint(L), l_begin + uint(chunk));

threadgroup float Ssh[HG * KT];      // scores, then probabilities P
threadgroup float Dsh[2 * 64];       // diag(corr) for the two 8-row blocks
threadgroup float msh[HG], zsh[HG];
if (tid < HG) { msh[tid] = -INFINITY; zsh[tid] = 0.0f; }

simdgroup_matrix<float, 8, 8> O[OCOLS];
for (int i = 0; i < OCOLS; ++i) O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
uint orb = sg % 2;                    // my O row block
uint ocb0 = (sg / 2) * OCOLS;         // my first O column tile

const device T* Q = qa + (b * uint(H) + h0) * DK;
const device T* C = ckv + b * uint(Lcap) * DK;
threadgroup_barrier(mem_flags::mem_threadgroup);
````]
] <lst:mla3-setup>

*Lines 32–33* fix the key width $D_K = 576$ and the number of accumulator tiles per SIMD-group: $512 \/ 8 \/ 4 =
16$ (64 column tiles shared by 4 column groups). Both are `constexpr`, so the loops over `OCOLS` have
compile-time bounds and the array `O` can stay in registers — the lesson of bug \#14 in Chapter 3.

*Lines 34–40* decode the grid. The x-dimension of the grid enumerates (sequence, head group) pairs: with
`n_hg` $= H \/ 16$ groups per sequence, threadgroup `x` serves sequence `x / n_hg` and heads `h0` to `h0 + 15`.
The y-dimension enumerates splits, as in every split-K kernel since Chapter 3. *Lines 42–43* give the split its
keys, $[ell_"begin", ell_"end")$; the wrapper (@sec:mla3-wrapper) makes `chunk` a multiple of 32, so every split
starts on a tile boundary.

*Lines 45–48* declare all the threadgroup memory the kernel uses: `Ssh`, the $16 times 32$ score block (later
overwritten by $P$), `Dsh`, two $8 times 8$ diagonal matrices (one per row block), and the running `msh`, `zsh`
of the 16 heads, initialized to the empty online-softmax state $(-infinity, 0)$. In bytes:
$16 dot 32 dot 4 + 128 dot 4 + 2 dot 16 dot 4 = 2048 + 512 + 128 = 2688$ — under a tenth of the 32 KiB limit
that bit the staged kernel (bug \#17). Note what is *not* here: the kernel does not stage cache rows in
threadgroup memory at all. `simdgroup_load` reads $8 times 8$ blocks straight from device memory; the GPU's
caches, not our code, serve repeated reads (we return to this in @sec:mla3-limits).

*Lines 50–53* create the 16 output accumulators, zero them, and compute this SIMD-group's ownership from
@fig:mla3-own: row block `orb = sg % 2`, first column tile `ocb0 = (sg / 2) * 16`. *Lines 55–56* point `Q` at the
group's 16 absorbed queries (rows of length 576) and `C` at this sequence's cache. *Line 57* is a barrier so that
every SIMD-group sees the initialized `msh`, `zsh` before the loop.

== Step 1: the scores <sec:mla3-step1>

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_mla_mma.metal", lines: "59–72")[
#numbered(59)[````cpp
for (uint t0 = l_begin; t0 < l_end; t0 += KT) {
    // ---- S = Q~ K^T for this tile: one 8x8 tile per SIMD-group ----
    {
        uint rb = sg / 4, cb = sg % 4;
        simdgroup_matrix<float, 8, 8> Sacc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> A, Bt;
        for (int k = 0; k < DK; k += 8) {
            simdgroup_load(A, Q + rb * 8 * DK + k, DK);
            simdgroup_load(Bt, C + (t0 + cb * 8) * DK + k, DK, ulong2(0, 0), true);  // K^T block
            simdgroup_multiply_accumulate(Sacc, A, Bt, Sacc);
        }
        simdgroup_store(Sacc, Ssh + rb * 8 * KT + cb * 8, KT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
````]
] <lst:mla3-scores>]

The loop of line 59 walks the split one tile of 32 keys at a time. Inside, each SIMD-group computes *one*
$8 times 8$ block of $S = tilde(Q) K^top$, as a sum of 72 products of $8 times 8$ blocks along the 576-long inner
dimension:
$ S_(r_b, c_b) = sum_(k = 0, 8, 16, dots, 568) tilde(Q)_(r_b, k) thin (K_(c_b, k))^top. $
*Line 66* loads $tilde(Q)_(r_b, k)$: 8 query rows starting at row $8 r_b$, 8 columns starting at $k$; the leading
dimension is `DK` because the queries are rows of 576 numbers. *Line 67* loads the matching block of $K$ — rows
$t_0 + 8 c_b, dots, t_0 + 8 c_b + 7$ of the cache, columns $k, dots, k + 7$ — *transposed*, which gives the
$8 times 8$ block of $K^top$ the product needs. The transpose costs nothing in our code: it is a flag of the load.
*Line 68* accumulates in fp32. *Line 70* writes the finished block to its place in `Ssh` (leading dimension 32,
the width of the score block), and *line 72* waits until all eight blocks are there.

Note that the first 512 columns of the inner dimension multiply latent entries $bold(c)_j$ by the absorbed
$W_"UK"^top bold(q)^"n"_h$, and the last 64 multiply the RoPE key $bold(k)^"r"_j$ by $bold(q)^"r"_h$; the kernel does not
distinguish them. That is the decoupled-RoPE design of #_sec("RoPE and why") paying off: the score is one dot
product over a single 576-wide row.

== Step 2: the online-softmax row step <sec:mla3-step2>

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_mla_mma.metal", lines: "74–92")[
#numbered(74)[````cpp
    // ---- online softmax per head row ----
    if (tid < HG) {
        uint n_valid = metal::min(uint(KT), l_end - t0);
        float m_old = msh[tid], m_new = m_old;
        for (uint j = 0; j < n_valid; ++j) m_new = metal::max(m_new, Ssh[tid * KT + j] * scale);
        float corr = rescale(m_old, m_new);
        float sum = 0.0f;
        for (uint j = 0; j < uint(KT); ++j) {
            float p = j < n_valid ? metal::exp(Ssh[tid * KT + j] * scale - m_new) : 0.0f;
            Ssh[tid * KT + j] = p;
            sum += p;
        }
        msh[tid] = m_new;
        zsh[tid] = zsh[tid] * corr + sum;
        // diag(corr) for this head's 8-row block
        uint blk = tid / 8, r = tid % 8;
        for (uint c = 0; c < 8; ++c) Dsh[blk * 64 + r * 8 + c] = (c == r) ? corr : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
````]
] <lst:mla3-softmax>]

Sixteen threads — `tid` 0 to 15, which are lanes 0–15 of SIMD-group 0 — each take one head's row of `Ssh`. This
is @eq:mla3-tile's second to fourth lines written out for one head, using the `rescale` helper of
`decode_common.metal` (Chapter 3), which returns exactly 0 when the old maximum is $-infinity$:

- *Line 76:* `n_valid` is the number of keys of this tile that really belong to the split: 32 except in the last
  tile of the last split, where it is `L - t0`.
- *Line 78:* the new maximum over the *valid* scaled scores only.
- *Lines 79–85:* the correction factor, then $p_j = e^(sigma S_(h j) - m')$ for valid keys and *exactly 0* for the
  rest, written back over the scores, and their sum.
- *Lines 86–87:* the new $m$ and $z$.
- *Lines 89–90:* thread $h$ writes row $r = h mod 8$ of the diagonal matrix for its row block $h \/ 8$: the
  value $gamma_h$ on the diagonal, zeros elsewhere. Sixteen threads write the two $8 times 8$ matrices of
  `Dsh` completely, so no stale entry survives from the previous tile.

*Line 92* is the second barrier: $P$ and `Dsh` must be complete before any SIMD-group starts step 3.

#pitfall[
  Masking by "$p = 0$" protects the *softmax*, not the *product*. Rows past the end of the sequence still enter
  $P C$ (step 3 always multiplies a full $32$-row tile), as $0 dot c$. If such a row contained an infinity or a
  NaN, $0 dot infinity = "NaN"$ would poison the head's output. The header (line 21) says the buffer needs at
  least $ceil(L \/ 32) dot 32$ rows and that "zero padding is fine"; what actually matters is that the rows between
  $L$ and the next multiple of 32 exist *and hold finite numbers* (the capacity test below pads with 7.0). A freshly
  allocated, never-written buffer gives no such guarantee. (Line 22's "masked to -inf" is also loose: the code
  never writes $-infinity$; line 82 sets $p = 0$.)
]

== Step 3: rescale and accumulate <sec:mla3-step3>

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_mla_mma.metal", lines: "94–110")[
#numbered(94)[````cpp
    // ---- O = diag(corr) O + P C ----
    {
        simdgroup_matrix<float, 8, 8> Dm, P;
        simdgroup_load(Dm, Dsh + orb * 64, 8);
        for (int i = 0; i < OCOLS; ++i) simdgroup_multiply(O[i], Dm, O[i]);
        simdgroup_matrix<T, 8, 8> Cm;
        for (int kk = 0; kk < KT; kk += 8) {
            simdgroup_load(P, Ssh + orb * 8 * KT + kk, KT);
            for (int i = 0; i < OCOLS; ++i) {
                simdgroup_load(Cm, C + (t0 + kk) * DK + (ocb0 + i) * 8, DK);
                simdgroup_multiply_accumulate(O[i], P, Cm, O[i]);
            }
        }
    }
    // Ssh / Dsh are rewritten by the next tile.
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
````]
] <lst:mla3-update>]

*Lines 97–98* are the rescale. The SIMD-group loads the diagonal matrix of its row block and replaces each of its
16 accumulators by $"diag"(bold(gamma)) O_i$ — row $r$ of every tile is multiplied by its head's correction
factor. (The header comment on line 6 writes this product as `O * diag(corr)`; with the diagonal on the *right*
that would scale *columns*. The code multiplies with `Dm` on the left, which is what @eq:mla3-tile needs.)

*Lines 99–106* accumulate $P C$. For each of the four $8$-key slices `kk` of the tile, the SIMD-group loads the
$8 times 8$ slice of $P$ for its row block from `Ssh` (line 101), then, for each of its 16 column tiles, the $8
times 8$ block of latent values — rows $t_0 + "kk", dots, t_0 + "kk" + 7$, columns $8("ocb0" + i), dots$ — straight
from the cache (line 103), and accumulates (line 104). Here the "value reuse" of MLA is visible in the
addresses: line 103 reads the *same rows* of `C` that line 67 read as keys, columns $0$–$511$ only.

Per tile, each SIMD-group therefore issues 72 MMAs in step 1, 16 multiplies in the rescale, and $4 dot 16 = 64$
MMAs in step 3: 152 matrix operations, 1216 per threadgroup.

*Line 109* is the third barrier: the next iteration's step 1 overwrites `Ssh`, and a fast SIMD-group must not do
that while a slow one is still reading $P$.

#check[
  Why are three barriers per tile necessary, and not two? Name, for each barrier, a SIMD-group that could read
  wrong data without it.
  #text(size: 8.5pt, fill: ink-2)[(Answer: line 72 — SIMD-group 0's threads would run the softmax on blocks that
  SIMD-groups 1–7 have not stored; line 92 — any SIMD-group could load $P$ or `Dsh` before threads 0–15 finish;
  line 109 — a SIMD-group starting the next tile would overwrite `Ssh` while another still loads $P$ at line 101.)]
]

== Writing the partial state and merging <sec:mla3-write>

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_mla_mma.metal", lines: "112–119")[
#numbered(112)[````cpp
// ---- write the unnormalized partial state ----
if (tid < HG) {
    uint p_idx = (b * uint(H) + h0 + tid) * S_ + split;
    part_m[p_idx] = msh[tid];
    part_z[p_idx] = zsh[tid];
}
device float* dst = part_acc + ((b * uint(H) + h0 + orb * 8) * S_ + split) * DC;
for (int i = 0; i < OCOLS; ++i) simdgroup_store(O[i], dst + (ocb0 + i) * 8, S_ * DC);
````]
] <lst:mla3-write>]

After its last tile, the threadgroup writes the split's *unnormalized* state: $m$ and $z$ per head (threads 0–15,
lines 113–117), and the $16 times 512$ numerator, stored directly from the accumulators (lines 118–119). Row $r$ of
a tile is head `h0 + orb*8 + r`, and consecutive heads are `S_ * DC` floats apart in `part_acc` (shape
$(B H, S, d_c)$), which is exactly the leading dimension passed to `simdgroup_store`. This is the same partial-state
format as the staged kernel and as Chapter 3's split-K kernels with $D = d_c = 512$, so the *same* merge kernel,
`decode_merge.metal`, combines the splits (Chapter 3, Section 3.6).

== The wrapper: padding, splits and the merge <sec:mla3-wrapper>

#code-listing("src/metal_attention/ops/mla.py", lines: "11–47")[
#numbered(11)[````python
_mla = _kernel("decode_mla", ["qa", "ckv", "L", "chunk", "scale"], ["part_m", "part_z", "part_acc"])
_mla_mma = _kernel("decode_mla_mma", ["qa", "ckv", "H", "L", "Lcap", "chunk", "scale"],
                   ["part_m", "part_z", "part_acc"])
MMA_HEADS = 16   # heads per threadgroup in the matrix kernel
MMA_KT = 32      # keys per tile


def mla_latent_attention_mma(qa: mx.array, ckv: mx.array, d_c: int, scale: float, L: int | None = None,
                             n_splits: int | None = None) -> mx.array:
    """Matrix-instruction version of mla_latent_attention (H multiple of 16, half/float).

    ``ckv`` may hold more rows than ``L`` (preallocated capacity); it must have
    at least ceil(L / 32) * 32 rows — if not, it is zero-padded here (a copy).
    """
    B, H, DK = qa.shape
    L = L or ckv.shape[1]
    assert H % MMA_HEADS == 0 and d_c % 128 == 0 and (DK - d_c) % 8 == 0
    assert qa.dtype in (mx.float16, mx.float32) and qa.dtype == ckv.dtype
    need = -(-L // MMA_KT) * MMA_KT
    if ckv.shape[1] < need:
        ckv = mx.pad(ckv, [(0, 0), (0, need - ckv.shape[1]), (0, 0)])
    S = n_splits or choose_splits(L, B * H // MMA_HEADS)
    chunk = -(-L // S)
    chunk = -(-chunk // MMA_KT) * MMA_KT     # splits start on tile boundaries
    S = -(-L // chunk)
    part_m, part_z, part_acc = _mla_mma(
        inputs=[qa, ckv, H, L, ckv.shape[1], chunk, scale],
        template=[("T", qa.dtype), ("DC", d_c), ("DR", DK - d_c), ("HG", MMA_HEADS), ("KT", MMA_KT)],
        grid=(B * (H // MMA_HEADS) * 256, S, 1), threadgroup=(256, 1, 1),
        output_shapes=[(B * H, S), (B * H, S), (B * H, S, d_c)], output_dtypes=[mx.float32] * 3,
    )
    (out,) = _merge(
        inputs=[part_m, part_z, part_acc, S], template=[("T", qa.dtype), ("D", d_c)],
        grid=(B * H * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(B * H, d_c)], output_dtypes=[qa.dtype],
    )
    return out.reshape(B, H, d_c)
````]
] <lst:mla3-wrapper>

Three decisions in this wrapper keep the kernel simple.

*The padding rule (lines 29–31).* A tile always reads 32 rows. Splits start on multiples of 32 (lines 33–35, below),
so the last tile of the last split starts at the largest multiple of 32 below $L$ and ends at row
$ceil(L \/ 32) dot 32 - 1$. The buffer must have at least $ceil(L \/ 32) dot 32$ rows; if it has fewer, line 31
pads with zeros (a copy, so a production cache should be allocated with a capacity that is a multiple of 32 —
the cache of Chapter 4, or a preallocated buffer, typically is). *Example:* $L = 70$: tiles start at 0, 32, 64;
the last has `n_valid` $= 6$ and reads rows 64–95, so the buffer needs 96 rows; rows 70–95 are masked to $p = 0$.

*Splits on tile boundaries (lines 32–35).* The number of splits comes from Chapter 3's `choose_splits`, but it
counts head *groups*, not heads: `B * H // 16` threadgroup units. The chunk is rounded up to a multiple of 32
and the split count recomputed, so no split is empty and only the last tile of the whole sequence is partial.

*Launch shape (line 39).* The grid has $B dot (H \/ 16)$ threadgroups of 256 threads in x and $S$ in y. Lines
42–46 run the merge with one SIMD-group per (sequence, head), exactly as in Chapter 3.

The `assert` on line 27 states the kernel's limits: $H$ must be a multiple of 16, $d_c$ a multiple of 128 (four
column groups of whole $8$-wide tiles), and the RoPE width a multiple of 8. `mla_decode` (@sec:mla3-full) picks
this kernel automatically when they hold and falls back to the staged kernel otherwise.

== Resources: what the kernel costs per lane <sec:mla3-resources>

Recall from Chapter 3 (Section 3.12) that per-thread state lives in registers until there is too much of it,
and that a kernel whose state spills runs at a fraction of its speed. Count the MMA kernel's state per lane:

#figure(
  _tbl(
    (auto, auto, auto),
    align: (left, left, right),
    table.header([Object], [Matrices], [Values per lane]),
    [`O[0..15]` (accumulators, float)], [16], [32 floats],
    [`Sacc`, `Dm`, `P` (float)], [3], [6 floats],
    [`A`, `Bt`, `Cm` (`T` = half)], [3], [6 halves],
    [indices, `m_old`, `m_new`, `sum`, …], [—], [a few dozen scalars],
  ),
  caption: [Per-lane state of `decode_mla_mma.metal` (each $8 times 8$ matrix is 2 values per lane). The
  accumulators dominate and do not depend on the total head count $H$: more heads mean more threadgroups, not
  more state per lane.],
) <tab:mla3-regs>

This is the structural difference from the staged kernel of #_sec("Kernel 1"): there, a SIMD-group served
$H \/ 8$ heads and each lane carried accumulator state for all of them, so the state per lane grew with $H$
until, at $H = 128$, the kernel was too slow to benchmark, most likely because of spilling (inferred, not
observed; #_sec("Why it is slow"), bug \#18). Here the per-lane state is fixed by the tile shape ($H_g = 16$ heads,
$d_c = 512$ columns, 8 SIMD-groups) and $H$ only changes the number of threadgroups. Threadgroup memory is
2688 bytes, and the launch is 256 threads — far from both limits that the staged kernel hit (bugs \#16 and \#17). (We did not
read the compiler's register allocation for this kernel either; the count above is from the source.)

== Testing <sec:mla3-tests>

#code-listing("tests/test_mla.py", lines: "67–77 and 88–97")[
#numbered(67)[````python
@pytest.mark.parametrize("kernel", ["staged", "mma"])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
@pytest.mark.parametrize("L", [1, 7, 31, 32, 33, 1000, 4096])
@pytest.mark.parametrize("H", [16, 32])
def test_decode_vs_naive_reference(kernel, dtype, L, H):
    W_UK, W_UV = weights(H, dtype=dtype)
    qn, qr, ckv = inputs(1, H, L, dtype, seed=L)
    out = mla_decode(qn, qr, ckv, W_UK, W_UV, mma=(kernel == "mma"))
    want = ref.mla_decode_naive(qn, qr, ckv[..., :DC], ckv[..., DC:], W_UK, W_UV)
    assert np.abs(np.asarray(out.astype(mx.float32)) - want).max() <= ATOL[dtype]

````]
#v(2pt)
#numbered(88)[````python
def test_mma_128_heads_batch_and_capacity_padding():
    H = 128
    W_UK, W_UV = weights(H, dtype=mx.float16)
    qn, qr, ckv = inputs(2, H, 70, mx.float16)
    qa = absorb_query(qn, qr, W_UK)
    # Capacity larger than L, filled with garbage beyond L: must be ignored.
    cap = mx.concatenate([ckv, mx.full((2, 26, DC + DR), 7.0).astype(mx.float16)], axis=1)
    lat = mla_latent_attention_mma(qa, cap, DC, 1 / np.sqrt(DN + DR), L=70)
    lat_ref = mla_latent_attention(qa, ckv, DC, 1 / np.sqrt(DN + DR))
    assert np.abs(np.asarray(lat.astype(mx.float32)) - np.asarray(lat_ref.astype(mx.float32))).max() <= 2e-3
````]
] <lst:mla3-tests>

The kernel tests compare the *full* MLA decode (absorption, kernel, merge, $W_"UV"$) against the *naive* reference
of #_sec("Weight absorption"), which reconstructs every head's keys and values and never absorbs anything. The
lengths are chosen to hit every tile case: $L = 1$ (one partial tile with one valid key), 7, 31 (partial tiles),
32 (exactly one full tile), 33 (one full tile plus a 1-key tile), 1000 and 4096 (many splits). The capacity test
(lines 88–97) puts 26 rows of 7.0 after $L = 70$ real rows — $70 + 26 = 96$, exactly the minimum of the padding
rule — and checks that they are ignored, with 128 heads (8 head groups) and a batch of 2. A further test
(`test_mma_split_counts`, lines 100–108) forces 1, 2, 5 and 64 splits. The tolerances (line 64 of the test file) are
$2 times 10^(-3)$ in fp16 and $2 times 10^(-5)$ in fp32. Together with the reference identities of this chapter, the
MLA tests number 70 (`PROGRESS.md`).

= Results <sec:mla3-results>

*How the numbers were taken.* `bench/decode_mla.py` times one decode step of one layer, batch $B = 1$, fp16, at
$L in {1024, 4096, 16384, 32768}$ for the DeepSeek-V2-Lite shape ($H = 16$) and $L <= 16384$ for the DeepSeek-V2
shape ($H = 128$; the comparison MHA cache would exceed our memory budget beyond that). All implementations run
interleaved in 3 rounds on a hot GPU, and each reported time is the median of the three round medians
(`round_medians_s`); we give the spread of the rounds in parentheses. The comparison implementations use the
*same* number of query heads:

- `mha_v6`, `mha_sdpa`: ordinary multi-head attention with $H$ KV heads of $D = 128$ — our Chapter 3 kernel
  (version 6) and MLX's `mx.fast.scaled_dot_product_attention`;
- `gqa8_v6`: grouped-query attention with $H \/ 8$ KV heads of $D = 128$ (2 for the Lite shape, 16 for the large
  one), version 6 — a common alternative way to shrink the cache;
- `mla_staged`, `mla_mma`: our two latent-attention kernels (absorbed query in, latent result out);
- `mla_full_mma`: the full MLA step — query absorption, the MMA kernel and merge, and the $W_"UV"$ projection.

#pitfall[
  *A first run on battery, and a re-run on AC.* These benchmarks were first run on battery power (2026-11-26): the
  charger of this MacBook Air (fanless) was not delivering power, and the owner approved it. Chapters 0–4, and the
  roofs we compare against (83.6 GB/s read bandwidth, 3.16 TFLOP/s fp16 matmul), were measured on AC power, so the
  benchmark was re-run on AC power on a quiet machine (`bench/harness.py` waits for at least 300 s without keyboard
  or mouse input and a 1-minute load average of at most 4.0). Every time in this chapter comes from the re-run:
  `results/decode_mla.json` records `power_source = AC`, Low Power Mode off, and, at the end of the run
  (2026-12-01, 04:12 UTC), a 1-minute load average of 3.72 and 460 s without user input. The battery file is kept
  in `results/battery-2026-11-26/`, and `bench/compare_battery.py` matches its 39 rows with the re-run's: the
  median ratio of battery time to AC time is 1.008, the range 0.93–1.13, and 95% of the rows agree to within
  ±10%. The power source changed little here — but a few rows moved by up to 13%, enough to flip a close ordering
  (Exercise 9).
]

== Time per decode step <sec:mla3-time>

#figure(
  image("../../results/plots/m6_mla_time.svg", width: 100%),
  caption: [Time of one decode step of one layer versus context length $L$, fp16, $B = 1$, log–log. Left: the
  DeepSeek-V2-Lite shape ($H = 16$); right: the DeepSeek-V2 shape ($H = 128$; the staged kernel is not run there).
  Medians of 3 interleaved rounds from `results/decode_mla.json` (AC power); exact values in @tab:mla3-times.],
) <fig:mla3-time>

#figure(
  {
    set text(size: 8.4pt)
    _tbl(
      (auto, auto, auto, auto, auto),
      align: (left, right, right, right, right),
      table.header([$H = 16$], [$L = 1024$], [$4096$], [$16384$], [$32768$]),
      [`mla_staged`], _mr[213.9][200][218], _mr[579.4][571][599], _mr[2084.8][2060][2279], _mr[4055.3][4023][4062],
      [`mla_mma`], _mr[123.4][123][129], _mr[294.4][291][295], _mr[780.9][763][852], _mr[1413.7][1410][1434],
      [`mla_full_mma`], _mr[264.3][261][270], _mr[331.3][331][340], _mr[843.5][840][845], _mr[1467.0][1463][1521],
      [`mha_v6`], _mr[166.0][164][191], _mr[490.4][488][492], _mr[1731.2][1731][1825], _mr[3593.0][3580][3890],
      [`mha_sdpa`], _mr[137.8][136][140], _mr[442.9][441][471], _mr[1616.6][1604][1682], _mr[3224.5][3207][3323],
      [`gqa8_v6`], _mr[100.7][100][101], _mr[148.0][144][151], _mr[365.8][362][515], _mr[605.7][598][606],
    )
    v(6pt)
    _tbl(
      (auto, auto, auto, auto, auto),
      align: (left, right, right, right, right),
      table.header([$H = 128$], [$L = 1024$], [$4096$], [$16384$], []),
      [`mla_mma`], _mr[404.4][404][411], _mr[1345.2][1336][1352], _mr[5431.5][5339][47541], [],
      [`mla_full_mma`], _mr[837.6][836][842], _mr[1764.0][1754][1796], _mr[5698.3][5557][6009], [],
      [`mha_v6`], _mr[873.3][856][877], _mr[3751.5][3694][4060], _mr[13778.7][13542][14543], [],
      [`mha_sdpa`], _mr[802.4][800][850], _mr[3123.1][3031][3147], _mr[13470.8][13469][13768], [],
      [`gqa8_v6`], _mr[234.9][233][242], _mr[600.7][599][602], _mr[2197.9][2126][2198], [],
    )
  },
  caption: [Time per decode step of one layer in µs: median of the 3 round medians, with the range of the round
  medians (rounded to whole µs) in parentheses. `results/decode_mla.json`, rows; fp16, $B = 1$, AC power. At
  $H = 128$, $L = 16384$ the first of the three rounds of `mla_mma` took 47541 µs, almost nine times the other
  two; the median ignores it, and nothing in the results file tells us its cause.],
) <tab:mla3-times>

*The matrix instructions pay.* The MMA kernel is faster than the staged kernel at every length, and the gap grows
with $L$: from the $1.73 times$ at $L = 1024$ and $2.87 times$ at 32768 computed in #_sec("Why it is slow"), through
$579.4 \/ 294.4 = 1.97 times$ at 4096 and $2084.8 \/ 780.9 = 2.67 times$ at 16384. Both kernels read the same bytes and do the same arithmetic; only the
instructions differ. For 128 heads the staged kernel is not even in the table: the benchmark script skips it
because it was impractically slow (bug \#18), while the MMA kernel runs 128 heads at $L = 16384$ in 5.43 ms.

*MLA against MHA at the same head count.* At long contexts the latent kernel beats ordinary multi-head attention
by a wide margin: at $H = 16$, $L = 32768$ it is $3593.0 \/ 1413.7 = 2.54$ times faster than our version 6 and
$3224.5 \/ 1413.7 = 2.28$ times faster than MLX's SDPA; at $H = 128$, $L = 16384$ the factors are 2.54 and 2.48.
That is not because the MLA kernel is efficient — we will see that it is not — but because the MHA kernels must
read $8192 \/ 1152 = 7.1$ times more bytes per token at $H = 16$, and $65536 \/ 1152 = 56.9$ times more at $H = 128$
(`memory` in the JSON; @fig:ch6p1-kv-bytes and @tab:mla3-bytes). At $L = 1024$, $H = 16$ the picture is different: MHA's cache is only
8.4 MB, and SDPA (137.8 µs) is only about 12% slower than the MMA kernel (123.4 µs). Short contexts are dominated by fixed
costs, as in every chapter since Chapter 0.

#figure(
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.header([Model shape], [MLA], [without MLA], [bench MHA], [bench GQA], [MLA vs w/o]),
    [DeepSeek-V2-Lite ($H = 16$)], [1152], [10240], [8192], [1024], [8.9×],
    [DeepSeek-V2 ($H = 128$)], [1152], [81920], [65536], [8192], [71.1×],
  ),
  caption: [KV-cache bytes per token per layer (fp16), from `memory` in `results/decode_mla.json` (computed from
  the shapes, not measured); @fig:ch6p1-kv-bytes draws the first row. The last column is "without MLA" divided by
  "MLA". Note that the MLA cache does not depend on $H$.],
) <tab:mla3-bytes>

== On the roofline <sec:mla3-roofline>

#figure(
  image("../../results/plots/m6_mla_roofline.svg", width: 80%),
  caption: [The MMA kernel, MHA (version 6) and GQA (version 6) on the roofline of Chapter 0 (83.6 GB/s read,
  3.16 TFLOP/s fp16 matmul), at the longest $L$ of each shape. Intensity counts FLOPs per byte of KV cache;
  `results/decode_mla.json`, `bandwidth.json`, `compute.json`.],
) <fig:mla3-roofline>

With the intensities of @tab:mla2-intensity (1.0 for MHA, 8.0 for GQA, 30.2 and 241.8 for MLA) and the
37.8 FLOP/B ridge of #_sec("Arithmetic intensity"), MHA and GQA sit far left of the ridge (memory-bound), MLA
with 16 heads just left of it, and MLA with 128 heads far right of it — *compute-bound decode*, which the decode
kernels of Chapters 2–4 never were. @fig:mla3-roofline adds the measured points.

How close does each get to its roof? We compute the time the roofline allows,
$t_"roof" = max("bytes" \/ 83.6 "GB/s", "FLOPs" \/ 3.16 "TFLOP/s")$, and compare it with the measurement in @tab:mla3-roof.

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.header([Case ($H$, $L$)], [bytes (µs)], [FLOPs (µs)], [$t_"roof"$ (µs)], [measured (µs)], [ratio]),
    [MLA MMA, 16, 32768], [451.4], [360.6], [451.4], [1413.7], [3.13],
    [MLA MMA, 128, 16384], [225.7], [1442.3], [1442.3], [5431.5], [3.77],
    [GQA v6, 16, 32768], [401.2], [—], [401.2], [605.7], [1.51],
    [GQA v6, 128, 16384], [1605.0], [—], [1605.0], [2197.9], [1.37],
    [MHA v6, 128, 16384], [12839.7], [—], [12839.7], [13778.7], [1.07],
  ),
  caption: [Roofline bound versus measurement. Bytes are `kv_bytes`, FLOPs `flops` from
  `results/decode_mla.json`; roofs 83.6 GB/s (`bandwidth.json`) and 3.16 TFLOP/s (`compute.json`). For the
  memory-bound kernels the FLOP term is far smaller and omitted. Ratio = measured / $t_"roof"$.],
) <tab:mla3-roof>

In throughput terms the MMA kernel reaches 0.81 TFLOP/s at $H = 16$, $L = 32768$ and 0.84 TFLOP/s at $H = 128$,
$L = 16384$ (`tflops` in the JSON): 26% and 27% of the 3.16 TFLOP/s matmul roof. Its bandwidth, 26.7 and 3.5
GB/s, is a small fraction of the 83.6 GB/s roof — it does not *need* more, since each byte now feeds 30 or 242
FLOPs. The memory-bound kernels, by contrast, run close to their roof: MHA version 6 at 77.9 GB/s ($H = 128$,
$L = 16384$; 93% of 83.6), GQA at 55.4–61.1 GB/s at the longest lengths.

#key-idea[
  Absorption moves MLA decode across the ridge: from about 1 FLOP per byte (MHA) to $1.9 H$. At $H = 16$ it lands
  just below the ridge; at $H = 128$ far beyond it. A kernel for such a problem is judged against the *compute*
  roof — and by that measure our MMA kernel, at 26–27% of 3.16 TFLOP/s, still has most of its potential
  untapped.
]

== The full path: absorption and $W_"UV"$ <sec:mla3-full>

#code-listing("src/metal_attention/ops/mla.py", lines: "50–56 and 99–114")[
#numbered(50)[````python
def absorb_query(qn: mx.array, qr: mx.array, W_UK: mx.array) -> mx.array:
    """q~ = [W_UK^T qn ; qr]: (B, H, d_c + d_r). qn (B, H, d_n), qr (B, H, d_r), W_UK (H, d_n, d_c)."""
    # Batched matmul in the weights' dtype (MLX accumulates in fp32 internally).
    # Casting W_UK to fp32 on every call would read and write H*d_n*d_c*4 extra
    # bytes per decode step (32 MiB for 128 heads) — bug #23.
    qc = (qn.transpose(1, 0, 2) @ W_UK.astype(qn.dtype)).transpose(1, 0, 2)    # (B, H, d_c)
    return mx.concatenate([qc, qr], axis=-1)
````]
#v(2pt)
#numbered(99)[````python
def mla_decode(qn: mx.array, qr: mx.array, ckv: mx.array, W_UK: mx.array, W_UV: mx.array,
               scale: float | None = None, **kw) -> mx.array:
    """Full MLA decode with absorption: (B, H, d_v). ckv (B, L, d_c + d_r)."""
    d_c = W_UK.shape[2]
    if scale is None:
        scale = 1.0 / math.sqrt(qn.shape[-1] + qr.shape[-1])
    qa = absorb_query(qn, qr, W_UK)
    use_mma = kw.pop("mma", None)
    if use_mma is None:
        use_mma = qn.shape[1] % MMA_HEADS == 0 and qn.dtype in (mx.float16, mx.float32) and d_c % 128 == 0
    if use_mma:
        latent = mla_latent_attention_mma(qa, ckv, d_c, scale, **kw)
    else:
        latent = mla_latent_attention(qa, ckv, d_c, scale, **kw)      # (B, H, d_c)
    # out_h = W_UV[h] @ latent_h, batched over heads, in the input dtype (bug #23).
    return (latent.transpose(1, 0, 2) @ W_UV.astype(latent.dtype).transpose(0, 2, 1)).transpose(1, 0, 2)
````]
] <lst:mla3-full>

A model does not want the latent result; it wants each head's 128-wide output. `mla_decode` adds two batched
matrix products around the kernel: `absorb_query` (line 55) computes $W_"UK"^top bold(q)^"n"_h$ for every head, and
line 114 multiplies each head's latent result by $W_"UV"$. Both are done by MLX in the weights' dtype. They do
little arithmetic but must *read the weights*: $W_"UK"$ and $W_"UV"$ are each $H dot 128 dot 512$ fp16 values,
together $2 dot 16 dot 128 dot 512 dot 2 = 4 "MiB"$ for $H = 16$ and 32 MiB for $H = 128$, every decode step,
whatever $L$ is. At 83.6 GB/s that is at least $4 dot 2^20 \/ (83.6 dot 10^9) approx 50$ µs and $approx 401$ µs.

The full path costs, on top of the latent kernel:

#figure(
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.header([], [$L = 1024$], [4096], [16384], [32768], [weight-read floor]),
    [$H = 16$], [+140.9], [+36.9], [+62.6], [+53.3], [50],
    [$H = 128$], [+433.3], [+418.8], [+266.8], [—], [401],
  ),
  caption: [`mla_full_mma` minus `mla_mma` median times (µs), `results/decode_mla.json`, and the time to read
  $W_"UK"$ and $W_"UV"$ once at 83.6 GB/s. The $H = 128$, $L = 16384$ difference is the least reliable: the
  rounds of `mla_mma` there were 47541, 5432 and 5339 µs, those of `mla_full_mma` 5557–6009 µs.],
) <tab:mla3-full>

If every weight byte came from DRAM at 83.6 GB/s, after the kernel and with nothing overlapping, no overhead
could be below this floor. Two of the seven are: 36.9 µs against 50 µs at $H = 16$, $L = 4096$ (every pairing of
the two rows' rounds gives 36–49 µs), and 266.8 µs against 401 µs at $H = 128$, $L = 16384$. The other five are
above it: 53.3 and 62.6 µs at $H = 16$ for $L >= 16384$, 419–433 µs at $H = 128$ for $L <= 4096$, and 140.9 µs at
$H = 16$, $L = 1024$, almost three times the floor. So the floor's assumptions do not all hold in this benchmark,
and we have not measured which one fails. Two candidates, both inferred: the benchmark calls the same step many
times in a row, so the 4 MiB of weights at $H = 16$ may be served partly from a cache rather than from DRAM; and a
difference of two separately timed medians carries the noise of both. At $H = 128$, $L = 16384$ the standalone
`mla_mma` row is the row of this chapter that slowed most from battery to AC, by 7% (5431.5 versus 5058.8
µs), which shrinks that difference. In the first run, on battery, all seven overheads happened to lie above the
floor (59–153 µs at 16 heads and 433–821 µs at 128 heads, `results/battery-2026-11-26/decode_mla.json`) — evidence of how little a
difference of two noisy times can bear, not that the floor held. Nor is the floor an explanation of the 140.9 µs
at $H = 16$, $L = 1024$; we have no measurement that explains it.

At long contexts with 16 heads the projections add only $1467.0 \/ 1413.7 - 1 = 3.8%$; at short contexts and with
128 heads they are a large part of the step: at $H = 128$, $L = 1024$, the full step takes $837.6$ µs, of which
the latent kernel is only $404.4$. At $H = 128$, $L = 1024$ the full MLA step is about 4% faster than our MHA
version 6 (837.6 versus 873.3 µs; rounds 836–842 and 856–877 µs, which do not overlap) and about 4% slower than
SDPA (802.4 µs) — but SDPA's rounds, 800–850 µs, overlap the full step's, so this run does not settle that
ordering. From $L = 4096$ on it is much faster (1764.0 versus 3123.1 µs for SDPA). Before bug \#23 was fixed,
the projections were far more expensive (@sec:mla3-bugs).

#pitfall[
  The `flops` and `kv_bytes` of the `mla_full_mma` rows count only the attention itself, so their `tflops` and
  `gbps` (0.135 TFLOP/s at $H = 16$, $L = 1024$) understate the work done and are not comparable to a roof. Use
  the times for the full path, and the intensity arguments for the latent kernel.
]

== MLA versus GQA: an honest comparison <sec:mla3-vs-gqa>

The most important row of @tab:mla3-times is the last one. GQA with $H \/ 8$ KV heads is *faster than our MLA at
every point we measured*: at $H = 16$, $L = 32768$, $605.7$ versus $1413.7$ µs ($2.33 times$); at $H = 128$,
$L = 16384$, $2197.9$ versus $5431.5$ µs ($2.47 times$). This deserves a careful reading rather than a shrug.

*Bytes.* At the Lite shape, GQA with 2 KV heads stores $1024$ bytes per token per layer and MLA $1152$ — nearly
the same (@tab:mla3-bytes). At the large shape GQA with 16 KV heads stores $8192$, 7.1 times more than MLA — and is
still 2.5 times faster.

*Intensity.* GQA with groups of 8 does 8 FLOPs per byte: it stays memory-bound and our version 6 runs it at 55.4 and
61.1 GB/s (66% and 73% of the roof). MLA with 16 or 128 heads does 30 or 242 FLOPs per byte, which puts it at or
beyond the ridge, where our kernel runs at only 26–27% of the compute roof.

*What the roofline predicts.* With both kernels at their roofs (@tab:mla3-roof), GQA would still beat MLA at the
Lite shape (401.2 versus 451.4 µs: it reads fewer bytes, and MLA is still memory-bound there). At the DeepSeek-V2
shape the order would flip: MLA's compute bound (1442.3 µs) is *below* GQA's memory bound (1605.0 µs). So the 2.5×
we measured at $H = 128$ is not a property of MLA; it is the distance of *our MMA kernel* from the compute roof.

*What we did not measure.* MLA was proposed in the DeepSeek-V2 paper as a way to keep the modelling quality of
full multi-head attention with a cache as small as that of grouped-query attention. Our benchmark compares *speed*
on random data; it says nothing about quality. A GQA model and an MLA model with similar cache sizes are different
models, and choosing between them is a modelling decision that this chapter cannot settle.

#key-idea[
  Honest summary: in our kernels, on this machine, GQA with $H\/8$ KV heads decodes faster than MLA. MLA's cache
  is the smallest of all (1152 bytes per token per layer at any head count, @tab:mla3-bytes). At 128 heads the
  roofline leaves room for MLA to overtake GQA, but only for a kernel within about 10% of the compute roof
  (Exercise 12); ours runs at 27%.
]

== What limits the MMA kernel <sec:mla3-limits>

We have *not* profiled the MMA kernel; Metal's GPU counters were not used in this project. What follows separates
what the data shows from what we infer.

*Shown by the data: throughput rises with the number of threadgroups.* The launch has $(H \/ 16) dot S$
threadgroups, and `choose_splits(L, H/16)` gives $S = min(ceil(128 \/ (H\/16)), ceil(L \/ 256))$ (Chapter 3's
defaults: at least 256 keys per split, about 128 threadgroups in total). Working that out for each measured point
and setting it next to the `tflops` column:

#figure(
  _tbl(
    (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    table.header([Shape, $L$], [splits $S$], [threadgroups], [keys per split], [TFLOP/s (`mla_mma`)]),
    [$H = 16$, 1024], [4], [4], [256], [0.29],
    [$H = 16$, 4096], [16], [16], [256], [0.48],
    [$H = 128$, 1024], [4], [32], [256], [0.71],
    [$H = 16$, 16384], [64], [64], [256], [0.73],
    [$H = 16$, 32768], [128], [128], [256], [0.81],
    [$H = 128$, 4096], [16], [128], [256], [0.85],
    [$H = 128$, 16384], [16], [128], [1024], [0.84],
  ),
  caption: [Threadgroups launched by `mla_latent_attention_mma` (derived from `choose_splits` and the wrapper,
  @lst:mla3-wrapper) versus the measured throughput (`results/decode_mla.json`), sorted by threadgroup count.],
) <tab:mla3-occ>

A threadgroup runs on one GPU core, and the M2 in this machine has 10 GPU cores. With 4 threadgroups at most 4
cores have anything to do, so the low throughput at $H = 16$, $L = 1024$ is no mystery. The split heuristic was
tuned in Chapter 3 for *memory-bound* kernels, where a split shorter than 256 keys made the merge dominate; for a
compute-bound kernel with 1.1 MFLOP of work per 32-key tile, smaller splits might pay (Exercise 11). From about 64
threadgroups on, throughput levels off at 0.73–0.85 TFLOP/s: the remaining limit is *inside* a threadgroup.

*Inferred, not measured: what limits a single threadgroup.* Reading the code suggests four candidates; we list
them with the arithmetic that makes each plausible, and we have not tested which dominates.

+ *A serial step between the products.* In step 2, 16 of 256 threads work — each a loop of 32 maxima, 32
  exponentials and 32 additions — while 240 wait at the barrier. Three barriers per tile serialize the three
  steps: while threads 0–15 compute exponentials, no MMA is issued anywhere in the threadgroup.
+ *Repeated loads.* Each tile's unique data is $32 dot 1152 = 36 thin 864$ bytes of cache. But per tile the eight
  SIMD-groups load $8 dot 72$ blocks of $tilde(Q)$ and $8 dot 72$ of $K$ in step 1 and $8 dot 64$ blocks of $C$ in
  step 3, at 128 bytes per fp16 block: $8 dot (72 + 72 + 64) dot 128 = 212 thin 992$ bytes of load traffic, 5.8
  times the unique bytes. The 16 queries never change, yet they are reloaded every tile. Caches presumably serve
  most of these loads, but each is still an instruction with a latency.
+ *Work that is not attention.* The rescale is 16 MMAs per SIMD-group per tile, $8 dot 16 dot 1024 = 131 thin 072$
  FLOPs per tile of matrix work, against $1 thin 114 thin 112$ useful FLOPs: 11.8% extra, spent multiplying by
  zeros.
+ *Small products.* Each SIMD-group's step 1 is a single $8 times 8$ output tile — one long chain of 72 dependent
  MMAs into the same accumulator `Sacc`. Long dependent chains limit how much the hardware can overlap.

#pitfall[
  It is tempting to write "the kernel is limited by X" after reading code. Each item above is a *hypothesis*.
  Chapter 3 showed how such hypotheses fail (bug \#10: the merge kernel was suspected and was innocent). The next
  step would be to change one thing at a time — keep $tilde(Q)$ in registers, drop the diagonal MMA, give the
  softmax step more threads — and time each change.
]

#check[
  At $H = 128$ eight threadgroups (one per head group) read the same latent rows. Even if none of those reads hit
  in a cache, what bandwidth would `mla_mma` need at $L = 16384$? Is that a plausible limit?
  #text(size: 8.5pt, fill: ink-2)[(Answer: $8 dot 18 thin 874 thin 368$ bytes in 5431.5 µs is about 27.8 GB/s,
  about a third of the 83.6 GB/s roof — so DRAM bandwidth is not what limits it.)]
]

= Bugs and lessons <sec:mla3-bugs>

Four entries of `PROGRESS.md` belong to this milestone. Two are about *limits a kernel must respect*, one about
choosing the right instructions for compute-bound work, and one about a cost hiding outside the kernel.

Bugs \#16 and \#17 are told in full, symptom to lesson, in @sec:mla2-limits; we only recall them here.

- *Bug \#16: the launch that was too big for its pipeline.* Metal refused a 1024-thread launch of the staged kernel
  because that compiled pipeline allowed only 448 threads per threadgroup. *Lesson:* a kernel's resource use sets
  its maximum launch shape; when a launch shape depends on the problem size, clamp it.
- *Bug \#17: a tile that did not fit.* A 16-row fp32 tile needed 36864 bytes of threadgroup memory against a limit
  of 32768. *Lesson:* size tiles by *bytes*, not rows. (The MMA kernel stages no rows at all and uses 2688 bytes.)

#bug[Bug \#18: the right algorithm on the wrong instructions][
  The staged kernel was slow: in the final measurements 4055.3 µs at $H = 16$, $L = 32768$ (0.28 TFLOP/s), and at
  $H = 128$ so slow that the benchmark does not run it.
][
  After absorption the kernel is at or beyond the ridge (#_sec("Arithmetic intensity")): it needs *arithmetic*
  throughput, which one-dot-product-per-lane code with `simd_sum` reductions does not deliver. At $H = 128$, each
  SIMD-group served 16 heads, and the per-lane state for 16 heads (about 594 live floats) is, we infer, far more
  than fits in registers — the register cliff of Chapter 3 again (#_sec("Why it is slow"); not observed).
][
  Rewrite one tile as two small matrix products with `simdgroup_matrix` $8 times 8$ MMAs (half inputs, fp32
  accumulators, the rescale as a diagonal MMA): the kernel of @sec:mla3-mma. Result: 1413.7 µs at $H = 16$, $L = 32768$
  (0.81 TFLOP/s, 2.87 times faster) and 5431.5 µs at $H = 128$, $L = 16384$ (0.84 TFLOP/s).
][
  When a transformation (here absorption) turns a memory-bound operation into a compute-bound one, the
  implementation must change too: switch to the matrix instructions, and organize the per-lane state so that it
  does not grow with the problem.
]

#bug[Bug \#23: the cast that cost more than the attention][
  The full MLA decode (absorption + kernel + $W_"UV"$) cost about three times the latent kernel alone at
  $H = 16$, $L = 1024$ (`PROGRESS.md`; a development measurement, not in the results file).
][
  `absorb_query` and the $W_"UV"$ projection converted the weights to fp32 on every call (`.astype(mx.float32)`). A
  dtype conversion is not free: it reads the whole tensor and writes a new one, twice as large. $W_"UK"$ and
  $W_"UV"$ are $4$ MiB in fp16 for 16 heads and 32 MiB for 128 heads, so every decode step read and wrote several
  times the size of a short context's entire cache.
][
  Do the batched matrix products in the weights' own dtype (MLX accumulates in fp32 internally); the remaining
  `.astype(qn.dtype)` and `.astype(latent.dtype)` on lines 55 and 114 of @lst:mla3-full convert to the activations'
  dtype, which in our fp16 benchmark is already the weights' dtype. After the fix, the full path costs 264.3 µs
  against 123.4 µs for the kernel at $L = 1024$ (@tab:mla3-full). The 141 µs difference is almost three times the
  50 µs needed to read the weights once from DRAM, and we have not explained the rest; at $L >= 4096$ the
  difference is 37–63 µs, at $L = 4096$ even below that floor (@sec:mla3-full).
][
  A dtype cast is a full read and write of the tensor. In a decode step, which is all about bytes, look for
  per-step casts and copies of *weights* — they are as large as a short KV cache and are paid on every token.
]

= Summary <sec:mla3-summary>

- *The cache.* MLA stores, per token and layer, one latent vector $bold(c)_j$ ($d_c = 512$) and one shared RoPE key
  $bold(k)^"r"_j$ ($d_r = 64$): 1152 bytes in fp16 whatever the head count — 8.9 times less than the same 16-head
  model without MLA, 71 times less at 128 heads.
- *The math.* Keys and values are low-rank projections of the latent: $bold(k)_(h j) = W_"UK"^((h)) bold(c)_j$,
  $bold(v)_(h j) = W_"UV"^((h)) bold(c)_j$. RoPE cannot be applied to such keys without destroying absorption, so
  MLA *decouples* it into a separate, shared key part.
- *Absorption.* By associativity and linearity, $W_"UK"$ moves onto the query and $W_"UV"$ after the attention
  sum. Decode becomes attention of $H$ query heads on one 576-wide KV head whose first 512 entries are also the
  value.
- *Intensity.* Every head reads every latent row: about $1.9 H$ FLOP per byte. With $H = 16$ that is 30, just
  below the M2's ridge of 37.8; with $H = 128$ it is 242. MLA turns decode *compute-bound*.
- *Kernel 1 (staged)* copies tiles into threadgroup memory and computes dot products per lane. It ran into two
  pipeline limits (448 threads for that kernel; 32 KiB threadgroup memory) and was too slow — 0.28 TFLOP/s at
  $H = 16$ and impractical at $H = 128$.
- *Kernel 2 (MMA)* computes each 32-key tile as $S = tilde(Q) K^top$ and $O <- "diag"(bold(gamma)) O + P C$
  with `simdgroup_matrix` $8 times 8$ MMAs: one score tile per SIMD-group, 16 output accumulators per SIMD-group
  (32 floats per lane, independent of $H$), an online-softmax row step by 16 threads in threadgroup memory, and
  padded tiles whose extra keys get $p = 0$ (padding rows must hold finite values).
- *Results* (AC power, on a quiet machine; a first run on battery agreed to within ±10% on 95% of the rows).
  MMA beats staged by $1.7$–$2.9 times$; MLA beats MHA at equal head count by $2.3$–$2.5 times$ at the longest
  contexts; the full path adds 37–141 µs at 16 heads and 267–433 µs at 128 heads — two of these below the
  weight-read "floors" of 50 and 401 µs, which therefore do not bound this benchmark. The MMA kernel reaches
  0.81–0.84 TFLOP/s at the longest contexts, 26–27% of the 3.16 TFLOP/s roof, and GQA with $H\/8$ KV heads is
  2.3–2.5 times faster in our kernels; at 128 heads only an MLA kernel near the compute roof (above about 90% of it) could win.
- *Method.* Count FLOPs and bytes before choosing instructions; respect per-pipeline limits; label inferred
  causes as inferred; and look for costs (like weight casts) outside the kernel you are optimizing.

= Exercises <sec:mla3-exercises>

Exercises marked *easy* check that you can apply a definition; *medium* ones need a derivation, careful reading
of the code, or arithmetic on our measurements; *hard* ones ask you to design or implement something. Do not run
benchmarks while anything else uses the GPU (bug \#15 of Chapter 3). Full solutions are in Appendix A.

#exercise("easy")[
  *Tile ownership.* In `decode_mla_mma.metal` with $H_g = 16$, $T = 32$, $d_c = 512$ and 8 SIMD-groups:
  (a) Which SIMD-group computes the score of head 3 for key $t_0 + 29$? (b) Which SIMD-group and which accumulator
  `O[i]` hold head 12, latent column 77? (c) How many $8 times 8$ tiles does each SIMD-group load from the cache per
  tile of 32 keys, in step 1 and in step 3? (d) Which SIMD-groups read latent column 400 in step 3?
]

#exercise("easy")[
  *Cache size.* DeepSeek-V2 has 60 layers (`models` in `results/decode_mla.json`). (a) How many bytes does its
  MLA cache hold per token over all layers, in fp16? (b) How many GiB for one sequence of 32768 tokens? (c) The
  same for the 128-head model without MLA (81920 bytes per token per layer). (d) Would either fit in this
  machine's 8 GB?
]

#exercise("easy")[
  *Intensity by hand.* (a) Compute the arithmetic intensity of absorbed MLA decode for $H = 32$ and $H = 64$
  heads with $d_c = 512$, $d_r = 64$. (b) Against the FMA roof (ridge 17.5 FLOP/B, @sec:mla2-roofline), for
  which $H$ is the staged kernel's work compute-bound? How does storing the cache in fp32 change the answer? (c) What
  is the intensity of GQA with group size $g$, and for which $g$ would GQA reach the ridge?
]

#exercise("medium")[
  *The diagonal trick, costed.* (a) Show that $"diag"(bold(v)) A$ scales row $i$ of $A$ by $v_i$, and that
  $A thin "diag"(bold(v))$ scales column $j$ by $v_j$. Which one does line 98 compute, and which one does the
  comment on line 6 write? (b) How many FLOPs of matrix work does the rescale cost per tile, and what fraction
  is that of the useful FLOPs $2 H_g T (d_c + d_r + d_c)$? (c) In a long split the running maximum of a head
  usually stops changing after the first few tiles. Propose a change that skips the rescale when it is not
  needed; what must be true for *all* rows of a SIMD-group's row block for the skip to be correct?
]

#exercise("medium")[
  *Padding.* (a) For $L = 100$ and a single split, list the tiles, their `n_valid`, and the rows they read. What
  is the minimum buffer size? (b) Explain why line 82 sets $p = 0$ for invalid keys instead of just not
  storing anything. (c) A colleague preallocates a cache with `mx.zeros` and later overwrites rows with real
  data; another uses uninitialized memory. Which one can produce NaN outputs from this kernel, and through which
  line?
]

#exercise("medium")[
  *Register budget.* (a) Write the number of float accumulator values per lane as a function of $H_g$ (heads per
  threadgroup), $d_c$ and the number of SIMD-groups $N$, assuming the same ownership scheme. Check it gives 32
  for the actual kernel. (b) What happens to that number if one wanted $H_g = 32$ heads per threadgroup with 8
  SIMD-groups? (c) Holding $tilde(Q)$ in registers instead of reloading it every tile would need how many
  `simdgroup_matrix<half, 8, 8>` per SIMD-group (step 1 ownership), and how many half values per lane? Is that
  more or less than the accumulators?
]

#exercise("medium")[
  *The other RoPE convention.* The pitfall of @sec:ch6p1-rope-def mentions implementations that rotate the pairs
  $(t, t + d\/2)$ instead of $(2t, 2t + 1)$. Let $R_m$ be our block-diagonal rotation for position $m$ (pairs
  $(2t, 2t+1)$) and let $R'_m$ be the other convention's. (a) Write the $d times d$ permutation matrix $P$ with
  $R'_m = P^top R_m P$, and check it for $d = 4$. (b) Using only $R_m^top R_n = R_(n - m)$ and $P P^top = I$, prove
  that $R'_m$ has the same relative-position property. (c) A model was trained with one convention and you run it
  with the other, without permuting any weights. Is the score of a query and a key still a function of $n - m$
  only? Why are the outputs still wrong?
]

#exercise("medium")[
  *Absorbing $W_"UV"$ into the output projection.* In a transformer layer the head outputs are concatenated and
  multiplied by an output matrix $W_O in RR^(d times H d_v)$; write $W_O = [W_O^((1)), dots, W_O^((H))]$ with
  blocks $W_O^((h)) in RR^(d times d_v)$. (a) Show that $W_O [W_"UV"^((1)) bold(o)_1; dots; W_"UV"^((H)) bold(o)_H]
  = sum_h (W_O^((h)) W_"UV"^((h))) bold(o)_h$, where $bold(o)_h in RR^(d_c)$ is head $h$'s latent result. (b) Count
  the multiply-adds per head per decode step with and without precomputing $W_O^((h)) W_"UV"^((h))$, for
  $d_v = 128$, $d_c = 512$. (c) For which model widths $d$ is absorbing $W_"UV"$ into $W_O$ cheaper? What do you
  conclude?
]

#exercise("medium")[
  *Reading the measurements.* Using @tab:mla3-times only: (a) By what factor does `mla_mma` time grow from $L =
  16384$ to $L = 32768$ at $H = 16$, and from $L = 4096$ to $L = 16384$ at $H = 128$? What would a kernel whose
  time is proportional to $L$ give? (b) At $H = 16$, $L = 16384$, which is faster, `mha_v6` or `mha_sdpa`? Is the
  answer trustworthy, given the round ranges? (c) Estimate the fixed (length-independent) part of the full path's
  extra cost at $H = 16$ from @tab:mla3-full.
]

#exercise("hard")[
  *An FP16-accumulate variant.* Design (on paper) a variant of the kernel whose output accumulators are
  `simdgroup_matrix<half, 8, 8>` instead of `float`. (a) What changes in the code (types of `O`, `P`, `Dm`, `Ssh`,
  and the partial-state output)? (b) How does the per-lane register use of `O` change, in bytes? (c) Give two
  numerical risks of accumulating $sum_j p_j bold(c)_j$ over a split of 1024 keys in fp16 (unit roundoff
  $2^(-11)$, largest finite value 65504), and say whether the online-softmax rescaling helps against either. (d) How
  would you test the variant, and what tolerance would you expect to need compared with the fp32-accumulate
  kernel's $2 times 10^(-3)$?
]

#exercise("hard")[
  *More threadgroups at short context.* (a) Using `choose_splits` (Chapter 3), compute the number of threadgroups
  the MMA kernel launches for $H = 16$ at $L = 1024$ and $L = 4096$. (b) Add an optional `min_chunk` argument to
  `mla_latent_attention_mma` that is passed to `choose_splits`, and compute how many threadgroups `min_chunk = 32`
  would give at $L = 1024$. (c) What new cost appears as the splits get shorter? Write a test that the new argument
  does not change the result (beyond the fp32 tolerance), and describe the benchmark you would run — and under
  which conditions — to decide the default.
]

#exercise("hard")[
  *When would MLA beat GQA?* Suppose a better MLA kernel reached a fraction $f$ of the 3.16 TFLOP/s roof and the
  GQA kernel ran at 83.6 GB/s. (a) For the DeepSeek-V2 shape ($H = 128$) at length $L$, write the two times as
  functions of $f$ and $L$ (use the `flops` and `kv_bytes` formulas of `bench/decode_mla.py`). (b) For which $f$
  does MLA win? (c) Our kernel has $f approx 0.27$ there. Name the change from @sec:mla3-limits you would try first,
  and the measurement that would tell you whether it helped.
]

= Glossary <sec:mla3-glossary>

#glossary(
  ([Accumulator], [The matrix (or variable) that a sequence of multiply-adds adds into; here `float` even when the
    inputs are `half`, so that long sums lose little precision.]),
  ([Compute-bound decode], [A decode step whose time is set by arithmetic throughput rather than memory bandwidth,
    because its arithmetic intensity is at or beyond the ridge point. MLA after absorption with many heads is the
    first example in this book.]),
  ([Decoupled RoPE], [MLA's design of applying rotary position embedding only to a separate, small key part
    $bold(k)^"r"_j$ (shared by all heads) and query part $bold(q)^"r"_h$, so that the compressed part stays
    position-free and can be absorbed.]),
  ([Down-projection $W_"DKV"$], [The matrix that maps a token's hidden state to its latent vector,
    $bold(c)_j = W_"DKV" bold(h)_j$.]),
  ([Latent vector], [The compressed per-token vector $bold(c)_j in RR^(d_c)$ ($d_c = 512$ in DeepSeek-V2) that MLA
    caches instead of per-head keys and values.]),
  ([Leading dimension], [The number of elements between the starts of consecutive rows of a matrix in memory;
    the `stride` argument of `simdgroup_load` / `simdgroup_store`.]),
  ([Low-rank projection], [A linear map that factors through a space of small dimension $r$: $W = U D$ with $D$ of
    shape $r times n$. Its outputs lie in an $r$-dimensional subspace, so storing the $r$-dimensional
    intermediate loses nothing.]),
  ([MMA (matrix multiply-accumulate)], [The operation $D = A B + C$ on small matrix tiles, executed cooperatively
    by a SIMD-group; an $8 times 8 times 8$ MMA is 1024 FLOPs.]),
  ([Padding rule], [The requirement that the cache buffer of the MMA kernel holds at least $ceil(L\/32) dot 32$
    rows, and that rows past $L$ hold finite values; their probabilities are set to 0.]),
  ([Pipeline limits], [Limits that a compiled kernel (a pipeline) must respect at launch: a per-kernel maximum
    number of threads per threadgroup that depends on its resource use (448 for the staged kernel in bug \#16,
    below the 1024 we had assumed for the device), and 32 KiB of threadgroup memory per threadgroup on this GPU.]),
  ([Rotary position embedding (RoPE)], [Encoding a token's position by rotating pairs of query/key coordinates by
    position-dependent angles, so that a query–key dot product depends only on their relative position.]),
  ([`simdgroup_matrix`], [Metal type for an $8 times 8$ matrix held collectively by the 32 lanes of a SIMD-group
    (2 elements per lane), loaded, multiplied and stored with `simdgroup_load`, `simdgroup_multiply(_accumulate)`
    and `simdgroup_store`.]),
  ([Threadgroup memory staging], [Copying a tile of device memory into threadgroup memory with all threads of a
    threadgroup cooperating, so that every SIMD-group can then read it at threadgroup-memory speed; used by the
    staged kernel, not by the MMA kernel.]),
  ([Tile], [A fixed-size block of a larger matrix or sequence processed as a unit: 32 cache rows per iteration
    of the MMA kernel; $8 times 8$ blocks for the matrix instructions.]),
  ([Up-projections $W_"UK"$, $W_"UV"$], [Per-head matrices that reconstruct a head's (non-RoPE) key and its value
    from the latent vector: $bold(k)_(h j) = W_"UK"^((h)) bold(c)_j$, $bold(v)_(h j) = W_"UV"^((h)) bold(c)_j$.]),
  ([Weight absorption], [Moving $W_"UK"$ onto the query ($bold(q)^top W_"UK" bold(c) = (W_"UK"^top bold(q))^top
    bold(c)$) and applying $W_"UV"$ after the attention sum, so that attention runs directly on the latent cache.]),
)

= Further reading <sec:mla3-further-reading>

- DeepSeek-AI. "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model." 2024.
  arXiv:2405.04434. Introduces Multi-head Latent Attention: the low-rank joint compression of keys and values,
  decoupled RoPE, and the observation that the up-projections can be absorbed into neighbouring matrices at
  inference time. The model shapes of this chapter (DeepSeek-V2 and DeepSeek-V2-Lite) are from the published
  configuration files listed in `models` of `results/decode_mla.json`.
- J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu. "RoFormer: Enhanced Transformer with Rotary Position
  Embedding." 2021. arXiv:2104.09864. The paper that introduced rotary position embedding and its
  relative-position property (#_sec("RoPE and why")).
- Apple. _Metal Shading Language Specification_. The section on SIMD-group matrix functions defines
  `simdgroup_matrix`, `simdgroup_load`, `simdgroup_store`, `simdgroup_multiply` and
  `simdgroup_multiply_accumulate`, including the `transpose` argument used on line 67 of @lst:mla3-scores.

#appendix[
= Solutions to exercises <sec:mla3-solutions>

#solution[
  (a) Head 3 is in row block $r_b = 0$; key offset 29 is in column block $c_b = floor(29\/8) = 3$; so
  $s = 4 r_b + c_b = 3$.

  (b) Head 12 is in row block 1. Column 77 is in column tile $floor(77\/8) = 9$, which is in column group
  $floor(9\/16) = 0$. So $s = 2 dot 0 + 1 = 1$, and $i = 9 - 16 dot 0 = 9$: accumulator `O[9]` of SIMD-group 1.

  (c) Step 1: 72 blocks of $K$ (plus 72 of $tilde(Q)$, which is not cache). Step 3: $4 dot 16 = 64$ blocks of $C$.
  So 136 cache blocks per SIMD-group per tile, $136 dot 128 = 17 thin 408$ bytes in fp16.

  (d) Column 400 is in tile 50, group $floor(50\/16) = 3$: SIMD-groups $2 dot 3 + 0 = 6$ and $2 dot 3 + 1 = 7$
  (one per row block). Every latent column is read by exactly two SIMD-groups in step 3.
]

#solution[
  (a) $1152 dot 60 = 69 thin 120$ bytes per token.
  (b) $69 thin 120 dot 32768 = 2 thin 264 thin 924 thin 160$ bytes $= 2 thin 264 thin 924 thin 160 \/ 2^30 approx
  2.11$ GiB.
  (c) $81 thin 920 dot 60 = 4 thin 915 thin 200$ bytes per token; times 32768: $161 thin 061 thin 273 thin 600$
  bytes $= 150$ GiB.
  (d) The MLA cache of one 32K-token sequence (2.11 GiB) would fit in 8 GB of memory (though not alongside the
  model's weights, which are not our subject); the cache without MLA would not fit by a factor of almost 20.
]

#solution[
  (a) Intensity $= 2 H (576 + 512) \/ 1152 = 2176 H \/ 1152 approx 1.889 H$: $H = 32$ gives $60.4$, $H = 64$
  gives $120.9$ FLOP/B.

  (b) In fp16, $1.889 H > 17.5$ gives $H > 9.3$: from 10 heads on, code limited to FMA speed is compute-bound. In
  fp32 the bytes double and the FLOPs do not, so the intensity is $0.944 H$ and $0.944 H > 17.5$ needs $H > 18.5$,
  i.e. 19 heads or more. (Against the matmul ridge of 37.8, the fp16 threshold is $H approx 20$, as in the check of
  @sec:mla2-roofline.)

  (c) GQA with group $g$: per KV head, $g$ queries each do $4 dot 128$ FLOPs per key (score and value), over
  $2 dot 128 dot 2$ bytes of K and V: intensity $g$ FLOP/B (8 for `gqa8`, as in the JSON). GQA would reach the
  ridge at $g approx 38$ query heads per KV head.
]

#solution[
  (a) $("diag"(bold(v)) A)_(i j) = sum_k "diag"(bold(v))_(i k) A_(k j) = v_i A_(i j)$, since only $k = i$
  contributes: row $i$ is scaled by $v_i$. Similarly $(A thin "diag"(bold(v)))_(i j) = A_(i j) v_j$: column $j$
  is scaled. Line 98 calls `simdgroup_multiply(O[i], Dm, O[i])`, i.e. $O_i <- D O_i$: rows (heads) are scaled,
  which is correct. The comment on line 6 writes `O * diag(corr)`, which read literally scales columns — the
  comment is wrong, the code right.

  (b) 16 multiplies of $8 times 8 times 8$ per SIMD-group, 8 SIMD-groups: $128 dot 1024 = 131 thin 072$ FLOPs per
  tile. Useful: $2 dot 16 dot 32 dot (576 + 512) = 1 thin 114 thin 112$. Ratio: $11.8%$.

  (c) Skip lines 97–98 for a SIMD-group when every $gamma_h$ of its row block equals 1 (i.e. none of its 8 heads'
  maxima changed in this tile). The decision must be the same for all 32 lanes of the SIMD-group (an MMA is a
  SIMD-group-wide operation), so compute it once — e.g. threads 0–15 write a flag per row block into threadgroup
  memory in step 2, read after the barrier. Correctness needs *all 8* factors of the block to be exactly 1; if
  even one head's maximum rose, the whole block must be rescaled (or that row would keep an old, too-large scale).
  Note that $e^(m - m') = 1$ exactly when $m = m'$, so the test is exact, not a tolerance.
]

#solution[
  (a) Tiles start at $t_0 = 0, 32, 64, 96$. `n_valid` $= 32, 32, 32, 4$. They read rows 0–31, 32–63, 64–95, 96–127.
  Minimum buffer: $ceil(100\/32) dot 32 = 128$ rows.

  (b) Step 3 always multiplies the full $8 times 32$ slice of $P$ by 32 rows of $C$; whatever is in `Ssh` for
  invalid keys enters $P C$. Those entries still hold the *scores* of the padding rows from step 1. Writing
  $p = 0$ removes them from both the sum $z$ and the product.

  (c) Zero-initialized memory is safe (zeros are finite, $0 dot 0 = 0$). Uninitialized memory may contain bit
  patterns of fp16 infinities or NaNs. Their scores are ignored (line 78 looks at valid keys only, line 82
  replaces them), but in line 104 the zero probability multiplies the padding row: $0 dot "NaN" = "NaN"$ and
  $0 dot infinity = "NaN"$, so the head's accumulator, and its output, become NaN.
]

#solution[
  (a) The output has $H_g dot d_c \/ 64$ tiles of $8 times 8$, shared by $N$ SIMD-groups, 2 floats per lane per tile:
  $2 H_g d_c \/ (64 N) = H_g d_c \/ (32 N)$. For $H_g = 16$, $d_c = 512$, $N = 8$: $16 dot 512 \/ 256 = 32$. #sym.checkmark

  (b) $H_g = 32$, $N = 8$: 64 floats per lane for the accumulators alone — double, on top of everything else. The
  ownership scheme would also need 4 row blocks shared among 8 SIMD-groups. Chapter 3's register cliff (and bug
  \#18) suggests caution: growing per-lane state is what we believe made the staged kernel spill.

  (c) In step 1 a SIMD-group uses the 72 blocks $tilde(Q)_(r_b, k)$ of its row block. Holding them would take 72
  `simdgroup_matrix<half, 8, 8>`, i.e. $72 dot 2 = 144$ half values per lane (288 bytes) — 4.5 times as many
  values as the 32 float accumulators, and 2.25 times the bytes (288 versus 128). Holding $tilde(Q)$ in registers is therefore not free; holding it in
  threadgroup memory instead ($16 dot 576 dot 2 = 18 thin 432$ bytes, under 32 KiB) is a cheaper alternative.
]

#solution[
  (a) Let $P$ move coordinate $t$ to position $2t$ and coordinate $t + d\/2$ to position $2t + 1$: $(P bold(x))_(2t)
  = x_t$ and $(P bold(x))_(2t+1) = x_(t + d\/2)$ for $t = 0, dots, d\/2 - 1$. Then $P^top R_m P$ applies our rotation
  of pair $t$ to the coordinates $(t, t + d\/2)$, which is the other convention. For $d = 4$ the rows of $P$ are
  $(1,0,0,0)$, $(0,0,1,0)$, $(0,1,0,0)$, $(0,0,0,1)$: $P (x_0, x_1, x_2, x_3)^top = (x_0, x_2, x_1, x_3)^top$, so the
  pairs $(0, 2)$ and $(1, 3)$ are rotated, as they should be.

  (b) A permutation matrix is orthogonal, $P P^top = I$. So $R'^top_m R'_n = P^top R_m^top P P^top R_n P = P^top
  R_m^top R_n P = P^top R_(n - m) P = R'_(n - m)$, and $(R'_m bold(q)) dot (R'_n bold(k)) = bold(q)^top R'_(n - m)
  bold(k)$ depends on $m, n$ only through $n - m$.

  (c) Yes: with either convention alone the score is $bold(q)^top R'_(n-m) bold(k)$ or $bold(q)^top R_(n-m)
  bold(k)$, a function of $n - m$. But the two functions differ, $R'_(n-m) != R_(n-m)$ in general: the model's
  weights were trained so that scores computed with *its* convention are meaningful, and the other convention
  rotates different pairs of coordinates by the trained frequencies. The relative-position property survives; the
  scores the model learned do not. (Permuting the RoPE rows of the query and key projections by $P$ would convert
  one convention into the other.)
]

#solution[
  (a) Block matrix multiplication: $W_O bold(y) = sum_h W_O^((h)) bold(y)_h$ for $bold(y) = [bold(y)_1; dots;
  bold(y)_H]$ split into blocks of length $d_v$. With $bold(y)_h = W_"UV"^((h)) bold(o)_h$ and associativity,
  $W_O^((h)) (W_"UV"^((h)) bold(o)_h) = (W_O^((h)) W_"UV"^((h))) bold(o)_h$.

  (b) Without precomputing: $W_"UV"^((h)) bold(o)_h$ is $d_v d_c = 128 dot 512 = 65 thin 536$ multiply-adds, then
  $W_O^((h))$ times a 128-vector is $128 d$: total $65 thin 536 + 128 d$. With the precomputed $d times 512$
  matrix: $512 d$.

  (c) Absorbing is cheaper when $512 d < 65 thin 536 + 128 d$, i.e. $d < 170.7$. Transformer model widths are usually far
  larger than 171, so absorbing $W_"UV"$ into $W_O$ *increases* both the arithmetic and the weight bytes read per step. Absorption is
  an option, not an automatic win; our implementation applies $W_"UV"$ separately (`mla_decode`, line 114), which
  for $d > 171$ is the cheaper choice by this count. (The same reasoning applies to absorbing $W_"UK"$ into the query
  projection.)
]

#solution[
  (a) $H = 16$: $1413.7 \/ 780.9 = 1.81$ for a doubling of $L$. $H = 128$: $5431.5 \/ 1345.2 = 4.04$ for a
  quadrupling. A kernel with time exactly proportional to $L$ would give 2 and 4. The first is less, because part
  of the time is fixed (launch, merge) and because throughput still rose with $L$ (@tab:mla3-occ: 0.73 to 0.81
  TFLOP/s). The second is slightly *more* than 4: throughput fell from 0.85 to 0.84 TFLOP/s, though both points
  launch 128 threadgroups. A 1% difference is within this benchmark's run-to-run noise — the first run, on
  battery, gave $5058.8 \/ 1345.1 = 3.76$ for the same ratio — so the honest answer is that at $H = 128$ the time
  is proportional to $L$ from 4096 on, as far as these measurements can tell.

  (b) The medians say SDPA (1616.6 µs) beats version 6 (1731.2 µs), by 7%. SDPA's rounds range from 1604 to
  1682 µs and version 6's from 1731 to 1825: the ranges do not overlap, so within this run the ordering holds. But
  the first run of the same benchmark, on battery (`results/battery-2026-11-26/decode_mla.json`), had the opposite
  medians (version 6 1677.7 µs, SDPA 1823.5 µs) with overlapping ranges. Three rounds within one run say nothing
  about the variation between runs; a 7% difference between two kernels should be checked with interleaved
  comparisons repeated in separate sessions before it is trusted. Chapter 3, section “Versus MLX's SDPA, at every
  $L$”, does exactly that for version 6 against SDPA (`results/ab_summary.json`): in five interleaved sessions on
  AC, at $L = 32768$, $B = 1$, fp16, batched timing, version 6 was faster in every session for all three GQA
  shapes, with medians of the session ratios 0.936 (range 0.931–0.964), 0.978 (0.942–0.989) and 0.968
  (0.953–0.978) for Llama 3.2 1B, Qwen 2.5 1.5B and Llama 3 8B. Those are GQA shapes at a different $L$, not this
  chapter's 128-head MHA shape at $L = 16384$, so they do not settle this row; they show the method that would.

  (c) The extra cost is 36.9–62.6 µs for $L = 4096$ to 32768 (140.9 µs at $L = 1024$ is an outlier that the
  remaining data does not explain), with no clear trend in $L$ — consistent with a fixed cost of about 40–60 µs.
  That is about the 50 µs needed to read the 4 MiB of weights from DRAM, and at $L = 4096$ it is below it: either
  not every weight byte comes from DRAM on every call, or the difference of two medians is off by more than 13 µs
  (@sec:mla3-full discusses both).
]

#solution[
  (a) `O` becomes `simdgroup_matrix<half, 8, 8> O[OCOLS]`; `Dm` and `P` would be `half` so that the MMAs have
  uniform types (and `Ssh`, `Dsh` could become `half`, halving 2560 bytes of threadgroup memory); `Sacc` should stay
  `float` (576-long dot products). The partial state can still be written as float (convert on store) so that the
  merge kernel is unchanged: either store the half tiles to threadgroup memory and convert them to float while
  copying out, or make the partial output half and instantiate the merge for it (check in the Metal Shading
  Language Specification which matrix and pointer type combinations `simdgroup_store` accepts).

  (b) 16 accumulators $times$ 2 values per lane: 32 halves $= 64$ bytes instead of 128 bytes per lane.

  (c) *Overflow:* $z$ and the numerators are sums of up to 1024 terms $p_j c_(j k)$ with $p_j <= 1$; with
  $|c| lt.tilde 10$ the sum is at most about $10^4$, below 65504, and the rescaling keeps $p_j <= 1$, so overflow is
  unlikely but not impossible for larger latent values. *Rounding:* each addition rounds to 11 significant bits;
  after $n$ additions the relative error can grow like $n dot 2^(-11)$ in the worst case ($1024 dot 2^(-11) =
  0.5$!) and like $sqrt(n) dot 2^(-11)$ typically. Online softmax does not help against rounding; it only prevents
  overflow in the exponentials. Shorter splits (more splits, merged in fp32) reduce $n$.

  (d) Run the same test matrix as `test_decode_vs_naive_reference` (lengths 1–4096, 16 and 32 heads), plus long
  splits (force `n_splits=1` at $L = 4096$) to stress accumulation. Expect to need a looser tolerance than $2
  times 10^(-3)$ — perhaps $10^(-2)$ — and decide by measuring the error distribution, not by picking a number.
]

#solution[
  (a) $H = 16$: one head group, so `choose_splits(L, 1)`: want $= 128$; $L = 1024$: $min(128, ceil(1024\/256)) = 4$
  threadgroups; $L = 4096$: 16.

  (b) Add a parameter to the wrapper and pass it on line 32:
  #block(inset: (left: 1em))[`min_chunk: int = 256` \ `choose_splits(L, B * H // MMA_HEADS, min_chunk=min_chunk)`] With `min_chunk = 32` at $L = 1024$:
  $min(128, 1024\/32) = 32$ splits, so 32 threadgroups, each with one tile of 32 keys.

  (c) Each split writes a partial state of $16 times 512$ floats (32 KiB) that the merge must read: with 32 splits,
  1 MiB of partial state for 1.2 MB of cache — the merge's cost becomes comparable to the attention's. The test:
  for several $L$, compare `min_chunk=32` against the default with fp32 inputs and the $2 times 10^(-5)$
  tolerance, in the style of `test_mma_split_counts`. The benchmark: time the kernel for `min_chunk` in
  ${32, 64, 128, 256}$ at each $L$, interleaved over several rounds, on AC power, with nothing else using the GPU
  (bug \#15), and pick the value with the best geometric-mean time.
]

#solution[
  (a) MLA (compute-bound at this shape): $t_"MLA" = 2 dot 128 dot L dot 1088 \/ (f dot 3.164 dot 10^12)$. GQA
  (memory-bound): $t_"GQA" = 2 dot 16 dot L dot 128 dot 2 \/ (83.6 dot 10^9) = 8192 L \/ (83.6 dot 10^9)$.

  (b) MLA wins when $278 thin 528 \/ (f dot 3.164 dot 10^12) < 8192 \/ (83.6 dot 10^9)$, i.e.
  $f > 278 thin 528 dot 83.6 dot 10^9 \/ (8192 dot 3.164 dot 10^12) approx 0.90$. Both times are proportional to
  $L$, so the threshold does not depend on $L$. (At $f = 1$, @tab:mla3-roof's 1442.3 versus 1605.0 µs.) A
  kernel at 90% of the matmul roof is a demanding target; GQA at the roof is a high bar for MLA on this machine.

  (c) From @sec:mla3-limits: first remove the serial step and its barriers — e.g. let the softmax step be done by
  more threads (two or more threads per head, combining with `simd_max`/`simd_sum`) — because it idles the whole
  threadgroup. Measure `mla_mma` time at $H = 128$, $L = 16384$ before and after, interleaved over several rounds,
  and check that `tflops` rises; then try the next hypothesis (keep $tilde(Q)$ in threadgroup memory, skip the
  diagonal MMA when possible).
]
]
