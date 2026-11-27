// part2.typ — Chapter 6, second part: the arithmetic intensity of MLA decode and its place on the roofline;
// Kernel 1 (decode_mla.metal, staged in threadgroup memory) line by line, with the pipeline-limit bugs #16/#17;
// why it is slow (bug #18).
// Listings: `git show 8b8b894:<path>`, verbatim, line ranges stated in each caption.
// Numbers: results/decode_mla.json (rows, models), results/bandwidth.json (summary.peak_read_gbps),
// results/compute.json (summary.matmul_best_tflops_fp16, summary.fma_peak_tflops_fp32), or arithmetic on them
// shown in the text.
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
#import "@preview/cetz:0.4.2"

// One code size for every listing of the chapter.
#show raw.where(block: true): set text(size: 7pt)

// Keep short callouts on one page (a callout split after its title reads badly).
#let key-idea(body) = block(breakable: false, width: 100%, _key-idea(body))
#let pitfall(body) = block(breakable: false, width: 100%, _pitfall(body))
#let check(body) = block(breakable: false, width: 100%, _check(body))

// A plain table: a rule under the header row only.
#let _tbl(cols, align: auto, ..cells) = block(breakable: false, table(
  columns: cols,
  align: align,
  stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
  inset: (x: 5pt, y: 3pt),
  ..cells,
))

#let _lg(v) = calc.log(v, base: 10)

= Arithmetic intensity of MLA decode <sec:mla2-intensity>

The previous section ended with a surprisingly simple picture. After weight absorption, one decode step of MLA
for one layer is plain attention in which *all* $H$ query heads look at *one* cache row per earlier token. That row
holds $d_c + d_r = 512 + 64 = 576$ numbers: the latent vector $bold(c)_j$ followed by the shared RoPE key $bold(k)^"r"_j$; @eq:ch6p1-row called the whole row $hat(bold(c))_j$. The
whole row is the key, and its first $d_c = 512$ entries are also the value. In Chapter 2's vocabulary this is
*multi-query attention* (one KV head for every query head) with an unusually wide key.

In Chapter 2 (Section 2.8) we found that ordinary decode is memory-bound. Its arithmetic intensity was the group
size $H_q \/ H_"kv"$: 1 FLOP per byte for multi-head attention, 8 for a group of 8. Both are far below the M2's
ridge point. This section repeats that count for MLA. The answer changes the character of the problem, and it
explains why the rest of this chapter is about arithmetic rather than bytes.

== Counting the work

Fix one query head $i$ and one cached token $j$. With the absorbed query $tilde(bold(q))_i$ (also 576 numbers long),
the kernel does two things with row $j$:

+ *Score.* $s_(i j) = tilde(bold(q))_i dot hat(bold(c))_j$ (before the scale), a dot product of length $d_c + d_r = 576$: 576 multiplies
  and 576 adds, which we count as $2(d_c + d_r) = 1152$ FLOPs. (As in Chapter 0, a fused multiply-add counts as
  2 FLOPs.)
+ *Value.* $"acc"_i arrow.l "acc"_i + p_(i j) bold(c)_j$, a scaled vector add of length $d_c = 512$: $2 d_c = 1024$
  FLOPs.

So one (head, token) pair costs $2(d_c + d_r) + 2 d_c = 2176$ FLOPs, and one token costs $H$ times that, because
every head uses every row. This is the count the benchmark uses for its `flops` field: `2 * H * L * (dc + dr + dc)`
(lines 67–68 of `bench/decode_mla.py`). For DeepSeek-V2-Lite's shape ($H = 16$) at $L = 1024$ tokens it gives
$2 dot 16 dot 1024 dot 1088 = #[35,651,584]$ FLOPs, the value stored in `results/decode_mla.json`.

Like Chapter 2's count, this one leaves out the softmax itself (the maximum, the two exponentials, the running
sum) and the rescaling of the accumulator. Those operations are real work for the GPU, and in
@sec:mla2-why-slow they turn out to matter. But they do not grow with the row width, so they are not part of the
"useful" arithmetic that the roofline compares against.

== Counting the bytes

The compulsory traffic (Chapter 2's term: bytes that any correct kernel must read at least once) is the cache
itself. In fp16 a row is $576 times 2 = 1152$ bytes, and the decode step must read all $L$ rows, so

$ Q = 1152 L "bytes". $

At $L = 1024$ that is $#[1,179,648]$ bytes, again the stored `kv_bytes`. The query vectors ($16 times 576 times 2$
bytes = 18 KiB for 16 heads) and the output are small next to this, and we ignore them as Chapter 2 did. The
number we must *not* write is $H times 1152 L$. A row is shared by all $H$ heads, and a well-built kernel reads it
from DRAM once and uses it $H$ times. Building that kernel is the subject of @sec:mla2-staged.

== The intensity is proportional to the head count

Divide work by bytes. The $L$ cancels, and so does a factor of 2 (two bytes per fp16 number against two FLOPs per
multiply-add):

$ I_"MLA" = (2 H (2 d_c + d_r) L) / (2 (d_c + d_r) L) = H dot (2 d_c + d_r) / (d_c + d_r)
  = H dot 1088 / 576 approx 1.89 H "FLOP/byte". $ <eq:mla2-intensity>

Read the middle form of @eq:mla2-intensity as a sentence. Every number in the row is used once *per head* as part
of the key, and the first $d_c$ of them are used once more per head as the value. Each use is one multiply-add, 2
FLOPs on 2 bytes. If the RoPE part were absent ($d_r = 0$) every number would be used exactly twice per head and the
intensity would be exactly $2H$. The 64 RoPE numbers are used only once, which pulls the factor down from 2 to
$1088 \/ 576 approx 1.89$.

Compare Chapter 2's multi-head attention with head dimension $D$. There every head has its *own* key and value rows,
and each of their numbers is used exactly once, by one head. That is 1 FLOP per byte, whatever $H$ is. Grouped-query
attention (GQA) shares each KV head among $G$ query heads and gets $G$. MLA shares *one* row among *all* $H$ heads,
and it uses most of that row twice.

#aside("Worked example by hand")[
  Take a toy MLA layer with $H = 2$ heads, $d_c = 4$ and $d_r = 2$, stored in fp16. One cache row has $4 + 2 = 6$
  numbers, which is 12 bytes. Per head, the score is a 6-term dot product (12 FLOPs) and the value update adds
  $p$ times the 4 latent numbers into a 4-element accumulator (8 FLOPs). That is 20 FLOPs per head and 40 for both
  heads. So $I = 40 \/ 12 approx 3.33$ FLOP/byte. @eq:mla2-intensity gives the same:
  $2 dot (2 dot 4 + 2) \/ (4 + 2) = 20 \/ 6 approx 3.33$. Now double the heads to $H = 4$. The row is still 12
  bytes, but the work is 80 FLOPs, so the intensity doubles to 6.67. In this kernel, adding heads adds arithmetic
  and no traffic.
]

@tab:mla2-intensity lists the intensities of the six configurations this chapter benchmarks. Each row's value is
the stored `intensity_flop_per_byte` of `results/decode_mla.json` and agrees with the formula.

#figure(
  _tbl((auto, auto, auto, auto, auto), align: (left, right, right, right, right),
    [*configuration*], [*$H$*], [*FLOPs / token*], [*bytes / token*], [*FLOP/B*],
    [MHA, $D = 128$], [16], [8,192], [8,192], [1.00],
    [GQA ($H\/8$ KV heads), $D = 128$], [16], [8,192], [1,024], [8.00],
    [MLA (DeepSeek-V2-Lite)], [16], [34,816], [1,152], [30.22],
    [MHA, $D = 128$], [128], [65,536], [65,536], [1.00],
    [GQA ($H\/8$ KV heads), $D = 128$], [128], [65,536], [8,192], [8.00],
    [MLA (DeepSeek-V2)], [128], [278,528], [1,152], [241.78],
  ),
  caption: [Arithmetic intensity of one decode step for one layer, fp16, per cached token. The MHA and GQA rows
    are the comparison kernels of Chapters 3 and 6 at the same head count ($4 D$ FLOPs per head and token: $2D$ for
    the score, $2D$ for the value). MLA does $2 H dot 1088$ FLOPs on one 1152-byte row per token, so its intensity is $1.89 H$ (@eq:mla2-intensity). All six values are the
    `intensity_flop_per_byte` fields of `results/decode_mla.json`.],
) <tab:mla2-intensity>

== Placing MLA decode on the roofline <sec:mla2-roofline>

Chapter 0 (Section 0.7.3) built our roofline from two measured numbers. The bandwidth roof is
$beta = 83.6$ GB/s (`results/bandwidth.json`, `summary.peak_read_gbps`). The compute roof is the fastest measured
matrix multiply, $pi = 3.16$ TFLOP/s in fp16 (`results/compute.json`, `summary.matmul_best_tflops_fp16`). The
ridge point is where the two roofs meet:

$ I^*_"fp16" = (3.16 times 10^12) / (83.6 times 10^9) approx 37.8 "FLOP/byte". $

Multi-head decode, at $I = 1$, sits a factor of 38 to the left of this ridge. GQA with groups of 8 sits a factor of
5 to the left. MLA with 16 heads, at $I = 30.2$, sits *just* to the left. MLA with 128 heads, at $I = 241.8$, is
more than six times to the *right*, deep in the compute-bound region.

That ridge assumes the arithmetic runs at matrix-multiply speed, and arithmetic only reaches that speed on the
GPU's matrix hardware. The first kernel of this chapter does not use that hardware. Its inner loops are ordinary
fp32 multiply-adds, one per lane, just like Chapter 0's FMA probe. That probe peaked at 1.46 TFLOP/s in fp32
(`summary.fma_peak_tflops_fp32`). Chapter 0 left the gap between this number and the fp32 matrix multiply's
2.80 TFLOP/s (`summary.matmul_best_tflops_fp32`) unexplained, and we do not explain it here either. For code built from that kind of instruction the ridge sits much
further left:

$ I^*_"FMA" = (1.46 times 10^12) / (83.6 times 10^9) approx 17.5 "FLOP/byte". $

Against this lower roof even the 16-head shape ($I = 30.2$) is compute-bound. @fig:mla2-roofline draws both roofs
and the four intensities of @tab:mla2-intensity.

#figure(
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let sx = 3.5
    let sy = 1.55
    let X(i) = _lg(i) * sx
    let Y(p) = (_lg(p) - 1) * sy
    let bw = 83.62678795287884
    let pi16 = 3164.0743292202216
    let pi32 = 1462.3108211399922
    let r16 = pi16 / bw
    let r32 = pi32 / bw
    let grey = rgb("#d4d3ce")
    let ink = rgb("#52514e")
    let acc = rgb("#2a78d6")
    let wrn = rgb("#c4561f")
    let okc = rgb("#1a7f55")
    for e in (0, 1, 2, 3) {
      line((X(calc.pow(10.0, e)), 0), (X(calc.pow(10.0, e)), Y(10000)), stroke: 0.3pt + grey)
    }
    for e in (1, 2, 3, 4) {
      line((0, Y(calc.pow(10.0, e))), (X(1000), Y(calc.pow(10.0, e))), stroke: 0.3pt + grey)
    }
    line((0, 0), (X(1000), 0), stroke: 0.7pt)
    line((0, 0), (0, Y(10000)), stroke: 0.7pt)
    for (v, lab) in ((1, "1"), (10, "10"), (100, "100"), (1000, "1000")) {
      content((X(v), -0.3), text(size: 7.5pt, lab))
    }
    for (v, lab) in ((10, "10"), (100, "100"), (1000, "1000"), (10000, "10000")) {
      content((-0.15, Y(v)), anchor: "east", text(size: 7.5pt, lab))
    }
    content((X(1000) / 2, -0.85), text(size: 8pt)[arithmetic intensity $I$ (FLOP per cache byte, log scale)])
    content((-1.3, Y(1000) - 0.4), angle: 90deg, text(size: 8pt)[attainable GFLOP/s (log)])
    // bandwidth roof up to the fp16 ridge, then the fp16 matmul roof
    line((X(1), Y(bw)), (X(r16), Y(pi16)), stroke: 1.4pt + acc)
    line((X(r16), Y(pi16)), (X(1000), Y(pi16)), stroke: 1.4pt + acc)
    // fp32 FMA roof (dashed)
    line((X(r32), Y(pi32)), (X(1000), Y(pi32)), stroke: (paint: wrn, thickness: 1.1pt, dash: "dashed"))
    content((X(r16) + 0.1, Y(pi16) + 0.05), anchor: "south-west",
      text(size: 7pt, fill: acc)[fp16 matmul roof, 3.16 TFLOP/s])
    content((X(1000) - 0.05, Y(pi32) - 0.08), anchor: "north-east",
      box(fill: white, inset: 1pt, text(size: 7pt, fill: wrn)[fp32 FMA probe, 1.46 TFLOP/s]))
    content((X(2.2), Y(2.2 * bw) + 0.38), angle: calc.atan(sy / sx),
      text(size: 7pt, fill: acc)[$beta = 83.6$ GB/s])
    // ridges
    line((X(r16), 0), (X(r16), Y(pi16)), stroke: (paint: acc, thickness: 0.5pt, dash: "dotted"))
    line((X(r32), 0), (X(r32), Y(pi32)), stroke: (paint: wrn, thickness: 0.5pt, dash: "dotted"))
    content((X(r16) + 0.08, Y(12)), anchor: "west", text(size: 6.5pt, fill: acc)[37.8])
    content((X(r32) - 0.08, Y(12)), anchor: "east", text(size: 6.5pt, fill: wrn)[17.5])
    // the configurations
    let mark(i, lab) = {
      line((X(i), 0), (X(i), Y(calc.min(i * bw, pi16))), stroke: (paint: ink, thickness: 0.6pt, dash: "dashed"))
      circle((X(i), Y(calc.min(i * bw, pi16))), radius: 0.07, fill: white, stroke: 0.8pt + ink)
      content((X(i) + 0.05, Y(26)), anchor: "north-west", angle: 90deg,
        box(fill: white, inset: 1pt, text(size: 6.5pt, lab)))
    }
    mark(1.0, [MHA])
    mark(8.0, [GQA, $H\/8$])
    mark(30.2222, [MLA, $H = 16$])
    mark(241.778, [MLA, $H = 128$])
    // measured: staged kernel, H = 16, L = 32768
    circle((X(30.2222), Y(285.0)), radius: 0.09, fill: okc, stroke: none)
    content((X(30.2222) + 0.2, Y(285.0) - 0.12), anchor: "south-west",
      box(fill: white, inset: 1.5pt, text(size: 6.5pt, fill: okc)[staged kernel, \ $H = 16$, $L = 32768$: \ 285 GFLOP/s (measured)]))
  }),
  caption: [MLA decode on the M2's roofline. Hollow circles are the *ceilings* of the six configurations of
    @tab:mla2-intensity on the solid roof (MHA and GQA at either head count share an intensity). The solid roof uses
    the fp16 matmul peak, the dashed one the fp32 FMA probe (`results/compute.json`). The bandwidth roof is the
    measured read bandwidth (`results/bandwidth.json`). The filled point is the first kernel of this chapter
    measured on the 16-head shape (`results/decode_mla.json`). @sec:mla2-why-slow explains why it lies so far below
    its ceiling. The Results section plots the matrix kernel the same way.],
) <fig:mla2-roofline>

#key-idea[
  *MLA turns decode compute-bound.* Weight absorption makes all $H$ heads share every cache row, so the arithmetic
  per byte grows in proportion to $H$ (@eq:mla2-intensity). With 16 heads MLA decode is at the ridge. With 128 heads
  it is six times past the ridge. We will call a decode step whose speed is limited by arithmetic rather than by
  reading the cache *compute-bound decode*. Everything Chapters 2–5 did to save *bytes* (sharing rows, paging,
  quantizing) matters much less here. What matters now is how fast we can do the multiply-adds.
]

=== What the roofline promises, in microseconds

A roofline bound turns into a time bound by dividing: the step cannot finish faster than the bytes allow
($Q \/ beta$), nor faster than the arithmetic allows ($W \/ pi$). Take the longest context of each shape.

*DeepSeek-V2-Lite shape, $H = 16$, $L = 32768$.* $Q = 1152 dot 32768 = #[37,748,736]$ bytes and
$W = 2 dot 16 dot 32768 dot 1088 = #[1,140,850,688]$ FLOPs, so

$ Q / beta = (3.77 times 10^7) / (8.36 times 10^10) approx 451 "µs", quad
  W / pi_"fp16" approx 361 "µs", quad W / pi_"FMA" approx 780 "µs". $

With matrix-speed arithmetic the bytes are the limit (451 µs), but barely. With plain FMAs the arithmetic is the
limit (780 µs), as @fig:mla2-roofline showed.

*DeepSeek-V2 shape, $H = 128$, $L = 16384$.* $Q = #[18,874,368]$ bytes and $W = #[4,563,402,752]$ FLOPs, so
$Q \/ beta approx 226$ µs, $W \/ pi_"fp16" approx 1442$ µs and $W \/ pi_"FMA" approx 3121$ µs. Now the arithmetic
bound is more than six times the byte bound, whichever compute roof applies. Reading the cache faster would not
help at all.

#pitfall[
  *A roof is a property of your instruction mix, not only of the chip.* The ridge at 37.8 FLOP/byte holds only for
  code that reaches the measured matmul speed. A kernel built from one-lane FMAs has the lower ceiling of the FMA
  probe, so it becomes compute-bound at half the intensity. Before you call a kernel "memory-bound" or
  "compute-bound", ask which compute roof its arithmetic can actually reach.
]

#aside("What the count leaves out")[
  Two costs are missing from @eq:mla2-intensity, and both are real.
  *(1) Absorption.* Forming $tilde(bold(q))_i$ (the product $W_"UK"^((i) top) bold(q)^"n"_i$) for all heads, and applying $W_"UV"$ at the end, costs
  $2 H d_n d_c$ and $2 H d_v d_c$ FLOPs per step, no matter how long the context is. These run as separate MLX matrix multiplies.
  The Results section measures them as the "full" path.
  *(2) Partial results.* The split-K kernels of this chapter write each split's unnormalized accumulator in fp32 for
  the merge kernel of Chapter 3 (Section 3.9.2) to read. With the first kernel's settings every split covers 256
  tokens (the next section shows why), so each split reads $256 times 1152$ cache bytes once and writes
  $512 times 4 = 2048$ accumulator bytes per head. Over 16 heads that is $16 dot 2048 \/ (256 dot 1152) approx 11%$ extra
  traffic, written once and read once more. It is small next to the factor between the measured time and the bound,
  which @sec:mla2-why-slow is about, so we keep the compulsory-bytes convention of earlier chapters.
]

#check[
  (a) A hypothetical MLA layer stores its cache in fp32 instead of fp16. What is its intensity at $H = 16$? Is it
  still compute-bound against the FMA roof? (b) What head count puts the fp16 MLA layer exactly on the matmul ridge?
  #text(size: 9pt, fill: ink-2)[
    _Answers._ (a) The bytes double and the FLOPs do not, so $I = 0.94 H approx 15.1$. That is just below
    $17.5$, so it is (slightly) memory-bound even against the FMA roof. (b) $1.89 H = 37.8$ gives $H approx 20$.
  ]
]

= Kernel 1: staged in threadgroup memory <sec:mla2-staged>

Our first MLA kernel, `decode_mla.metal`, is a direct descendant of Chapter 3's version 6. It uses the same online
softmax (Section 3.4), the same split-K over the key axis with a separate merge kernel (Section 3.9), and the same
rule that loop bounds over heads must be compile-time constants (bug \#14, Section 3.12.5). It changes one thing:
how the many heads that share a row get to see it. We call it the *staged* kernel.

== The design problem: $H$ heads, one row

Bug \#11 (Chapter 3, Section 3.10) taught us to count the bytes a kernel *really* moves. If each query head read
its rows from DRAM on its own, the 16-head shape would move 16 times the compulsory bytes, and the 128-head shape
128 times. That would destroy exactly the advantage the previous section computed. So one threadgroup must serve
*all* $H$ heads of a split, and every row it reads from DRAM must be used by all of them.

Chapter 3's version 5 (Section 3.12.4) solved a smaller version of this problem for GQA groups of up to 8 heads. It
had teams of SIMD-groups walk the same keys in step, each SIMD-group reading the rows from device memory for its
own chunk of heads. MLA has more heads (16 or 128) and wider rows (576 numbers, against 128),
so this kernel does the sharing explicitly. It *stages* the rows through threadgroup memory, the on-chip scratchpad
of Chapter 0 (Section 0.5.5) that Chapter 1's tree reduction used (Section 1.8). Two new terms:

- A *tile* is a block of consecutive cache rows that a threadgroup processes as a unit, here `TILE` rows of
  `DK` $= d_c + d_r = 576$ numbers.
- *Threadgroup-memory staging* means copying a tile from device memory into a threadgroup array with all threads
  cooperating, waiting at a barrier, and then letting every thread read whatever parts of the tile it needs from
  the fast on-chip copy. DRAM sees each row once. The reuse happens on chip.

== Who does what <sec:mla2-roles>

The kernel's division of labour has three levels. @fig:mla2-staged draws them for the DeepSeek-V2-Lite shape.

+ *Threadgroups split the keys.* As in Chapter 3, threadgroup $("b", "split")$ owns one sequence of the batch and
  one contiguous chunk of its $L$ tokens, and it produces a partial online-softmax state $(m, z, "acc")$ for each
  of the $H$ heads over that chunk.
+ *SIMD-groups split the heads.* A threadgroup has `n_sg` SIMD-groups (8 by default). SIMD-group $s$ serves heads
  $s, s + 8, s + 16, dots$, at most `HPS` of them ("heads per SIMD-group"). For $H = 16$ that is two heads each:
  SIMD-group 3 serves heads 3 and 11.
+ *Lanes split the row.* Within a SIMD-group, lane $i$ owns latent elements $[16 i, 16 i + 16)$ and RoPE elements
  $[512 + 2i, 512 + 2i + 2)$. Its share of a row is 18 numbers. It loads them from the tile *once per key* and uses
  them for every head it serves: all 18 for the score, and the 16 latent ones again for the value, since the value
  *is* the latent part of the row.

#figure(
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let grey = rgb("#f3f2ee")
    let ink = rgb("#52514e")
    let acc = rgb("#2a78d6")
    let acc-soft = rgb("#e8f1fb")
    let wrn = rgb("#c4561f")
    let wrn-soft = rgb("#fcefe8")
    let W = 12.6
    let wl = W * 512 / 576
    let lbl(body) = box(fill: white, inset: (x: 2pt, y: 1pt), body)
    // ---- device memory: 16 contiguous rows
    content((0, 0.35), anchor: "south-west",
      text(size: 7pt)[*device memory* (DRAM): rows $t_0, dots, t_0 + 15$ of this split's chunk, contiguous, $16 times 576$ fp16])
    let rw = W / 16
    for k in range(16) {
      rect((k * rw, 0), ((k + 1) * rw, 0.32), fill: grey, stroke: 0.4pt + ink)
      content((k * rw + rw / 2, 0.16), text(size: 5.5pt, if k == 0 { $t_0$ } else { [+#k] }))
    }
    // ---- copy arrow
    line((1.0, -0.05), (1.0, -0.95), mark: (end: ">"), stroke: 0.8pt + ink)
    content((1.2, -0.5), anchor: "west",
      text(size: 6.5pt)[cooperative copy: thread `tid` copies flat elements `tid`, `tid + 256`, `tid + 512`, … (9216 elements, 36 per thread); then a barrier])
    // ---- the tile in threadgroup memory
    let y0 = -1.05
    let rh = 0.15
    let y1 = y0 - 16 * rh
    rect((0, y0), (wl, y1), fill: acc-soft, stroke: 0.6pt + acc)
    rect((wl, y0), (W, y1), fill: wrn-soft, stroke: 0.6pt + wrn)
    for k in range(1, 16) {
      line((0, y0 - k * rh), (W, y0 - k * rh), stroke: 0.25pt + ink)
    }
    let kk = 9
    rect((0, y0 - kk * rh), (W, y0 - (kk + 1) * rh), fill: rgb("#2a78d6").lighten(55%), stroke: 0.6pt + acc)
    content((wl / 2, y0 - 4 * rh), lbl(text(size: 6.5pt)[latent $bold(c)_j$: 512 numbers (key *and* value)]))
    content(((wl + W) / 2, y0 - 4 * rh), lbl(text(size: 6.5pt)[RoPE $bold(k)^"r"_j$: 64]))
    content((W + 0.1, y0 - (kk + 0.5) * rh), anchor: "west", text(size: 6.5pt)[row `kk`])
    content((0, y1 - 0.08), anchor: "north-west",
      text(size: 7pt)[*threadgroup memory*: `tile[TILE * DK]`, 16 rows $times$ 576 fp16 = 18 KiB, read by all 8 SIMD-groups])
    // ---- zoom of one row: lane ownership (not to scale)
    let z0 = y1 - 0.75
    let zh = 0.62
    let zl = W - 4.6
    line((0, y0 - (kk + 1) * rh), (0, z0), stroke: (paint: acc, thickness: 0.4pt, dash: "dashed"))
    line((W, y0 - (kk + 1) * rh), (W, z0), stroke: (paint: acc, thickness: 0.4pt, dash: "dashed"))
    let cell(x0, x1, top, bot, f, s) = {
      rect((x0, z0), (x1, z0 - zh), fill: f, stroke: 0.5pt + s)
      content(((x0 + x1) / 2, z0 - 0.19), text(size: 5.8pt, top))
      content(((x0 + x1) / 2, z0 - 0.44), text(size: 5.8pt, bot))
    }
    let cw = 1.2
    cell(0, cw, [lane 0], [0–15], acc-soft, acc)
    cell(cw, 2 * cw, [*lane 1*], [*16–31*], rgb("#2a78d6").lighten(55%), acc)
    cell(2 * cw, 3 * cw, [lane 2], [32–47], acc-soft, acc)
    rect((3 * cw, z0), (zl - cw, z0 - zh), fill: acc-soft, stroke: 0.5pt + acc)
    content(((3 * cw + zl - cw) / 2, z0 - zh / 2), text(size: 6.5pt)[… lanes 3–30 …])
    cell(zl - cw, zl, [lane 31], [496–511], acc-soft, acc)
    let x0 = zl + 0.2
    let rcw = (W - x0) / 4
    cell(x0, x0 + rcw, [lane 0], [512–513], wrn-soft, wrn)
    cell(x0 + rcw, x0 + 2 * rcw, [*lane 1*], [*514–515*], rgb("#c4561f").lighten(60%), wrn)
    rect((x0 + 2 * rcw, z0), (x0 + 3 * rcw, z0 - zh), fill: wrn-soft, stroke: 0.5pt + wrn)
    content((x0 + 2.5 * rcw, z0 - zh / 2), text(size: 6.5pt)[…])
    cell(x0 + 3 * rcw, W, [lane 31], [574–575], wrn-soft, wrn)
    content((0, z0 - zh - 0.1), anchor: "north-west",
      text(size: 6.5pt)[row `kk` as the 32 lanes of *every* SIMD-group split it (not to scale): lane $i$ loads latent $[16i, 16i+16)$ and RoPE $[512+2i, 512+2i+2)$, once per key])
    // ---- SIMD-groups and their heads
    let s0 = z0 - zh - 0.7
    let bw = 1.45
    let gap = (W - 8 * bw) / 7
    for s in range(8) {
      let x = s * (bw + gap)
      rect((x, s0), (x + bw, s0 - 0.62), fill: grey, stroke: 0.5pt + ink, radius: 0.06)
      content((x + bw / 2, s0 - 0.19), text(size: 6pt)[SIMD-group #s])
      content((x + bw / 2, s0 - 0.44), text(size: 6pt)[heads #s, #(s + 8)])
    }
    content((0, s0 - 0.72), anchor: "north-west",
      text(size: 6.5pt)[each SIMD-group loops over the rows of the tile; for each row it updates the online-softmax state of its 2 heads])
  }),
  caption: [Work assignment in the staged kernel (`decode_mla.metal`) for the DeepSeek-V2-Lite shape: $H = 16$ heads,
    fp16 cache, the default 8 SIMD-groups (256 threads) and `TILE` = 16 rows. Top: the split's rows in device memory
    are copied, all 256 threads cooperating, into a tile in threadgroup memory. Middle: the tile. Bottom: how the 32
    lanes of a SIMD-group divide one row (lane 1's 18 numbers highlighted), and which heads each SIMD-group serves.
    Every SIMD-group reads every row of the tile: the tile is read from DRAM once and from threadgroup memory 8 times.],
) <fig:mla2-staged>

== The wrapper <sec:mla2-wrapper>

As in every chapter, we read the Python side first, because it fixes the launch shape and the template constants
the kernel is compiled with. @lst:mla2-wrapper is lines 59–96 of `src/metal_attention/ops/mla.py` at commit
`8b8b894`.

#code-listing("src/metal_attention/ops/mla.py", lines: "59–96")[
#numbered(59)[
```python
# SIMD-groups per threadgroup. Metal caps threads per threadgroup PER PIPELINE
# (the limit depends on the compiled kernel's register use): this kernel was
# refused at 1024 threads (limit 448, Ch. 6), so we stay at <= 8 SIMD-groups
# (256 threads) unless asked otherwise.
DEFAULT_SIMDGROUPS = 8
MAX_THREADGROUP_MEMORY = 32 * 1024  # bytes; Metal rejected 36864 (Ch. 6)


def mla_latent_attention(qa: mx.array, ckv: mx.array, d_c: int, scale: float, tile: int = 16,
                         n_splits: int | None = None, simdgroups: int | None = None) -> mx.array:
    """sum_j softmax_j(scale * qa_h . ckv_j) * ckv_j[:d_c]  ->  (B, H, d_c).

    qa (B, H, d_c + d_r) absorbed queries; ckv (B, L, d_c + d_r) cache rows [c_j ; kr_j].
    """
    B, H, DK = qa.shape
    Bc, L, DK2 = ckv.shape
    assert Bc == B and DK2 == DK and d_c % 32 == 0 and (DK - d_c) % 32 == 0
    assert qa.dtype == ckv.dtype
    # Threadgroup memory is capped at 32 KiB on this GPU: a tile of fp32 rows of
    # 576 numbers fits only 14 rows. Shrink the tile to what fits.
    tile = max(1, min(tile, MAX_THREADGROUP_MEMORY // (DK * qa.itemsize)))
    n_sg = min(H, simdgroups or DEFAULT_SIMDGROUPS)
    hps = -(-H // n_sg)                   # heads per SIMD-group
    S = n_splits or choose_splits(L, B)
    chunk = -(-L // S)
    S = -(-L // chunk)
    part_m, part_z, part_acc = _mla(
        inputs=[qa, ckv, L, chunk, scale],
        template=[("T", qa.dtype), ("DC", d_c), ("DR", DK - d_c), ("H", H), ("HPS", hps), ("TILE", tile)],
        grid=(B * 32 * n_sg, S, 1), threadgroup=(32 * n_sg, 1, 1),
        output_shapes=[(B * H, S), (B * H, S), (B * H, S, d_c)], output_dtypes=[mx.float32] * 3,
    )
    (out,) = _merge(
        inputs=[part_m, part_z, part_acc, S], template=[("T", qa.dtype), ("D", d_c)],
        grid=(B * H * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(B * H, d_c)], output_dtypes=[qa.dtype],
    )
    return out.reshape(B, H, d_c)
```
]
] <lst:mla2-wrapper>

*Lines 59–64* are two constants that each record a bug. They are the subject of @sec:mla2-limits; for now just
read them as "use 8 SIMD-groups" and "a threadgroup may hold at most 32 KiB of threadgroup memory".

*Lines 73–76* unpack the shapes and check the assumptions the kernel's lane layout relies on. `qa` is the absorbed
query, one 576-number row per head. `ckv` is the cache, one 576-number row per token. Both $d_c$ and $d_r$ must be
multiples of 32, so that the 32 lanes can split each part evenly.

*Line 79* chooses the tile size in rows. The request (default 16) is clamped to what fits in 32 KiB:
`32768 // (576 * itemsize)` rows. For fp16 and bf16 rows are 1152 bytes and 28 rows would fit, so the tile stays at
16 rows, 18,432 bytes. For fp32 rows are 2304 bytes and only 14 fit, so a 16-row request becomes 14 rows, 32,256
bytes.

*Lines 80–81* choose the number of SIMD-groups and the heads per SIMD-group:
`n_sg = min(H, 8)` and `hps` $= ceil(H \/ "n_sg")$. @tab:mla2-hps lists the head counts this book uses (the test
suite's 1, 4 and 40 are the shapes `tests/test_mla.py` runs through this kernel). `hps` becomes the template
constant `HPS`, so the kernel's per-head loops have compile-time bounds and can be fully unrolled (Chapter 3,
bug \#14).

#figure(
  _tbl((auto, auto, auto, auto), align: (right, right, right, left),
    [$H$], [`n_sg`], [`HPS`], [heads of SIMD-group $s$],
    [1], [1], [1], [$s = 0$: head 0],
    [4], [4], [1], [head $s$],
    [16], [8], [2], [$s, s + 8$],
    [40], [8], [5], [$s, s + 8, s + 16, s + 24, s + 32$],
    [128], [8], [16], [$s, s + 8, dots, s + 120$],
  ),
  caption: [SIMD-groups and heads per SIMD-group chosen by lines 80–81 of @lst:mla2-wrapper.],
) <tab:mla2-hps>

*Lines 82–84* split the key axis with Chapter 3's `choose_splits`, called with `n_heads = B`. The whole threadgroup
counts as *one* head-unit because it serves all $H$ heads. With $B = 1$ the heuristic wants
$ceil(128 \/ 1) = 128$ threadgroups but never chunks shorter than 256 keys, so

$ S = min(128, ceil(L \/ 256)): quad S = 4, 16, 64, 128 "for" L = 1024, 4096, 16384, 32768. $

In every case the chunk is exactly 256 keys, 16 tiles of 16 rows. Keep the $S = 4$ at $L = 1024$ in mind.

*Lines 85–90* launch the kernel. In MLX the grid is given in *threads* (Chapter 1), so `grid = (B * 32 * n_sg, S, 1)`
with `threadgroup = (32 * n_sg, 1, 1)` makes $B times S$ threadgroups of 256 threads. Threadgroup
$(x, y)$ = (sequence `b`, split). The outputs are Chapter 3's partial states, one per (sequence·head, split), in
fp32. *Lines 91–96* run Chapter 3's merge kernel with `D = d_c`, which combines the $S$ partials of each head into
the latent result $sum_j p_(i j) bold(c)_j$ of every head $i$. The caller, `mla_decode`, then multiplies by $W_"UV"$.

== The kernel, part 1: setup <sec:mla2-setup>

The kernel body follows. Lines 27–28 of the file are the loader markers of Chapter 0's header/body split (Section 0.9.1). They pull in
`decode_common.metal`, which defines the `rescale` helper of Chapter 3 (Section 3.4.5).

#code-listing("src/metal_attention/kernels/decode_mla.metal", lines: "31–56")[
#numbered(31)[
```cpp
constexpr int DK = DC + DR;
constexpr int EC = DC / 32;          // latent elements per lane
constexpr int ER = DR / 32;          // RoPE elements per lane
uint b = threadgroup_position_in_grid.x;
uint split = threadgroup_position_in_grid.y;
uint n_splits = threadgroups_per_grid.y;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint n_sg = simdgroups_per_threadgroup;
uint tid = thread_position_in_threadgroup.x;
uint n_threads = threads_per_threadgroup.x;

uint l_begin = split * uint(chunk);
uint l_end = metal::min(uint(L), l_begin + uint(chunk));

// This SIMD-group's heads: sg, sg + n_sg, ... (at most HPS of them).
float qc[HPS][EC], qr[HPS][ER];
float m[HPS], z[HPS], acc[HPS][EC];
for (int j = 0; j < HPS; ++j) {
    uint h = sg + j * n_sg;
    bool ok = h < uint(H);
    for (int e = 0; e < EC; ++e) qc[j][e] = ok ? float(qa[(b * H + h) * DK + lane * EC + e]) * scale : 0.0f;
    for (int e = 0; e < ER; ++e) qr[j][e] = ok ? float(qa[(b * H + h) * DK + DC + lane * ER + e]) * scale : 0.0f;
    m[j] = -INFINITY; z[j] = 0.0f;
    for (int e = 0; e < EC; ++e) acc[j][e] = 0.0f;
}
```
]
] <lst:mla2-setup>

*Lines 31–33* derive the row width `DK` = 576 and each lane's share: `EC` $= 512 \/ 32 = 16$ latent elements and
`ER` $= 64 \/ 32 = 2$ RoPE elements. *Lines 34–44* are the usual position variables (Chapter 0, Section 0.5) and the
split's key range $[l_"begin", l_"end")$, exactly as in Chapter 3's split-K kernels.

*Lines 47–56* set up the private state of the `HPS` heads this SIMD-group serves. For head slot `j` the head is
`h = sg + j * n_sg` (line 50), the striding of @tab:mla2-hps. For each head the lane keeps:

- its 16 + 2 elements of the absorbed query, `qc[j]` and `qr[j]`, already multiplied by the softmax scale (lines 52–53),
  so that the score needs no extra multiply later;
- the running maximum `m[j]` and running sum `z[j]` of the online softmax, starting at $(-infinity, 0)$, the identity
  state of Chapter 3 (Section 3.6);
- its 16-element slice `acc[j]` of the 512-element unnormalized output.

Line 51's `ok` handles head counts that do not divide evenly. A missing head gets a zero query and is computed but
never written, which is Chapter 3's "run all heads, predicate only the writes" fix for bug \#14. Note the size of this
state. It is $16 + 2 + 1 + 1 + 16 = 36$ floats per head *per lane*, and `HPS` heads of it. We return to this number in
@sec:mla2-why-slow.

== The kernel, part 2: the tile loop <sec:mla2-loop>

#code-listing("src/metal_attention/kernels/decode_mla.metal", lines: "58–86")[
#numbered(58)[
```cpp
threadgroup T tile[TILE * DK];
const device T* rows = ckv + b * uint(L) * DK;
for (uint t0 = l_begin; t0 < l_end; t0 += TILE) {
    uint n_keys = metal::min(uint(TILE), l_end - t0);
    // Cooperative, coalesced copy of n_keys contiguous rows into threadgroup memory.
    for (uint i = tid; i < n_keys * DK; i += n_threads) tile[i] = rows[t0 * DK + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0; kk < n_keys; ++kk) {
        threadgroup const T* row = tile + kk * DK;
        float c[EC], r[ER];
        for (int e = 0; e < EC; ++e) c[e] = float(row[lane * EC + e]);
        for (int e = 0; e < ER; ++e) r[e] = float(row[DC + lane * ER + e]);
        for (int j = 0; j < HPS; ++j) {
            float part = 0.0f;
            for (int e = 0; e < EC; ++e) part += qc[j][e] * c[e];
            for (int e = 0; e < ER; ++e) part += qr[j][e] * r[e];
            float s = simd_sum(part);
            float m_new = metal::max(m[j], s);
            float cr = rescale(m[j], m_new);
            float p = metal::exp(s - m_new);
            z[j] = z[j] * cr + p;
            for (int e = 0; e < EC; ++e) acc[j][e] = acc[j][e] * cr + p * c[e];   // value = latent row
            m[j] = m_new;
        }
    }
    // Everyone must finish reading this tile before it is overwritten.
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
```
]
] <lst:mla2-loop>

*Line 58* declares the tile in threadgroup memory: `TILE * DK` elements of the cache's type `T`, not converted to
float. Converting would double the bytes for fp16, and 16 fp32 rows do not fit at all (@sec:mla2-limits).
*Line 59* points at the cache rows of sequence `b`.

*Lines 60–64: stage the tile.* The outer loop walks the split's keys 16 at a time. `n_keys` is 16 except possibly
in the last tile of the last split. The copy on line 63 treats the tile's `n_keys` rows as one flat array of
`n_keys * DK` contiguous elements. This is legal because consecutive cache rows are adjacent in memory, row-major,
as in every chapter. Thread `tid` copies elements `tid`, `tid + 256`, `tid + 512` and so on. Within any one
iteration, consecutive threads copy consecutive elements, so every SIMD-group's 32 loads hit one contiguous run of
memory: the copy is *coalesced* (Chapter 0, Section 0.6.4). It does not matter that the row boundaries (every 576
elements) fall in the middle of a SIMD-group's run. The barrier on line 64 guarantees that the whole tile is in
threadgroup memory before anyone reads it (Chapter 1, Section 1.7.1).

*Lines 66–70: load my share of row `kk`, once.* For each row of the tile, every lane copies its 16 latent and 2 RoPE
numbers from threadgroup memory into the registers `c` and `r`, converting to fp32. These 18 loads are shared by all
`HPS` heads of the SIMD-group.

*Lines 71–82: update every head.* For each head slot `j`:

- *Lines 72–75: the score.* The lane forms its partial dot product over its 18 elements. `simd_sum` (Chapter 1,
  Section 1.9) adds the 32 partials across the SIMD-group and returns the full 576-term score `s` to *every* lane.
  That is necessary, because every lane needs `s` to update its own slice of the accumulator.
- *Lines 76–79, 81: the online softmax.* This is Chapter 3's update verbatim: new maximum, rescale factor
  `cr` $= e^(m - m')$ (via `rescale`, which is safe at $m = -infinity$), new weight $p = e^(s - m')$, new sum.
- *Line 80: the value is the key.* `acc[j][e] = acc[j][e] * cr + p * c[e]` uses the same register array `c` that
  the score just used. This line is where weight absorption pays off in the code. In MHA the value row is a second,
  separate read. Here it is the same 16 numbers per lane, already in registers.

*Line 85: the second barrier.* The next iteration of the outer loop overwrites `tile`. If a fast SIMD-group started
that copy while a slower one was still reading row 12 of the old tile, the slow one would read a mix of old and new
rows. This is a *write-after-read* race, and the barrier prevents it. Both barriers are reached by all threads the
same number of times. The loop bounds `l_begin`, `l_end` and `n_keys` depend only on the split, never on the thread,
which is what Metal requires of a barrier inside a loop.

== The kernel, part 3: writing the partial states

#code-listing("src/metal_attention/kernels/decode_mla.metal", lines: "88–95")[
#numbered(88)[
```cpp
for (int j = 0; j < HPS; ++j) {
    uint h = sg + j * n_sg;
    if (h < uint(H)) {
        uint p_idx = (b * H + h) * n_splits + split;
        if (lane == 0) { part_m[p_idx] = m[j]; part_z[p_idx] = z[j]; }
        for (int e = 0; e < EC; ++e) part_acc[p_idx * DC + lane * EC + e] = acc[j][e];
    }
}
```
]
] <lst:mla2-write>

Each real head writes one partial state at index `p_idx` $= (b H + h) S + "split"$ of the $(B H, S)$ arrays. Every
lane holds the same `m` and `z` (they were computed from the broadcast `s`), so lane 0 writes them alone. Each lane
writes its own 16 accumulator elements to positions $[16 i, 16 i + 16)$ of the 512-element slice. These are
contiguous across lanes, so the write is coalesced as well.

#aside("Hand trace: one thread, one tile")[
  DeepSeek-V2-Lite shape, $B = 1$, $H = 16$, fp16, $L = 1024$. The wrapper picks `n_sg` = 8, `HPS` = 2, `TILE` = 16
  and $S = 4$ splits of 256 keys. Follow thread `tid` = 103 of the threadgroup with `split` = 2.
  - *Its identity.* $103 = 3 dot 32 + 7$, so it is lane 7 of SIMD-group 3. It serves heads $3$ and $3 + 8 = 11$.
    It owns latent elements $[112, 128)$ and RoPE elements $[512 + 14, 512 + 16) = [526, 528)$ of every row.
  - *Its keys.* $l_"begin" = 2 dot 256 = 512$ and $l_"end" = 768$: 16 tiles, the first covering tokens 512–527.
  - *Its share of the first copy.* The tile is $16 times 576 = 9216$ elements, so the loop on line 63 gives thread
    103 the 36 flat indices $103, 359, 615, dots, 9063$. Index 615 is row $floor(615 \/ 576) = 1$, column
    $615 - 576 = 39$: the 40th latent number of token 513. The thread copies it, but the thread that will *use* it
    is lane 2 of each SIMD-group, the owner of columns 32–47. Copying and using are deliberately decoupled. That is
    what the staging buys.
  - *Its writes.* For head 3, `p_idx` $= 3 dot 4 + 2 = 14$, and it writes `part_acc[14 * 512 + 112 ...+127]`. For
    head 11, `p_idx` $= 11 dot 4 + 2 = 46$.
]

== Pipeline limits: two launches Metal refused <sec:mla2-limits>

The first versions of this kernel did not run at all. Each failure taught us a limit that earlier kernels, whose
per-thread state and threadgroup arrays were small, never hit. Both limits are *pipeline
limits*: constraints that Metal checks when a compiled kernel is launched.

In Metal, a *compute pipeline* (pipeline state) is a kernel compiled for the device and ready to launch. MLX builds
one per distinct set of template constants, the first time a kernel is called with them (Chapter 1, Section 1.4).
The pipeline knows how many registers each thread of the compiled kernel needs and how much threadgroup memory it
declares, and Metal refuses any launch that the hardware could not honour.

=== Bug \#16: the largest threadgroup depends on the kernel

*Symptom.* The test with 40 heads failed with

#block(inset: (x: 10pt))[`Thread group size (1024) is greater than the maximum allowed threads per threadgroup (448)`]

An earlier version of the wrapper launched 32 SIMD-groups (1024 threads) for the 40-head shape.

*Diagnosis.* 1024 threads is the device-wide ceiling we had assumed (`PROGRESS.md`; no results file records the
device's maximum), and that is the number we had in mind. But each *pipeline* has its own, possibly lower, maximum: the pipeline property
`maxTotalThreadsPerThreadgroup`. It depends on what the compiled kernel uses. All threads of a threadgroup must be
resident on one GPU core at the same time, so if each thread needs many registers, fewer threads fit. This kernel's
per-lane state (36 floats per head, plus the 18-element row share) is large, and its pipeline allowed only 448
threads, which is 14 SIMD-groups.

*Fix.* Lines 59–63 of @lst:mla2-wrapper: by default use 8 SIMD-groups (256 threads), the default of Chapter 3's decode
kernels, and give each SIMD-group several heads instead.

*Lesson.* A kernel's resource use sets its maximum launch shape. The limit is a property of the compiled pipeline,
not of the device, so it can change whenever the kernel's register use changes, for example with `HPS`.

=== Bug \#17: 32 KiB of threadgroup memory

*Symptom.* An fp32 test failed with

#block(inset: (x: 10pt))[`Threadgroup memory size (36864) exceeds the maximum threadgroup memory allowed (32768)`]

*Diagnosis.* The tile was a fixed 16 rows. In fp32 a row is $576 times 4 = 2304$ bytes, and
$16 times 2304 = 36864$ bytes. The error message itself tells us the limit on this GPU: 32,768 bytes = 32 KiB of
threadgroup memory per threadgroup. (Chapter 0 said only "tens of kilobytes". This is the first time we have a
number, and it comes from Metal's own error.)

*Fix.* Line 79 of @lst:mla2-wrapper: `tile = min(tile, 32 KiB // row bytes)`, which is 14 rows (32,256 bytes) in
fp32 and leaves fp16 at 16 rows.

*Lesson.* Size tiles by *bytes*, not by rows. The same 16-row tile is 18 KiB in fp16 and 36 KiB in fp32, and a
kernel that is generic in its element type must compute its tile from the element size. Note also what this limit
does *not* tell us. Several threadgroups may share one core, and how many 18 KiB tiles one core can hold at once
depends on its total threadgroup-memory capacity, which we have not measured.

#check[
  (a) In fp32 with $H = 16$ the kernel uses 14-row tiles. How many tiles does one 256-key split need, and how many
  rows are in the last one? (b) Why could the fix for bug \#16 not simply be "use 14 SIMD-groups, the pipeline's
  maximum"?
  #text(size: 9pt, fill: ink-2)[
    _Answers._ (a) $ceil(256 \/ 14) = 19$ tiles. The first 18 cover 252 rows and the last has 4; `n_keys` on line 61
    handles it. (b) The 448 belonged to the pipeline that was compiled then. A different `HPS` compiles a different
    pipeline with a different register count and possibly a different maximum. 8 SIMD-groups is a safe default that
    every shape we use launches with; it is not a derived optimum.
  ]
]

= Why it is slow <sec:mla2-why-slow>

The staged kernel passes every test of `tests/test_mla.py` against the float64 reference: fp32 and fp16 with 16 and
32 heads at lengths from 1 to 4096, and bf16 with 1, 4 and 40 heads. It reads each cache row from DRAM once, as designed. Yet it is slow, and
this section works out why. All numbers come from the chapter's benchmark run, `results/decode_mla.json`; the
Results section describes the run's conditions (including that, unlike Chapters 0–4, it ran on battery power). Each
configuration was timed in 3 interleaved rounds. We quote the median of the round medians and, where it matters,
the range of the rounds.

== What we measured

@tab:mla2-staged-times compares the staged kernel with the other kernels at the same head count, the DeepSeek-V2-Lite
shape. The times cover the latent attention only: absorbed query in, latent result out, including the merge kernel.

#figure(
  _tbl((auto, auto, auto, auto, auto, auto), align: (right, right, right, right, right, right),
    [$L$], [*MLA staged*], [*staged TFLOP/s*], [*MLA MMA*], [*MHA v6*], [*GQA v6*],
    [1024], [229.1 µs], [0.156], [131.7 µs], [177.5 µs], [108.9 µs],
    [4096], [639.8 µs], [0.223], [302.1 µs], [487.9 µs], [155.7 µs],
    [16384], [2047.7 µs], [0.279], [770.4 µs], [1677.7 µs], [363.7 µs],
    [32768], [4003.2 µs], [0.285], [1420.7 µs], [3638.4 µs], [610.3 µs],
  ),
  caption: [One decode step of one layer, $B = 1$, $H = 16$, fp16 (`results/decode_mla.json`, `median_s` and
    `tflops` of the rows `mla_staged`, `mla_mma`, `mha_v6`, `gqa8_v6`). "MLA MMA" is the matrix kernel, the subject of
    the next section. "MHA v6" and "GQA v6" are Chapter 3's version 6 on caches with $D = 128$: 16 KV heads for MHA,
    $H \/ 8 = 2$ for GQA.],
) <tab:mla2-staged-times>

Three comparisons make the problem plain.

*Against its own roof.* At $L = 32768$ the bounds of @sec:mla2-roofline were 451 µs (bytes) and 780 µs
(arithmetic at FMA speed). The kernel takes 4003.2 µs, with rounds from 3996.5 to 4082.2 µs. That is 8.9 times the
byte bound and 5.1 times the FMA bound. In rates: 0.285 TFLOP/s is 19.5% of the FMA probe's 1.46 and 9.0% of the
matmul's 3.16, and the $#[37,748,736]$ cache bytes in 4.0 ms are 9.43 GB/s, 11% of the bandwidth roof. The kernel
sits on neither roof (@fig:mla2-roofline). Something other than bytes and useful FLOPs sets its time.

*Against multi-head attention.* The MHA comparison reads $#[268,435,456] \/ #[37,748,736] approx 7.1$ times more
bytes than MLA at every $L$. Yet the staged MLA kernel is *slower* than it at every length in the table: 1.29 times
the MHA time at $L = 1024$, 1.31 at 4096, 1.22 at 16384 and 1.10 at 32768. At $L = 32768$ the MHA rounds are noisy
(3407.6 to 3901.4 µs), but even its slowest round beats the staged kernel's fastest. For this shape, the memory MLA
saved was more than spent on arithmetic done badly.

*Against the matrix kernel.* The kernel of the next section computes exactly the same result from exactly the same
bytes (up to rounding), 1.74 to 2.82 times faster (229.1 / 131.7 and 4003.2 / 1420.7).

#pitfall[
  *A logged number that the results file does not confirm.* `PROGRESS.md` (bug \#18) records a faster time for the
  staged kernel at $L = 32768$, from a development run whose output was not saved. The saved benchmark, whose three
  rounds agree to within about 2%, is the one quoted here. Whenever a log and a results file disagree, the results
  file wins, and the disagreement itself is worth noting: this chapter's runs were noisier than earlier ones.
]

== Cause 1: too few threadgroups at short contexts

Divide the time by the number of keys. Per key and for all 16 heads, the staged kernel needs 224 ns at
$L = 1024$, 156 ns at 4096, 125 ns at 16384 and 122 ns at 32768 ($229.1 "µs" \/ 1024$ and so on). For long contexts
the cost per key is constant, which is the signature of a kernel limited by throughput. For short contexts it is
higher, and the reason is in the wrapper. At $L = 1024$, `choose_splits` gave $S = 4$ splits, so the whole step runs as
*four* threadgroups. A threadgroup runs on one GPU core, and the M2 in this machine has 10 GPU cores
(`system_profiler`), so at least 6 of the 10 cores have nothing to do. Chapter 3 (Section 3.8) called this the
*supply* limit on occupancy. It explains the low 0.156 TFLOP/s at $L = 1024$, but not the plateau at about 0.28
TFLOP/s once there are 64 or 128 threadgroups. That plateau has other causes.

== Cause 2: the work the roofline does not count

@sec:mla2-intensity counted 2176 useful FLOPs per (head, key): 68 per lane, the equivalent of 34 multiply-adds.
Now count what one lane *actually executes* for one head and one key in @lst:mla2-loop. @tab:mla2-ops does this
from the source code. It counts operations in the source, not machine instructions; we did not inspect the compiled
code.

#figure(
  _tbl((auto, auto, auto), align: (left, right, left),
    [*source line(s)*], [*per lane, per head and key*], [*operation*],
    [69–70], [$18 \/ "HPS" = 9$], [threadgroup-memory loads + half→float conversions (shared by the 2 heads)],
    [73–74], [18], [multiply-adds for the partial score (useful)],
    [75], [1], [`simd_sum`: a cross-SIMD-group reduction (several dependent steps)],
    [76–79], [≈ 6], [max, compare, two `exp`, subtract, one multiply-add for `z`],
    [80], [16 + 16], [`acc * cr` (rescale, not counted as useful) and `+ p * c` (useful)],
  ),
  caption: [Operations one lane performs per (head, key) in the staged kernel, $H = 16$, counted from the source of
    @lst:mla2-loop. Of the about 66 operations, 34 are the useful multiply-adds the FLOP count credits.],
) <tab:mla2-ops>

Three things in this table cost time that the roofline never sees.

- *The rescale doubles the value work.* Line 80 multiplies all 16 accumulator elements by `cr` for *every* key,
  even when the maximum did not change and `cr` is exactly 1. So the value update costs 32 operations per lane where
  the useful work is 16 multiply-adds.
- *One reduction and two exponentials per head per key.* The softmax bookkeeping is per score, and in this layout
  each score is finished by a `simd_sum` whose result every later step of that key depends on. The chain
  `simd_sum` → `max` → `exp` → accumulator update runs once per key, and the next key's update must wait for this
  one, because `m`, `z` and `acc` are updated in place. The GPU can hide such waits only by switching to other
  resident SIMD-groups.
- *Every lane computes every softmax step.* `m`, `z`, `p` and `cr` are the same in all 32 lanes, and all 32
  compute them. The kernel pays 32 lanes for the work of one.

Even if every operation in @tab:mla2-ops cost exactly what one multiply-add costs, only $34 \/ 66 approx 52%$ of the
issued work would be useful. Measured against the FMA probe the kernel reaches 19.5%. The rest of the gap must be
time when the lanes issue nothing useful: waiting on the dependent chain, on loads from threadgroup memory, at the
two barriers per tile, or for registers (next). We have not profiled the kernel, so we cannot split the gap among
these.

== Cause 3: registers, and why the 128-head shape is missing

Count the private state a lane keeps alive across the key loop (@lst:mla2-setup and @lst:mla2-loop): 36 floats per
head it serves (`qc`, `qr`, `m`, `z`, `acc`), plus the 18-element row share `c`, `r`:

$ "live floats per lane" approx 36 dot "HPS" + 18 = cases(90 & "for" H = 16 " (HPS = 2)", 594 & "for" H = 128 " (HPS = 16).") $

For comparison, Chapter 3's version 3 (Section 3.12.2) fell off its register cliff between 58 and 68 floats per
thread. That is a different kernel, so it only suggests where trouble starts, but the 16-head staged kernel is already
past it, and the 128-head one is almost ten times past it. We do not know the M2's per-thread register budget, but it
is very unlikely that 594 live floats fit in it. The compiler would then *spill*: keep part of the state in memory
and reload it inside the key loop (Chapter 3, Section 3.12.2). We infer this; we did not observe it. That is consistent with bug \#16 too. A kernel whose pipeline allows only 448 threads per threadgroup
is one whose threads need a lot of registers.

The 128-head shape was so slow that the benchmark does not even time it. Lines 80–81 of `bench/decode_mla.py` drop
it, with a comment:

#code-listing("bench/decode_mla.py", lines: "80–81")[
#numbered(80)[
```python
            if H == 128:
                del fns["mla_staged"]   # > 100 ms per call: register spilling (see Ch. 6)
```
]
] <lst:mla2-bench-skip>

That "> 100 ms" is a remark in the code, not a saved measurement. There is no `mla_staged` row for $H = 128$ in
`results/decode_mla.json`, so this chapter gives no measured time for it. For scale only: the arithmetic bound at
$L = 16384$ was 3.1 ms at FMA speed (@sec:mla2-roofline), and the comment's figure, taken at face value, is more than
30 times that.

== Cause 4: copy, then compute, never both

The tile loop has two phases separated by barriers. All 256 threads copy, everyone waits, everyone computes on 16
keys, everyone waits again. While a threadgroup copies, it does no arithmetic. While it computes, it issues no DRAM
loads for the next tile. Only *other* threadgroups resident on the same core can fill those gaps. Their number
depends on the register and threadgroup-memory capacity of a core, and we have measured neither. This cause is
therefore an inference from the structure of the code, not a measurement. Even an ideal overlap would only remove
the copy time, though. At 9.43 GB/s achieved against 83.6 available, the copy is not where most of the 4 ms goes.

#pitfall[
  *Measured versus inferred.* We measured the times of @tab:mla2-staged-times and nothing else. Causes 2–4 are
  inferences: from the operation count of the source (not from the compiled code), from the size of the private
  state (we did not read the compiler's register allocation or observe a spill), and from the structure of the loop
  (we did not measure occupancy). Cause 1 is plain arithmetic on the launch shape. Treat the rest as the best
  explanation we have, and as the hypotheses the next kernel was designed to test.
]

== The way out: see the matrices

Step back from lanes and look at what one tile asks for. Stack the $H$ absorbed queries as the rows of a matrix
$tilde(Q)$ ($H times 576$) and the tile's $T$ cache rows as the rows of $K$ ($T times 576$), and let $C =
K_(:, 0:512)$ be their latent parts, which are the values. Then *all* scores of the tile are one matrix product,
and so is the whole value update:

$ S = tilde(Q) K^top quad (H times T), wide "acc" arrow.l "diag"("cr") dot "acc" + P C quad (H times 512), $

where $P$ holds the softmax weights of the tile ($H times T$) and $"cr"$ the $H$ rescale factors.

The staged kernel computes $S$ as $H dot T$ separate dot products, each finished by a `simd_sum`. It computes the
value update as $H dot T$ separate scaled vector adds, each with its own rescale. For $H = 16$ and $T = 16$ these are
two small dense matrix multiplies, $(16 times 576) dot (576 times 16)$ and $(16 times 16) dot (16 times 512)$, and
for $H = 128$ the first has 128 rows. Small dense matrix multiplies are exactly what GPUs build dedicated hardware
for, and the matrix roof of @fig:mla2-roofline (3.16 TFLOP/s, measured with `mx.matmul`) is what that hardware can
reach on this machine. Two of our causes also disappear in the matrix form. The softmax bookkeeping becomes once per
*tile row* instead of once per key and lane, and the rescale becomes a single multiply by a diagonal matrix per tile.

#key-idea[
  *When absorption turns a memory-bound operation compute-bound, switch to the matrix unit.* The staged kernel
  is a good memory-bound design applied to a problem that is no longer memory-bound. It reads exactly the
  compulsory bytes, and it wastes arithmetic: a cross-lane reduction per score, a rescale per key, and per-lane state
  that grows with the head count until, we infer, it no longer fits in registers. This is bug \#18 in `PROGRESS.md` (symptom: the staged
  kernel is slow, and unusable at 128 heads; diagnosis: compute-bound at $1.89 H$ FLOP/byte, with per-lane state
  growing with heads per SIMD-group; fix: the matrix kernel of the next section).
]

#check[
  (a) In the staged kernel at $H = 16$, how many `simd_sum` calls does one SIMD-group make per tile of 16 keys? How
  many does the whole threadgroup make? (b) Using @tab:mla2-ops, by what factor would the operations per (head, key)
  drop if the rescale on line 80 were applied once per tile of 16 keys instead of once per key? (Ignore the extra
  bookkeeping that would need.)
  #text(size: 9pt, fill: ink-2)[
    _Answers._ (a) One per head per key: $2 dot 16 = 32$ per SIMD-group and $16 dot 16 = 256$ per threadgroup, one
    for each (head, key) pair of the tile. (b) The 16 rescale multiplies per key become $16 \/ 16 = 1$ per key on
    average, so about $66 - 15 = 51$ operations instead of 66, a factor of about 1.3. The softmax itself must still be
    done per key, which is why the matrix kernel also changes *who* does the bookkeeping.
  ]
]
