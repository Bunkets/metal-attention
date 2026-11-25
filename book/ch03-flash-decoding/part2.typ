// part2.typ — Chapter 3, second part: version 1 (single pass, coalesced), why split-K, version 2
// (split-K + merge kernel), diagnosing version 2 (bugs #10 and #11, the splits sweep), version 3 (GQA sharing).
// Every number below comes from results/decode_flash.json (decode benchmark, 3 interleaved rounds),
// results/decode_experiments.json (splits sweep, kernel_split), results/bandwidth.json summary.peak_read_gbps
// (83.6 GB/s), or is arithmetic on those numbers shown in the text.
// Listings: `git show a0b60be:<path>`, verbatim, line ranges stated in each caption.
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
#import "@preview/cetz:0.4.2"
// Keep the unit "GB/s" on one line (a line may otherwise break after the slash).
#show "GB/s": it => box(it)

// Keep short callouts on one page (a callout split after its title reads badly).
#let key-idea(body) = block(breakable: false, width: 100%, _key-idea(body))
#let pitfall(body) = block(breakable: false, width: 100%, _pitfall(body))
#let check(body) = block(breakable: false, width: 100%, _check(body))

// A plain results table: a rule under the header row only.
#let _tbl(cols, ..args) = table(
  columns: cols,
  stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
  inset: (x: 6pt, y: 3pt),
  ..args,
)

= Version 1: one pass, coalesced <sec:ch3-v1>

Chapter 2 ended with a working but slow decode kernel. From now on we call it *version 0* (v0); the numbers in this
chapter come from a fresh run of the decode benchmark (`results/decode_flash.json`) in which all versions were timed
side by side, so they differ slightly from Chapter 2's. Chapter 2 listed the suspects for v0's slowness. *Version 1*
(v1, `decode_online.metal`) keeps v0's grid — still one threadgroup per (batch, query head) pair — and replaces
everything that happens inside the threadgroup:

#align(center, _tbl(
  (auto, auto),
  align: (left, left),
  table.header([*v0's problem (Chapter 2)*], [*what v1 does instead*]),
  [scores make a round trip through device memory], [no scores are stored: online softmax, one pass],
  [three phases separated by barriers], [one loop; a single barrier at the very end],
  [uncoalesced key reads (one key per lane)], [32 lanes share one key row: coalesced],
  [phase 3 idles half or more of the threads], [every thread works on every key it is given],
  [only $B dot H_q$ threadgroups], [*unchanged* — the subject of @sec:ch3-why-split],
  [each query head re-reads its KV head], [*unchanged* — fixed by version 3 (@sec:ch3-v3)],
))

The first row is what @sec:ch3-online was for: the online-softmax state $(m, z, "acc")$ lets one
SIMD-group read a key row, use it, and forget it. The other changes are about *who reads what*, and they are the
subject of this section.

== The layout: lanes split the head dimension <sec:ch3-v1-layout>

In v0 each lane of a SIMD-group took a whole key, so the 32 lanes of one load instruction read 32 different rows
(Chapter 2's address-pattern figure, panel (a)). v1 turns this around: the *32 lanes of a SIMD-group cooperate on one key row*.
Let

$ E = D / 32 $ <eq:ch3-E>

be the number of elements per lane. Lane $i$ ($0 <= i < 32$) *owns* elements $i E, i E + 1, dots, i E + E - 1$ of
every $D$-vector it touches: its slice of the query, its slice of each key row and value row, and its slice of the
accumulator. For our shapes:

#align(center, block(breakable: false, _tbl(
  (auto, auto, auto, auto),
  align: (left, right, right, right),
  table.header([*head dim*], [$E = D \/ 32$], [*bytes per lane (fp16)*], [*bytes per row (32 lanes)*]),
  [$D = 64$ (Llama-3.2-1B)], [2], [$2 dot 2 = 4$ B], [$32 dot 4 = 128$ B],
  [$D = 128$ (Qwen2.5-1.5B, Llama-3-8B)], [4], [$4 dot 2 = 8$ B], [$32 dot 8 = 256$ B],
)))

Because rows are stored one after another (row-major, Chapter 2's cache layout $(B, H_"kv", L, D)$), the 32 lane
slices of one row are *adjacent in memory*: lane 0's 8 bytes are followed by lane 1's, and so on. When a SIMD-group
processes key $ell$, it reads exactly one contiguous 256-byte run (for $D = 128$) and nothing else. Be precise about
what one *instruction* does: the inner loop `for (e = 0; e < E; ++e)` issues $E$ loads, and the load for a fixed
$e$ has lane $i$ reading element $i E + e$ — 32 two-byte reads spaced $E$ elements apart, all inside the same
256-byte row. Over the $E$ iterations the SIMD-group covers the row exactly once. Compare v0, where a single load
instruction touched 32 different rows spread over 8 KiB. (Whether the compiler fuses a lane's $E$ adjacent loads
into one wider load we have not checked in the generated code; version 6, later in this chapter, tries doing it by hand.)

*The dot product.* With $q$ and $k_ell$ both split across lanes, lane $i$ can compute only a *partial* dot product,

$ p_i = sum_(e=0)^(E-1) q[i E + e] dot k_ell [i E + e], $

and the full score is $s_ell = sum_(i=0)^(31) p_i$. That is a sum across the 32 lanes of a SIMD-group — exactly what
`simd_sum` from Chapter 1 does, in registers, without threadgroup memory or barriers. `simd_sum` returns the total
*in every lane*. That turns out to be convenient: every lane now knows $s_ell$, so every lane can update the scalars
$m$ and $z$ itself (all 32 lanes compute identical values — redundant, but free, because they execute in lockstep
anyway), and lane $i$ updates its own $E$ accumulator entries with $V[ell][i E .. i E + E)$. No lane ever needs
another lane's slice of $V$.

*Worked example: where does a lane read?* Take the Qwen2.5-1.5B shape ($H_q = 12$, $H_"kv" = 2$, so
$G = H_q \/ H_"kv" = 6$, which the kernels call `GROUP`; $D = 128$, $E = 4$) at $L = 32768$, batch $b = 0$, query head $h = 7$. The KV head is
$"kvh" = floor(7 \/ 6) = 1$ (Chapter 2's index map). Lane 3 working on key $ell = 5$ reads

$ "kv_base" &= (b dot H_"kv" + "kvh") dot L dot D + "lane" dot E = 1 dot 32768 dot 128 + 3 dot 4
  = #[4,194,316], \
  "off" &= "kv_base" + ell dot D = #[4,194,316] + 5 dot 128 = #[4,194,956], $

so it loads `k[4194956]` through `k[4194959]`: elements 12–15 of row 5 of KV head 1. Lane 4 loads the next four.

== SIMD-groups stride over keys <sec:ch3-v1-stride>

A threadgroup of 256 threads (the wrapper's default) has $n_"sg" = 256 \/ 32 = 8$ SIMD-groups. They divide the keys
the way a grid-stride loop divides an array (Chapter 0): SIMD-group $g$ takes keys

$ ell = g, quad g + n_"sg", quad g + 2 n_"sg", quad dots $

so at $L = 32768$ each SIMD-group processes $32768 \/ 8 = 4096$ keys. Each SIMD-group keeps its *own* online-softmax
state over its own keys. The eight key sets (keys $equiv g mod 8$) are disjoint and together cover all $L$ keys, so
at the end the eight partial states can be combined with the $n$-way merge of @sec:ch3-merge (@eq:ch3-nway) —
which holds for *any* partition of the keys, interleaved or contiguous, because merging is associative and
commutative. @fig:ch3-v1-layout puts the two levels together.

#figure(
  kind: image,
  placement: auto,
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let small(s, body) = text(size: s, font: sans-font, body)
    let sgcol = (rgb("#cfe0f5"), rgb("#fbd9c6"), rgb("#cdeedd"), rgb("#ead7f2"),
                 rgb("#f7ecb5"), rgb("#d5ecef"), rgb("#f3d0dc"), rgb("#e2e1dc"))
    let w = 0.27
    let h = 0.34
    let x0 = 1.15
    let top = 5.0
    // lane numbers
    content((x0 - 0.12, top + 0.42), small(5.6pt, text(fill: ink-2)[lane]), anchor: "east")
    for i in range(32) {
      content((x0 + i * w + w / 2, top + 0.42), small(4.6pt, text(fill: ink-2, str(i))))
    }
    // element ranges for a few lanes
    content((x0 + 0 * w + w / 2, top + 0.8), small(5pt)[0–3])
    content((x0 + 3 * w + w / 2, top + 0.8), small(5pt)[12–15])
    content((x0 + 31 * w + w / 2, top + 0.8), small(5pt)[124–127])
    content((x0 - 0.12, top + 0.8), small(5.6pt, text(fill: ink-2)[elements]), anchor: "east")
    content((x0 + 16 * w, top + 1.2), small(6pt)[lane $i$ owns elements $[4i, 4i + 4)$ of every row])
    // rows 0..9
    let row(y, l, g, label) = {
      for i in range(32) {
        rect((x0 + i * w, y), (x0 + (i + 1) * w, y + h), fill: sgcol.at(g), stroke: 0.3pt + rule-c)
      }
      rect((x0, y), (x0 + 32 * w, y + h), stroke: 0.6pt + ink-2)
      content((x0 - 0.12, y + h / 2), small(5.8pt, label), anchor: "east")
      content((x0 + 32 * w + 0.12, y + h / 2), small(5.8pt)[SG #g], anchor: "west")
    }
    for l in range(10) {
      row(top - (l + 1) * h, l, calc.rem(l, 8), [$ell = #l$])
    }
    content((x0 + 16 * w, top - 10.55 * h), small(8pt)[$dots.v$])
    row(top - 12 * h, 7, 7, [$ell = L - 1$])
    // one row = one coalesced read
    let yb = top - 12 * h - 0.2
    line((x0, yb), (x0 + 32 * w, yb), stroke: 0.6pt + accent, mark: (start: "|", end: "|", size: 0.1))
    content((x0 + 16 * w, yb - 0.22),
      small(6pt, text(fill: accent)[one row = 32 lanes × 8 B = 256 contiguous bytes: one coalesced read]))
    content((x0 + 16 * w, yb - 0.6),
      small(6pt, text(fill: ink-2)[`k` (and `v`), one KV head: $L$ rows of $D = 128$ fp16 elements]))
    // right panel: the per-threadgroup flow
    let px = 12.15
    let box2(y0, y1, body, fill: accent-soft, stroke: accent) = {
      rect((px, y0), (px + 3.6, y1), fill: fill, stroke: 0.6pt + stroke, radius: 2pt)
      content((px + 1.8, (y0 + y1) / 2), box(width: 3.4cm, { set par(justify: false); align(center,
        text(size: 6pt, font: sans-font, body)) }))
    }
    box2(3.95, 5.35, [*loop* (lines 40–51): SIMD-group $g$ updates its state $(m_g, z_g, "acc"_g)$ for keys
      $g, g + 8, dots$; lane $i$ holds $"acc"_g [4i .. 4i + 4)$])
    line((px + 1.8, 3.95), (px + 1.8, 3.55), stroke: 0.6pt + ink-2, mark: (end: ">", size: 0.12))
    box2(2.45, 3.55, [*park* (lines 54–56): all 8 states $arrow.r$ threadgroup memory `tg_m`, `tg_z`, `tg_acc`],
      fill: rgb("#f7f7f5"), stroke: ink-2)
    line((px - 0.05, 2.3), (px + 3.65, 2.3), stroke: (paint: warn, thickness: 0.8pt, dash: "dashed"))
    content((px + 1.8, 2.12), small(5.6pt, text(fill: warn)[`threadgroup_barrier` (line 57)]))
    line((px + 1.8, 1.95), (px + 1.8, 1.65), stroke: 0.6pt + ink-2, mark: (end: ">", size: 0.12))
    box2(0.45, 1.65, [*merge* (lines 59–70): SIMD-group 0 combines the 8 states, divides by $Z$, writes
      `out[b, h, :]`])
  }),
  caption: [Version 1's work assignment inside *one* threadgroup ($D = 128$, 256 threads = 8 SIMD-groups).
    Left: the key rows of one KV head; colour shows which SIMD-group ("SG") processes each row. SIMD-group
    $g$ takes rows $g, g + 8, g + 16, dots$ (for $L$ a multiple of 8, the last row goes to SG 7). Within a row,
    the 32 lanes of that SIMD-group each own 4 consecutive elements, so a row is one contiguous 256-byte read.
    The value rows are read with the same pattern, right after the key row. Right: the three stages of the
    kernel, with the line numbers of @lst:ch3-v1-loop and @lst:ch3-v1-merge.],
) <fig:ch3-v1-layout>

== The main loop, line by line <sec:ch3-v1-loop>

@lst:ch3-v1-loop is everything up to the end of the main loop. Everything after `// @@body` becomes the body of a
kernel function generated by MLX (Chapter 1), and `T`, `D` and `GROUP` are template parameters fixed when the kernel
is compiled.

#code-listing("src/metal_attention/kernels/decode_online.metal", lines: "20–51")[
#numbered(20)[#show raw.where(block: true): set text(size: 7pt)
```cpp
// @@body
constexpr int E = D / 32;                 // elements per lane
uint bh = threadgroup_position_in_grid.x; // b * Hq + h
uint b = bh / uint(Hq), h = bh % uint(Hq);
uint kvh = h / uint(GROUP);
uint Hkv = uint(Hq) / uint(GROUP);
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint n_sg = simdgroups_per_threadgroup;

// This lane's slice of q, pre-multiplied by the softmax scale.
float qv[E];
for (int e = 0; e < E; ++e) {
    qv[e] = float(q[bh * D + lane * E + e]) * scale;
}

uint kv_base = (b * Hkv + kvh) * uint(L) * D + lane * E;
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
```]
] <lst:ch3-v1-loop>

*Lines 21–28* compute indices. `E` is a `constexpr`: because `D` is a template parameter, the compiler knows $E$
when it compiles the kernel, so every loop `for (int e = 0; e < E; ++e)` has a bound known at compile time and
can be fully *unrolled* — replaced by $E$ copies of its body — and the arrays `qv[E]` and `acc[E]` can live in
registers. (We will see later in the chapter what happens when that is *not* true.) `bh` is the threadgroup's
position in the 1-D grid, exactly as in v0, and `kvh = h / GROUP` is Chapter 2's index map from query head to KV
head.

*Lines 30–34* load this lane's $E$ query elements once, into registers, converted to `float` and already multiplied
by the softmax scale $lambda = 1\/sqrt(D)$. Since $lambda (q dot k) = (lambda q) dot k$, scaling $q$ once saves one
multiplication per key: over $L = 32768$ keys, each SIMD-group handles $32768 \/ 8 = 4096$ of them, so 4096 multiplications per lane are replaced by $E$ done once up front.

*Lines 36–38* set up the pointer arithmetic of the worked example above, and initialize the empty state
$(m, z, "acc") = (-infinity, 0, 0)$ — the identity element of the merge.

*Lines 40–51* are the whole algorithm. Line 40 is the SIMD-group stride over keys. Lines 42–44 are the dot
product: $E$ multiply–adds per lane, then `simd_sum`. Lines 45–50 are the online-softmax update of @eq:ch3-update,
written out: the new maximum, the rescale factor $c = e^(m - m')$ for the old terms (computed by
`rescale`, which returns exactly 0 on the first key without relying on how `exp` treats $-infinity$; the $(-infinity) - (-infinity)$ case arises only in the merge below), the weight
$p = e^(s - m')$ of the new key, and the two updates $z' = z c + p$ and $"acc"' = "acc" dot c + p dot v_ell$. Note
*line 49*: the value row is read immediately after the key row, in the same iteration. Nothing is written to
memory inside the loop. Each K and V byte is read once per threadgroup, and the scores never exist outside a
register.

Count the work per key for one SIMD-group with $D = 128$: it reads $2 dot 256 = 512$ bytes (one K row, one V row),
and each lane performs $E = 4$ multiply–adds for the score, one `simd_sum`, two exponentials, and $2E + 1$
multiplies and multiply–adds for the updates. That is a few dozen instructions per 512 bytes: as Chapter 2 predicted, the
arithmetic is negligible, and the job is to keep the K and V bytes flowing.

#pitfall[
  It is tempting to "optimize" by letting only lane 0 update $m$ and $z$. Don't: every lane needs $c$ and $p$ for
  its own accumulator slice, so lane 0 would have to broadcast them, which costs more than the redundant
  arithmetic. Lanes of a SIMD-group execute together anyway (Chapter 0), so the 31 duplicate updates take no extra
  time.
]

== Merging the SIMD-groups <sec:ch3-v1-merge>

After the loop, the threadgroup holds eight partial states, one per SIMD-group, spread over the lanes' registers.
@lst:ch3-v1-merge combines them.

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_online.metal", lines: "53–70")[
#numbered(53)[#show raw.where(block: true): set text(size: 7pt)
```cpp
// Merge the n_sg states. Each SIMD-group parks (m, z, acc[D]) in threadgroup memory.
threadgroup float tg_m[32], tg_z[32], tg_acc[32 * D];
if (lane == 0) { tg_m[sg] = m; tg_z[sg] = z; }
for (int e = 0; e < E; ++e) tg_acc[sg * D + lane * E + e] = acc[e];
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0) {
    float M = -INFINITY;
    for (uint g = 0; g < n_sg; ++g) M = metal::max(M, tg_m[g]);
    float Z = 0.0f, o[E];
    for (int e = 0; e < E; ++e) o[e] = 0.0f;
    for (uint g = 0; g < n_sg; ++g) {
        float w = rescale(tg_m[g], M);     // 0 for a SIMD-group that saw no key
        Z += tg_z[g] * w;
        for (int e = 0; e < E; ++e) o[e] += tg_acc[g * D + lane * E + e] * w;
    }
    for (int e = 0; e < E; ++e) out[bh * D + lane * E + e] = static_cast<T>(o[e] / Z);
}
```]
] <lst:ch3-v1-merge>]

*Line 54* declares threadgroup memory for up to 32 SIMD-groups — the most a 1024-thread threadgroup can have — so
the same kernel works for any threadgroup size the wrapper accepts. For $D = 128$ the accumulator buffer alone is
$32 dot 128 dot 4 = #[16,384]$ bytes, 16 KiB, whatever the actual number of SIMD-groups. *Line 55*: since all lanes hold the same $m$ and $z$,
lane 0 alone writes them. *Line 56*: each lane writes its own $E$ accumulator entries into row `sg` of `tg_acc`.
*Line 57* is the only barrier in the kernel: after it, every SIMD-group's state is visible to every thread of the
threadgroup.

*Lines 59–70* run in SIMD-group 0 only. They are the merge rule applied to $n_"sg"$ states at once instead of two
at a time: find the overall maximum $M$ (line 61), weight each state by $w_g = e^(m_g - M)$ (line 65, again via
`rescale`, so a SIMD-group that saw no key at all — possible when $L < n_"sg"$ — has $m_g = -infinity$ and weight
exactly 0), sum the weighted $z_g$ into $Z$ and the weighted accumulators into $o$, and finally divide (line 69).
Lane $i$ handles output elements $[i E, i E + E)$, so the final write is coalesced too. The other seven
SIMD-groups simply finish. The merge reads $n_"sg" dot D$ floats from threadgroup memory once per threadgroup;
compared with the $L$-iteration loop, its cost is negligible for long caches.

*Worked example (by hand).* Shrink everything: one value element per key ($D = 1$, so think of each $v_ell$ as a
number), two SIMD-groups, four keys with scores $s = (1, 3, 2, 0)$ and values $v = (10, 20, 30, 40)$.
SIMD-group 0 takes keys 0 and 2; SIMD-group 1 takes keys 1 and 3.

#align(center, _tbl(
  (auto, auto, auto, auto, auto),
  align: (left, center, right, right, right),
  table.header([*SIMD-group*], [*key (score, value)*], [$m$], [$z$], [$"acc"$]),
  [0], [start], [$-infinity$], [0], [0],
  [0], [$ell = 0$ (1, 10)], [1], [$0 + e^0 = 1$], [$0 + 1 dot 10 = 10$],
  [0], [$ell = 2$ (2, 30)], [2], [$1 dot e^(-1) + 1 = 1.36788$], [$10 e^(-1) + 30 = 33.6788$],
  [1], [$ell = 1$ (3, 20)], [3], [1], [20],
  [1], [$ell = 3$ (0, 40)], [3], [$1 + e^(-3) = 1.04979$], [$20 + 40 e^(-3) = 21.9915$],
))

The merge: $M = max(2, 3) = 3$, weights $w_0 = e^(2 - 3) = 0.367879$ and $w_1 = e^0 = 1$, so

$ Z &= 1.36788 dot 0.367879 + 1.04979 = 1.55300, \
  o &= 33.6788 dot 0.367879 + 21.9915 = 34.3812, \
  "out" &= o \/ Z = 22.1386. $

Directly, $sum_ell e^(s_ell) v_ell \/ sum_ell e^(s_ell) = (10 e + 20 e^3 + 30 e^2 + 40) \/ (e + e^3 + e^2 + 1) =
22.1386$ (to the digits shown; we checked both computations in Python). The interleaved split of the keys between
SIMD-groups changes nothing.

#check[
  With a threadgroup of 256 threads and $L = 5$, which SIMD-groups see a key, and what are $m$, $z$ and `acc` for
  the others when they reach line 54? _Answer:_ SIMD-groups 0–4 see one key each; SIMD-groups 5–7 never enter the
  loop and park $(-infinity, 0, 0)$, which `rescale` turns into weight 0 at line 65. The test suite runs
  $L = 1$, where seven of the eight SIMD-groups are empty.
]

== Launching version 1

The Python wrapper (@lst:ch3-v1-wrapper) is v0's, with a different kernel: one threadgroup of `threadgroup`
threads per $(b, h)$ pair, one output.

#block(breakable: false)[#code-listing("src/metal_attention/ops/attention.py", lines: "104–110")[
#numbered(104)[
```python
    if variant == "online":
        (out,) = _online(
            inputs=[q, k, v, Hq, L, scale], template=tmpl,
            grid=(B * Hq * threadgroup, 1, 1), threadgroup=(threadgroup, 1, 1),
            output_shapes=[(B, Hq, D)], output_dtypes=[q.dtype],
        )
        return out.reshape(q_shape)
```]
] <lst:ch3-v1-wrapper>]

== Results: version 0 to version 1 <sec:ch3-v1-results>

@tab:ch3-v1-results compares v0 and v1 at the two longest context lengths. Recall the two timing modes of
Chapter 0: *single* is one call per `mx.eval` (it includes the fixed CPU–GPU round trip), *batched* is eight
independent calls per `eval`, timed per call. Effective bandwidth is, as in Chapter 2, the *compulsory* KV bytes —
K and V read once — divided by the median time.

#figure(
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.header([*shape*], [$L$], [*v0 batched*], [*v1 batched*], [*v0 single*], [*v1 single*]),
    [Llama-3.2-1B], [16384], [18.6], [64.9], [7.3], [32.2],
    [], [32768], [18.3], [*68.2*], [7.3], [38.3],
    [Qwen2.5-1.5B], [16384], [25.7], [39.7], [3.7], [15.7],
    [], [32768], [26.0], [*42.7*], [3.8], [19.0],
    [Llama-3-8B], [16384], [31.4], [64.0], [13.2], [34.7],
    [], [32768], [19.2], [*35.1*], [13.0], [38.2],
  ),
  caption: [Effective bandwidth in GB/s (compulsory KV bytes / median time), fp16, $B = 1$, from
    `results/decode_flash.json`. For scale: the measured read roof is 83.6 GB/s.],
) <tab:ch3-v1-results>

The single pass pays off everywhere. In batched mode at $L = 32768$, Llama-3.2-1B goes from 18.3 to 68.2 GB/s
(3672.9 µs to 983.3 µs per call, $3.7 times$ faster) and reaches $68.2 \/ 83.6 = 82%$ of the roof. But the table
also shows what v1 does *not* fix:

- *Qwen2.5-1.5B lags*: 42.7 GB/s at $L = 32768$, about half the roof, even batched. It is the shape with the fewest
  threadgroups: $B dot H_q = 12$.
- *Single calls are slow*: no shape reaches half the roof in single mode (at most 38.3 GB/s). At $L = 32768$ a
  single call takes 1750.8 µs (Llama-3.2-1B) and 1765.7 µs (Qwen), versus 983.3 µs and 785.2 µs per call when
  eight calls are queued together — gaps of 768 µs and 981 µs per call, far too large to be the fixed per-`eval`
  overhead (the argument of Chapter 2's Hypothesis B). Something lets eight queued calls run faster per call than
  one call alone.
- *Llama-3-8B at $L = 32768$, batched* (35.1 GB/s) is below its own $L = 16384$ value (64.0) and even below its
  single-mode value (38.2). v0 showed the same batched-only drop at this one point in Chapter 2. Single mode scales
  normally (1931.3 µs to 3516.0 µs for twice the keys). We report it and, as in Chapter 2, do not claim a cause.

The first two observations point at the same thing — too little parallelism — and the next section makes that
precise.

= Why split-K <sec:ch3-why-split>

== Counting threadgroups

v1's grid has one threadgroup per $(b, h)$ pair: $B dot H_q$ threadgroups. In our benchmark $B = 1$, so Qwen gets 12
threadgroups and both Llama shapes get 32. Our M2's GPU has 10 cores (Chapter 0), and a threadgroup runs on a single
core from start to finish — its threads share that core's threadgroup memory, so it cannot be spread over two
cores. With 12 threadgroups, then, at most 12 threadgroups can be resident (a term defined in the next subsection) across the 10 cores, however much room the cores have, and how they
are distributed over the 10 cores is up to the hardware. Making the KV cache longer does not change this: a longer
cache makes each threadgroup's loop longer, not the grid wider. In total the Qwen grid contains $12 dot 8 = 96$
SIMD-groups and the Llama grids $32 dot 8 = 256$.

== Occupancy, more precisely

Chapter 0 used *occupancy* informally, for how full the cores are. We can now be more precise. A SIMD-group is
*resident* on a core when the core has allocated everything it needs to run — its registers, and its
threadgroup's share of threadgroup memory — so the core's scheduler can switch to it at any cycle. *Occupancy* is
the number of SIMD-groups resident on a core at a time (often quoted as a fraction of the most the core allows).
It is limited from two sides:

- *Capacity*: each core has a fixed register file, a fixed amount of threadgroup memory, and a cap on resident
  threads. A kernel that uses many registers per thread, or much threadgroup memory per threadgroup, fits fewer
  SIMD-groups per core. We have not measured the M2's limits and do not quote any.
- *Supply*: a core can only host SIMD-groups that the grid provides. If the grid has fewer threadgroups than the
  cores could hold, occupancy is low no matter how frugal the kernel is.

v1 at $B = 1$ is limited by supply: 96 or 256 SIMD-groups spread over 10 cores, whatever the cores could hold.

Why does occupancy matter for a memory-bound kernel? Because of Little's law (Chapter 0): to sustain bandwidth
$beta$ against memory latency $t$, there must be $beta dot t$ bytes of requests in flight. Chapter 0's illustrative
example — with an *assumed* latency of 500 ns, not a measurement — needed $83.6 "GB/s" times 500 "ns" = #[41,800]$
bytes in flight. Now look at a v1 SIMD-group. In one iteration it issues its K row load, but it cannot compute the
score until that load returns, cannot compute the exponentials until `simd_sum` finishes, and cannot finish the
accumulator update until the V row arrives. Unless the compiler or hardware overlaps successive iterations, a
SIMD-group has at most one or two rows (256–512 bytes for $D = 128$) in flight at a time, and *none* while it
computes. Under the illustrative assumption, even if each of Qwen's 96 SIMD-groups always had one 256-byte row in
flight, that is $96 dot 256 = #[24,576]$ bytes, $59%$ of the #[41,800] needed. The GPU's answer to a SIMD-group
that is busy computing or waiting is to run *another* resident SIMD-group (latency hiding, Chapter 0) — but with
few SIMD-groups per core there is often nothing else to run.

This estimate is a toy, and we should not lean on it: the 500 ns is invented, and Llama-3-8B, whose 256
SIMD-groups read 256-byte rows ($256 dot 256 = #[65,536]$ bytes), would pass the same test and is still far from
the roof in single mode (38.2 GB/s). What is measured is the
symptom: a single call leaves bandwidth on the table that eight queued calls recover (@tab:ch3-v1-results). The
remedy follows either way: give the GPU more independent SIMD-groups per decode step.

== The idea: split the key axis

How can one $(b, h)$ pair — a single output vector — occupy many threadgroups? Through the merge rule. The output
for head $h$ is a reduction over the $L$ keys, and @sec:ch3-merge showed that partial states over
*disjoint* key sets combine exactly. So:

+ cut the key sequence into $S$ contiguous *chunks* (or *splits*);
+ give each $(b, h, "split")$ triple its own threadgroup, which runs v1's loop over its chunk only and writes its
  *unnormalized* partial state $(m, z, "acc")$ to a scratch buffer in device memory;
+ run a second, small kernel that merges the $S$ partial states of each $(b, h)$ and divides by $Z$.

The grid now has $B dot H_q dot S$ threadgroups: with $S = 11$, Qwen's 12 become 132. This is called *split-K*: in
matrix multiplication, "K" conventionally names the dimension that is summed over, and splitting that dimension
across workers (then adding up their partial sums) is the classic way to get parallelism when the output is too
small to keep a GPU busy. (Here the summed dimension happens to be the *keys*, so the name is doubly apt.) Applied to
decode attention, with the online-softmax merge in place of a plain sum, the technique is known as *flash decoding*
(see Further reading).

#key-idea[
  When the output is too small to occupy the GPU, parallelize the *reduction*: split it into independent chunks,
  reduce each chunk in its own threadgroup, and combine the partial results in a second step. This is only possible
  because the partial results have an associative merge — which is exactly what the online-softmax state
  $(m, z, "acc")$ provides.
]

The price is a second kernel launch and a little extra memory traffic. Per $(b, h)$ the scratch holds $S$ states
of $D + 2$ floats, so for Qwen with $S = 11$: $12 dot 11 dot (128 + 2) dot 4 = #[68,640]$ bytes, written once and
read once — about 0.4% of the #[33,554,432] bytes of K and V at $L = 32768$. On paper, split-K is all upside.

= Version 2: split-K + merge kernel <sec:ch3-v2>

== Which keys does a threadgroup get?

Version 2 uses a 2-D grid of threadgroups: $B dot H_q$ along $x$, as before, and $S$ along $y$. A threadgroup reads
its split index from `threadgroup_position_in_grid.y` and the number of splits from `threadgroups_per_grid.y`. With

$ "chunk" = ceil(L / S), $

split $j$ covers keys $[j dot "chunk", min(L, (j + 1) dot "chunk"))$. *Example:* $L = 10$, $S = 3$ gives
$"chunk" = ceil(10\/3) = 4$ and the splits $[0, 4)$, $[4, 8)$, $[8, 10)$ — the last chunk is shorter. Rounding up
can also leave *empty* splits at the end, so the wrapper recomputes $S = ceil(L \/ "chunk")$ before launching.
*Example (from the test suite):* $L = 100$ with 64 splits requested gives $"chunk" = ceil(100\/64) = 2$, and then
$S = ceil(100\/2) = 50$: 50 threadgroups per head, not 64, because splits 50–63 would start at key $100 >= L$.

@lst:ch3-v2 shows what changes relative to v1. Lines 33–38 compute the query slice and the empty state
exactly as v1's lines 30–38 do, and lines 41–51 are the same as v1's lines 41–51; both are omitted.

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_split.metal", lines: "18–31, 40")[
#numbered(18)[
```cpp
// @@body
constexpr int E = D / 32;
uint n_splits = threadgroups_per_grid.y;
uint bh = threadgroup_position_in_grid.x;
uint split = threadgroup_position_in_grid.y;
uint b = bh / uint(Hq), h = bh % uint(Hq);
uint kvh = h / uint(GROUP);
uint Hkv = uint(Hq) / uint(GROUP);
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint n_sg = simdgroups_per_threadgroup;

uint l_begin = split * uint(chunk);
uint l_end = metal::min(uint(L), l_begin + uint(chunk));
```]
#v(1pt)
#numbered(40)[
```cpp
for (uint l = l_begin + sg; l < l_end; l += n_sg) {
```]
] <lst:ch3-v2>]

*Lines 20–22*: the split index and count come from the $y$ dimension of the grid. *Lines 30–31*: this
threadgroup's key range. *Line 40*: the SIMD-group stride now runs over the chunk, starting at `l_begin`. Within the
chunk everything is v1: SIMD-group $g$ takes keys $ell_"begin" + g, ell_"begin" + g + 8, dots$.

The end of the kernel (@lst:ch3-v2-end) merges the SIMD-groups exactly as v1 does, but stops before the
division.

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_split.metal", lines: "53–73")[
#numbered(53)[#show raw.where(block: true): set text(size: 7pt)
```cpp
// Merge the SIMD-groups of this threadgroup (as in version 1), but write the
// result UNNORMALIZED, with its own max, for the cross-split merge.
threadgroup float tg_m[32], tg_z[32], tg_acc[32 * D];
if (lane == 0) { tg_m[sg] = m; tg_z[sg] = z; }
for (int e = 0; e < E; ++e) tg_acc[sg * D + lane * E + e] = acc[e];
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0) {
    float M = -INFINITY;
    for (uint g = 0; g < n_sg; ++g) M = metal::max(M, tg_m[g]);
    float Z = 0.0f, o[E];
    for (int e = 0; e < E; ++e) o[e] = 0.0f;
    for (uint g = 0; g < n_sg; ++g) {
        float w = rescale(tg_m[g], M);
        Z += tg_z[g] * w;
        for (int e = 0; e < E; ++e) o[e] += tg_acc[g * D + lane * E + e] * w;
    }
    uint p_idx = bh * n_splits + split;
    if (lane == 0) { part_m[p_idx] = M; part_z[p_idx] = Z; }
    for (int e = 0; e < E; ++e) part_acc[p_idx * D + lane * E + e] = o[e];
}
```]
] <lst:ch3-v2-end>]

*Lines 70–72* are the only new lines: instead of `o[e] / Z`, the threadgroup writes $M$, $Z$ and the unnormalized
vector $o$ — a partial state in exactly the sense of @sec:ch3-merge — to `part_m`, `part_z` and `part_acc` at
index $"p_idx" = "bh" dot S + "split"$. The partials of one head therefore occupy the $S$ consecutive entries starting at index
$"bh" dot S$. They are stored as `float32` even when the inputs are fp16: they are intermediate sums, and rounding
them to half precision would throw away accuracy for no measurable saving (they are about 0.4% of the traffic).

@fig:ch3-v2-layout shows the whole arrangement for Qwen at $L = 32768$ ($S = 11$, chunk 2979).

#figure(
  kind: image,
  placement: auto,
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let small(s, body) = text(size: s, font: sans-font, body)
    let w = 0.42
    let h = 0.25
    let x0 = 1.3
    let top = 4.6
    let hl = 7
    // grid of partial-kernel threadgroups: rows bh, columns split
    content((x0 + 5.5 * w, top + 0.75), small(6.2pt)[partial kernel: $12 times 11 = 132$ threadgroups])
    content((x0 + 5.5 * w, top + 0.42), small(5.6pt, text(fill: ink-2)[split $j$ (grid $y$) $arrow.r$]))
    for j in range(11) {
      content((x0 + j * w + w / 2, top + 0.15), small(4.8pt, text(fill: ink-2, str(j))))
    }
    for r in range(12) {
      let y = top - (r + 1) * h
      for j in range(11) {
        rect((x0 + j * w, y), (x0 + (j + 1) * w, y + h),
          fill: if r == hl { accent-soft } else { rgb("#f7f7f5") }, stroke: 0.3pt + rule-c)
      }
      if r == 0 or r == hl or r == 11 {
        content((x0 - 0.1, y + h / 2), small(5.4pt)[bh $= #r$], anchor: "east")
      }
    }
    content((x0 - 1.05, top - 6 * h), small(5.6pt, text(fill: ink-2)[$arrow.b$ bh (grid $x$)]), anchor: "east")
    let yb = top - 12 * h - 0.2
    content((x0 + 5.5 * w, yb - 0.05), box(width: 5.2cm, { set par(justify: false); align(center,
      small(5.6pt)[threadgroup (bh, $j$) runs the online softmax over keys $[2979 j, 2979 (j + 1))$ of head bh,
      clipped to $L$]) }), anchor: "north")
    // scratch buffers
    let sx = 7.6
    let sw = 0.5
    let sy = 3.5
    content((sx + 6 * sw, sy + 1.2), small(6.2pt)[scratch `part_m`, `part_z`, `part_acc` (float32)])
    content((sx + 6 * sw, sy + 0.87), small(5.6pt, text(fill: ink-2)[entry $"p_idx" = "bh" dot 11 + j$; one block of 11 entries per bh]))
    content((sx + hl * sw + sw / 2, sy + 0.5), small(5.4pt, text(fill: accent)[entries 77–87]))
    for b in range(12) {
      rect((sx + b * sw, sy), (sx + (b + 1) * sw, sy + 0.32),
        fill: if b == hl { accent-soft } else { rgb("#f7f7f5") }, stroke: 0.4pt + ink-2)
      content((sx + b * sw + sw / 2, sy + 0.16), small(4.6pt, str(b)))
    }
    // arrow: row hl of the grid -> block hl
    let ry = top - (hl + 0.5) * h
    line((x0 + 11 * w + 0.08, ry), (sx + hl * sw + 0.12, sy - 0.03),
      stroke: 0.7pt + accent, mark: (end: ">", size: 0.12))
    content((x0 + 11 * w + 0.2, ry - 0.12), small(5.4pt, text(fill: accent)[each writes \ $(M, Z, bold(o))$]), anchor: "north-west")
    // merge kernel
    let my1 = sy - 0.75
    let my0 = my1 - 1.15
    line((sx + (hl + 1) * sw - 0.12, sy - 0.03), (sx + (hl + 1) * sw - 0.12, my1),
      stroke: 0.7pt + ink-2, mark: (end: ">", size: 0.12))
    rect((sx + 0.2, my0), (sx + 12 * sw - 0.2, my1), fill: rgb("#f7f7f5"), stroke: 0.6pt + ink-2, radius: 2pt)
    content((sx + 6 * sw, (my0 + my1) / 2), box(width: 5.4cm, { set par(justify: false); align(center,
      small(5.8pt)[*merge kernel*: one 32-thread threadgroup per bh (12 in all). Threadgroup 7 reads entries 77–87,
      combines them with @eq:ch3-nway, divides by $Z$ and writes `out[7]`]) }))
  }),
  caption: [Version 2 on the Qwen shape at $L = 32768$: $B dot H_q = 12$ heads, $S = 11$ splits of 2979 keys. Each
    of the 132 partial-kernel threadgroups writes one partial state to the scratch buffers at index
    $"bh" dot S + j$, so a head's partials are contiguous; a second kernel with one threadgroup per head merges
    them. Highlighted: head bh $= 7$.],
) <fig:ch3-v2-layout>

== The merge kernel

@lst:ch3-merge is the second kernel, `decode_merge.metal`. It is tiny.

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_merge.metal", lines: "17–32")[
#numbered(17)[#show raw.where(block: true): set text(size: 7pt)
```cpp
// @@body
constexpr int E = D / 32;
uint bh = threadgroup_position_in_grid.x;
uint lane = thread_index_in_simdgroup;
uint S = uint(n_splits);

float M = -INFINITY;
for (uint j = 0; j < S; ++j) M = metal::max(M, part_m[bh * S + j]);
float Z = 0.0f, o[E];
for (int e = 0; e < E; ++e) o[e] = 0.0f;
for (uint j = 0; j < S; ++j) {
    float w = rescale(part_m[bh * S + j], M);
    Z += part_z[bh * S + j] * w;
    for (int e = 0; e < E; ++e) o[e] += part_acc[(bh * S + j) * D + lane * E + e] * w;
}
for (int e = 0; e < E; ++e) out[bh * D + lane * E + e] = static_cast<T>(o[e] / Z);
```]
] <lst:ch3-merge>]

One SIMD-group handles one $(b, h)$ (the wrapper launches threadgroups of 32 threads, one per head), and lane $i$
again owns output elements $[i E, i E + E)$. *Line 24* finds the largest partial maximum $M$; *lines 27–31* weight
each split by $e^(m_j - M)$ and accumulate; *line 32* divides and converts to the output type. A split with no keys
would carry $m = -infinity$ and get weight 0 — but the wrapper never launches one. Every lane reads all $S$ values of
`part_m` and `part_z` (the same addresses, a broadcast) and its own $E$ entries of each `part_acc` row
(coalesced across lanes).

== Choosing the number of splits

How large should $S$ be? Too small and the GPU idles as in v1; too large and each chunk is so short that the fixed
costs (setting up the state, the in-threadgroup merge, writing the partial, and the merge kernel's loop over $S$)
dominate. @lst:ch3-choose is the wrapper's heuristic, and the launch code shared by all split-K versions.

#code-listing("src/metal_attention/ops/attention.py", lines: "70–80, 112–113, 133–147")[
#numbered(70)[#show raw.where(block: true): set text(size: 7pt)
```python
def choose_splits(L: int, n_heads: int, min_chunk: int = 256, target_threadgroups: int = 128) -> int:
    """How many chunks to cut the key sequence into.

    Enough threadgroups in total to fill the GPU (``target_threadgroups``
    across ``n_heads`` head-units), but never chunks shorter than
    ``min_chunk`` keys: tiny chunks make the merge cost dominate.
    Defaults chosen by a sweep (Ch. 3): min_chunk in {32..256} x target in
    {128, 256, 512}; (256, 128) had the best geometric-mean bandwidth.
    """
    want = max(1, -(-target_threadgroups // n_heads))
    return max(1, min(want, -(-L // min_chunk)))
```]
#v(1pt)
#numbered(112)[#show raw.where(block: true): set text(size: 7pt)
```python
    if variant == "split":
        units, kern = B * Hq, _split
```]
#v(1pt)
#numbered(133)[#show raw.where(block: true): set text(size: 7pt)
```python
    S = n_splits or choose_splits(L, units)
    chunk = -(-L // S)
    S = -(-L // chunk)  # drop splits that would be empty
    part_m, part_z, part_acc = kern(
        inputs=[q, k, v, Hq, L, chunk, scale], template=tmpl,
        grid=(units * threadgroup, S, 1), threadgroup=(threadgroup, 1, 1),
        output_shapes=[(B * Hq, S), (B * Hq, S), (B * Hq, S, D)],
        output_dtypes=[mx.float32] * 3,
    )
    (out,) = _merge(
        inputs=[part_m, part_z, part_acc, S], template=[("T", q.dtype), ("D", D)],
        grid=(B * Hq * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(B * Hq, D)], output_dtypes=[q.dtype],
    )
    return out.reshape(q_shape)
```]
] <lst:ch3-choose>

`choose_splits` (lines 70–80) aims for `target_threadgroups` threadgroups in total, spread over `n_heads` *head
units* — the number of threadgroups the grid would have with $S = 1$ — but never cuts chunks shorter than
`min_chunk` keys. (Line 79 uses Python's `-(-a // b)` idiom for $ceil(a\/b)$ on integers.) In formula form,

$ S = max(1, min(ceil(T \/ n), ceil(L \/ c_"min"))), quad T = 128, c_"min" = 256. $

For v2 the head units are $B dot H_q$ (lines 112–113).
*Worked examples.* Qwen at $L = 32768$: $n = 12$, $ceil(128\/12) = 11$, $ceil(32768\/256) = 128$, so $S = 11$,
$"chunk" = ceil(32768\/11) = 2979$, and the grid has $12 dot 11 = 132$ threadgroups. The Llama shapes: $n = 32$,
$S = ceil(128\/32) = 4$, 128 threadgroups. At $L = 1024$ the chunk floor caps every shape at
$S = ceil(1024\/256) = 4$. The defaults $(c_"min", T) = (256, 128)$ came from a sweep reported later in the chapter (bug #13).

Lines 133–147 are the launch: the partial kernel on a grid of `units * threadgroup` threads by `S`, three
`float32` scratch outputs, then the merge kernel on `B * Hq` threadgroups of 32 threads. MLX records both kernels
in its lazy graph and runs them back to back; the merge kernel's inputs are the partial kernel's outputs, so it
cannot start before they are written.

== Results: the surprise <sec:ch3-v2-results>

#figure(
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.header([*shape*], [$S$ (threadgroups)], [*v1 batched*], [*v2 batched*], [*v1 single*], [*v2 single*]),
    [Llama-3.2-1B], [4 (128)], [68.2], [*59.7*], [38.3], [42.5],
    [Qwen2.5-1.5B], [11 (132)], [42.7], [*30.5*], [19.0], [24.0],
    [Llama-3-8B], [4 (128)], [35.1], [44.1], [38.2], [47.5],
  ),
  caption: [Version 1 versus version 2 at $L = 32768$, GB/s, from `results/decode_flash.json`. $S$ is the split
    count `choose_splits` picks; the number of threadgroups is $H_q dot S$.],
) <tab:ch3-v2-results>

Split-K did what it promised in *single* mode: every shape got faster (Qwen 19.0 to 24.0 GB/s). But in *batched*
mode — the mode in which v1 was best — v2 is *slower* for two of the three shapes: Llama-3.2-1B drops from 68.2 to
59.7 GB/s and Qwen from 42.7 to 30.5 GB/s. (Llama-3-8B's batched gain is measured against v1's anomalous point.)
The pattern is not a fluke of one context length: at $L = 8192$, batched, v2 is slower than v1 for all three shapes
(56.3 vs 58.0, 32.4 vs 37.2, 53.8 vs 61.0 GB/s), while in single mode it is faster for all three (28.1 vs 24.0,
17.0 vs 11.9, 35.0 vs 29.9 GB/s). And even v2's best single-mode number, 47.5 GB/s, is barely more than half the
roof.

So more parallelism helped a little where parallelism was scarce, and *hurt* where eight queued calls already
supplied it. Something about split-K costs more than it should. What?

= Diagnosing version 2 <sec:ch3-diagnosing-v2>

This section is a small detective story told in two entries of the lab notebook (`PROGRESS.md`, bugs #10 and
#11). The evidence comes from a diagnostic benchmark, `bench/decode_experiments.py`, which fixes Qwen2.5-1.5B's
shape — $H_q = 12$, $H_"kv" = 2$, $D = 128$, $L = 32768$, fp16, so #[33,554,432] bytes of K and V — and varies one
thing at a time. All its timings use the batched mode (eight calls per `eval`) and the hot-GPU protocol of
Chapter 2.

== Suspect 1: the merge kernel (bug \#10)

The obvious suspect is the new kernel. The merge kernel launches only 12 threadgroups of 32 threads, each looping
serially over $S$ splits — a textbook latency-bound kernel (Chapter 1). Perhaps it is simply slow. Rather than
optimize it on a hunch, the experiment *times the two kernels separately*, calling each one on its own with the
same inputs the wrapper would give it.

#figure(
  _tbl(
    (auto, auto, auto, auto),
    align: (right, right, right, right),
    table.header([$S$], [*partial kernel (µs)*], [*merge kernel (µs)*], [*merge share*]),
    [2], [724.1], [30.3], [4.0%],
    [8], [952.2], [32.0], [3.3%],
    [32], [2240.2], [35.4], [1.6%],
    [128], [2181.4], [40.0], [1.8%],
  ),
  caption: [Version 2's two kernels timed separately (Qwen shape, $L = 32768$; `kernel_split` in
    `results/decode_experiments.json`). Merge share = merge / (partial + merge).],
) <tab:ch3-kernel-split>

@tab:ch3-kernel-split rejects the hypothesis. The merge kernel takes 30–40 µs at any split count, a few percent of
the total. The *partial* kernel is where the time goes, and it gets *three times slower* — 724.1 µs at $S = 2$,
2240.2 µs at $S = 32$ — while doing exactly the same arithmetic on exactly the same keys, merely cut into more
pieces. Whatever is wrong, it is in the partial kernel, and it grows with $S$.

#key-idea[
  *Time the pieces before optimizing one.* A plausible story ("the merge is latency-bound") is not evidence. One
  measurement showed that a perfect merge kernel would have saved at most 30–40 µs out of 750–2300.
]

== The splits sweep

The second experiment sweeps $S$ from 1 to 128 for the whole operation (both kernels), shown in @fig:ch3-splits.
For now look only at the v2 curve; the other two are versions we have not met yet.

#figure(
  image("../../results/plots/m3_splits_sweep.svg", width: 82%),
  caption: [Compulsory bandwidth (#[33,554,432] B / median time per call) versus the number of splits, Qwen2.5-1.5B
    shape at $L = 32768$, batched (`splits_sweep` in `results/decode_experiments.json`). Version 2 (blue) gets
    *slower* as the key sequence is cut into more pieces. Version 3 (orange) and version 6 (green) are
    discussed in @sec:ch3-v3 and in the register-cliff section that follows it.],
) <fig:ch3-splits>

#align(center, _tbl(
  (auto,) * 9,
  align: right,
  table.header([$S$], [1], [2], [4], [8], [16], [32], [64], [128]),
  [µs], [798.1], [743.0], [785.5], [940.0], [1339.4], [2173.6], [2238.5], [2189.1],
  [GB/s], [42.0], [45.2], [42.7], [35.7], [25.1], [15.4], [15.0], [15.3],
))

From $S = 1$ to $S = 4$ the curve is flat at 42–45 GB/s, about where v1 was (42.7 GB/s in the main benchmark;
with $S = 1$, v2 *is* v1 plus a trivial merge). Then it falls: 35.7 GB/s at $S = 8$, 25.1 at 16, and a floor of
about 15 GB/s from $S = 32$ on — three times slower than with two splits. The $S = 11$ that `choose_splits` picks
sits between the 8 and 16 points, and indeed the main benchmark measured 30.5 GB/s for it. More parallelism made
things monotonically worse. Why would that be?

== Counting the bytes really moved (bug \#11)

Go back to how v2 assigns work. Qwen has $G = H_q \/ H_"kv" = 6$: six query heads share each KV head. v2 gives
every *query* head its own threadgroups, and each of those reads its KV head's rows. So every row of K and V is
*requested* six times — once by each of the six query heads' threadgroups for that chunk. (Chapter 2 noted the same
redundancy in v0 as its "fifth inefficiency"; v1 inherited it.) The bytes requested per call are

$ 6 times #[33,554,432] "B" = #[201,326,592] "B" approx 201.3 "MB". $

Suppose every one of those requests went to DRAM. Then the bandwidth the memory system would have to deliver is

$ S = 128: quad (201.3 "MB") / (2189.1 "µs") approx 92.0 "GB/s", quad quad
  S = 2: quad (201.3 "MB") / (743.0 "µs") approx 271 "GB/s". $

The second number is impossible: it is more than three times the 83.6 GB/s roof. So at $S = 2$ most of the
repeated requests *cannot* have gone to DRAM; they must have been served from an on-chip cache. Taking the roof as
a ceiling, DRAM can have delivered at most $83.6 "GB/s" times 743.0 "µs" approx 62.1$ MB in that time — less than a
third of the 201.3 MB requested. The first number is about 10% above the 83.6 GB/s roof
($92.0 \/ 83.6 approx 1.10$), and above every individual round Chapter 0 measured (82.6–87.6 GB/s), so even at
$S = 128$ a few of the repeated requests must still hit in cache. But it is close: at $S = 128$ the kernel is
*moving several times the compulsory bytes, at about the speed DRAM can deliver*.
That is bug #11: v2 is not slow because it is badly parallelized; at many splits it is moving roughly six times the
compulsory bytes, at full speed.

Why would the cache help at two splits and not at 128? Here we must separate measurement from interpretation.
What is *measured* is the time; the cache behaviour is *inferred* from the byte arithmetic — we have no cache
counters. The interpretation in the lab notebook is this:

- Reuse *within* a threadgroup is under the program's control: if one threadgroup reads a row twice, the second read
  is close in time to the first and has a good chance of hitting in cache. (v1 never needs it: each threadgroup
  reads each row once.)
- Reuse *across* threadgroups is not. Six sibling threadgroups (same KV head, same chunk) hit in cache only if one of
  them fetches a row and the others ask for it before it is evicted. Whether that happens depends on *when* the
  hardware runs each threadgroup, which the program does not control.
- With $S = 2$ the grid has only $12 dot 2 = 24$ threadgroups. They can plausibly all be running at once, starting
  together and sweeping their 16384-key chunks at similar speeds, so the six siblings request each row at about
  the same time and most of the six requests can be cache hits.
- With $S >= 32$ the grid has 384 or more threadgroups, each with a chunk of at most 1024 keys. Unless a core can hold dozens of threadgroups at once (we have
  not measured how many it can), they run in waves; which ones run together is the hardware's choice, and siblings
  no longer need to be running at the same time. Each one then pays for its own trip to DRAM.

The data fit this story, and nothing we measured contradicts it, but we have not observed the GPU's scheduling or
its cache directly; treat it as the best current explanation. It is also consistent with the batched-mode
surprise of @tab:ch3-v2-results: plausibly, eight queued calls of v1 already supplied enough parallelism while
v1's few, long threadgroups kept sibling heads in step, so v2's extra threadgroups added little and broke the
accidental sharing.

#key-idea[
  *Compute the bytes your kernel really requests*, not just the bytes the problem needs. "Compulsory bandwidth"
  (problem bytes / time) can look low for a kernel that is actually saturating DRAM with redundant traffic. And
  never rely on reuse across threadgroups: it depends on scheduling luck. If data is shared, share it *inside* one
  threadgroup, where the program guarantees it.
]

#check[
  Llama-3-8B has $G = 4$ and #[134,217,728] bytes of K and V at $L = 32768$ ($8 dot 32768 dot 128 dot 2 dot
  2$). If v2 moved all four requests of every row from DRAM at the 83.6 GB/s roof, what is the shortest time a call
  could take, and what compulsory bandwidth would that show? _Answer:_ $4 dot #[134,217,728] "B" thin\/thin 83.6 "GB/s"
  approx 6422$ µs, i.e. a compulsory $83.6 \/ 4 = 20.9$ GB/s. The measured v2 batched time, 3040.2 µs (44.1 GB/s),
  is less than half of that, so at $S = 4$ a large part of the sharing still happened in cache.
]

= Version 3: share K/V across the GQA group <sec:ch3-v3>

The diagnosis dictates the fix. Instead of six threadgroups that each read a row and hope to share it through the
cache, use *one* threadgroup per (batch, KV head, split) that reads each K and V row *once* into registers and
uses it for all $G$ query heads. DRAM traffic drops to the compulsory $2 dot H_"kv" dot L dot D dot 2$ bytes by
construction. The kernel finally attains the arithmetic intensity Chapter 2 computed for decode, proportional to
$H_q \/ H_"kv"$,
and each loaded element now feeds $G$ dot products instead of one.

The kernel is `decode_split_gqa.metal`. At commit `a0b60be` it already contains a parameter we will need in the next
section: `HPT`, the number of query heads whose state each thread holds (the code's comments say "heads per threadgroup", which is the same thing in versions 3 and 4 but not in version 5). Here $G$ is the template parameter `GROUP`. *Version 3 is the case
$"HPT" = G$*: one threadgroup serves all $G$ heads of its KV head, so the number of head chunks
$"NCH" = ceil(G \/ "HPT")$ is 1. Read the listings with that case in mind.

== Setup: one threadgroup per KV head and split

#code-listing("src/metal_attention/kernels/decode_split_gqa.metal", lines: "31–60")[
#numbered(31)[#show raw.where(block: true): set text(size: 7pt)
```cpp
// @@body
constexpr int E = D / 32;
uint n_splits = threadgroups_per_grid.y;
constexpr uint NCH = (GROUP + HPT - 1) / HPT;  // head chunks per KV head
uint bkv = threadgroup_position_in_grid.x / NCH;   // b * Hkv + kvh
uint hc = threadgroup_position_in_grid.x % NCH;    // which chunk of heads
uint split = threadgroup_position_in_grid.y;
uint Hkv = uint(Hq) / uint(GROUP);
uint b = bkv / Hkv, kvh = bkv % Hkv;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint n_sg = simdgroups_per_threadgroup;

uint l_begin = split * uint(chunk);
uint l_end = metal::min(uint(L), l_begin + uint(chunk));

// This threadgroup serves query heads h0 .. h0 + n_h - 1 (all share KV head kvh).
uint h0 = kvh * uint(GROUP) + hc * HPT;
int n_h = metal::min(int(HPT), int(GROUP) - int(hc * HPT));
float qv[HPT][E];
for (int g = 0; g < HPT; ++g)
    for (int e = 0; e < E; ++e)
        qv[g][e] = g < n_h ? float(q[(b * uint(Hq) + h0 + g) * D + lane * E + e]) * scale : 0.0f;

float m[HPT], z[HPT], acc[HPT][E];
for (int g = 0; g < HPT; ++g) {
    m[g] = -INFINITY; z[g] = 0.0f;
    for (int e = 0; e < E; ++e) acc[g][e] = 0.0f;
}

```]
] <lst:ch3-v3-setup>

*Lines 33–39*: the grid's $x$ dimension now counts $B dot H_"kv" dot "NCH"$ threadgroups — for v3,
$B dot H_"kv"$ — and `bkv` $= b dot H_"kv" + "kvh"$ identifies the KV head. For Qwen that is just 2 threadgroups
per split. *Lines 48–53*: the threadgroup serves query heads $h_0, dots, h_0 + n_h - 1$; with one chunk,
$h_0 = "kvh" dot G$ and $n_h = G$ — exactly the query heads that map to KV head `kvh` under Chapter 2's
index map $"kvh" = floor(h \/ G)$. Each lane loads its $E$-element slice of *every* one of these heads' query
vectors into a 2-D register array `qv[HPT][E]`. (The `g < n_h ? ... : 0.0f` guard matters only when the last chunk
of heads is incomplete, which cannot happen in v3.) *Lines 55–59*: one online-softmax state per head: `m[HPT]`,
`z[HPT]`, `acc[HPT][E]`.

== The loop: load once, update $G$ states

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_split_gqa.metal", lines: "61–82")[
#numbered(61)[#show raw.where(block: true): set text(size: 7pt)
```cpp
uint kv_base = bkv * uint(L) * D + lane * E;
for (uint l = l_begin + sg; l < l_end; l += n_sg) {
    uint off = kv_base + l * D;
    float kk[E], vv[E];
    for (int e = 0; e < E; ++e) { kk[e] = float(k[off + e]); vv[e] = float(v[off + e]); }
    // Always process all HPT heads, with a loop bound known at COMPILE time.
    // In an uneven last chunk the missing heads have q = 0 and are simply never
    // written out. A loop bounded by the runtime n_h (or one that breaks at
    // n_h) is not fully unrolled; the per-head arrays are then indexed
    // dynamically, leave registers, and the kernel slows ~2-3x (Ch. 3, bug #14).
    for (int g = 0; g < int(HPT); ++g) {
        float part = 0.0f;
        for (int e = 0; e < E; ++e) part += qv[g][e] * kk[e];
        float s = simd_sum(part);
        float m_new = metal::max(m[g], s);
        float c = rescale(m[g], m_new);
        float p = metal::exp(s - m_new);
        z[g] = z[g] * c + p;
        for (int e = 0; e < E; ++e) acc[g][e] = acc[g][e] * c + p * vv[e];
        m[g] = m_new;
    }
}
```]
] <lst:ch3-v3-loop>]

*Line 65* is the point of the whole version: each lane loads its $E$ elements of the K row *and* the V row once,
into `kk` and `vv`. *Lines 71–81* then run v1's update once per head, with the head's own query slice and state:
$G$ partial dot products, $G$ `simd_sum`s, $G$ sets of exponentials — all on the same 512 bytes of registers.
The memory traffic per key is that of v1 for *one* head; the arithmetic is $G$ times v1's. Since decode is so
far below the compute roof (Chapter 2), that trade is overwhelmingly favourable.

The comment on lines 66–70 records a lesson told later in the chapter (bug #14): the head loop is bounded by the
compile-time constant `HPT`, never by the runtime `n_h`, so that the compiler unrolls it and every
`qv[g][e]`, `m[g]`, `acc[g][e]` is a fixed register. For v3, where $"HPT" = G = n_h$, the two bounds coincide.

*Worked example: how much state does a thread carry?* Count the `float`s each thread keeps live inside the loop:
`qv` and `acc` hold $"HPT" dot E$ each, `m` and `z` hold HPT each, and `kk`, `vv` hold $E$ each:

$ "HPT" dot (2E + 2) + 2E "floats". $ <eq:ch3-v3-floats>

With $D = 128$ ($E = 4$): Llama-3-8B ($G = 4$) needs $4 dot 10 + 8 = 48$ floats per thread, and Qwen
($G = 6$) needs $6 dot 10 + 8 = 68$, plus loop counters, addresses and temporaries. v1 needed
$1 dot 10 + 8 = 18$ by the same count. Registers are a per-core resource (the "capacity" side of occupancy), so this
number will matter. Keep it in mind.

== Merging the SIMD-groups, one head at a time

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_split_gqa.metal", lines: "84–107")[
#numbered(84)[#show raw.where(block: true): set text(size: 7pt)
```cpp
// Merge SIMD-groups one query head at a time, so the buffer holds only
// n_sg * D floats (<= 8 * 128 * 4 B = 4 KiB) instead of n_sg * HPT * D.
threadgroup float tg_m[MAX_SG], tg_z[MAX_SG], tg_acc[MAX_SG * D];
for (int g = 0; g < int(HPT); ++g) {
    if (lane == 0) { tg_m[sg] = m[g]; tg_z[sg] = z[g]; }
    for (int e = 0; e < E; ++e) tg_acc[sg * D + lane * E + e] = acc[g][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && g < n_h) {
        float M = -INFINITY;
        for (uint j = 0; j < n_sg; ++j) M = metal::max(M, tg_m[j]);
        float Z = 0.0f, o[E];
        for (int e = 0; e < E; ++e) o[e] = 0.0f;
        for (uint j = 0; j < n_sg; ++j) {
            float w = rescale(tg_m[j], M);
            Z += tg_z[j] * w;
            for (int e = 0; e < E; ++e) o[e] += tg_acc[j * D + lane * E + e] * w;
        }
        uint p_idx = (b * uint(Hq) + h0 + g) * n_splits + split;
        if (lane == 0) { part_m[p_idx] = M; part_z[p_idx] = Z; }
        for (int e = 0; e < E; ++e) part_acc[p_idx * D + lane * E + e] = o[e];
    }
    // Don't let the next head overwrite the buffer while SIMD-group 0 reads it.
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
```]
] <lst:ch3-v3-merge>]

The end of the kernel merges the SIMD-groups as v2 does, but now there are HPT states per SIMD-group. Parking all
of them at once would need $n_"sg" dot "HPT" dot D$ floats of threadgroup memory; instead *lines 87–107* loop over
the heads and reuse one buffer of `MAX_SG * D` floats ($8 dot 128 dot 4 = 4096$ bytes; line 29 of the file sets
`MAX_SG = 8`, and the wrapper enforces threadgroups of at most 256 threads). Each head costs two barriers: the one
on line 90 makes the parked state visible to SIMD-group 0; the one on line 106 stops the other SIMD-groups from
overwriting the buffer with the *next* head's state while SIMD-group 0 is still reading this one. *Line 101*
computes the same partial-state index as v2, $(b dot H_q + h) dot S + "split"$, so v3 writes partials in the
layout `decode_merge.metal` already expects, and the merge kernel is reused unchanged.

== Launching version 3

In the wrapper (@lst:ch3-choose, lines 133–147, and lines 114–123 below), the only changes are the template
parameter `HPT` and the number of head units passed to `choose_splits`:

#block(breakable: false)[#code-listing("src/metal_attention/ops/attention.py", lines: "114–123")[
#numbered(114)[#show raw.where(block: true): set text(size: 7pt)
```python
    elif variant in ("split_gqa", "split_gqa_hc"):
        assert threadgroup <= 256, "split_gqa merges at most 8 SIMD-groups"
        if variant == "split_gqa":
            hpt = group                                     # version 3: all heads together
        else:
            nch = -(-group // MAX_HEADS_PER_THREADGROUP)    # version 4: <= 4 heads each
            hpt = -(-group // nch)
        nch = -(-group // hpt)
        units, kern = B * Hkv * nch, _split_gqa
        tmpl = tmpl + [("HPT", hpt)]
```]
] <lst:ch3-v3-wrapper>]

For v3 (`variant == "split_gqa"`), $"HPT" = G$, $"NCH" = 1$, and the head units are $B dot H_"kv"$. With fewer
head units, `choose_splits` picks *more* splits: at $L = 32768$, Qwen ($n = 2$) gets
$S = min(ceil(128\/2), 128) = 64$ and the Llama shapes ($n = 8$) get $S = 16$; both give 128 threadgroups again.
The grid is as wide as v2's, but each threadgroup does $G$ heads' worth of arithmetic on one head's worth of
bytes.

== Results: two shapes fixed, one broken <sec:ch3-v3-results>

#figure(
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.header([*shape* ($G$)], [*v1*], [*v2*], [*v3*], [*SDPA*], [*v3 single*]),
    [Llama-3.2-1B (4)], [68.2], [59.7], [*81.2*], [76.9], [56.9],
    [Qwen2.5-1.5B (6)], [42.7], [30.5], [*27.1*], [68.9], [21.9],
    [Llama-3-8B (4)], [35.1], [44.1], [*86.7*], [81.6], [70.0],
  ),
  caption: [Versions 1–3 and MLX's fused `mx.fast.scaled_dot_product_attention` ("SDPA") at $L = 32768$, batched,
    GB/s, from `results/decode_flash.json`; last column v3 in single mode.],
) <tab:ch3-v3-results>

For the two Llama shapes, version 3 is the breakthrough. Llama-3.2-1B reaches 81.2 GB/s, $81.2 \/ 83.6 = 97%$ of the
measured roof; Llama-3-8B reaches 86.7 GB/s, slightly *above* it ($104%$) — the roof is a median of repeated read
measurements, not a hard wall, and the results section at the end of the chapter returns to what such numbers
mean. Both beat MLX's own fused kernel at this length (76.9 and 81.6 GB/s). The gains are not limited to the
longest cache: for Llama-3-8B, v3 measures 64.7, 75.9 and 83.3 GB/s at $L = 4096$, 8192 and 16384, against v1's
55.1, 61.0 and 64.0. Even in single mode v3 reaches 70.0 GB/s for Llama-3-8B, more than v2's best batched number.

And Qwen? Version 3 makes it *worse*: 27.1 GB/s, below v1 (42.7) and v2 (30.5), at the very shape where sharing
should help most — six heads per KV head instead of four. The splits sweep (@fig:ch3-splits, orange) shows that it
is not a matter of choosing $S$: v3 stays between 22.0 and 27.7 GB/s for every split count from 1 to 128. Each K and
V row is now read once, so the byte count of bug #11 cannot be the explanation. Qwen and Llama-3-8B have the same $D = 128$;
their compiled kernels differ only in the template parameter `GROUP` (= `HPT`) — and with it the per-thread state of the worked example
above, 48 floats for $G = 4$ and 68 for $G = 6$. The next section runs the experiment that isolates
$G$ and finds a cliff.

#check[
  (a) For Qwen at $L = 32768$, how many bytes of K and V does version 3 read from DRAM per call, at least, and
  how many did version 2 *request*? (b) Using the measured v3 time per call, 1236.5 µs, what DRAM bandwidth does
  that minimum imply? Is the memory system the bottleneck? _Answer:_ (a) at least #[33,554,432] B for v3 (each
  row once); v2 requested $6 times$ that, #[201,326,592] B. (b) $#[33,554,432] "B" thin\/thin 1236.5 "µs" approx 27.1$
  GB/s, a third of the roof: v3's problem on this shape is not memory traffic.
]
