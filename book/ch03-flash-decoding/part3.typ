// part3.typ — Chapter 3, third part: the register cliff (v4, v5, bug #14), version 6 (vector loads), results
// (optimization log, bandwidth vs L, % of roof, ratio vs SDPA, auto dispatch), bugs & lessons #10–#15, summary,
// exercises, glossary, further reading, and the appendix with full solutions.
// Every number below comes from results/decode_flash.json (batched rows unless stated; the summary block),
// results/decode_experiments.json (group_cliff, splits_sweep, kernel_split), results/bandwidth.json
// summary.peak_read_gbps (83.6 GB/s), results/ab_summary.json (the A/B aside in sec:fd3-sdpa: v6_vs_sdpa at
// L = 32768, auto_vs_sdpa at L = 1024), or is arithmetic on those numbers shown in the text.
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

// A compact "bug report" block: symptom -> diagnosis -> fix -> lesson (same layout as Chapters 0–2).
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

= The register cliff <sec:fd3-cliff>

Version 3 (#_sec("Version 3")) did exactly what bug \#11 asked for: one threadgroup serves all $G$ query heads
of a KV head, loads each K and V row *once*, and updates $G$ online-softmax states from it. On the two Llama
shapes ($G = 4$) it worked beautifully: at $L = 32768$ it reached 81.2 GB/s on Llama-3.2-1B and 86.7 GB/s on
Llama-3-8B, up from 59.7 and 44.1 GB/s for version 2. On Qwen2.5-1.5B ($G = 6$) it did the opposite. It fell to
27.1 GB/s, slower than version 2 (30.5 GB/s) and far slower than the humble single-kernel version 1 (42.7 GB/s).
The same idea, the same code, a different group size, and the result flips. This section is about finding out
why, and it is the most instructive detective story of the chapter.

== An experiment that isolates the group size <sec:fd3-cliff-exp>

The three model shapes differ in more than $G$: Qwen also has fewer KV heads ($H_"kv" = 2$ instead of 8) and
hence fewer threadgroups, a different $D$ than Llama-3.2-1B, and a smaller cache. To blame $G$ we must vary $G$
*alone*. `bench/decode_experiments.py` does that. It fixes the KV cache at Qwen's KV shape —
$H_"kv" = 2$, $L = 32768$, $D = 128$, fp16, which is $2 dot 2 dot 32768 dot 128 dot 2 = "33,554,432"$ bytes — and
fixes the number of splits at 64, so every run launches the same $2 times 64 = 128$ threadgroups and reads the
same bytes. Only the number of query heads changes: $H_q = 2G$ for $G = 1, 2, dots, 8$. Each point is the median
of 15 batched samples (8 calls per sample) on a hot GPU.

What should we expect? The bytes are fixed, and version 3 reads each row once no matter how many heads share it,
so the time should be roughly *constant* in $G$. More heads only add arithmetic, and decode has arithmetic to
spare: its intensity is $G$ FLOP/byte, far below the M2's ridge (Chapter 2). Said differently, the time *per
query head* should fall like $1 \/ G$: the same bytes are amortized over more heads.

#figure(
  placement: auto,
  image("../../results/plots/m3_group_cliff.svg", width: 82%),
  caption: [Time of one decode step versus the group size $G$, with the KV cache held fixed (2 KV heads $times$
    32768 keys $times$ 128, fp16) and 64 splits. Blue: version 3, all $G$ heads in every thread ($"HPT" = G$).
    Orange: version 6, at most 4 heads per thread, after the fix of bug \#14. Batched medians from
    `results/decode_experiments.json` (`group_cliff`).],
) <fig:fd3-cliff>

@fig:fd3-cliff and @tab:fd3-cliff show what happened. For $G = 1$ to 5 version 3 behaves exactly as predicted:
428–466 µs, nearly flat, and the time per query head falls from 218.3 µs to 46.6 µs, a factor of 4.7 for a
5-fold increase in heads. Then, between $G = 5$ and $G = 6$, the time jumps from 465.7 µs to 1238.8 µs —
$1238.8 \/ 465.7 = 2.66$ times slower — and stays up there for $G = 7$ and 8. Nothing about the bytes changed.
Something inside the kernel ran out.

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto, auto),
    align: (center, right, right, right, center, right, right),
    table.header([$G$], [v3 time (µs)], [v3 per head (µs)], [v3 live floats], [v6 chunks], [v6 time (µs)],
      [v6 live floats]),
    [1], [436.7], [218.3], [18], [1 × 1], [433.0], [18],
    [2], [428.4], [107.1], [28], [1 × 2], [432.2], [28],
    [3], [436.4], [72.7], [38], [1 × 3], [451.7], [38],
    [4], [438.7], [54.8], [48], [1 × 4], [439.9], [48],
    [5], [465.7], [46.6], [58], [2 × 3], [475.0], [38],
    [6], [*1238.8*], [103.2], [68], [2 × 3], [476.8], [38],
    [7], [*1439.7*], [102.8], [78], [2 × 4], [554.0], [48],
    [8], [*1351.9*], [84.5], [88], [2 × 4], [555.4], [48],
  ),
  caption: [The group-cliff experiment in numbers (`group_cliff` in `results/decode_experiments.json`; per-head
    time is time $\/ (2G)$, since there are 2 KV heads). "Live floats" is the estimate of @eq:ch3-v3-floats for
    $D = 128$ ($E = 4$), with $"HPT" = G$ for version 3 and the head-per-thread count of version 6. "Chunks" is
    $"NCH" times "HPT"$, version 6's split of the $G$ heads (@sec:fd3-v5).],
) <tab:fd3-cliff>

#key-idea[
  *A cliff in a sweep is a resource limit.* Smooth costs (more arithmetic, more bytes) produce smooth curves. A
  sudden, large step at one parameter value means some fixed-size resource was exceeded at that value — and the
  question becomes *which* resource.
]

== Registers, occupancy and spilling <sec:fd3-registers>

Which fixed-size resource grows with $G$? Not threadgroup memory: version 3 merges its SIMD-groups one head at a
time, so its threadgroup buffer is $8 dot 128 dot 4$ B = 4 KiB whatever $G$ is (lines 84–86 of the kernel). Not the
number of threadgroups: it is 128 at every $G$. What *does* grow is the private state of each thread. Recall from
#_sec("Version 3") (@lst:ch3-v3-setup, lines 50–59) that in version 3 every thread holds, for each of the heads it
serves, its slice of the query `qv`, a running max `m`, a running sum `z` and an accumulator slice `acc`, each slice
`E` $= D \/ 32$ floats long (4 for $D = 128$). The worked example there counted the 32-bit values a thread keeps
alive across the key loop, @eq:ch3-v3-floats: $(2E + 2) "HPT" + 2E$ floats, plus a handful of indices and loop
counters that do not depend on $"HPT"$. For $D = 128$ that is $10 dot "HPT" + 8$: 58 floats at $"HPT" = 5$, 68 at
$"HPT" = 6$ (@tab:fd3-cliff). @sec:ch3-why-split defined occupancy and its two limits, capacity and supply. Version 3
has 128 threadgroups at every $G$, so supply is fixed; only capacity can change with $G$, and the register file is
the capacity that grows with the per-thread state. To see how, we need a few more terms.

*Registers.* A GPU core has one large register file, shared by all the threads resident on it. When the compiler
builds a kernel, it decides how many registers each thread needs — enough for every value that must stay alive at
the same time. That number is fixed for the whole dispatch.

*Occupancy and registers.* If each thread needs twice the registers, at most half as many threads fit in a
core's register file, and — if registers were the binding limit — half as many SIMD-groups are resident and half
as many loads are in flight (Little's law, Chapter 0), so the achievable bandwidth can drop.

*Spilling.* If the compiler cannot fit a thread's live values into the registers it is willing to give a thread,
it *spills*: it stores some of them in memory (which is backed by the caches and, ultimately, DRAM) and reloads them
when needed. A spilled value turns a register access, which is essentially free, into a memory access inside the
innermost loop. Our accumulator is updated for every key, so spilling it would add memory traffic on every key.

*Register pressure* is the number of registers a kernel needs per thread. When it is high, one of two things
happens: fewer SIMD-groups fit on a core (lower occupancy), or the compiler spills. Either way the kernel slows down
without moving any more useful bytes.

Either effect produces a cliff rather than a slope, because both are thresholds: occupancy changes in steps when
one fewer threadgroup fits on a core, and spilling starts when the live values first exceed the budget.

#pitfall[
  *What we measured and what we inferred.* We measured the times in @tab:fd3-cliff and nothing else. We did *not*
  read the compiler's register allocation, did not observe a spill, and did not use a GPU profiler to measure
  occupancy. Apple does not publish the M2's per-thread register budget in any document we have checked, so we
  do not state one. "Register pressure" is an *inference*, supported by three facts: (1) the step is sharp, at one
  value of $G$; (2) the only per-thread quantity that grows with $G$ is the state of @eq:ch3-v3-floats; (3) capping
  the heads per thread removes the cliff (version 6 in @fig:fd3-cliff). It is the best explanation we have, not an
  observation. Confirming it with the toolchain's reports is left as Exercise 11.
]

Whatever the precise mechanism, the evidence suggests a working rule: *with $D = 128$, keep at most 5 heads of
state per thread.* The repository uses 4, a margin of one head:

#code-listing("src/metal_attention/ops/attention.py", lines: "66–67")[
#numbered(66)[#show raw.where(block: true): set text(size: 7pt)
```python
DECODE_VARIANTS = ("naive", "online", "split", "split_gqa", "split_gqa_hc", "split_gqa_tg", "split_gqa_tg_vec")
MAX_HEADS_PER_THREADGROUP = 4  # register-pressure cliff above this (Ch. 3, bug #10)
```]]

(The comment says bug \#10, but in `PROGRESS.md` the cliff is bug \#12; the comment's number is stale. The same
mismatch appears in the header comment of `decode_split_gqa.metal`.)

#check[
  Version 3 at $G = 3$ and version 4 at $G = 6$ both run with $"HPT" = 3$, so their threads hold the same
  state. Which of the two reads more bytes per KV head and split, and why? (_Answer:_ version 4 at $G = 6$
  launches two chunk threadgroups for each (KV head, split), and each reads all its rows; version 3 at $G = 3$
  launches one. The register budget is the same; the traffic is not — see the next section.)
]

== Version 4: cap the heads per thread at 4 <sec:fd3-v4>

The simplest fix: never give one thread more than 4 heads. With $G = 6$ we need $"NCH" = ceil(6 \/ 4) = 2$ *head
chunks*, and we make them equal: $"HPT" = ceil(6 \/ 2) = 3$ heads per chunk. Version 4 is the same kernel as
version 3 (`decode_split_gqa.metal`), compiled with a smaller `HPT`. The wrapper computes the two numbers and
launches $"NCH"$ times as many threadgroups — one per (KV head, chunk, split). The code is the `else` branch of
@lst:ch3-v3-wrapper (lines 118–120), the branch version 3 does not take; lines 119–121 deserve a worked
example. For $G = 6$: `nch` $= ceil(6\/4) = 2$, `hpt` $= ceil(6\/2) = 3$, and
`nch` is recomputed as $ceil(6\/3) = 2$. For $G = 5$: `nch` $= 2$, `hpt` $= 3$, so the chunks hold 3 and 2 heads —
an *uneven* split, which will matter in @sec:fd3-bug14. Inside the kernel, threadgroup $x$ finds its KV head and
chunk as `bkv = x / NCH`, `hc = x % NCH` (lines 35–36), and serves heads `h0 .. h0 + n_h - 1` with
`h0 = kvh * GROUP + hc * HPT` (lines 48–49 of @lst:ch3-v3-setup).

*Result.* On Qwen at $L = 32768$ version 4 runs at 43.4 GB/s (772.4 µs): better than version 3's 27.1, but only
level with version 1 (42.7). The cliff is gone, but we have bought something back. Count bytes, as bug \#11 taught
us. Each of the two chunk threadgroups for a given (KV head, split) walks the *same* 1024 keys (version 4 has $2 dot 2 = 4$ head units, so `choose_splits` picks $S = 32$) and loads every K and
V row. If the cache between them caught none of the second reads, DRAM would move twice the compulsory bytes:

$ (2 times "33,554,432" "B") / (772.4 "µs") = 86.9 "GB/s", $

about 4% above the measured roof (83.6 GB/s) — the same small excess that the Llama-3-8B kernels show in
@tab:fd3-roof. The arithmetic is consistent
with "every byte is read from DRAM twice and DRAM runs flat out". It does not prove it — we did not count DRAM
transactions — but it would be a remarkable coincidence otherwise. Notice what the header comment of
`decode_split_gqa.metal` hoped (its lines 15–17): that the chunks "run back to back and re-read the same K/V rows,
mostly from cache". The measurement says no. Two threadgroups are scheduled independently, possibly on different
cores and at different times (Chapter 0); nothing makes them pass over the same row while it is still in a cache.

#key-idea[
  *Reuse across threadgroups is luck; reuse within a threadgroup can be designed.* The hardware promises nothing
  about when or where two threadgroups run. The SIMD-groups of *one* threadgroup run on the same core at the same
  time, so data they read together can be shared on purpose.
]

== Version 5: head chunks inside one threadgroup <sec:fd3-v5>

Version 5 (`decode_split_gqa_tg.metal`) keeps version 4's register budget — at most 4 heads per thread — but puts
all $"NCH"$ chunks of a KV head into *one* threadgroup. The 8 SIMD-groups of a 256-thread threadgroup are divided
into *teams* of $"NCH"$: SIMD-group `sg` serves head chunk `hc = sg % NCH` and belongs to team `team = sg / NCH`.
Each team walks its own stream of keys, and the $"NCH"$ members of a team walk the *same* stream in step, each
updating the state of its own chunk of heads (@fig:fd3-v5).

#code-listing("src/metal_attention/kernels/decode_split_gqa_tg.metal", lines: "28–47")[
#numbered(28)[#show raw.where(block: true): set text(size: 7pt)
```cpp
// @@body
constexpr int E = D / 32;
constexpr uint NCH = (GROUP + HPT - 1) / HPT;
uint n_splits = threadgroups_per_grid.y;
uint bkv = threadgroup_position_in_grid.x;
uint split = threadgroup_position_in_grid.y;
uint Hkv = uint(Hq) / uint(GROUP);
uint b = bkv / Hkv, kvh = bkv % Hkv;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint n_sg = simdgroups_per_threadgroup;
uint hc = sg % NCH;            // my head chunk
uint team = sg / NCH;          // which key stream I follow
uint n_team = n_sg / NCH;

uint l_begin = split * uint(chunk);
uint l_end = metal::min(uint(L), l_begin + uint(chunk));

uint h0 = kvh * uint(GROUP) + hc * HPT;
int n_h = metal::min(int(HPT), int(GROUP) - int(hc * HPT));
```]] <lst:fd3-v5-setup>

*Lines 30–35* are as before, except that the grid is now one threadgroup per (KV head, split): `bkv` is the
threadgroup index itself (line 32), with no chunk index. *Lines 39–41* are the new layout. For Qwen ($G = 6$,
$"NCH" = 2$, $"HPT" = 3$) and 8 SIMD-groups: SIMD-groups 0, 2, 4, 6 serve heads $0..2$ of the KV head and
SIMD-groups 1, 3, 5, 7 serve heads $3..5$; teams are $\{0, 1\}, \{2, 3\}, \{4, 5\}, \{6, 7\}$, and there are
`n_team` $= 4$ key streams. *Lines 46–51* (the first lines of @lst:fd3-v5-loop) are unchanged from version 3.

#figure(
  kind: image,
  placement: auto,
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let small(s, body) = text(size: s, font: sans-font, body)
    let tcol = (accent, ok, warn, rgb("#8a5cc2"))
    // ---- key strip helper: 8 rows of one split, coloured by team (l - l_begin) mod 4
    let keys(x0, y0, colored) = {
      for i in range(8) {
        let c = if colored { tcol.at(calc.rem(i, 4)).lighten(70%) } else { rgb("#f3f2ee") }
        rect((x0 + i * 0.72, y0), (x0 + i * 0.72 + 0.66, y0 + 0.55), fill: c, stroke: 0.4pt + ink-2)
        content((x0 + i * 0.72 + 0.33, y0 + 0.275), small(5.6pt, if i == 0 [$ell_0$] else [$ell_0 + #i$]))
      }
      content((x0 + 2.85, y0 - 0.3), small(6pt, text(fill: ink-2)[K/V rows of one split, in DRAM]))
    }
    // ---------------- panel (a): version 4
    content((2.85, 5.25), small(7.5pt, strong[(a) version 4: two threadgroups]))
    for (j, lbl) in ((0, [chunk 0: heads 0–2]), (1, [chunk 1: heads 3–5])) {
      let y = 3.9 - j * 1.25
      rect((0, y), (5.7, y + 0.95), fill: accent-soft, stroke: 0.6pt + accent, radius: 2pt)
      content((2.85, y + 0.72), small(6.4pt)[threadgroup #if j == 0 [$x = 2 "bkv"$] else [$x = 2 "bkv" + 1$] · #lbl])
      for s in range(8) {
        rect((0.15 + s * 0.69, y + 0.1), (0.15 + s * 0.69 + 0.6, y + 0.45), fill: white, stroke: 0.4pt + accent)
        content((0.45 + s * 0.69, y + 0.275), small(5.2pt)[SG#s])
      }
    }
    keys(0, 0.35, false)
    // bracket over all rows of the split
    line((0, 1.0), (5.7, 1.0), stroke: 0.8pt + warn)
    line((0, 1.0), (0, 0.92), stroke: 0.8pt + warn)
    line((5.7, 1.0), (5.7, 0.92), stroke: 0.8pt + warn)
    // both threadgroups: matching connectors down the left side, joining at the row bracket
    line((0, 4.37), (-0.4, 4.37), (-0.4, 1.0), (-0.02, 1.0), stroke: 0.8pt + warn, mark: (end: ">", size: 0.14))
    line((0, 3.12), (-0.4, 3.12), stroke: 0.8pt + warn)
    circle((-0.4, 3.12), radius: 0.04, fill: warn, stroke: none)
    content((2.85, 1.75), box(fill: white, inset: 2pt,
      small(6pt, text(fill: warn)[each threadgroup reads *all* rows:\ up to 2× the DRAM traffic])))
    // ---------------- panel (b): version 5
    let bx = 7.0
    content((bx + 2.85, 5.25), small(7.5pt, strong[(b) version 5: one threadgroup, 4 teams of 2]))
    rect((bx, 2.65), (bx + 5.7, 5.0), fill: accent-soft, stroke: 0.6pt + accent, radius: 2pt)
    content((bx + 2.85, 4.78), small(6.4pt)[threadgroup $x = "bkv"$ (all 6 heads of KV head `kvh`)])
    for t in range(4) {
      let x = bx + 0.2 + t * 1.38
      rect((x - 0.06, 2.75), (x + 1.26, 4.5), fill: tcol.at(t).lighten(80%), stroke: 0.5pt + tcol.at(t), radius: 2pt)
      content((x + 0.6, 4.33), small(5.8pt, text(fill: tcol.at(t).darken(20%))[team #t]))
      for hc in range(2) {
        let y = 3.55 - hc * 0.72
        rect((x + 0.02, y), (x + 1.18, y + 0.6), fill: white, stroke: 0.4pt + tcol.at(t))
        content((x + 0.6, y + 0.4), small(5.4pt)[SG#(2 * t + hc)])
        content((x + 0.6, y + 0.16), small(4.8pt, text(fill: ink-2)[heads #(3 * hc)–#(3 * hc + 2)]))
      }
    }
    keys(bx, 0.35, true)
    for t in range(4) {
      let x = bx + 0.2 + t * 1.38 + 0.6
      for i in (t, t + 4) {
        line((x, 2.75), (bx + i * 0.72 + 0.33, 0.9), stroke: 0.5pt + tcol.at(t), mark: (end: ">", size: 0.1))
      }
    }
  }),
  caption: [Two ways to cover $G = 6$ query heads (Qwen2.5-1.5B) with at most 3 heads of state per thread, for one
    KV head and one split starting at key $ell_0$. (a) Version 4 launches one threadgroup per head chunk; each
    walks all keys of the split with its 8 SIMD-groups (SIMD-group `sg` takes keys $ell_0 + "sg", ell_0 + "sg" +
    8, dots$). (b) Version 5 puts both chunks into one threadgroup: SIMD-group `sg` serves chunk `sg % 2` and
    follows key stream `sg / 2`: team $t$ reads rows $ell_0 + t, ell_0 + t + 4, dots$, and its two SIMD-groups
    load the same row at about the same time on the same core. Only the first 8 rows of the split are drawn.],
) <fig:fd3-v5>

Why does this help? The two members of a team issue loads for the same K row at about the same moment, on the same
GPU core. Only one of those requests needs to reach DRAM; the other can be served by the caches between the core
and DRAM, which Chapter 0 showed exist but whose sizes we have not measured. Again this is an inference from timing:
we measured bandwidth, not cache hits.

The merge at the end of the kernel changes accordingly. In version 3 one SIMD-group combined all 8 SIMD-groups'
states for a head. Now each SIMD-group holds states for only one chunk's heads, so the $g$-th head of chunk
$"hc"$ has 4 states, one in each of the 4 SIMD-groups serving chunk $"hc"$ (one per team), and SIMD-group number
$"hc"$ (0 or 1) combines them with the merge rule of #_sec("Merging partial"):

#code-listing("src/metal_attention/kernels/decode_split_gqa_tg.metal", lines: "88–111")[
#numbered(88)[#show raw.where(block: true): set text(size: 7pt)
```cpp
// Merge: for the g-th head of every chunk, SIMD-group hc (< NCH) combines the
// n_team states of the SIMD-groups that served chunk hc.
threadgroup float tg_m[MAX_SG], tg_z[MAX_SG], tg_acc[MAX_SG * D];
for (int g = 0; g < int(HPT); ++g) {
    if (lane == 0) { tg_m[sg] = m[g]; tg_z[sg] = z[g]; }
    for (int e = 0; e < E; ++e) tg_acc[sg * D + lane * E + e] = acc[g][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < NCH && g < n_h) {   // here sg plays the role of the chunk index
        float M = -INFINITY;
        for (uint t = 0; t < n_team; ++t) M = metal::max(M, tg_m[t * NCH + sg]);
        float Z = 0.0f, o[E];
        for (int e = 0; e < E; ++e) o[e] = 0.0f;
        for (uint t = 0; t < n_team; ++t) {
            uint j = t * NCH + sg;
            float w = rescale(tg_m[j], M);
            Z += tg_z[j] * w;
            for (int e = 0; e < E; ++e) o[e] += tg_acc[j * D + lane * E + e] * w;
        }
        uint p_idx = (b * uint(Hq) + h0 + g) * n_splits + split;
        if (lane == 0) { part_m[p_idx] = M; part_z[p_idx] = Z; }
        for (int e = 0; e < E; ++e) part_acc[p_idx * D + lane * E + e] = o[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
```]] <lst:fd3-v5-merge>

*Line 95*: SIMD-group `sg` doubles as a chunk index, so SIMD-groups 0 and 1 merge, while the others wait at the
barrier of line 110. *Lines 97 and 101*: the states of chunk `sg` sit at buffer positions `t * NCH + sg`,
exactly the SIMD-groups with `sg % NCH == hc`. *Line 95* also tests `g < n_h`: for an uneven last chunk, the
missing heads are computed but never written (more on that in @sec:fd3-bug14). Correctness depends on the merge
being associative and commutative (#_sec("Merging partial")): we merge the 4 team states of each split here, and
the merge kernel later combines the splits — a different tree than the one version 3 used, and the same answer.

The wrapper requires that the SIMD-groups divide evenly into teams:

#block(breakable: false)[
#code-listing("src/metal_attention/ops/attention.py", lines: "124–135")[
#numbered(124)[#show raw.where(block: true): set text(size: 7pt)
```python
    elif variant in ("split_gqa_tg", "split_gqa_tg_vec"):
        nch = -(-group // MAX_HEADS_PER_THREADGROUP)
        hpt = -(-group // nch)
        n_sg = threadgroup // 32
        assert n_sg <= 8 and n_sg % nch == 0, "need SIMD-groups divisible by head chunks"
        units, kern = B * Hkv, _split_gqa_tg
        tmpl = tmpl + [("HPT", hpt), ("VEC", variant.endswith("_vec"))]
    else:
        raise ValueError(f"unknown variant {variant!r}")
    S = n_splits or choose_splits(L, units)
    chunk = -(-L // S)
    S = -(-L // chunk)  # drop splits that would be empty
```]] <lst:fd3-v5-wrap>
]

*Line 128* is a real restriction: with 8 SIMD-groups, $"NCH"$ must be 1, 2, 4 or 8. Exercise 8 asks what happens
to a model with $G = 9$. *Line 133* chooses the number of splits with `choose_splits` (#_sec("Version 2")); with
only `B * Hkv` units, Qwen gets 64 splits at $L = 32768$ and the Llama shapes 16, i.e. 128 threadgroups in every
case.

*Result.* On Qwen at $L = 32768$ version 5 runs at 69.4 GB/s (483.5 µs), up from 43.4 GB/s for version 4 and level
with MLX's SDPA (68.9 GB/s). In the group-cliff experiment (@fig:fd3-cliff; the orange curve is version 6, which
differs from version 5 only in its loads) the time stays between 432.2 and 555.4 µs for every $G$ from 1 to 8.
The step from 476.8 µs at $G = 6$ to 554.0 µs at $G = 7$ coincides with $"HPT"$ rising from 3 to 4; we have not
investigated it, and note only that version 3 at $G = 4$, also with 4 heads per thread, took 438.7 µs, so the
4-head state alone does not explain it.

== Bug \#14: a loop bound that defeated unrolling <sec:fd3-bug14>

The orange curve in @fig:fd3-cliff is the *corrected* version 6. The first version-6 run of the group-cliff
experiment looked very different: fast at $G = 6$, but much slower at $G = 5$, 7 and 8 — a pattern that made no
sense as register pressure, since $G = 5$ needs *fewer* heads per thread than $G = 6$ would in version 3, and
exactly as many (3) as $G = 6$ in version 6. (The lab notebook, `PROGRESS.md`, records the size of that slowdown;
the raw timings of the faulty run were replaced by the corrected run and are not in `results/`, so we do not plot
or quote them.)

The tell was *which* values were slow. With $"HPT" = ceil(G \/ "NCH")$:

#align(center, _tbl(
  (auto, auto, auto, auto),
  align: center,
  table.header([$G$], [chunk sizes], [even?], [first run]),
  [5], [3 + 2], [no], [slow],
  [6], [3 + 3], [yes], [fast],
  [7], [4 + 3], [no], [slow],
  [8], [4 + 4], [yes], [slow],
))

Uneven splits were slow — and so was $G = 8$, which is even but has $"HPT" = 4$; we come back to it below. The
original head loop was bounded by the *runtime* value `n_h`, the number of heads actually present in this chunk
(line 47 of @lst:fd3-v5-setup), so that the short chunk would not process a head that does not exist. To see why
that hurts, we need two compiler terms.

*Loop unrolling.* When a loop's trip count is a compile-time constant, the compiler can *unroll* it: replace
`for (g = 0; g < 3; ++g) body(g);` by `body(0); body(1); body(2);`, three straight-line copies with constant `g`.
Chapter 1 relied on this for the register array `vals[N]` of its softmax kernel.

*Dynamic indexing of register arrays.* Registers have no addresses: an instruction names a register directly, and
on GPUs in general there is no cheap way to say "register number `g`" for a run-time `g`. So an array access
`acc[g][e]` with a compile-time `g` and `e` becomes a plain register access, while an access whose index the
compiler cannot resolve at compile time forces the whole array into memory that *can* be indexed (the same place
spilled values go). Unrolling is what turns `acc[g][e]` into constant indices.

A loop bounded by `n_h` has a run-time trip count, so it is not fully unrolled, `g` is a run-time value, and the
per-head arrays `qv`, `m`, `z`, `acc` are indexed dynamically: they leave registers, and every key's update goes
through memory. Why then was $G = 6$ fast? In version 6 for $G = 6$, `n_h = min(3, 6 - hc * 3)` with `hc = sg % 2`
equals 3 for *both* possible values of `hc`, and `GROUP`, `HPT` and `NCH` are compile-time constants — so the
compiler can prove `n_h == HPT` and unroll anyway. For $G = 5$ or 7, `n_h` really does differ between the two
chunks, and it cannot. This is our explanation, consistent with every point; like the register cliff, it is
inferred from timings, not read from the compiler's output. $G = 8$ also splits evenly (4 + 4), so by this argument
it should have been fast; it was slow in the first run, and our explanation does not account for that point. The
fix below removed the slowdown at all four values.

*The fix* makes every loop bound a compile-time constant and moves the "does this head exist?" test from the loop
bound to the *writes*:

#code-listing("src/metal_attention/kernels/decode_split_gqa_tg.metal", lines: "46–86")[
#numbered(46)[#show raw.where(block: true): set text(size: 7pt)
```cpp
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

uint kv_base = bkv * uint(L) * D + lane * E;
for (uint l = l_begin + team; l < l_end; l += n_team) {
    uint off = kv_base + l * D;
    float kk[E], vv[E];
    if (VEC) {
        vec<T, E> kx = *reinterpret_cast<const device vec<T, E>*>(k + off);
        vec<T, E> vx = *reinterpret_cast<const device vec<T, E>*>(v + off);
        for (int e = 0; e < E; ++e) { kk[e] = float(kx[e]); vv[e] = float(vx[e]); }
    } else {
        for (int e = 0; e < E; ++e) { kk[e] = float(k[off + e]); vv[e] = float(v[off + e]); }
    }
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
```]] <lst:fd3-v5-loop>

*Lines 48–51*: a missing head gets the query $q = 0$ instead of being skipped. *Line 75*: the head loop runs to
`HPT`, a template constant, every time. *Line 95* of @lst:fd3-v5-merge is the only place that still tests
`g < n_h`: the phantom head's result is simply never written. Is the phantom head harmless? With $q = 0$ every score
is $s = 0$, so $m = 0$, each $p = e^0 = 1$ and $z$ counts the keys: all finite, no NaN, and no effect on any real
head. Its cost is arithmetic only: for $G = 5$ we compute 6 heads' worth of updates instead of 5, 20% more
arithmetic in a kernel whose intensity is a few FLOP per byte. The same fix is in `decode_split_gqa.metal` (lines
66–71), so the blue version-3 curve in @fig:fd3-cliff was measured *with* compile-time loops: its cliff at $G = 6$
is not bug \#14 but the register limit of @sec:fd3-registers.

#pitfall[
  *Register arrays need compile-time indices.* Any time a kernel keeps a small array in registers — per-head
  states, a row slice, a tile — check that every loop over it has a bound the compiler can see. "Saving work" with
  a run-time bound or an early `break` can cost far more than the work it saves. Predicate the side effects
  instead.
]

#check[
  Version 6 for $G = 7$ has chunks of 4 and 3 heads. After the fix, how many heads' worth of online-softmax updates
  does one team perform per key, and how many results does it write? (_Answer:_ 8 updates — two SIMD-groups of 4
  — and 7 writes; the 8th head has $q = 0$ and `g < n_h` fails for it.)
]

= Version 6: vector loads <sec:fd3-v6>

Version 6 changes only how a lane loads its slice of a row. Each lane owns `E` consecutive elements — 4 halves (8
bytes) for $D = 128$, 2 halves (4 bytes) for $D = 64$ — and version 5 loads them with `E` scalar loads. Version 6,
the same kernel compiled with `VEC = true`, loads them with a single *vector load*: one instruction that reads a
short vector type such as `half4` (4 fp16 values, 8 bytes) from consecutive addresses.

Version 6 is lines 59–69 of @lst:fd3-v5-loop, compiled with `VEC = true`; the `if (VEC)` branch on lines 63–66
is the only code that behaves differently from version 5.

*Line 64* reinterprets the address `k + off` as a pointer to `vec<T, E>` (for fp16 and $D = 128$, `half4`). The
cast is legal only if the address is aligned to the vector's size; the header comment (lines 15–18 of the file)
argues it is: `off` is a multiple of `E` because both the row start `l * D` and the lane offset `lane * E` are.
Because `VEC` is a template parameter, the `if` on line 63 is resolved at compile time and costs nothing.

*Result: no measurable gain.* @tab:fd3-v6 compares version 5 and version 6 on all three shapes.

#figure(
  _tbl(
    (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    table.header([Shape], [v5, $L = 32768$], [v6, $L = 32768$], [v5, geomean $L >= 4096$],
      [v6, geomean $L >= 4096$]),
    [Llama-3.2-1B], [81.1], [81.2], [64.5], [64.8],
    [Qwen2.5-1.5B], [69.4], [69.5], [52.1], [52.7],
    [Llama-3-8B], [86.1], [85.9], [76.8], [76.9],
  ),
  caption: [Version 5 (scalar loads) versus version 6 (vector loads), effective GB/s, batched. Geometric mean over
    $L in {4096, 8192, 16384, 32768}$. From `summary` in `results/decode_flash.json`.],
) <tab:fd3-v6>

The largest difference is 1.1% (Qwen geomean, 52.71 versus 52.12 before rounding). How big a difference could we even detect? The
benchmark times `auto` and the kernel it dispatches to as separate implementations, so it measures the *same*
kernel twice. Those two measurements differ by up to 4.8% at $L >= 4096$ and up to 11.4% at short $L$ (Llama-3-8B,
$L = 512$). A 1% effect is far below that noise floor. Honest conclusion: *vector loads made no measurable
difference here.*

Why is that plausible? The vector load does not change *which* bytes are read: a SIMD-group's 32 lanes still
read one contiguous row of $2D$ bytes (256 B for $D = 128$), already a perfectly coalesced access (#_sec("Version 1")). Whether the hardware sees 4 scalar loads per lane or 1 vector load, the memory system receives requests for
the same contiguous bytes, and a kernel at the DRAM roof is limited by DRAM, not by the number of load
instructions. It is also possible that the compiler already merged the 4 adjacent scalar loads into one vector load
in version 5; we did not inspect the generated code, so we cannot say which. We keep version 6 as the default for
long contexts because it is no worse, and because the explicit vector load documents the intended access.

#key-idea[
  *Report the null result.* An optimization that "should" help and doesn't is information: it tells you the
  bottleneck is elsewhere. Writing it down (with the noise floor that makes it a null) stops you, and your readers,
  from trying it again.
]

= Putting it together: results <sec:fd3-results>

All numbers in this section are from `results/decode_flash.json`: fp16, $B = 1$, one layer's attention for one new
token, hot-GPU protocol, batched timing (8 calls per sample), with all nine implementations interleaved over 3
rounds and the median of the round medians reported (the protocol introduced after bug \#15,
@sec:fd3-bugs). Effective bandwidth is compulsory KV bytes divided by time, as in Chapter 2. The roof is the
measured read bandwidth of Chapter 0, 83.6 GB/s.

== The optimization log <sec:fd3-optlog>

#figure(
  placement: auto,
  image("../../results/plots/m3_optimization_log.svg", width: 84%),
  caption: [The optimization log at $L = 32768$: effective bandwidth of every version on every shape, batched
    medians; orange is MLX's fused SDPA (`mx.fast.scaled_dot_product_attention`). Dotted: the measured roof,
    83.6 GB/s. Bar labels are rounded to integers. From `summary.gbps_at_Lmax` in `results/decode_flash.json`.],
) <fig:fd3-optlog>

@fig:fd3-optlog is the chapter in one picture. Read each panel left to right as a story:

- *Llama-3.2-1B* (32 query heads, 8 KV heads, $D = 64$): v0 18.3 → v1 68.2 → v2 59.7 → v3 81.2 GB/s, and v4–v6
  stay at 81.1–81.2 (with $G = 4$, versions 4–6 compute exactly what version 3 does, in the same layout).
  The single-pass, coalesced kernel did most of the work; split-K alone hurt; GQA sharing finished the job.
- *Qwen2.5-1.5B* (12/2, $D = 128$, $G = 6$): v0 26.0 → v1 42.7 → v2 30.5 → v3 27.1 → v4 43.4 → v5 69.4 → v6
  69.5 GB/s. Every step of this chapter's detective story is visible: v2 slower than v1 (bug \#11), v3 over the
  register cliff (bug \#12), v4 paying double traffic, v5 recovering it.
- *Llama-3-8B* (32/8, $D = 128$): v0 19.2 → v1 35.1 → v2 44.1 → v3 86.7 GB/s, then 86.7, 86.1, 85.9.

From the naive kernel of Chapter 2 to version 6, the time per decode step at $L = 32768$ fell from 3672.9 to
826.9 µs (Llama-3.2-1B, 4.4×), from 1288.4 to 482.8 µs (Qwen, 2.7×) and from 6975.0 to 1562.4 µs (Llama-3-8B,
4.5×).

== Bandwidth versus context length <sec:fd3-bw>

#figure(
  placement: auto,
  image("../../results/plots/m3_bandwidth_vs_L.svg", width: 100%),
  caption: [Effective bandwidth versus context length $L$ (log scale) for selected versions; dashed orange is
    MLX's SDPA, dotted grey the 83.6 GB/s roof. Batched medians from `rows` in `results/decode_flash.json`.],
) <fig:fd3-bw>

@fig:fd3-bw adds the second dimension. Three things stand out.

*At short $L$, every curve rises with $L$.* A decode step has a fixed cost (launching kernels, the merge, starting and draining
threadgroups) plus a cost proportional to the bytes. The fixed part dominates when the cache is small, so
effective bandwidth climbs as $L$ grows and the fixed part is amortized. We return to the short-$L$ end in
@sec:fd3-short. At long $L$ not every curve keeps rising: version 0 on Llama-3.2-1B peaks at $L = 2048$
(19.3 GB/s), version 2 on Qwen at $L = 8192$ (32.4 GB/s), and on Llama-3-8B versions 0–2 all fall at the
longest $L$ (below).

*Version 6 is faster than SDPA at the longest $L$ on all three shapes* — by a few percent, narrowly on Qwen, and confirmed by repeated A/B sessions (@sec:fd3-sdpa) — and tracks it on the Llama shapes, while versions 1 and 2 flatten out, most
dramatically for Qwen, the shape with the fewest threadgroups and the largest group.

*An unexplained drop.* On Llama-3-8B, versions 0, 1 and 2 *fall* from $L = 16384$ to $L = 32768$ (v1: 64.0 → 35.1
GB/s; v0: 31.4 → 19.2; v2: 55.9 → 44.1), while version 3 and later keep rising (83.3 → 86.7 for v3). Chapter 2
reported the naive kernel's drop at this point without a confirmed cause, and we cannot confirm one now either.
One observation narrows it down: the three kernels that drop are exactly those that give each *query head* its own
threadgroups, so each K/V row is requested by $G = 4$ independent threadgroups and the kernel depends on the cache
to absorb the repeats — and this point has the largest cache of all our runs, 134,217,728 bytes. A hypothesis
consistent with that is that cross-threadgroup reuse through the cache breaks down at this size; we have not tested
it. The kernels that read each row once (v3–v6) do not care.

== How close to the roof? <sec:fd3-roof>

#figure(
  _tbl(
    (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    table.header([Shape], [KV bytes], [v6 GB/s (% roof)], [`auto` GB/s (% roof)], [SDPA GB/s (% roof)]),
    [Llama-3.2-1B], [67,108,864], [81.2 (97.0%)], [81.2 (97.1%)], [76.9 (91.9%)],
    [Qwen2.5-1.5B], [33,554,432], [69.5 (83.1%)], [69.7 (83.4%)], [68.9 (82.4%)],
    [Llama-3-8B], [134,217,728], [85.9 (102.7%)], [86.2 (103.0%)], [81.6 (97.5%)],
  ),
  caption: [Effective bandwidth at $L = 32768$ as a percentage of the measured 83.6 GB/s roof. From
    `summary.gbps_at_Lmax` and `summary.pct_peak_at_Lmax` in `results/decode_flash.json`.],
) <tab:fd3-roof>

On the two Llama shapes we are at the roof: 97% and 103% of it. *Above* 100% needs a word. The roof is not a
law of physics; it is a measurement — the median of several rounds of a large read in Chapter 0, whose individual
rounds scattered on both sides of the median. A kernel that reads a 134 MB cache at 103% of that median is within
the scatter of the roof measurement itself, not faster than the hardware. What the table says is: *on these shapes
our decode kernel reads the KV cache as fast as we have ever seen this machine read memory.*

Qwen stops at 83%. Its whole cache is 33,554,432 bytes, so fixed costs weigh more than for the Llama-3-8B cache,
which is four times larger. But size is not the whole story: Llama-3.2-1B at $L = 16384$ has *exactly* the same
33,554,432 KV bytes and the same 128 threadgroups, and version 6 reads it at 73.7 GB/s (455.4 µs) versus Qwen's 69.5
GB/s (482.8 µs). Differences we can name: Qwen's 6 heads per KV head mean more arithmetic per byte, each row is
processed by two SIMD-groups instead of one, and the merge combines more partial states — $12 times 64$ of them,
whose float32 accumulators are $12 dot 64 dot 128 dot 4 = "393,216"$ bytes, written once and read once (about 2% of
the cache). We have not measured which of these costs the remaining 6%. SDPA lands in the same place on this shape
(68.9 GB/s), which suggests — no more — that the limit is not specific to our kernel.

== Versus MLX's SDPA, at every $L$ <sec:fd3-sdpa>

#figure(
  _tbl(
    (auto, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right, right, right),
    table.header([$L$], [128], [512], [1024], [2048], [4096], [8192], [16384], [32768]),
    [Llama-3.2-1B], [0.90], [0.98], [1.03], [0.97], [0.91], [0.94], [1.02], [1.06],
    [Qwen2.5-1.5B], [0.88], [0.82], [0.85], [0.85], [0.86], [0.88], [0.92], [1.01],
    [Llama-3-8B], [1.01], [0.97], [0.96], [1.01], [1.00], [1.04], [1.07], [1.06],
  ),
  caption: [Speed of `auto` relative to MLX's SDPA (bandwidth ratio; above 1 means we are faster), batched. From
    `summary.ratio_auto_vs_sdpa_by_L` in `results/decode_flash.json`.],
) <tab:fd3-sdpa>

@tab:fd3-sdpa is the honest scoreboard. At $L = 32768$ we are faster than SDPA on all three shapes (1.01–1.06), narrowly on Qwen. At
intermediate lengths we are within 10% on the Llama shapes, and between 12% and 18% slower on Qwen at
$L = 512$ to $8192$. Keep the noise floor of @sec:fd3-v6 in mind: differences of a few percent at one point are
not meaningful; Qwen's deficit at every length below 32768 is.

#aside("Checked again: interleaved A/B sessions")[
  A single benchmark run can be off by the variation between sessions, so the two claims of this section were
  re-measured later as *interleaved A/B ratios*: in each of 15 rounds our kernel and SDPA are timed back to back
  (order alternating; 8 calls per evaluation; fp16, $B = 1$, batched timing), and the per-round ratio
  $"time(ours)" \/ "time(SDPA)"$ — *below* 1 means we are faster, the inverse of the bandwidth ratio in
  @tab:fd3-sdpa — is summarized by its median. This was repeated in 5 sessions about an hour apart on 2026-12-01, on AC
  power and a quiet machine (`results/ab_summary.json`). It is not the same measurement as the table, only a check
  of its headline points.

  - *Version 6 at $L = 32768$:* median of the 5 session medians 0.94 on Llama-3.2-1B (sessions 0.93–0.96),
    0.98 on Qwen2.5-1.5B (0.94–0.99) and 0.97 on Llama-3-8B (0.95–0.98); ours was faster in every session on
    all three shapes. "Faster than SDPA at the longest $L$" holds: by about 6%, 2% and 3% of SDPA's time.
  - *`auto` at $L = 1024$:* 1.10 on Qwen (sessions 1.09–1.12), slower in every session — Qwen's short-$L$ deficit
    is real, though here about 10% more time rather than the table's. (The table's 0.85 at $L = 1024$ reads as a
    15% bandwidth deficit in the paragraph above; as a time ratio it is $1 \/ 0.85 approx 1.18$, 18% more time.) On Llama-3-8B, 1.02 with
    sessions from 0.91 to 1.04: faster in some sessions, slower in others, so the table's 0.96 is within noise.

  Every such comparison in the book is in `results/ab_summary.json` (per-session files in `results/ab/`, figure
  `results/plots/ab_ratios.svg`); the script is `bench/ab_sessions.py`. Chapter 7, section “How sure are the headline claims?”, explains the method and reads every comparison.
]

== Short contexts and the "auto" dispatch <sec:fd3-short>

At short $L$, every implementation — ours and SDPA — is far from the roof. Take Qwen at $L = 128$: the cache is
131,072 bytes, which at 83.6 GB/s would take $131072 \/ (83.6 times 10^9) = 1.6$ µs, yet the fastest
implementation (SDPA) needs 37.9 µs and version 1 44.1 µs. More than 95% of the time is fixed cost; this is the
*overhead-bound* regime of Chapter 1's small inputs: when the time per call does not scale with bytes, bytes
are not the limit.

In this regime, the split-K versions have a structural handicap: they launch *two* kernels (partials, then merge)
where version 1 launches one. The data show the price. At $L = 128$, version 6 takes 56.9, 56.6 and 59.1 µs on the
three shapes and version 1 takes 42.9, 44.1 and 46.6 µs: the second kernel and its extra memory round trip cost
12.5–14.0 µs. (Timed in isolation the merge kernel took 30–40 µs per call — `kernel_split` in
`results/decode_experiments.json` — which includes its own fixed per-call cost; inside a back-to-back pair some
of that overlaps. We have not measured the overlap directly.)

So the best kernel depends on $L$: version 1 when the fixed cost dominates, version 6 when the bytes dominate.
@tab:fd3-cross compares the two around the crossover.

#figure(
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.header([$L$], [512], [1024], [2048], [4096], [8192]),
    [Llama-3.2-1B], [19.3 / 14.3], [31.0 / 25.9], [*39.8* / 34.9], [*51.2* / 48.2], [58.0 / *61.4*],
    [Qwen2.5-1.5B], [10.3 / 8.5], [18.0 / 15.2], [*27.8* / 26.3], [33.5 / *38.0*], [37.2 / *50.0*],
    [Llama-3-8B], [30.4 / 28.4], [44.1 / 43.8], [52.0 / *57.0*], [55.1 / *64.5*], [61.0 / *76.2*],
  ),
  caption: [Version 1 / version 6, effective GB/s, batched; bold marks the winner near the crossover. From `rows` in
    `results/decode_flash.json`.],
) <tab:fd3-cross>

The `auto` variant encodes the crossover as a single threshold on $L$:

#code-listing("src/metal_attention/ops/attention.py", lines: "83–93")[
#numbered(83)[#show raw.where(block: true): set text(size: 7pt)
```python
# "auto": below this context length the single-kernel v1 wins (no merge
# launch); above it v6 does. Threshold from results/decode_flash.json (Ch. 3).
AUTO_SINGLE_KERNEL_MAX_L = 2048


def decode_attention(q: mx.array, k: mx.array, v: mx.array, scale: float | None = None,
                     variant: str = "auto", threadgroup: int = 256,
                     n_splits: int | None = None) -> mx.array:
    """Decode attention with the chosen kernel variant (see DECODE_VARIANTS, or "auto")."""
    if variant == "auto":
        variant = "online" if k.shape[2] <= AUTO_SINGLE_KERNEL_MAX_L else "split_gqa_tg_vec"
```]] <lst:fd3-auto>

A *dispatch heuristic* like line 93 is a rule that picks an implementation from the shape of the inputs, at
run time, for free. The threshold 2048 is right for Qwen (version 1 wins at 2048, version 6 at 4096) and, at
$L = 2048$, for Llama-3.2-1B. It is not perfect: Llama-3.2-1B would be better served by version 1 up to $L = 4096$
(51.2 versus 48.2 GB/s), and Llama-3-8B by version 6 already at $L = 2048$ (57.0 versus 52.0). The crossover moves
with the shape, and Exercise 12 asks you to find a better rule. A single threshold on $L$ costs at most 10% at
the points we measured ($57.0 \/ 52.0 = 1.10$), which is why it is a reasonable first rule.

*What limits us at short $L$.* Not DRAM, and — at $L <= 2048$, where `auto` runs a single kernel — not the merge.
What remains is the fixed cost of a dispatch through MLX plus starting and finishing the threadgroups of a kernel
whose total work is a few microseconds. SDPA pays a similar cost (37.9–45.0 µs at $L = 128$ across the shapes), and
we are within 0.88–1.01 of it there (@tab:fd3-sdpa). Lowering that fixed cost — for example by fusing attention
with the operations around it, so that one launch does more work — is a different project from making the
attention kernel itself faster.

#check[
  From @tab:fd3-cross: at Llama-3-8B and $L = 2048$, how much time per decode step would `auto` save by choosing
  version 6? (_Answer:_ the KV cache is $2 dot 8 dot 2048 dot 128 dot 2 = "8,388,608"$ bytes; at 52.0 GB/s that is
  161.3 µs, at 57.0 GB/s 147.2 µs; about 14 µs per layer per token.)
]

= Bugs and lessons <sec:fd3-bugs>

The bug numbers are those of the lab notebook in `PROGRESS.md`. Milestone 3 produced six entries. Bugs \#10 and
\#11 were told in #_sec("Diagnosing version 2") and bugs \#12 and \#14 in @sec:fd3-cliff; they are collected here with
the numbers from `results/` so that the lessons can be read in one place. Two of the six are not code bugs at all
but *wrong hypotheses* and *wrong measurements* — which is typical of performance work.

#bug(
  [Bug 10: the merge kernel was not the problem],
  [Version 2 (split-K) was slower than version 1, and slower still with more splits. Hypothesis: the merge
    kernel, which runs once per decode step with little parallelism, is latency-bound and dominates.],
  [Timed the two kernels separately (Qwen KV shape, $L = 32768$; `kernel_split`): the merge took 30.3–40.0 µs at
    every split count from 2 to 128, while the partial kernel grew from 724.1 µs (2 splits) to 2240.2 µs (32) and
    2181.4 µs (128).],
  [None needed for the merge; the investigation moved to the partial kernel (bug \#11).],
  [Time the pieces before optimizing one. A plausible culprit that was never measured is just a guess.],
)

#bug(
  [Bug 11: more splits, less speed],
  [On the Qwen shape, version 2's effective bandwidth fell from 45.2 GB/s at 2 splits to about 15 GB/s at 32 or
    more splits (`splits_sweep`).],
  [Count the bytes the kernel really moves. Version 2 gives each of the $G = 6$ query heads its own threadgroups,
    so each K/V row is requested 6 times. At 128 splits, if no request is served by a cache:
    $6 times "33,554,432" "B" thin\/thin 2189.1 "µs" = 92.0$ GB/s — about 10% above the DRAM roof, so nearly every repeat goes to DRAM. With few splits the 6 heads'
    threadgroups for the same keys run concurrently and share rows through the cache; with many they do not.],
  [Version 3: one threadgroup serves all $G$ heads of a KV head and reads each row once.],
  [Compute the bytes your kernel *really* moves, not the bytes it *should* move. "Effective bandwidth" divides
    compulsory bytes by time; if the kernel moves more, the two can differ by a factor of $G$.],
)

#bug(
  [Bug 12: the register cliff],
  [Version 3 was fast for the Llama shapes ($G = 4$) but ran at 27.1 GB/s on Qwen ($G = 6$), below version 1.],
  [Varied $G$ alone at fixed bytes and splits (@fig:fd3-cliff): 428–466 µs for $G <= 5$, 1238.8–1439.7 µs for
    $G >= 6$. The per-thread state grows with $G$ (@eq:ch3-v3-floats); the sharp step points to register pressure
    (inferred; no profiler or compiler report was used).],
  [Version 4 caps heads per thread at 4 (43.4 GB/s on Qwen — but each chunk threadgroup reads every row, about
    $2 times$ the traffic: $2 times 33.55 "MB" thin\/thin 772.4 "µs" = 86.9$ GB/s). Version 5 puts the chunks in one
    threadgroup as teams of SIMD-groups on the same rows: 69.4 GB/s, level with SDPA.],
  [A cliff in a sweep is a resource limit; find which one. And reuse is reliable only *within* a threadgroup.],
)

#bug(
  [Bug 13: vector loads did nothing (and other tuning)],
  [Version 6 (one `half4` load per lane instead of 4 scalar loads) was expected to help; it changed bandwidth
    by at most 1.1% (@tab:fd3-v6).],
  [A SIMD-group already reads one contiguous, coalesced row; at the roof the limit is DRAM, not load
    instructions. The difference is far below the benchmark's noise floor (the same kernel measured twice differs
    by up to 4.8% at $L >= 4096$). The same entry records two tuning results: `choose_splits`'s defaults
    (`min_chunk` 256, 128 target threadgroups) were picked by a sweep whose data are not kept in `results/`, so we
    only cite its outcome; and short $L$ stays overhead-bound (in the final run, Qwen at $L = 1024$: `auto`
    17.4 GB/s versus SDPA 20.6 GB/s; `results/decode_flash.json`).],
  [Kept version 6 (no worse); documented the null result.],
  [Measure the noise floor before claiming a small win — and report null results.],
)

#bug(
  [Bug 14: a run-time loop bound defeated unrolling],
  [In the group-cliff experiment, the first version 6 was fast at $G = 6$ but much slower at $G = 5$, 7 and 8.],
  [The head loop ran to the run-time `n_h`. When the chunks are unequal (5 = 3 + 2, 7 = 4 + 3) the compiler cannot
    prove `n_h == HPT`, so the loop is not fully unrolled and the per-head arrays are indexed dynamically and leave
    registers (inferred from the pattern; $G = 8$ fits the pattern less well, see @sec:fd3-bug14).],
  [Always run all `HPT` heads with compile-time loop bounds; a missing head gets $q = 0$; only the writes test
    `g < n_h` (@lst:fd3-v5-loop, @lst:fd3-v5-merge). Version 6 then took 432.2–555.4 µs for every $G$ from 1 to
    8.],
  [Register arrays need compile-time indices. Keep loop bounds compile-time and predicate the side effects.],
)

#bug(
  [Bug 15: the same kernel, two numbers],
  [In one run, `auto` (which *is* version 1 at $L <= 2048$) and version 1 itself, on Llama-3.2-1B at $L = 1024$,
    were reported at very different bandwidths — the same kernel measured twice.],
  [The benchmark had run while other jobs on the same machine (document builds and other MLX programs) were
    also using the GPU. Contention slowed whichever implementation happened to be timed during it.],
  [`bench/decode_flash.py` now interleaves all implementations over 3 rounds and reports the median of the round
    medians, so a transient slowdown hits one round of every implementation rather than every round of one; and
    benchmarks are run only when nothing else uses the GPU. In the final data the same kernel measured twice
    agrees to within 4.8% at $L >= 4096$ and 11.4% at worst.],
  [A measurement that disagrees with itself is the cheapest bug detector you have. Build such self-checks into
    the benchmark (here, `auto` doubles as a second measurement of v1 and v6).],
)

#aside("The pattern behind this chapter's bugs")[
  Only one of the six entries (\#14) was a defect in a kernel's code, and even that one produced correct results —
  only slowly. The others were a wrong hypothesis (\#10), a wrong mental model of the bytes moved (\#11), a hidden
  resource limit (\#12), an optimization that did nothing (\#13), and a contaminated measurement (\#15). In
  performance engineering the program usually computes the right answer; what is wrong is your model of *why it
  takes the time it takes*. Each fix above started from a number that disagreed with a prediction.
]

= Summary <sec:fd3-summary>

- *Online softmax* computes $sum_ell "softmax"(s)_ell v_ell$ in one pass by keeping a partial state $(m, z,
  "acc")$ — running max, running sum, unnormalized accumulator — and rescaling the old terms by $e^(m - m')$
  whenever the max grows. It is exact, not an approximation: after every key the state equals the two-pass
  quantities computed with the current max.
- *Partial states merge.* Two states over disjoint key sets combine by the same rescaling. The merge is
  associative and commutative with identity $(-infinity, 0, 0)$ — a commutative monoid — so the keys can be cut
  into any chunks, processed in any order and combined in any tree. That freedom is what makes split-K possible.
- *Version 1* (one pass, coalesced: lane $i$ owns elements $[i E, i E + E)$, one row is one contiguous read) took
  Llama-3.2-1B from 18.3 to 68.2 GB/s at $L = 32768$.
- *Split-K / flash decoding* cuts the keys into chunks so that enough threadgroups exist to fill the GPU, and a
  merge kernel combines the partial states. Alone (version 2) it was often *slower*, because each K/V row was
  requested by all $G$ heads' threadgroups (bug \#11).
- *GQA sharing* (version 3) reads each row once for all $G$ heads — until the per-thread state exceeds a register
  budget: a cliff between $G = 5$ and $G = 6$ at $D = 128$ (2.66× slower), inferred to be register pressure.
- *Reuse within a threadgroup is designable; across threadgroups it is luck.* Capping heads per thread with
  separate threadgroups (version 4) doubled the traffic; putting the head chunks into one threadgroup as teams of
  SIMD-groups on the same rows (version 5) recovered it: Qwen 27.1 → 43.4 → 69.4 GB/s.
- *Register arrays need compile-time indices* (bug \#14): a run-time loop bound blocked unrolling; the fix runs
  all `HPT` heads and guards only the writes.
- *Vector loads* (version 6) made no measurable difference; we report the null result with its noise floor.
- *Results at $L = 32768$:* 97% and 103% of the measured 83.6 GB/s roof on the Llama shapes, 83% on Qwen;
  1.01–1.06× MLX's SDPA on all three, which interleaved A/B sessions confirm (ours faster in all 5 sessions on
  every shape, by about 2–6% of SDPA's time). At short $L$ everything is overhead-bound, and `auto` switches from
  version 1 to version 6 above $L = 2048$.
- *Method:* predict, measure, and treat every disagreement — a slower "optimization", a cliff, two numbers for one
  kernel — as the next thing to explain.

= Exercises <sec:fd3-exercises>

Exercises marked *easy* check that you can apply a definition; *medium* ones need a short derivation, a careful
reading of the code or arithmetic on our measurements; *hard* ones ask you to design, code or measure something.
Do not run benchmarks while anything else is using the GPU (bug \#15). Full solutions are in Appendix A.

#exercise("easy")[
  *Online softmax by hand.* Scores $s = (1, 3, 2)$ with scalar values $v = (4, -2, 1)$. (a) Starting from
  $(m, z, "acc") = (-infinity, 0, 0)$, give the rescale factor $c$, the weight $p$ and the state after each key
  (six decimals). (b) Compute the output $"acc" thin\/thin z$. (c) Check it against the two-pass definition
  $sum_ell e^(s_ell - max s) v_ell \/ sum_ell e^(s_ell - max s)$.
]

#exercise("easy")[
  *Merging by hand.* Split the keys of Exercise 1 into $A = \{1, 2\}$ (the first two keys) and $B = \{3\}$.
  (a) Compute the partial state of each part. (b) Merge them and compare with Exercise 1's final state. (c) Merge
  $B$ with the identity state $(-infinity, 0, 0)$ using `rescale()` from `decode_common.metal` (lines 27–29) and
  show that you get $B$ back. Why does the code test `m_old == -INFINITY` rather than computing $e^(-infinity - m)$?
]

#exercise("easy")[
  *Splits and threadgroups.* Using `choose_splits` (lines 70–80 of `ops/attention.py`) and lines 133–135 of the
  wrapper, give the number of splits $S$, the chunk length and the number of partial-kernel threadgroups for
  version 6 on (a) Llama-3-8B at $L = 32768$, (b) Qwen2.5-1.5B at $L = 32768$, (c) Qwen2.5-1.5B at $L = 1024$.
  (d) For version 2 on Qwen at $L = 32768$ (units $= B dot H_q$). (e) Why does line 135 exist? Give an $L$ and a
  forced `n_splits` for which it changes $S$.
]

#exercise("medium")[
  *Beyond three states.* #_sec("Merging partial") proved that $plus.o$ is associative for three states. (a) Prove by
  induction on $n$ that the $n$-way merge of @eq:ch3-nway equals the left fold
  $(dots((x_1 plus.o x_2) plus.o x_3) dots) plus.o x_n$, assuming all $m_g$ finite. (b) Prove associativity when
  exactly one of the three states is the identity $(-infinity, 0, bold(0))$, using the convention of `rescale`.
  (c) Give three float32 states $x, y, w$ for which $(x plus.o y) plus.o w$ and $x plus.o (y plus.o w)$ differ in
  the last bit, and explain why the tests compare with a tolerance.
]

#exercise("medium")[
  *Bytes really moved.* All on the Qwen shape at $L = 32768$ (compulsory KV bytes 33,554,432). (a) Version 4 took
  772.4 µs. Compute its effective bandwidth and the DRAM bandwidth it would need if both head-chunk threadgroups read
  every row from DRAM. (b) Version 2 with 128 splits took 2189.1 µs (`splits_sweep`). Repeat for "each of the 6
  heads reads every row". (c) In (b) your answer exceeds 83.6 GB/s. What does that tell you?
  (d) Version 6 with 16 splits took 467.2 µs. If each row were read once from DRAM, what fraction of the roof is
  that?
]

#exercise("medium")[
  *A register budget estimate.* (a) Using @eq:ch3-v3-floats, give the live floats per thread for version 3 at
  $G = 1..12$ for $D = 64$. (b) Suppose the cliff happens when the count first exceeds 60 floats (between 58 and
  68 at $D = 128$). At which $G$ would version 3 fall off the cliff for $D = 64$? (c) Give three reasons this
  prediction could be wrong.
]

#exercise("medium")[
  *Across versus within.* Explain in your own words, using the scheduling rules of Chapter 0, why the two
  head-chunk threadgroups of version 4 do not reliably share K/V rows through a cache, while the two SIMD-groups of
  a version-5 team do. What would you expect version 4 to do on a GPU with a much larger cache? What would
  version 5 do if its teams walked the keys in *opposite* directions?
]

#exercise("medium")[
  *Predict a new group size.* A model has $H_q = 28$, $H_"kv" = 4$, $D = 128$. (a) Which `nch` and `hpt` does
  version 6 use, and does the assertion on line 128 pass? (b) Using @tab:fd3-cliff, predict version 6's time at
  $L = 32768$; state your assumptions. (c) Another model has $G = 9$. What happens when you call
  `decode_attention(..., variant="split_gqa_tg_vec")`, and which `threadgroup` arguments would make it work?
]

#exercise("medium")[
  *Tune `choose_splits`.* The `splits_sweep` data for version 6 on the Qwen shape give 534.0, 610.4, 577.1,
  469.1, 467.2, 475.9, 482.4 and 497.1 µs for 1, 2, 4, 8, 16, 32, 64 and 128 splits. (a) Which $S$ does
  `choose_splits` pick, and how much slower is it than the best $S$? (b) Propose a change to `choose_splits`'s
  defaults that would pick 16 here, and say what it would do to the Llama shapes at $L = 32768$. (c) Why should
  you be wary of tuning a heuristic on a single shape?
]

#exercise("hard")[
  *A different heads-per-thread cap.* Add a variant `split_gqa_tg_hpt2` that uses version 5's kernel with at most
  2 heads per thread. (a) Write the wrapper change. (b) For which $G$ in $1..8$ does it work with 256 threads per
  threadgroup, and what `threadgroup` value would $G = 6$ need? (c) Predict, with reasons, how its time on the
  group-cliff setup compares with version 6. (d) Add a test that compares it with the reference for $G = 2, 4, 8$.
]

#exercise("hard")[
  *Confirm (or refute) the register explanation.* Design experiments that would test the claim that the cliff of
  @fig:fd3-cliff is register pressure, without running anything on a shared GPU. Consider: making the per-head state
  smaller without changing the bytes read; changing $D$; changing the threadgroup size; and any tool that reports
  a compiled kernel's register use or spills. For each, say what register pressure predicts and what would refute
  it.
]

#exercise("hard")[
  *A better `auto`.* Using @tab:fd3-cross (and the full rows of `results/decode_flash.json` if you like), (a) give,
  for each shape, the smallest measured $L$ at which version 6 beats version 1. (b) Show that no single threshold on
  $L$ picks the faster kernel at every measured point. (c) Propose a rule using $L$ and $D$ (or the KV bytes per
  KV head) that makes fewer wrong picks than `L <= 2048`, count its mistakes, and say why noise limits how far this
  kind of tuning is worth pushing.
]

= Glossary <sec:fd3-glossary>

#glossary(
  ([Associative merge], [A combination rule with $(a ast b) ast c = a ast (b ast c)$. For partial softmax states
    it lets any split tree give the same result.]),
  ([Cache reuse across threadgroups], [Two threadgroups reading the same data, the second getting it from a cache
    rather than DRAM. Not guaranteed: threadgroups are scheduled independently (version 4).]),
  ([Cache reuse within a threadgroup], [SIMD-groups of one threadgroup, which run on one core at the same time,
    reading the same data together so that only one request reaches DRAM (version 5's teams).]),
  ([Compulsory traffic], [The bytes any implementation must move: the whole KV cache once,
    $2 B H_"kv" L D dot "itemsize"$. Effective bandwidth is compulsory bytes $\/$ time.]),
  ([Dispatch heuristic], [A cheap rule that picks a kernel variant from the input shape at run time, e.g. `auto`:
    version 1 if $L <= 2048$, else version 6.]),
  ([Dynamic indexing], [Indexing an array with a value known only at run time. A register array indexed
    dynamically cannot stay in registers and is moved to memory.]),
  ([Flash decoding], [Decode attention with split-K: chunks of the key sequence are processed in parallel with
    online softmax, and their partial states are merged.]),
  ([Head chunk], [A group of at most `HPT` query heads served by one thread; a KV head's $G$ query heads form
    $"NCH" = ceil(G \/ "HPT")$ chunks.]),
  ([HPT, NCH], [Template constants of versions 3–6: `HPT` ("heads per threadgroup" in the code's comments) is
    the number of query heads whose state each thread holds ($G$ in version 3, at most 4 in versions 4–6);
    `NCH` $= ceil(G \/ "HPT")$ is the number of head chunks.]),
  ([Identity element], [A value $e$ with $e ast x = x$. For the merge it is the empty state $(-infinity, 0, 0)$.]),
  ([Loop unrolling], [Replacing a loop with a compile-time trip count by straight-line copies of its body, so that
    indices become constants.]),
  ([Merge kernel], [The second kernel of split-K, which combines the $S$ partial states of each head into the
    final output (`decode_merge.metal`).]),
  ([Monoid], [A set with an associative operation and an identity element; partial softmax states with the merge
    form a commutative monoid.]),
  ([Occupancy], [How many SIMD-groups a GPU core keeps resident at once, relative to the maximum. Limited by
    registers per thread, threadgroup memory per threadgroup and hardware limits; fewer resident SIMD-groups means
    fewer loads in flight.]),
  ([Online softmax], [Computing a softmax-weighted sum in one pass with a running max, running sum and
    accumulator, rescaling old terms when the max grows.]),
  ([Overhead-bound], [Dominated by fixed costs per call (launch, scheduling, merge) rather than by bytes or
    arithmetic; time barely changes with input size.]),
  ([Partial state $(m, z, "acc")$], [The online-softmax state over a subset of keys: its max score, its sum of
    $e^(s - m)$ and its unnormalized weighted sum of values.]),
  ([Phantom head], [A head slot in an uneven last chunk that is computed with $q = 0$ but never written; the price
    of compile-time loop bounds (bug \#14).]),
  ([Register pressure], [The demand of a kernel for registers per thread. High pressure lowers occupancy or causes
    spilling.]),
  ([Rescaling], [Multiplying a partial state's $z$ and $"acc"$ by $e^(m_"old" - m_"new")$ so that it refers to a
    new, larger max. `rescale()` in `decode_common.metal`.]),
  ([Running max, running sum], [The $m$ and $z$ of an online-softmax state: the largest score so far and the sum of
    exponentials relative to it.]),
  ([Spilling], [Storing values that do not fit in the registers assigned to a thread in memory and reloading them,
    turning register accesses into memory accesses.]),
  ([Split-K], [Splitting the reduction dimension (here the keys) across threadgroups to create parallelism, at
    the cost of a final merge.]),
  ([Team], [In versions 5–6, the $"NCH"$ SIMD-groups (`sg / NCH` equal) that walk the same key stream, each for its
    own head chunk.]),
  ([Vector load], [One instruction that loads a short vector (e.g. `half4`, 8 bytes) from consecutive, suitably
    aligned addresses.]),
)

= Further reading <sec:fd3-further-reading>

- M. Milakov, N. Gimelshein. "Online normalizer calculation for softmax." 2018. arXiv:1805.02867. The one-pass
  softmax normalizer with a running maximum, the idea of #_sec("Online softmax").
- T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. "FlashAttention: Fast and Memory-Efficient Exact Attention with
  IO-Awareness." _NeurIPS_ 2022. arXiv:2205.14135. Applies online softmax to tiles of keys and values so that
  attention never writes its score matrix to DRAM, and analyzes attention by the bytes it moves — the same
  accounting as this chapter.
- T. Dao. "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning." 2023.
  arXiv:2307.08691. Reorganizes the work across threadgroups and warps (NVIDIA's SIMD-groups); its discussion of
  how to partition work to keep all cores busy is the prefill-side counterpart of our split-K reasoning.
- T. Dao, D. Haziza, F. Massa, G. Sizov. "Flash-Decoding for long-context inference." Blog post, Stanford CRFM,
  October 2023. Introduces the name *flash-decoding*: split the keys of a single decode query across many
  threadgroups, compute partial results with online softmax, and combine them in a final reduction — versions 2–6
  of this chapter.

#appendix[
= Solutions to exercises <sec:fd3-solutions>

#solution[
  (a) Key 1 ($s = 1$, $v = 4$): $m' = 1$; `rescale` gives $c = 0$ because $m = -infinity$; $p = e^0 = 1$;
  $z = 0 dot 0 + 1 = 1$, $"acc" = 0 dot 0 + 1 dot 4 = 4$. State $(1, 1, 4)$.

  Key 2 ($s = 3$, $v = -2$): $m' = 3$; $c = e^(1 - 3) = 0.135335$; $p = e^0 = 1$;
  $z = 0.135335 + 1 = 1.135335$; $"acc" = 4 dot 0.135335 - 2 = -1.458659$. State $(3, 1.135335, -1.458659)$.

  Key 3 ($s = 2$, $v = 1$): $m' = 3$ (unchanged); $c = e^0 = 1$; $p = e^(2 - 3) = 0.367879$;
  $z = 1.503215$; $"acc" = -1.458659 + 0.367879 = -1.090779$ (to six decimals, $-1.090780$ if you round the
  intermediate values first).

  (b) $"acc" thin\/thin z = -1.090779 \/ 1.503215 = -0.725631$.

  (c) With $max s = 3$: weights $e^(-2), e^0, e^(-1) = 0.135335, 1, 0.367879$, sum $1.503215$; numerator
  $4 dot 0.135335 - 2 + 0.367879 = -1.090779$; output $-0.725631$. Identical, as the invariant promises: after the
  last key, $z$ and $"acc"$ *are* the two-pass sums with the true max.
]

#solution[
  (a) $A$ (keys 1 and 2) is the state after key 2 in Solution 1: $(3, 1.135335, -1.458659)$. $B$ (key 3 alone):
  $(2, 1, 1)$ — one key, so $m = 2$, $z = e^0 = 1$, $"acc" = 1 dot 1$.

  (b) $m = max(3, 2) = 3$; $z = 1.135335 dot e^0 + 1 dot e^(2 - 3) = 1.135335 + 0.367879 = 1.503214$
  (1.503215 unrounded); $"acc" = -1.458659 + 1 dot 0.367879 = -1.090780$. Same state as Exercise 1, as the merge
  theorem says.

  (c) $m = max(-infinity, 2) = 2$; the identity's weight is `rescale(-inf, 2)` $= 0$, $B$'s is
  `rescale(2, 2)` $= e^0 = 1$; so $z = 0 dot 0 + 1 dot 1 = 1$, $"acc" = 1$: $B$ unchanged. The explicit test
  matters when *both* states are empty: then $m = -infinity$ and $e^(m_"old" - m_"new") = e^((-infinity) -
  (-infinity))$ would be $e^"NaN"$, poisoning everything after it. `rescale` returns 0 instead, so merging two
  empty states gives an empty state. (It also avoids depending on how `exp` treats $-infinity$.)
]

#solution[
  `choose_splits(L, n)`: `want` $= max(1, ceil(128 \/ n))$, result $max(1, min("want", ceil(L \/ 256)))$. For
  versions 5–6 the units are $n = B dot H_"kv"$.

  (a) Llama-3-8B: $n = 8$, want $= 16$, $ceil(32768 \/ 256) = 128$, so $S = 16$; chunk $= ceil(32768 \/ 16) =
  2048$; $8 times 16 = 128$ threadgroups.

  (b) Qwen: $n = 2$, want $= 64$; $S = 64$, chunk $= 512$; $2 times 64 = 128$ threadgroups.

  (c) Qwen, $L = 1024$: want $= 64$ but $ceil(1024 \/ 256) = 4$, so $S = 4$, chunk 256, only 8 threadgroups — the
  `min_chunk` guard wins. (`auto` would run version 1 here anyway.)

  (d) Version 2: $n = H_q = 12$, want $= ceil(128 \/ 12) = 11$; $S = 11$; chunk $= ceil(32768 \/ 11) = 2979$; line
  135 gives $ceil(32768 \/ 2979) = 11$ (since $11 dot 2979 = 32769 >= 32768$); $12 times 11 = 132$ threadgroups.

  (e) After rounding the chunk *up*, fewer than $S$ chunks may be needed to cover $L$, and a trailing split would
  then start beyond $L$ and see no keys. Example: $L = 9$, `n_splits=4`: chunk $= ceil(9\/4) = 3$, and
  $ceil(9 \/ 3) = 3$, so $S$ becomes 3. Without line 135 the fourth threadgroup would produce the empty state —
  harmless for correctness thanks to the identity, but wasted work and an extra partial for the merge.
]

#solution[
  (a) For $n = 1$ both sides are $x_1$. Suppose the claim holds for $n - 1$: the fold of $x_1, dots, x_(n-1)$ is
  $(M', Z', "Acc"')$ with $M' = max_(g < n) m_g$, $Z' = sum_(g < n) e^(m_g - M') z_g$ and likewise for $"Acc"'$.
  Merging with $x_n$ gives maximum $max(M', m_n) = M$ and sum
  $ e^(M' - M) Z' + e^(m_n - M) z_n = sum_(g < n) e^(M' - M) e^(m_g - M') z_g + e^(m_n - M) z_n
    = sum_(g=1)^n e^(m_g - M) z_g, $
  using $e^(M' - M) e^(m_g - M') = e^(m_g - M)$ — the same cancellation as @eq:ch3-assoc. The accumulator is
  linear in $"acc"$ with the same coefficients, so it follows identically.

  (b) The identity is a two-sided identity (#_sec("Merging partial")), so if $x = e$ both sides equal
  $y plus.o w$; if $w = e$ both equal $x plus.o y$; if $y = e$ both equal $x plus.o w$. Each step only uses
  $e plus.o z = z plus.o e = z$, which holds because `rescale` gives the identity's factor exactly 0 and never
  forms $(-infinity) - (-infinity)$.

  (c) Take three states with maximum 0, so every rescale factor is $e^0 = 1$ exactly and only the additions
  round: $x = (0, 1, 1)$, $y = w = (0, 1, 2^(-24))$ with $D = 1$. The $z$ components agree (both sides give 3).
  The accumulators do not: $(1 + 2^(-24)) + 2^(-24)$ rounds to 1 at each step (each sum lies exactly halfway
  between 1 and the next float32 $1 + 2^(-23)$, and round-to-nearest-even picks 1), while
  $1 + (2^(-24) + 2^(-24)) = 1 + 2^(-23)$ exactly. So the two bracketings differ in the last bit. A
  parallel kernel's bracketing depends on how keys are split, so a test can only demand agreement to within a
  few rounding errors, not bit-for-bit.
]

#solution[
  (a) $"33,554,432" thin\/thin 772.4 "µs" = 43.4$ GB/s effective; if each row is read twice from DRAM,
  $2 dot "33,554,432" thin\/thin 772.4 "µs" = 86.9$ GB/s.

  (b) $"33,554,432" thin\/thin 2189.1 "µs" = 15.3$ GB/s effective; with 6 reads per row, $6 dot "33,554,432" thin\/thin 2189.1 "µs" =
  92.0$ GB/s.

  (c) 92.0 GB/s is 10% above the 83.6 GB/s roof. So the
  premise "every one of the 6 requests goes to DRAM" is slightly too pessimistic: even at 128 splits a few requests
  are still served by a cache. The conclusion of bug \#11 stands — the kernel moves several times the compulsory
  bytes and is pinned at the roof by the extra traffic.

  (d) $"33,554,432" thin\/thin 467.2 "µs" = 71.8$ GB/s, i.e. $71.8 \/ 83.6 = 86%$ of the roof.
]

#solution[
  (a) For $D = 64$, $E = 2$: $(2 dot 2 + 2) G + 2 dot 2 = 6G + 4$: 10, 16, 22, 28, 34, 40, 46, 52, 58, 64, 70, 76
  for $G = 1..12$.

  (b) First above 60 at $G = 10$ (64 floats). (Llama-3.2-1B has $G = 4$, 28 floats: far from the cliff, consistent
  with its v3 result of 81.2 GB/s.)

  (c) The model counts only the arrays; the compiler may keep `qv` in fp16, reuse registers for `kk`/`vv`, or
  need extra registers for addresses, the `simd_sum` and the exponentials — so the true count is not
  $6G + 4$. The limit may not be a float count at all: occupancy steps depend on how many *threadgroups* fit on a
  core, so the threshold depends on the threadgroup size too. And the mechanism itself is inferred (@sec:fd3-registers);
  if the cliff has another cause, nothing about $D = 64$ follows. A prediction like this is a hypothesis to test,
  not a result.
]

#solution[
  A threadgroup runs on one core, but different threadgroups may run on different cores, in any order, at
  different times (Chapter 0). The two chunk threadgroups of version 4 are independent: one may start after the
  other has finished, or on another core, so when the second requests a row, it may long since have left the
  cache. Nothing in the program ties them together, and the measurement (twice the traffic) says they usually do
  not meet. The two SIMD-groups of a version-5 team are in the *same* threadgroup, hence on the same core at the
  same time, and step through the same key sequence in lock-step order, so their requests for a row arrive close
  together.

  With a much larger cache, version 4 could do better: if the whole split's rows (here 1024 rows $times$ 256 B
  $times$ 2 for K and V $=$ 512 KiB per threadgroup, times all concurrent threadgroups) stayed in the cache until
  the second chunk ran, its rereads would hit. That is the luck the key idea refers to — it depends on cache size
  and scheduling. If version 5's two team members walked in opposite directions, they would meet in the middle
  of their stream and otherwise read rows far apart in time; they would lose most of their sharing, and we would
  expect version-4-like traffic.
]

#solution[
  (a) $G = 7$: `nch` $= ceil(7 \/ 4) = 2$, `hpt` $= ceil(7 \/ 2) = 4$. With 256 threads, `n_sg` $= 8$ and
  $8 mod 2 = 0$: the assertion passes. Chunks of 4 and 3 heads (one phantom head).

  (b) The group-cliff point for $G = 7$ took 554.0 µs for 2 KV heads, 33,554,432 bytes: 60.6 GB/s. The new model
  has 4 KV heads, so at $L = 32768$ the cache is $2 dot 4 dot 32768 dot 128 dot 2 = "67,108,864"$ bytes. Assuming
  the same effective bandwidth, about $"67,108,864" thin\/thin 60.6 "GB/s" approx 1107$ µs. Assumptions to state:
  `choose_splits` now picks $S = 32$ (units 4) rather than the experiment's 64, giving the same 128 threadgroups;
  doubling the KV heads does not change the per-byte efficiency; and the bump at $G = 7$ is real rather than noise.
  The Llama-3-8B data (more KV heads, bigger cache, *higher* bandwidth) suggest the prediction may be pessimistic.

  (c) $G = 9$: `nch` $= ceil(9\/4) = 3$, `hpt` $= 3$, and $8 mod 3 != 0$, so the assertion on line 128 fails with
  "need SIMD-groups divisible by head chunks". Passing `threadgroup=192` (6 SIMD-groups, 2 teams) or `96` (3
  SIMD-groups, 1 team) satisfies it; both have fewer SIMD-groups per threadgroup, so you would want to check the
  bandwidth (fewer loads in flight per threadgroup) and perhaps raise the number of splits.
]

#solution[
  (a) Units $= B dot H_"kv" = 2$, want $= 64$, $ceil(32768 \/ 256) = 128$: $S = 64$, measured 482.4 µs. The best
  measured is 467.2 µs at $S = 16$: the default is $482.4 \/ 467.2 = 1.033$, about 3% slower — within the noise
  floor of @sec:fd3-v6, so not clearly a loss at all.

  (b) For example `target_threadgroups=32`: want $= 16$ for Qwen. But for the Llama shapes (units 8) want becomes
  4, i.e. 32 threadgroups for ten cores at $L = 32768$; split-K exists precisely to avoid too few threadgroups, so
  this would likely hurt them. Lowering only for small `n_heads`, e.g. capping $S$ at 16, keeps the Llama shapes at
  $S = 16$ and gives Qwen $S = 16$ (32 threadgroups) — whether that is better must be *measured* on all three
  shapes.

  (c) One shape is one data point per $S$; the differences are a few percent, comparable to the noise; and the
  best $S$ depends on $H_"kv"$, $G$, $D$ and $L$. A rule tuned to one shape is likely to be tuned to its noise.
]

#solution[
  (a) In the `split_gqa_tg` branch (lines 124–130), replace `MAX_HEADS_PER_THREADGROUP` by 2 for the new variant,
  add `"split_gqa_tg_hpt2"` to `DECODE_VARIANTS`, and extend the `elif` to match it:
  `cap = 2 if variant == "split_gqa_tg_hpt2" else MAX_HEADS_PER_THREADGROUP`, then `nch = -(-group // cap)`,
  `hpt = -(-group // nch)`, `VEC` as you like. No kernel change is needed: `HPT` and `NCH` are template constants.

  (b) `nch` $= ceil(G \/ 2)$: 1, 1, 2, 2, 3, 3, 4, 4 for $G = 1..8$. With 8 SIMD-groups, $"NCH" = 3$ fails the
  assertion, so $G = 5, 6$ do not work at 256 threads; $G = 6$ works with `threadgroup=192` or `96`.

  (c) Each thread holds at most 2 heads (28 floats at $D = 128$), safely below the cliff. Each row is now read by
  $"NCH"$ SIMD-groups (up to 4) instead of at most 2, which relies more on cache sharing within the team and means
  fewer teams — fewer independent key streams — per threadgroup. Expect it to match version 6 for $G <= 2$ (identical
  configuration), and to be no faster, quite possibly slower, for larger $G$. Measure to find out.

  (d) Parametrize the existing test of `tests/test_decode_flash.py` over the new variant, or add one comparing
  `decode_attention(q, k, v, variant="split_gqa_tg_hpt2")` with the reference for $G in {2, 4, 8}$, $D in {64,
  128}$, several $L$ including one not divisible by the chunk, using the same tolerances as the other variants.
]

#solution[
  Possible experiments (none should be run while other work uses the GPU):

  - *Shrink the state, keep the bytes.* Store `qv` in fp16, or recompute it from `q` each key, at $G = 6$.
    Register pressure predicts the cliff moves right (to a larger $G$); if the time at $G = 6$ is unchanged, it
    refutes the explanation.
  - *Change $D$.* At $D = 64$ the state per head halves (Exercise 6). Register pressure predicts a cliff at a
    larger $G$; a cliff at the same $G$ would point at something per-head but not per-element (e.g. the number of
    `simd_sum` calls).
  - *Change the threadgroup size.* With 128 threads per threadgroup the register file is divided among fewer
    threads per threadgroup; if the cliff is occupancy, its position or height should change; if it is spilling
    inside one thread, it should not move.
  - *Ask the toolchain.* A GPU profiler or a compiler report of register count and spills for each specialization
    (for example via Xcode's GPU tools, if you can capture an MLX custom kernel) would observe the mechanism
    directly. Prediction: a jump in registers or the appearance of spills between `HPT = 5` and `HPT = 6`.

  For each, decide the outcome you expect *before* measuring and write it down; that is what makes the result
  capable of refuting the hypothesis.
]

#solution[
  (a) From @tab:fd3-cross: Llama-3.2-1B — version 6 first wins at $L = 8192$ (61.4 vs 58.0); Qwen — at $L = 4096$
  (38.0 vs 33.5); Llama-3-8B — at $L = 2048$ (57.0 vs 52.0). (At $L = 1024$ Llama-3-8B is a tie within noise,
  44.1 vs 43.8.)

  (b) The crossover is between 4096 and 8192 for Llama-3.2-1B, between 2048 and 4096 for Qwen and between 1024 and
  2048 for Llama-3-8B. A threshold $T$ that is right for Llama-3.2-1B needs $T >= 4096$, which picks version 1 for
  Llama-3-8B at 2048 and 4096, where version 6 wins; a threshold right for Llama-3-8B ($T < 2048$) is wrong for
  Qwen at 2048 and Llama-3.2-1B at 2048 and 4096. No single $T$ fits all three.

  (c) In terms of $L dot D$: the crossovers are at $L dot D$ between $2^(18)$ and $2^(19)$ (Llama-3.2-1B,
  $D = 64$: $4096 dot 64 = 2^(18)$), between $2^(18)$ and $2^(19)$ (Qwen: $2048 dot 128$), and between $2^(17)$ and
  $2^(18)$ (Llama-3-8B). The rule "version 1 if $L dot D <= 2^(18)$" (i.e. $L <= 4096$ for $D = 64$, $L <= 2048$
  for $D = 128$) is right at every measured point except Llama-3-8B at $L = 2048$; `L <= 2048` is wrong at two
  points (Llama-3.2-1B at 4096, Llama-3-8B at 2048). $L dot D$ is proportional to the KV bytes per KV head, a natural
  measure of work per threadgroup. But the margins at the wrong picks are 6–10% and the same kernel measured twice
  differs by up to 11% at short $L$ — so beyond this point you would be fitting noise; more rounds or more
  shapes would be needed before believing a finer rule.
]
]
