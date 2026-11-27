// part1.typ — Chapter 4, first part: learning objectives, prerequisites, motivation (the mixed batch),
// the memory problem in LLM serving (internal/external fragmentation, growth by copying, padding, a worked
// example by hand), virtual memory in one page (with the OS <-> KV-cache analogy and the block-table
// figure), and the PagedAttention idea (blocks, block tables, worst-case waste, block size, cost, sharing).
// Measured numbers: results/decode_paged.json (mixed_batch rows; overhead rows only for the overall range;
// metadata.max_recommended_working_set_bytes), results/bandwidth.json summary.peak_read_gbps (83.6 GB/s,
// recall). Every other number is arithmetic shown in the text.
// Listing: `git show 1808ef2:src/metal_attention/kv_cache/paged.py`, lines 1-22, verbatim.
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
#import "@preview/cetz:0.4.2"
// Keep the unit "GB/s" on one line (a line may otherwise break after the slash).
#show "GB/s": it => box(it)
// One code size for every listing of the chapter (part 3 sets the same).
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

// Colors shared by this part's figures (match template.typ).
#let _blue = rgb("#2a78d6")
#let _green = rgb("#1a7f55")
#let _orange = rgb("#c4561f")
#let _purple = rgb("#7a4fb5")
#let _gold = rgb("#9a7b12")
#let _ink = rgb("#52514e")
#let _grey = rgb("#f3f2ee")

= Learning objectives

#objectives(
  [Explain why storing each sequence's KV cache in one contiguous buffer wastes memory when a server runs many
    sequences of unknown and different lengths, and compute the three kinds of waste — *internal
    fragmentation*, *external fragmentation* and *padding* — by hand on a small pool.],
  [Describe *virtual memory* and *paging* as an operating system implements them — pages, frames, the page
    table, address translation — and map every one of those ideas onto a *paged KV cache*.],
  [Translate "token $ell$ of sequence $s$" into a block, a slot and a byte offset in the block pool, prove that a
    paged cache wastes less than one block per sequence, and reason about the choice of *block size*.],
  [Read our `PagedKVCache` line by line: the free list, reference counts, `fork` and *copy-on-write*, and prove
    the invariants that keep its bookkeeping correct.],
  [Read the paged decode kernel and name the *only* things that differ from Chapter 3's version 6, and explain
    why its output is *bitwise identical* to version 6 when the splits line up.],
  [Read this chapter's measurements: what one level of *indirection* costs on a single sequence, and what
    paging saves — in time and in memory — on a batch of sequences of very different lengths.],
)

= Prerequisites and where this fits <sec:ch4-prereq>

This chapter re-teaches nothing from the earlier ones; it points back to the exact section whenever it leans on
something.

From *Chapter 2* you need the *KV cache* itself (Section 2.7.4): the keys and values of every token seen so
far, one cache per layer, appended to at every decode step and read in full at every decode step. You need its
layout, a 4-D array of shape $(B, H_"kv", L, D)$ stored row-major (Section 2.7.4.1), and its size,
$2 dot H_"kv" dot D dot "itemsize"$ bytes per token per layer (Section 2.7.4.2). You need grouped-query
attention, in which $G = H_q \/ H_"kv"$ query heads share one KV head (Section 2.6.2), our three benchmark
shapes (Section 2.6.4), and the argument that decode attention is memory-bound, so that its speed is
measured in bytes per second (Section 2.8).

From *Chapter 3* you need the kernel we are about to modify, *version 6* (Section 3.13), and the ideas it is
made of: *split-K*, which cuts the key axis into chunks handled by different threadgroups and combines their
partial results with a second, merge kernel (Section 3.9); the head chunks that let one threadgroup serve a
whole GQA group (Section 3.12.4); and the *merge rule* for partial softmax states with its identity element
$(-infinity, 0, 0)$, the state of an empty set of keys (Section 3.6.4). That identity element will do real
work in this chapter: a split that finds no keys simply reports it.

From *Chapter 0* you need the bandwidth roof of our machine, a median of 83.6 GB/s for large reads
(`results/bandwidth.json`, `summary.peak_read_gbps`, Section 0.7.3), and the timing rules of Section 0.8.

You do *not* need an operating-systems course. The one idea we borrow from operating systems, paging, is
developed from scratch in @sec:ch4-vm. If you have taken such a course, that section will be a quick review
and the analogy table in it will be the interesting part.

*Where this fits.* M0 measured the machine. M1 built elementwise kernels, reductions and softmax. M2 defined
attention and wrote a correct but slow decode kernel. M3 made decode fast: version 6 reads the KV cache at close
to the bandwidth roof. But every kernel so far assumed that a sequence's keys and values sit in *one contiguous
array*, and that every sequence in a batch has the *same* length. *M4 (this chapter)* removes both
assumptions. It stores the cache in fixed-size *blocks* drawn from a shared pool, the way an operating system
stores a program's memory in pages, and it changes the kernel just enough to follow a table from tokens to
blocks. The next two milestones build on this one: M5 stores the blocks in compressed (quantized) form, reusing
the cache's bookkeeping unchanged, and M6 implements a different attention variant (multi-head latent
attention); M7 runs our kernels inside a real model.

= Motivation <sec:ch4-motivation>

A real language-model server does not decode one sequence at a time. It decodes a *batch* of sequences
together, and the sequences in that batch have whatever lengths their users' conversations happen to have.
Here is the batch our benchmark uses (`bench/decode_paged.py`): eight sequences of

#align(center)[256, #h(0.6em) 512, #h(0.6em) 1024, #h(0.6em) 1500, #h(0.6em) 2048, #h(0.6em) 3000, #h(0.6em) 4096, #h(0.6em) 8192]

tokens, one decode step for all eight, fp16, one layer. Every kernel we have written so far wants the batch's
keys as one array of shape $(B, H_"kv", L, D)$ — a rectangle — so the only way to feed it this batch is to
*pad* every sequence to the longest one, $L = 8192$. The alternative this chapter builds is a *paged* cache,
which stores, and reads, only the real tokens. Here is what each costs on our M2 (`results/decode_paged.json`,
`mixed_batch` rows; median of three interleaved rounds, batched timing, hot GPU):

#figure(
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.header([*shape*], [*paged (ours)*], [*padded, v6*], [*padded, MLX SDPA*], [*v6 ÷ paged*],
      [*SDPA ÷ paged*]),
    [`llama3.2-1b`], [706 µs], [1719 µs], [1812 µs], [2.43×], [2.57×],
    [`qwen2.5-1.5b`], [425 µs], [937 µs], [950 µs], [2.20×], [2.23×],
    [`llama3-8b`], [1124 µs], [3408 µs], [3276 µs], [3.03×], [2.91×],
  ),
  caption: [Time of one decode step for the mixed batch of eight sequences. "Padded" means a contiguous cache of
  shape $(8, H_"kv", 8192, D)$; "v6" is our Chapter 3 kernel and "MLX SDPA" is MLX's built-in
  `mx.fast.scaled_dot_product_attention`, both reading the padded cache. "Paged" is this chapter's kernel
  reading a paged cache with blocks of 16 tokens. The last two columns are ratios of the medians.],
) <fig:ch4-mixed-time>

On the largest shape, Llama-3-8B, one decode step over the padded cache takes 3408 µs with our own best kernel
and 3276 µs with MLX's; over the paged cache it takes 1124 µs, *three times less* (3.03×). On the two smaller
shapes the paged cache wins by 2.2× to 2.6×.

Memory tells the same story more cleanly. The eight sequences hold $256 + 512 + dots.c + 8192 = 20628$ tokens.
Padded to 8192 each, they occupy $8 times 8192 = 65536$ token slots, so $1 - 20628 \/ 65536 = 68.5%$ of the
padded cache is padding, and it allocates $65536 \/ 20628 = 3.18$ times the memory the tokens need. The paged
cache allocates within 0.06% of the real size, on all three shapes (@sec:ch4-waste works this out). Padding
does not make the kernels slow — our version 6 streams the padded Llama-3-8B cache at 78.8 GB/s, close to the
roof — it makes them do three times as much work (@sec:pk3-mixed).

Two honest caveats. First, the speedups are a little below 3.18× (and well below it for the two smaller
shapes): the paged kernel does work of its own that the contiguous kernel does not, and small problems pay
fixed costs. This benchmark does not separate those effects; #_sec("Results") measures the one cost we can
isolate, the indirection through the block table, on a single sequence. Second, a real padded implementation
would also have to *mask* the padding, so that a short sequence's query ignores the padded keys; the benchmark
leaves the mask out, so the padded times do not include its cost.

#key-idea[
  A contiguous cache forces every sequence in a batch to be as long as the longest. On our mixed batch that
  means 68.5% of the cache is padding: 3.18 times the memory, and — because decode attention is
  memory-bound and reads the whole cache — about three times the time. A *paged* cache stores and reads only
  real tokens, wasting at most one partly filled block per sequence. The price is one extra table lookup
  per key, and this chapter measures it at a few percent.
]

The next three sections explain where that waste comes from in general, not only in this benchmark; how
operating systems solved the same problem decades ago; and how the same solution, applied to the KV cache,
becomes *PagedAttention*. #_sec("PagedKVCache") to #_sec("Kernel inputs") build the paged cache in Python;
#_sec("The paged decode kernel") to #_sec("Results") build the kernel and measure it.

= The memory problem in LLM serving <sec:ch4-memory>

== Serving many sequences at once

*Serving* a language model means running it as a service: users send *requests* — a prompt, plus settings such
as the maximum number of tokens to generate — and the server streams generated tokens back. Each request
produces one *sequence*: the list of tokens of its prompt followed by the tokens generated so far. (Most of the
time one request owns one sequence; @sec:ch4-sharing shows cases where it owns several.) A sequence's KV cache
grows by one token per decode step, in every layer, until generation stops.

Three facts about serving make the cache hard to manage:

+ *Lengths are unknown in advance.* A sequence stops when the model emits its end-of-text token or hits the
  request's limit. The server learns the final length only when it gets there.
+ *Lengths differ wildly.* A one-line question and a long document summary can sit in the same batch; our mixed
  batch spans a factor of 32, from 256 to 8192 tokens.
+ *Sequences come and go.* New requests arrive while others finish. A server that waits for every sequence in a
  batch to finish before starting new ones leaves the GPU idle as the batch shrinks, so real servers admit new
  sequences into the running batch as soon as there is room. Room, here, means *KV-cache memory*.

Why batch at all? Because decode is memory-bound (Section 2.8). In one decode step the model's weight matrices
are read from memory once whether one sequence or eight use them, so the more sequences share a step, the
more tokens each byte of weights produces. The number of sequences a server can run together is therefore
limited mostly by how many KV caches fit in memory — which is why wasting that memory hurts.

How much memory is it? From Section 2.7.4.2, one token costs $2 dot H_"kv" dot D dot "itemsize"$ bytes per
layer. For our `llama3-8b` shape in fp16 that is $2 dot 8 dot 128 dot 2 = 4096$ bytes, so a single 8192-token
sequence needs $8192 times 4096 = 33 thin 554 thin 432$ bytes, about 33.6 MB ($1 "MB" = 10^6$ bytes), *per layer*; a model has many
layers, each with its own cache. For scale: Metal reports a recommended working set of
$5 thin 726 thin 633 thin 984$ bytes, about 5.73 GB, for our 8 GB machine
(`max_recommended_working_set_bytes` in the JSON metadata). Even if all of it held the cache of a *single
layer* and nothing else — no weights, no operating system — it would fit
$5 thin 726 thin 633 thin 984 \/ 33 thin 554 thin 432 approx 170$ such sequences. Divide by the number of
layers and the budget is small. Every wasted slot is a sequence that cannot be admitted.

== Contiguous caches and reservation

The simplest design gives each sequence its own *contiguous* buffer: one array per layer, with the layout of
Section 2.7.4.1, in which token $j$'s key sits at a fixed stride from the key of token 0. Our kernels from Chapters 2 and
3 read exactly this layout. The trouble is the size of the buffer. Since the final length is unknown, there
are two options, and both are bad.

*Option 1: reserve the maximum.* Allocate room for the longest sequence the server allows, say 8192 tokens, the
moment the request arrives. A sequence that stops at 300 tokens leaves $8192 - 300 = 7892$ slots reserved but
never used. Memory that is allocated to someone but not used by them is called *internal fragmentation* — the
waste is *inside* an allocation. We will also call this particular kind of internal fragmentation *reservation
waste*: it exists only because we had to reserve before we knew.

*Option 2: grow on demand.* Allocate a small buffer and, when it fills up, allocate a bigger one, copy the
sequence's keys and values into it, and free the old one — what Java's `ArrayList` or Python's `list` do. This
reduces internal fragmentation (usually the buffer is grown by a constant factor, so at most that factor's
worth of slack remains) but it brings two new problems. Copying costs time: moving an 8192-token `llama3-8b`
cache to a new buffer means reading 33.6 MB and writing 33.6 MB, per layer. At the copy bandwidth measured in
Chapter 0 (84.9 GB/s, counting both the bytes read and the bytes written; `results/bandwidth.json`,
`summary.peak_copy_gbps`), moving 67.1 MB takes about $67.1 "MB" \/ 84.9 "GB/s" approx 0.79$ ms — about 70% of
the time of a whole paged decode step for our eight-sequence batch (1124 µs) — and it must be paid in every
layer. The second problem is worse and is the subject of the next subsection: the bigger buffer has to be
found somewhere.

== External fragmentation

When buffers of *different sizes* are allocated and freed in an arbitrary order, the free memory ends up
scattered in holes between the buffers that are still alive. *External fragmentation* is free memory that
cannot be used because it is in pieces: there may be enough free memory in total for a new buffer, but no
single hole is big enough, and a contiguous buffer must fit in one hole. The waste is *outside* every
allocation, in the gaps between them.

The only general cure for external fragmentation in a contiguous scheme is *compaction*: move live buffers
together so the holes merge. Moving a buffer is a copy, the same cost as growing one, and every pointer to the
moved buffer must be updated while nobody uses it.

== Padding in batched decode

The third kind of waste is specific to batching. A batched kernel that reads a rectangular array of shape
$(B, H_"kv", L, D)$ needs every sequence to have the same $L$, so shorter sequences are *padded* to the longest.
The *padding waste* is $B dot L_max - sum_b L_b$ token slots: in the mixed batch, $65536 - 20628 = 44908$ slots,
or $44908 times 4096 = 183 thin 943 thin 168$ bytes for `llama3-8b`, about 184 MB per layer. Unlike
reservation waste, padding waste costs *time* as well as memory, because the kernel reads the padding. That
is the 3408 µs versus 1124 µs of @sec:ch4-motivation.

#pitfall[
  Internal and external fragmentation are easy to mix up. Ask *where the unusable memory is*. If it belongs to
  an allocation that does not use it — reserved slots at the end of a sequence's buffer — it is *internal*. If it
  belongs to nobody but is too scattered to satisfy a request — holes between buffers — it is *external*. A
  scheme can suffer from both at once; paging, as we will see, eliminates the second and bounds the first.
]

== A worked example by hand <sec:ch4-frag-example>

Let us make all of this concrete on a pool small enough to draw. The pool has *24 token slots*, numbered 0 to
23 (in a real cache each slot holds one token's keys and values for every KV head; the size of a slot does not
matter here). @fig:ch4-frag shows four situations.

#let _frag-fig = cetz.canvas(length: 1cm, {
  import cetz.draw: *
  let w = 0.5
  let h = 0.42
  let x0 = 3.0
  let colors = (A: _blue, B: _green, C: _orange, D: _purple, E: _gold)
  // A segment: `total` slots owned by `who`, the first `used` of them holding tokens.
  let seg(who, used, total) = range(total).map(i => (who, i < used))
  let free(n) = range(n).map(i => none)
  let draw-row(y, label, cells, bounds) = {
    content((x0 - 0.15, y), anchor: "east", text(size: 7.5pt, weight: "bold", label))
    for (i, c) in cells.enumerate() {
      let x = x0 + i * w
      if c == none {
        rect((x, y - h / 2), (x + w, y + h / 2), fill: _grey, stroke: 0.4pt + _ink.lighten(40%))
      } else {
        let (who, used) = c
        let col = colors.at(who)
        rect((x, y - h / 2), (x + w, y + h / 2),
          fill: if used { col.lighten(70%) } else { white },
          stroke: 0.4pt + col)
        if used { content((x + w / 2, y), text(size: 6.5pt, fill: col.darken(20%), weight: "bold", who)) }
      }
    }
    // thicker separators at allocation / block boundaries
    for b in bounds {
      line((x0 + b * w, y - h / 2 - 0.05), (x0 + b * w, y + h / 2 + 0.05), stroke: 1.3pt + _ink)
    }
  }
  // slot numbers
  for i in range(24) {
    if calc.rem(i, 4) == 0 {
      content((x0 + i * w + w / 2, 0.42), text(size: 5.5pt, fill: _ink, str(i)))
    }
  }
  content((x0 + 23 * w + w / 2, 0.42), text(size: 5.5pt, fill: _ink, "23"))
  let ya = 0.0
  let yb1 = -0.75
  let yb2 = -1.5
  let yc = -2.45
  draw-row(ya, [(a) reserve the max], seg("A", 3, 8) + seg("B", 5, 8) + seg("C", 2, 8), (0, 8, 16, 24))
  draw-row(yb1, [(b) exact, 4 requests], seg("A", 6, 6) + seg("B", 4, 4) + seg("C", 7, 7) + seg("D", 4, 4)
    + free(3), (0, 6, 10, 17, 21))
  draw-row(yb2, [(b′) B, D finished], seg("A", 6, 6) + free(4) + seg("C", 7, 7) + free(7), (0, 6, 10, 17))
  draw-row(yc, [(c) paged, BS = 4], seg("A", 4, 4) + seg("A", 2, 4) + seg("E", 4, 4) + seg("C", 4, 4)
    + seg("C", 3, 4) + seg("E", 4, 4), (0, 4, 8, 12, 16, 20, 24))
  for k in range(6) {
    content((x0 + (4 * k + 2) * w, yc - 0.36), text(size: 5.5pt, fill: _ink)[block #k])
  }
  // legend
  let yl = -3.3
  rect((x0, yl - 0.15), (x0 + 0.4, yl + 0.15), fill: _blue.lighten(70%), stroke: 0.4pt + _blue)
  content((x0 + 0.5, yl), anchor: "west", text(size: 6.5pt)[slot holds a token of that sequence])
  rect((x0 + 4.6, yl - 0.15), (x0 + 5.0, yl + 0.15), fill: white, stroke: 0.4pt + _blue)
  content((x0 + 5.1, yl), anchor: "west", text(size: 6.5pt)[allocated to it, unused])
  rect((x0 + 8.3, yl - 0.15), (x0 + 8.7, yl + 0.15), fill: _grey, stroke: 0.4pt + _ink.lighten(40%))
  content((x0 + 8.8, yl), anchor: "west", text(size: 6.5pt)[free])
})

#figure(
  _frag-fig,
  caption: [A 24-slot pool under three allocation policies. Thick lines mark allocation boundaries (rows a, b,
  b′) or block boundaries (row c). (a) Reserving the maximum, 8 slots, per sequence: 10 slots hold tokens,
  14 are internal fragmentation, and nothing more fits. (b) Exact contiguous reservations for four requests;
  (b′) after B and D finish, 11 slots are free but the largest hole has 7, so an 8-token request E cannot be
  placed: external fragmentation. (c) The same requests in a paged pool of six 4-slot blocks after B and D
  finish and E is admitted: E's tokens live in blocks 5 and 2, which need not be adjacent.],
) <fig:ch4-frag>

*Row (a): reserve the maximum.* Suppose the server's maximum length is 8 tokens, so each request reserves 8
slots: A gets slots 0–7, B gets 8–15, C gets 16–23. At the moment shown, A has 3 tokens, B has 5 and C has 2.
Then $3 + 5 + 2 = 10$ slots hold tokens and $24 - 10 = 14$ slots — 58% of the pool — are reserved but unused:
internal fragmentation. A fourth request must be turned away, although more than half the pool is empty.

*Rows (b) and (b′): exact reservations.* Now be generous to the contiguous scheme and suppose every request
announced its final length in advance, so we reserve exactly that: A needs 6, B 4, C 7 and D 4. Placing each in
the first hole that fits gives A = 0–5, B = 6–9, C = 10–16, D = 17–20, and slots 21–23 are free (row b). No
internal fragmentation at all. Then B and D finish (row b′). The free slots are 6–9 (a hole of 4) and 17–23
(a hole of 7, because D's slots merged with the old free ones): 11 free slots in total. A new request E
needs 8. Eleven is more than eight, but no hole has eight slots, and a contiguous buffer must sit in one hole: E is
refused. That is external fragmentation. To admit E we would have to compact — copy C's 7 tokens down to slots
6–12, opening a hole of 11 at 13–23 — and do so in every layer.

*Growth.* Rows (b) and (b′) also show the growth problem. In row (b), suppose A, against its own forecast,
needs a 7th token. Slot 6 belongs to B, so A cannot grow in place; it must move to a hole of at least 7 slots,
and the only hole, 21–23, has 3. A is stuck until something else finishes.

*Row (c): paging.* Cut the same 24 slots into six *blocks* of 4 slots, numbered 0 to 5, and let a sequence own
any set of whole blocks, in any order, keeping a small table that lists its blocks. A's 6 tokens need
$ceil(6 \/ 4) = 2$ blocks, B's 4 need 1, C's 7 need 2 and D's 4 need 1: six blocks, so all four requests fit.
Say A got blocks 0 and 1, B block 2, C blocks 3 and 4, D block 5. When B and D finish, blocks 2 and 5 are free.
E needs $ceil(8 \/ 4) = 2$ blocks; there are 2 free blocks, and *any* two will do, adjacent or not. E's table
might read $(5, 2)$: its tokens 0–3 are in block 5 and tokens 4–7 in block 2, as row (c) shows. Nothing is
copied, and nobody needed to know a length in advance — each sequence takes one more block when its last block
fills. The waste is the unused tail of each sequence's last block: 2 slots for A, 1 for C, 0 for E, 3 in
total, and never more than 3 per sequence.

#check[
  In row (c), A now wants a 7th and an 8th token, and then a 9th. Which of these need a new block, and can the
  pool supply it? _Answer:_ tokens 7 and 8 (positions 6 and 7) fill A's block 1, which had 2 free slots, so
  they need nothing new. Token 9 (position 8) starts A's third block, but all six blocks are taken (A 2, C 2,
  E 2): the pool is genuinely full, with only C's single unused slot to spare. Paging removes *fragmentation*;
  it cannot create memory that is not there.
]

= Virtual memory in one page <sec:ch4-vm>

The fix in row (c) is not new. Operating systems faced exactly this problem — many programs of unknown and
changing size sharing one physical memory — and their answer, *virtual memory* with *paging*, has been the
standard design for decades. This section explains just enough of it to borrow it. (A full treatment is
listed under further reading at the end of the chapter.)

== Virtual and physical addresses

When a program on your laptop reads the byte at address 37, the number 37 is not a location in the DRAM chips.
It is a *virtual address*: a position in the program's own private, contiguous view of memory, which starts at
0 for every program. The location in DRAM where that byte actually lives has a different number, its
*physical address*. Hardware translates every virtual address the program uses into a physical one, on every
load and store, using a table that the operating system maintains for that program. Two programs can both use
virtual address 37 and reach different physical bytes; one program's contiguous array can be spread over
physical memory in pieces. The program never knows.

== Pages, frames and the page table

Translating every byte individually would need a table as large as memory. Instead, both address spaces are
cut into equal-size chunks. A chunk of virtual memory is a *page*; a chunk of physical memory of the same size
is a *page frame*, or just *frame*. Real pages are a few kilobytes (4 KiB is a common size), but the arithmetic
is the same for any size, so take a toy page size of $P = 16$ bytes.

A virtual address $a$ splits into a *virtual page number* and an *offset* within the page:

$ "vpn" = floor(a \/ P), quad "offset" = a op("mod") P. $ <eq:ch4-vpn>

#block(breakable: false)[
The *page table* of the program is an array indexed by virtual page number; entry $"vpn"$ holds the number of
the frame that page lives in. The physical address is that frame's start plus the offset:

$ "physical address" = "page_table"["vpn"] dot P + "offset". $ <eq:ch4-translate>
]

*Worked translation.* Let the page table be $(3, 8, 7, 1)$ — virtual page 0 lives in frame 3, page 1 in frame 8,
page 2 in frame 7, page 3 in frame 1. Translate virtual address 37:
$"vpn" = floor(37 \/ 16) = 2$, $"offset" = 37 - 2 dot 16 = 5$, $"page_table"[2] = 7$, so the physical address is
$7 dot 16 + 5 = 117$. Virtual addresses 32 to 47, sixteen consecutive bytes of the program's view, are
physical bytes 112 to 127; virtual address 48 is the start of virtual page 3, which lives in frame 1, at
physical address 16 — far away. Within a page, memory is contiguous; across pages, it can be anywhere.

The operating system also keeps a *free list*: a list of the frames that no page currently uses. When a program
needs more memory, the operating system pops a frame off the free list and writes its number into the next
page-table entry; when a program exits, its frames go back on the list.

== What paging buys

Every benefit of row (c) of @fig:ch4-frag is a benefit of paging:

- *No external fragmentation.* Every frame is the same size, and any free frame can back any page, so if
  there are $n$ free frames, a request for $n$ pages succeeds. Holes cannot be "too small".
- *Bounded internal fragmentation.* A region of $s$ bytes occupies $ceil(s \/ P)$ pages; only the last one
  can be partly empty, so the waste is less than one page per region.
- *Growth without copying.* A region grows by mapping one more page. Existing pages never move.
- *Sharing.* Two page tables can point to the *same* frame, so two programs can share memory without a copy;
  the operating system counts how many page tables point at each frame (a *reference count*) and frees the
  frame only when the count drops to zero.
- *Copy-on-write.* When a Unix process calls `fork()` to create a copy of itself, the child initially shares
  all of the parent's frames. A shared frame is copied only when one of the two processes tries to *write* to
  it — and only that frame. This trick is called *copy-on-write*.

The price is one level of *indirection*: to reach a byte, you first read a table entry, then use what you read
to compute the address. Processors make this cheap with dedicated hardware that caches recent translations; we
will have no such hardware for our table, and @sec:ch4-cost discusses what that costs.

== The analogy

Now replace "program" with "sequence" and "byte" with "token". The match is nearly one to one:

// A short table: keep it on one page.
#[
#show figure: set block(breakable: false)
#set figure.caption(position: top)
#figure(
  _tbl(
    (auto, auto),
    align: (left, left),
    table.header([*operating system (virtual memory)*], [*paged KV cache (this chapter)*]),
    [program (process)], [sequence],
    [virtual address $a$], [logical token position $ell$ in the sequence],
    [page size $P$ bytes], [block size $"BS"$ tokens],
    [virtual page number $floor(a \/ P)$], [logical block index $floor(ell \/ "BS")$],
    [offset $a op("mod") P$], [slot $ell op("mod") "BS"$],
    [physical page frame], [physical block in the pool (`k_pool`, `v_pool`)],
    [page table, one per program], [block table, one per sequence],
    [free list of frames], [free list of blocks (`_free`)],
    [reference count per frame], [reference count per block (`_ref`)],
    [`fork()` shares all frames], [`fork(seq)` shares all blocks],
    [copy-on-write of a shared page], [copy-on-write of a shared, partly filled last block],
    [translation in hardware, on every access], [translation in our kernel: one extra load per key],
  ),
  caption: [Virtual memory and the paged KV cache. Names in code font are those of `PagedKVCache`
  (#_sec("PagedKVCache")). Some operating-system mechanisms have no counterpart here: our cache never moves
  blocks out to disk, and there is no hardware translation cache.],
) <fig:ch4-analogy>
]

Two differences deserve a sentence. First, the operating system's paging is *still happening underneath*: the
pool is an ordinary array in our process's virtual memory. Our block table is a *second*, separate level of
translation, from token positions to blocks inside one big array, which we manage ourselves. Second, writes
are simpler for us than for an operating system: a sequence only ever *appends* tokens at its end, and never
rewrites old ones. That is why copy-on-write in our cache concerns only a sequence's *last* block; a full block
is never written again (#_sec("Sharing prefixes")).

@fig:ch4-block-table shows the whole picture for two sequences.

#let _bt-fig = cetz.canvas(length: 1cm, {
  import cetz.draw: *
  let w = 0.5
  let h = 0.42
  let rh = 0.58
  let xl = 1.2      // logical view
  let xt = 4.55     // block tables
  let tw = 0.55
  let xp = 7.3      // physical pool
  let y-of(r) = -r * rh
  // headers
  content((xl + 2 * w, 0.75), text(size: 7pt, weight: "bold")[logical view])
  content((xt + tw / 2, 0.75), text(size: 7pt, weight: "bold")[block tables])
  content((xp + 2 * w, 0.75), text(size: 7pt, weight: "bold")[physical pool (8 blocks)])
  // ---- logical rows: (sequence, logical block, first token, n tokens, row)
  let logical = (
    ("A", 0, 0, 4, 0), ("A", 1, 4, 4, 1), ("A", 2, 8, 2, 2),
    ("B", 0, 0, 4, 4), ("B", 1, 4, 2, 5),
  )
  let colors = (A: _blue, B: _green)
  let tables = (A: (0, 2, 4), B: (1, 3))
  content((xl - 0.95, y-of(1)), anchor: "center", text(size: 7pt, weight: "bold", fill: _blue)[A])
  content((xl - 0.95, y-of(1) - 0.32), anchor: "center", text(size: 6pt, fill: _ink)[10 tokens])
  content((xl - 0.95, y-of(4.5)), anchor: "center", text(size: 7pt, weight: "bold", fill: _green)[B])
  content((xl - 0.95, y-of(4.5) - 0.32), anchor: "center", text(size: 6pt, fill: _ink)[6 tokens])
  for (s, lb, first, n, r) in logical {
    let y = y-of(r)
    let col = colors.at(s)
    content((xl - 0.12, y), anchor: "east", text(size: 5.5pt, fill: _ink)[#lb])
    for i in range(4) {
      let x = xl + i * w
      let hot = s == "A" and first + i == 9
      rect((x, y - h / 2), (x + w, y + h / 2),
        fill: if i < n { col.lighten(70%) } else { white },
        stroke: if hot { 1.4pt + _orange } else { 0.4pt + col })
      if i < n { content((x + w / 2, y), text(size: 6.5pt, str(first + i))) }
    }
    // the table entry for this logical block
    let blk = tables.at(s).at(lb)
    let hot = s == "A" and lb == 2
    rect((xt, y - h / 2), (xt + tw, y + h / 2), fill: col.lighten(85%),
      stroke: if hot { 1.4pt + _orange } else { 0.5pt + col })
    content((xt + tw / 2, y), text(size: 7pt, weight: "bold", str(blk)))
    line((xl + 4 * w + 0.08, y), (xt - 0.08, y), stroke: 0.4pt + _ink.lighten(30%), mark: (end: ">", size: 0.12))
    line((xt + tw + 0.08, y), (xp - 0.1, y-of(blk)), stroke: 0.6pt + col, mark: (end: ">", size: 0.14))
  }
  // ---- physical pool: block -> (owner, first token, n tokens)
  let pool = (("A", 0, 4), ("B", 0, 4), ("A", 4, 4), ("B", 4, 2), ("A", 8, 2), none, none, none)
  for (b, e) in pool.enumerate() {
    let y = y-of(b)
    for i in range(4) {
      let x = xp + i * w
      if e == none {
        rect((x, y - h / 2), (x + w, y + h / 2), fill: _grey, stroke: 0.4pt + _ink.lighten(40%))
      } else {
        let (s, first, n) = e
        let col = colors.at(s)
        let hot = s == "A" and first + i == 9
        rect((x, y - h / 2), (x + w, y + h / 2),
          fill: if i < n { col.lighten(70%) } else { white },
          stroke: if hot { 1.4pt + _orange } else { 0.4pt + col })
        if i < n { content((x + w / 2, y), text(size: 5.5pt)[#s#(first + i)]) }
      }
    }
    content((xp + 4 * w + 0.12, y), anchor: "west",
      text(size: 6pt, fill: _ink)[block #b#if e == none [ (free)]])
  }
  // slot numbers above the pool
  for i in range(4) { content((xp + i * w + w / 2, 0.38), text(size: 5.5pt, fill: _ink)[slot #i]) }
  // annotation for token 9 of A
  content((xl - 1.4, y-of(8.4)), anchor: "west", text(size: 7pt)[
    token 9 of A: logical block $floor(9 \/ 4) = 2$, block table $[2] = 4$, slot $9 op("mod") 4 = 1$ #sym.arrow.r
    physical block 4, slot 1
  ])
})

#figure(
  _bt-fig,
  caption: [A paged cache with block size 4 and a pool of 8 blocks. Left: each sequence's tokens in logical order,
  cut into logical blocks. Middle: each sequence's block table. Right: the physical pool, where "A9" is token 9
  of sequence A. This is the state our `PagedKVCache` reaches from an empty pool when A and B are appended
  to one token at a time, alternately, until A has 10 tokens and B 6 (each new block is taken from the free
  list as soon as a sequence's last block is full). One slot stands for one token's $D$-element key in *every*
  KV head; the V pool has the same layout and uses the same table. The orange outlines trace the translation
  of token 9 of A.],
) <fig:ch4-block-table>

#check[
  In @fig:ch4-block-table, where do tokens 5 of B and 7 of A live? What is the next block B will get, and when?
  _Answer:_ B's token 5 is in logical block 1, slot 1; B's table entry 1 is 3, so block 3, slot 1. A's token 7
  is in logical block 1, slot 3, so block 2, slot 3. B's block 3 still has 2 free slots, so B gets a new block
  only at its 9th token (position 8); with blocks 5, 6, 7 free it will get one of them (which one is the free
  list's policy, #_sec("PagedKVCache")).
]

= The PagedAttention idea <sec:ch4-paged-idea>

Applying paging to the KV cache was proposed by Kwon et al. in "Efficient Memory Management for Large Language
Model Serving with PagedAttention" (SOSP 2023, arXiv:2309.06180), the paper that introduced the vLLM serving
system. *PagedAttention* is their name for the idea we now state precisely: store the KV cache in fixed-size
blocks, and write the attention kernel so that it reads keys and values *through the block table*. Our
implementation is a small one written for this book; it follows the idea, not vLLM's code.

== Blocks and block tables

A *block* is a fixed number of consecutive token slots of one sequence's cache: the *block size*, $"BS"$
tokens (16 in our benchmark's mixed batch). All blocks live in one preallocated *pool*, one array for keys and
one for values. Each sequence owns a *block table*: a list of block ids, entry $i$ being the block that holds
its tokens $i dot "BS"$ to $(i + 1) dot "BS" - 1$. Token $ell$ of a sequence lives in

$ "blk" = "table"[floor(ell \/ "BS")], quad "slot" = ell op("mod") "BS", $ <eq:ch4-block-slot>

exactly @eq:ch4-vpn and @eq:ch4-translate with tokens for bytes. Our pool has shape $("NB", H_"kv", "BS", D)$,
where $"NB"$ is the number of blocks; one block holds $"BS"$ consecutive tokens of *every* KV head. With
row-major storage, element $d$ of the key of token $ell$ in KV head $"kvh"$ sits at element offset

$ "off" = (("blk" dot H_"kv" + "kvh") dot "BS" + "slot") dot D + d $ <eq:ch4-pool-offset>

from the start of `k_pool` (the same offset in `v_pool` holds the value). Compare the contiguous layout of
Section 2.7.4.1, offset $((b dot H_"kv" + "kvh") dot L + ell) dot D + d$: the batch index $b$ has become the
block number, the length $L$ has become the block size, and the position $ell$ has become the slot. This is
the one formula for an address in the pool; the cache's code, its tests and the kernel all compute it. Inside a block, a key is still $D$ contiguous
elements, so the coalesced row reads of Chapter 3 survive unchanged. The kernel's header comment gives the same
two formulas (`decode_paged.metal`, lines 5–10; the kernel is #_sec("The paged decode kernel")).

The module that implements the cache opens with a summary of everything in these sections, in 22 lines:

#code-listing("src/metal_attention/kv_cache/paged.py", lines: "1–22")[
#numbered(1)[
````python
"""A paged KV cache: fixed-size blocks, a free list, per-sequence block tables.

Why paging? A contiguous cache must reserve memory for a sequence's MAXIMUM
length up front, or be copied whenever it grows. Serving many sequences of
unknown length that way wastes memory (internal fragmentation) and fragments
the free space (external fragmentation). Paging borrows the operating-system
trick: memory is a pool of equal-size BLOCKS (pages); a sequence owns a list
of block ids (its BLOCK TABLE, like a page table) and grows one block at a
time. The attention kernel translates "token l of sequence s" into
"block table[s][l // block_size], slot l % block_size".

Layout of the pools (one for K, one for V):
    pool[block, kv_head, slot, d]     shape (num_blocks, Hkv, block_size, D)
so one block holds `block_size` consecutive tokens of every KV head, and the
D-vector of one (head, token) is contiguous: the kernel's coalesced row read.

Sharing: fork() makes a child sequence that shares ALL of the parent's blocks
(reference counts go up), e.g. several completions of one prompt. Appending
to a sequence whose last block is shared first COPIES that block
(copy-on-write), so the other owners never see the new tokens. Full shared
blocks are never written again, so they stay shared forever.
"""
````
]
] <lst:ch4-paged-doc>

Lines 3–6 are @sec:ch4-memory, lines 6–10 are @sec:ch4-vm and @eq:ch4-block-slot, lines 12–15 are
@eq:ch4-pool-offset, and lines 17–21 are the sharing story that #_sec("Sharing prefixes") tells in full.

*Why put all heads of a token in one block?* The alternative, a separate set of blocks per KV head, would
need $H_"kv"$ times as many table entries, and $H_"kv"$ allocations instead of one each time a sequence grows by
a block. With the layout of line 13, one entry serves every KV head (the kernel's $H_"kv"$ threadgroups of a
sequence, one per KV head, all read the same 4 bytes, which then likely sit in a cache), and within a block,
head $"kvh"$'s $"BS"$ keys are $"BS" dot D$ contiguous elements — for $"BS" = 16$ and $D = 128$ in fp16, $16 dot 128 dot 2 = 4096$
contiguous bytes.

== Worst-case waste: less than one block per sequence <sec:ch4-waste>

*Claim.* A sequence of $n gt.eq 1$ tokens in a paged cache with block size $"BS"$ occupies $ceil(n \/ "BS")$
blocks and wastes at most $"BS" - 1$ token slots.

*Proof.* Blocks are taken only when a token has no slot: the first token of each block-sized group of
positions $0..("BS"-1)$, $"BS"..(2"BS"-1)$, … takes a new block, so the sequence holds exactly
$ceil(n \/ "BS")$ blocks, with capacity $"BS" dot ceil(n \/ "BS")$ slots. Write $n = q dot "BS" + r$ with
$0 lt.eq r < "BS"$. If $r = 0$ the capacity is exactly $n$ and the waste is 0. Otherwise the capacity is
$(q + 1) dot "BS"$ and the waste is $(q + 1) dot "BS" - n = "BS" - r lt.eq "BS" - 1$. $square$

So a batch of $B$ sequences wastes at most $B dot ("BS" - 1)$ slots, *whatever their lengths*, and no slot is
lost to external fragmentation because any free block can serve any sequence. Compare reserving the maximum,
which wastes $L_max - n$ slots per sequence — unbounded relative to $n$.

*Worked number: the mixed batch.* With $"BS" = 16$, the bound for 8 sequences is $8 dot 15 = 120$ slots. The
actual waste is smaller, because six of the eight lengths are multiples of 16. Only 1500 and 3000 are not:
$1500 = 93 dot 16 + 12$, so the sequence takes 94 blocks and wastes $16 - 12 = 4$ slots, and
$3000 = 187 dot 16 + 8$, so it takes 188 blocks and wastes 8. The total is
$16 + 32 + 64 + 94 + 128 + 188 + 256 + 512 = 1290$ blocks $= 20640$ slots for 20628 tokens: 12 wasted slots,
$12 \/ 20640 = 0.06%$ of the allocation. For `llama3-8b` that is $12 times 4096 = 49 thin 152$ bytes, which
is exactly the difference between the measured `allocated_kv_bytes` ($84 thin 541 thin 440$) and `real_kv_bytes`
($84 thin 492 thin 288$) of the `llama3-8b` paged row of `mixed_batch` in `results/decode_paged.json`. The
ratio $65536 \/ 20640 = 3.18$ of padded to paged allocation is the same on all three shapes, because it depends
only on the lengths. The padded cache, by contrast, wastes $44 thin 908$ slots.

If you are willing to assume that a sequence's length is equally likely to end at any slot of its last block,
the average waste is $("BS" - 1) \/ 2$ slots per sequence — half a block. That assumption is ours, for intuition;
the worst-case bound needs no assumption.

== Choosing the block size <sec:ch4-block-size>

The block size trades waste against bookkeeping.

- *Small blocks* waste less (at most $"BS" - 1$ slots per sequence) but need more table entries,
  $ceil(n \/ "BS")$ per sequence, and the kernel crosses a block boundary — a jump to an unrelated part of the
  pool — every $"BS"$ keys.
- *Large blocks* need fewer table entries and keep more keys contiguous, but waste up to $"BS" - 1$ slots per
  sequence, and make sharing coarser (#_sec("Sharing prefixes")): two sequences can share only whole blocks.

The table itself is tiny either way. An 8192-token sequence with $"BS" = 16$ needs $8192 \/ 16 = 512$ entries
of 4 bytes, 2048 bytes, next to $33 thin 554 thin 432$ bytes of `llama3-8b` K and V per layer: $0.006%$.
What matters, then, is how the block size affects the kernel's speed, and that is an empirical question:
#_sec("Results") measures block sizes from 8 to 256 and finds that it makes little difference on our machine.

== What it costs: indirection <sec:ch4-cost>

In the contiguous kernel, the address of key $ell$ is pure arithmetic on $ell$. In the paged kernel, it is
arithmetic on a value that must first be *loaded from memory*: $"table"[floor(ell \/ "BS")]$. A load whose
address depends on the result of an earlier load is a *dependent load*; the second load cannot even be issued
until the first one returns. This is the indirection of virtual memory, paid in software on every key the kernel
reads. Two things make it cheap in practice: the table is small, and consecutive keys share the same entry
($"BS"$ keys per entry), so the same 4 bytes are read again and again and are likely to stay in a cache.

How cheap is "cheap" must be measured, not argued. On a single sequence, comparing the paged kernel with the
contiguous version 6 at the same split count, the measured difference ranges from $-5.6%$ to $+10.3%$ over all
three shapes, four lengths (1024 to 32768) and six block sizes (`overhead` rows of
`results/decode_paged.json`). #_sec("Results") reports those numbers shape by shape and interprets them.
Set that against @fig:ch4-mixed-time, where the paged cache made a mixed batch 2.2 to 3.0 times *faster*: a
few percent of indirection buys the right to read only real tokens.

#pitfall[
  Paging does not make attention over *one* sequence faster: the kernel still reads every one of the
  sequence's keys and values, now with an extra lookup. Its wins come from *many* sequences: memory that is
  not wasted can hold more sequences, and a batch need not be padded to its longest member. If you benchmark
  a paged cache on a single sequence and see a small slowdown, nothing is wrong.
]

== Sharing comes for free <sec:ch4-sharing>

The block table gives one more gift, the one that makes paging more than a memory allocator. Because a
sequence reaches its tokens only through its table, two sequences whose tables list the *same* block share
those tokens without copying them. This *prefix sharing* matters whenever several sequences start with the
same tokens:

- *A shared system prompt.* Many services prepend the same instructions to every user's message. Every
  sequence begins with the same tokens, hence the same keys and values in every layer.
- *Parallel sampling.* A request may ask for several different completions of one prompt (generation picks
  each next token at random from the model's probabilities, so the completions differ). All of them share the
  prompt.
- *Beam search.* A decoding method that keeps the $k$ most probable partial sequences (the *beams*) at every
  step and extends each; beams that descend from the same earlier beam share its prefix.

Sharing needs two of the operating-system mechanisms of @fig:ch4-analogy. A *reference count* per block
records how many sequences hold it, so that a block returns to the free list only when the last one lets go.
And when a sequence appends to a block that others still hold, it must not change *their* tokens, so it first
gets a private copy of that block — the copy-on-write of @sec:ch4-vm. Because sequences only append, the only block that can ever
be written while shared is a sequence's partly filled *last* block; full blocks stay shared forever. The
operation that creates a sharing sequence is `fork`. #_sec("Sharing prefixes") builds all three, with a
worked example and a diagram.

#check[
  A server holds 4 completions of one 1000-token prompt, block size 16, and each completion has generated 20
  tokens so far. The server generates the first completion in the prompt's own sequence and creates the other
  three with `fork`, so there are exactly four sequences. How many blocks do they hold in total with sharing,
  and how many without?
  _Answer:_ the prompt fills $floor(1000 \/ 16) = 62$ full blocks plus 8 tokens of a 63rd. The 62 full blocks
  are shared by all four. The 63rd was shared too, but it was partly filled, so each completion's first
  append copied it (copy-on-write) — except the last one's, which found the reference count back at 1 and
  kept the original. Each completion then has $8 + 20 = 28$ tokens past the full blocks, which need
  $ceil(28 \/ 16) = 2$ private blocks. Total with sharing: $62 + 4 dot 2 = 70$ blocks. Without sharing,
  each sequence of 1020 tokens needs $ceil(1020 \/ 16) = 64$ blocks: $4 dot 64 = 256$ blocks. (If the prompt
  were kept as a fifth sequence, all four completions would copy, and the prompt's block 63 would remain:
  $62 + 1 + 4 dot 2 = 71$ blocks.)
]

That completes the idea. #_sec("PagedKVCache") builds it: the cache's data structures and every operation
on them, line by line, and a proof that the bookkeeping is always consistent.
