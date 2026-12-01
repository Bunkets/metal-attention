// part3.typ — Chapter 4, third part: the paged decode kernel (a diff against version 6 of Chapter 3), testing,
// results (paging overhead, mixed-length batch), bugs & lessons, summary, exercises, glossary, further reading,
// and the appendix with full solutions.
// Every number below comes from results/decode_paged.json (overhead and mixed_batch rows), from
// results/bandwidth.json summary.peak_read_gbps (83.6 GB/s, recall only), results/ab_summary.json
// (paged_bs16_vs_contiguous at L = 32768, the A/B aside in sec:pk3-overhead), or is arithmetic on those numbers
// shown in the text. Listings: `git show 1808ef2:<path>`, line ranges stated in each caption.
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
// Keep the unit "GB/s" on one line (a line may otherwise break after the slash).
#show "GB/s": it => box(it)

// Keep short callouts on one page (a callout split after its title reads badly).
#let key-idea(body) = block(breakable: false, width: 100%, _key-idea(body))
#let pitfall(body) = block(breakable: false, width: 100%, _pitfall(body))
#let check(body) = block(breakable: false, width: 100%, _check(body))

// A "lesson" block (this milestone logged no bugs, so the lessons come from design decisions).
#let lesson(title, body) = block(
  width: 100%,
  breakable: false,
  above: 1.1em,
  below: 0.9em,
  [
    #set par(justify: true)
    #text(font: sans-font, weight: "bold", size: 9.5pt)[#title]
    #v(-2pt)
    #body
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

= The paged decode kernel <sec:pk3-kernel>

We now have a cache whose tokens live in scattered blocks (#_sec("PagedKVCache")) and a block table that says where
each block is (#_sec("Kernel inputs")). What we need is an attention kernel that reads through that table. We do
not write one from scratch. Chapter 3 ended with version 6 (`decode_split_gqa_tg.metal` with vector loads), a
kernel we measured at 97–103% of the 83.6 GB/s read roof on the two Llama shapes at $L = 32768$. It splits the
keys across threadgroups (split-K), serves all query heads of a KV head from one threadgroup (GQA head chunks),
keeps an online-softmax state per head, and leaves the partial states to `decode_merge.metal`. Every one of those
ideas is independent of *where in memory* key $ell$ lives. So the paged kernel, `decode_paged.metal`, is version 6
with the address computation replaced — and nothing else. Its header comment says exactly this:

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_paged.metal", lines: "1–18")[
#numbered(1)[#show raw.where(block: true): set text(size: 7pt)
```cpp
// decode_paged.metal — split-K decode attention reading K/V through a BLOCK TABLE.
//
// Same algorithm as decode_split_gqa_tg.metal (version 6, Ch. 3): split-K,
// GQA head chunks inside one threadgroup, online softmax, vector loads.
// What changes is only HOW the address of key l is found. In a contiguous
// cache, row l of KV head kvh of sequence b sits at a fixed stride:
//     ((b * Hkv + kvh) * L + l) * D
// In a paged cache it lives in whichever block the block table says:
//     blk  = block_table[b][l / BS]          (one extra dependent load)
//     addr = ((blk * Hkv + kvh) * BS + l % BS) * D
// Every sequence in the batch may have a different length (lengths[b]); a
// split that starts past the end of its sequence just reports "no keys"
// (m = -inf), which the merge rule ignores.
//
// Template: T, D, GROUP, HPT, BS (block size), VEC.
// Inputs:  q (B, Hq, D); k_pool, v_pool (NB, Hkv, BS, D);
//          block_table (B, MB) int32; lengths (B,) int32; Hq, MB, chunk (int); scale
// Outputs: part_m, part_z (B*Hq, S); part_acc (B*Hq, S, D) — merged by decode_merge.metal
```]] <lst:pk3-header>]

Two new template constants and inputs appear: `BS`, the block size, is a compile-time constant, like `D` and
`GROUP`; `block_table` is the $(B, M)$ table of #_sec("Kernel inputs"), where $M$ (`MB` in the code) is its width (the largest
number of blocks any sequence in the batch holds; shorter rows are padded with 0); `lengths` holds each sequence's
own number of tokens. `k` and `v` became `k_pool` and `v_pool`, of shape $("NB", H_"kv", "BS", D)$.

== Two code changes and one new situation

The cleanest way to see what paging costs in code is to compare the two files mechanically. Running
`diff decode_split_gqa_tg.metal decode_paged.metal` at commit `1808ef2` and ignoring comment lines and the renaming
`k` $->$ `k_pool`, `v` $->$ `v_pool`, the diff contains the new inputs (`block_table`, `lengths`, `MB`, and `BS` as
a template constant, replacing the input `L`) and two changed computations:

+ *Per-sequence length.* `L` is no longer a kernel argument shared by the whole batch; each threadgroup reads its
  own sequence's length from `lengths[b]`.
+ *Address via the block table.* The offset of key $ell$ is computed from a block id loaded from `block_table`,
  instead of from a fixed stride.

A third difference is not in the code but in the inputs:

3. *Empty splits are expected.* When sequences of different lengths share one launch, some threadgroups get no
  keys at all, and the kernel must handle that.

Everything else — the thread layout, the per-head state `qv`, `m`, `z`, `acc`, the compile-time head loop
(bug \#14 of Chapter 3), the vector loads, the merge of the team states through threadgroup memory, the output
format of the partial states, and the second kernel `decode_merge.metal` — is byte-for-byte the same. We take
the three in turn.

== Change 1: each sequence has its own length

In version 6, the key range of a threadgroup was computed from the scalar argument `L`:

#code-listing("src/metal_attention/kernels/decode_split_gqa_tg.metal", lines: "43–44")[
#numbered(43)[#show raw.where(block: true): set text(size: 7pt)
```cpp
uint l_begin = split * uint(chunk);
uint l_end = metal::min(uint(L), l_begin + uint(chunk));
```]] <lst:pk3-v6-range>

In the paged kernel, threadgroup $(b dot H_"kv" + "kvh", "split")$ first looks up the length of *its* sequence
$b$:

#code-listing("src/metal_attention/kernels/decode_paged.metal", lines: "39–41")[
#numbered(39)[#show raw.where(block: true): set text(size: 7pt)
```cpp
uint L = uint(lengths[b]);
uint l_begin = split * uint(chunk);
uint l_end = metal::min(L, l_begin + uint(chunk));
```]] <lst:pk3-paged-range>

This is one extra 4-byte load per *thread*, done once before the key loop, so its cost is negligible. Its
consequence is not: a batch can now mix a 256-token conversation with an 8192-token one in a single launch, and
each threadgroup reads only the real tokens of its own sequence. That is the whole point of the mixed-batch
experiment in @sec:pk3-mixed.

== Change 2: the address goes through the block table <sec:pk3-address>

Here is version 6's key loop header. `bkv` $= b dot H_"kv" + "kvh"$ numbers the (sequence, KV head) pairs, and
because the contiguous cache has shape $(B, H_"kv", L, D)$, the rows of one pair are one long run of $L dot D$
elements:

#code-listing("src/metal_attention/kernels/decode_split_gqa_tg.metal", lines: "59–61")[
#numbered(59)[#show raw.where(block: true): set text(size: 7pt)
```cpp
uint kv_base = bkv * uint(L) * D + lane * E;
for (uint l = l_begin + team; l < l_end; l += n_team) {
    uint off = kv_base + l * D;
```]] <lst:pk3-v6-addr>

And here is the paged kernel's version of the same lines, followed by the loads that use the offset:

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_paged.metal", lines: "56–67")[
#numbered(56)[#show raw.where(block: true): set text(size: 6.4pt)
```cpp
uint table_row = b * uint(MB);
for (uint l = l_begin + team; l < l_end; l += n_team) {
    uint blk = uint(block_table[table_row + l / BS]);                 // the indirection
    uint off = ((blk * Hkv + kvh) * BS + l % BS) * D + lane * E;
    float kk[E], vv[E];
    if (VEC) {
        vec<T, E> kx = *reinterpret_cast<const device vec<T, E>*>(k_pool + off);
        vec<T, E> vx = *reinterpret_cast<const device vec<T, E>*>(v_pool + off);
        for (int e = 0; e < E; ++e) { kk[e] = float(kx[e]); vv[e] = float(vx[e]); }
    } else {
        for (int e = 0; e < E; ++e) { kk[e] = float(k_pool[off + e]); vv[e] = float(v_pool[off + e]); }
    }
```]] <lst:pk3-paged-addr>]

Line 58 is address translation, exactly as an operating system does it (#_sec("Virtual memory")). The *logical*
position $ell$ splits into a block number $floor(ell \/ "BS")$ — the "page number" — and a slot $ell thick "mod"
thick "BS"$ — the "offset within the page". The block number indexes the sequence's row of the block table and
yields the *physical* block `blk`. Line 59 then computes where element `lane * E` of row (block `blk`, KV head
`kvh`, slot $ell thick "mod" thick "BS"$) lives in the pool: it is @eq:ch4-pool-offset with
$"blk" = "table"[b, floor(ell \/ "BS")]$ and $d = "lane" dot E$. Because a whole $D$-vector is still
contiguous, the SIMD-group's 32 lanes still read one contiguous row, each its own $E$-element slice — the same
coalesced read as in version 6. That is why `PagedKVCache` chose this pool layout (#_sec("PagedKVCache")): the
indirection changes *which* row is read, never *how* a row is read.

*A worked example.* Take $H_"kv" = 2$, $D = 64$ (so $E = D \/ 32 = 2$), $"BS" = 16$, and let sequence $b$'s
row of the block table be $(9, 4, 6, 0)$ with `lengths[b]` $= 40$. Where does lane 3 of a SIMD-group serving KV
head 1 read key $ell = 39$?

- Block number $floor(39 \/ 16) = 2$, slot $39 thick "mod" thick 16 = 7$; table entry 2 is physical block 6.
- $"off" = ((6 dot 2 + 1) dot 16 + 7) dot 64 + 3 dot 2 = (208 + 7) dot 64 + 6 = 13760 + 6 = 13766$.

So the lane reads elements 13766 and 13767 of `k_pool` (and of `v_pool`). Key $ell = 17$ would give block 4,
slot 1 and offset $((4 dot 2 + 1) dot 16 + 1) dot 64 + 6 = 9286$ — a *smaller* address for a *later* token. Nothing
in the formula requires physical blocks to be in order; that is the freedom paging buys. And the fourth table entry
(0) is never read: 40 tokens need $ceil(40 \/ 16) = 3$ blocks, the loop runs only while $ell < 40$, so
$floor(ell \/ 16) <= 2$. The 0 is padding, present only because some other sequence in the batch needs 4 blocks.
It happens to be a valid block id (block 0 may belong to someone else), which is harmless precisely because it is
never dereferenced.

#pitfall[
  *The padding value is not a sentinel.* `block_table` pads short rows with 0, which is a real block. The kernel is
  correct only because the guard $ell < L$ (from `lengths[b]`) keeps it from ever using a padded entry. If you
  change how `lengths` is built — say, pass the *allocated* length $"BS" dot ceil(L \/ "BS")$ instead of the
  token count — the kernel will silently attend to stale slots of the last block, or to another sequence's
  block 0. Exercise 4 asks what happens at the other extreme, a sequence of length 0.
]

*Why `l / BS` is cheap.* `BS` is a template constant, so the compiler sees, for example, `l / 16` and `l % 16`
with a literal 16. For the power-of-two block sizes we test and benchmark (8 to 256), division and remainder by a
known power of two can be done with a shift and a mask instead of a hardware divide. (The kernel does not require
a power of two; it only requires `BS` to be known at compile time. We have not inspected the generated code, so
take "shift and mask" as what a compiler is *able* to do, not something we verified.)

*The dependent load.* In version 6, the address of row $ell$ is pure arithmetic on $ell$; the GPU can issue the
loads of `k[off]` and `v[off]` immediately. In the paged kernel, `off` depends on `blk`, which is itself the
result of a memory load. The K and V loads cannot be *issued* until the `block_table` load has *returned*: this
is the dependent load of @sec:ch4-cost, and its latency adds to theirs instead of overlapping. Every key iteration of
every SIMD-group performs one such 4-byte table load (all 32 lanes of a SIMD-group ask for the same address).

How much can this cost? The table is tiny compared with the data it points to. For one sequence of $L$ tokens it
holds $ceil(L \/ "BS")$ entries of 4 bytes, while the K and V rows it describes hold
$2 dot H_"kv" dot L dot D dot 2$ bytes in fp16. For Llama-3.2-1B ($H_"kv" = 8$, $D = 64$) at $L = 32768$ with
$"BS" = 8$ that is $4096 dot 4 = "16,384"$ bytes of table against $"67,108,864"$ bytes of K and V, 0.024%. Each
table entry is also reused: all $"BS"$ keys of a block, and all $H_"kv"$ threadgroups of the sequence (one per KV
head), read the same entry. So the indirection adds essentially no DRAM *traffic*; whatever it costs must come from
*latency* and extra instructions — a longer chain of work per key, which the GPU hides only as well as it has
other SIMD-groups to switch to (Chapter 3's occupancy). @sec:pk3-overhead measures it.

#key-idea[
  *Indirection costs latency, not bandwidth.* A block table adds one 4-byte load per key per SIMD-group — a
  small, heavily reused table that is likely (we have not measured it) to be served from a cache — plus a few
  integer operations. It cannot change how many bytes of K and V the kernel
  moves; it can only lengthen the chain of dependent work that precedes each K/V load.
]

== The new situation: splits with no keys <sec:pk3-empty>

The wrapper launches the same grid for every sequence of the batch: $B dot H_"kv"$ threadgroups along $x$ and
$S$ splits along $y$, with $S$ chosen from the *longest* sequence (next section). A short sequence therefore owns
splits that begin past its end. Take the mixed batch of @sec:pk3-mixed on the Llama-3-8B shape: the longest
sequence has 8192 tokens, $S = 2$ and the chunk is 4096 keys. For the 256-token sequence, split 1 has
$ell_"begin" = 4096$ and $ell_"end" = min(256, 8192) = 256$, so the loop `for (l = l_begin + team; l < l_end; ...)`
runs zero times. Every SIMD-group of that threadgroup keeps its initial state $(m, z, "acc") = (-infinity, 0,
bold(0))$, the team merge combines empty states into an empty state, and the threadgroup writes
$"part_m" = -infinity$, $"part_z" = 0$, $"part_acc" = bold(0)$.

Chapter 3 built the merge so that this is harmless: the empty state is the *identity* of the merge. Both merges
weight a partial state by `rescale(m_j, M)`, which returns exactly 0 when $m_j = -infinity$ (`decode_common.metal`,
lines 27–29), so an empty split contributes nothing to $Z$ or to the output. No new code was needed: the paged
kernel relies on a property we proved in Chapter 3, for a reason that did not exist there. The one requirement is
that *some* split of every (sequence, head) sees at least one key; we return to that in Exercise 4.

== The wrapper: chunks of whole blocks <sec:pk3-wrapper>

`paged_decode_attention` in `ops/paged.py` prepares the launch. Its core mirrors version 6's wrapper, with one
addition, line 42:

#code-listing("src/metal_attention/ops/paged.py", lines: "36–50")[
#numbered(36)[#show raw.where(block: true): set text(size: 6.4pt)
```python
    group = Hq // Hkv
    nch = -(-group // MAX_HEADS_PER_THREADGROUP)
    hpt = -(-group // nch)
    assert threadgroup // 32 <= 8 and (threadgroup // 32) % nch == 0
    S = n_splits or choose_splits(max_len, B * Hkv)
    chunk = -(-max_len // S)
    chunk = -(-chunk // BS) * BS            # whole blocks per split
    S = -(-max_len // chunk)
    MB = block_table.shape[1]
    part_m, part_z, part_acc = _paged(
        inputs=[q, k_pool, v_pool, block_table, lengths, Hq, MB, chunk, scale],
        template=[("T", q.dtype), ("D", D), ("GROUP", group), ("HPT", hpt), ("BS", BS), ("VEC", vec)],
        grid=(B * Hkv * threadgroup, S, 1), threadgroup=(threadgroup, 1, 1),
        output_shapes=[(B * Hq, S), (B * Hq, S), (B * Hq, S, D)], output_dtypes=[mx.float32] * 3,
    )
```]] <lst:pk3-wrapper>

Lines 36–39 choose the head chunks exactly as version 6 does (at most 4 heads of state per thread, Chapter 3).
Line 40 uses the same `choose_splits` heuristic with the same $B dot H_"kv"$ head units; the one difference is
that the context length is `max_len`, the longest sequence (passed as a Python integer so the wrapper never has to
read a GPU array back). Line 41 is version 6's chunk length $ceil("max_len" \/ S)$. Line 42 then rounds the chunk
*up* to a multiple of the block size, and line 43 recomputes $S$, since a longer chunk may need fewer splits to
cover `max_len` (the same step as line 135 of `ops/attention.py`, version 6's wrapper:
`S = -(-L // chunk)  # drop splits that would be empty`). `-(-a // b)` is Python for $ceil(a \/ b)$ on
non-negative integers.

Three worked cases, by hand:

- $L = 1024$, $S = 4$, $"BS" = 16$: chunk $= 256$, already a multiple of 16; $S$ stays 4. The splits begin at
  keys 0, 256, 512, 768 — the same boundaries version 6 uses.
- $L = 1000$, $S = 4$, $"BS" = 16$: version 6 would use chunk $ceil(1000 \/ 4) = 250$; the paged wrapper rounds
  to 256 and $ceil(1000 \/ 256) = 4$. The splits begin at 0, 256, 512, 768 instead of 0, 250, 500, 750.
- $L = 100$, $S = 4$, $"BS" = 64$: chunk $25 -> 64$, and $ceil(100 \/ 64) = 2$: only two splits are launched.

Is the rounding needed for correctness? No: the kernel looks up the block of *every* key individually, so any
chunk length would give a correct result. What the rounding buys is that split boundaries coincide with block
boundaries, so no block is ever divided between two threadgroups and every threadgroup walks whole blocks. And it
has a pleasant side effect we exploit in testing: when $ceil(L \/ S)$ is *already* a multiple of `BS`, line 42
changes nothing, and the paged and contiguous kernels cut the keys at exactly the same places.

== Why the result can be bit-for-bit identical <sec:pk3-bitwise>

Suppose the paged kernel and version 6 run on the same query, the same K and V values (one laid out in blocks,
one contiguous), with the same $S$ and the same chunk length. Follow one thread of each.

+ Both compute the same `n_splits`, `b`, `kvh`, `lane`, `sg`, `hc`, `team`, `n_team`, and the same `l_begin` and
  `l_end` (the same chunk; `lengths[b]` equals version 6's `L`).
+ Both load the same `qv`, scaled by the same `scale`, and initialize the same state.
+ Both visit the same keys in the same order: $ell = ell_"begin" + "team", ell_"begin" + "team" + n_"team",
  dots$ The addresses differ, but by construction the values found there are the same fp16 numbers, and
  `float(...)` converts them identically.
+ Both then execute the same sequence of floating-point operations — the dot product, `simd_sum`, `max`,
  `rescale`, `exp`, the updates of `z` and `acc` — in the same order on the same operands, then the same team
  merge, then the same merge kernel over the same $S$ partial states.

IEEE floating-point arithmetic is deterministic: the same operations, in the same order, on the same operands,
round to the same results. So the outputs agree in every bit. When the chunk lengths differ — the $L = 1000$
case above — the split boundaries move, the merge combines *different* partial sums, and rounding differs in the
last bits. Both answers are then equally correct; they are just not identical.

#pitfall[
  *"Same source operations" is an argument, not a guarantee.* The two kernels are compiled separately. A compiler
  is allowed some freedom — for example, contracting `a * b + c` into a fused multiply-add rounds once instead of
  twice — and nothing in the language obliges it to make the same choice in two different functions. The argument
  above tells us what to *expect*; only the test of @sec:pk3-tests tells us it is *true* for these two compiled
  kernels on this toolchain (Metal via MLX 0.32.4 on macOS 15.6). If a future compiler breaks the identity without
  breaking correctness, the right fix is to fall back to a tolerance test, not to "fix" the kernel.
]

#check[
  Version 6 on a batch with $B = 2$ computes `kv_base = bkv * L * D + lane * E`. Why can the paged kernel not
  compute a per-threadgroup base address once, before the loop, and add `l * D` inside it?
  (_Answer:_ consecutive keys are contiguous only within a block. At every block boundary the next row may be
  anywhere in the pool, so the base must be looked up again — at least once per block, and in this kernel once
  per key, which is simpler and, as @sec:pk3-overhead shows, cheap.)
]

= Testing <sec:pk3-testing>

Milestone 4 has 118 tests: 15 in `tests/test_paged_cache.py`, which exercise the bookkeeping of #_sec("PagedKVCache")
and #_sec("Sharing prefixes") (7 parametrized round trips plus 8 single tests), and 103 in
`tests/test_paged_attention.py`, which exercise the kernel: $5 times 3 = 15$ bitwise-identity cases, $7 times 3
times 4 = 84$ variable-length cases, and 4 single tests. This section is about the second file. Its tests compare
the paged kernel against two different *oracles* — a trusted way to get the right answer — and each oracle catches
different mistakes.

== Oracle 1: the contiguous kernel, bit for bit <sec:pk3-tests>

#block(breakable: false)[#code-listing("tests/test_paged_attention.py", lines: "27–38")[
#numbered(27)[#show raw.where(block: true): set text(size: 7pt)
```python
@pytest.mark.parametrize("bs", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("S", [1, 2, 4])
def test_bitwise_identical_to_contiguous_when_splits_align(bs, S):
    # L = 1024 with S splits gives chunk = 1024 / S, a multiple of every block
    # size here, so both kernels visit keys in the same order: identical bits.
    L, Hq, Hkv, D = 1024, 12, 2, 128
    c, (s,) = filled_cache([L], Hkv, D, bs)
    q = mx.random.normal((1, Hq, D)).astype(mx.float16)
    k, v = c.gather(s)
    contiguous = att.decode_attention(q, k[None], v[None], variant="split_gqa_tg_vec", n_splits=S)
    paged = paged_decode(c, [s], q, n_splits=S)
    assert np.array_equal(np.asarray(contiguous), np.asarray(paged))
```]] <lst:pk3-bitwise-test>]

`filled_cache` (lines 15–24 of the same file) creates a `PagedKVCache` and appends 1024 random tokens to one
sequence. `c.gather(s)` (#_sec("Kernel inputs")) copies that sequence back into a contiguous $(H_"kv", L, D)$
array, and `k[None]` adds the batch axis. Both kernels then run with the same forced split count $S$, and line 38
demands `np.array_equal`: every one of the $12 times 128$ fp16 outputs identical in every bit. The shape is
Qwen2.5-1.5B's ($H_q = 12$, $H_"kv" = 2$, $D = 128$), so $G = 6$, two head chunks of 3 heads, and the team merge
inside each threadgroup is exercised too. The chunk lengths are $1024, 512, 256$ for $S = 1, 2, 4$, all
multiples of every tested block size 8–128, so by @sec:pk3-bitwise the identity should hold. It does, in all 15
cases.

Why is such a strict test worth having, when we already have a reference implementation? A tolerance test
catches gross mistakes. With random data the scores $q dot k \/ sqrt(D)$ spread over several units, so the
softmax weights are far from uniform and the heaviest keys carry many times $1 \/ 1024$ of the weight; dropping
even one of them typically moves some of the $12 times 128$ outputs by more than the test's float16 tolerance of
$2 times 10^(-3)$ (`ATOL`, line 12). What a tolerance cannot do is tell the *intended* computation from a
*slightly different* one that is also nearly right: split boundaries that moved (the $L = 1000$ case of
@sec:pk3-wrapper), keys handed to a different team so that the sums accumulate in a different order, an fp16
conversion done in a different place. Such changes alter only the last bits, and the reference test passes them
all. The bitwise test pins down that the paged kernel performs *exactly* version 6's operations, so any such
drift flips bits — and so, of course, does any dropped or misplaced key. Its weakness is the mirror image: it says nothing about cases where the two kernels
*should* differ, and it cannot detect a bug that both kernels share. That is what the second oracle is for.

#key-idea[
  *Bitwise identity is the strongest oracle you can get — when you can get it.* If a new kernel is the old,
  trusted kernel plus a change that should not alter the arithmetic, arrange the test so the arithmetic really is
  unaltered and demand equality of every bit. It catches mistakes far below any reasonable tolerance.
]

== Oracle 2: the reference, for variable lengths

#block(breakable: false)[#code-listing("tests/test_paged_attention.py", lines: "41–52")[
#numbered(41)[#show raw.where(block: true): set text(size: 7pt)
```python
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("lengths", [[1], [7], [16], [17], [1000], [1, 2, 3], [5, 300, 4096, 33]])
@pytest.mark.parametrize("group", [1, 4, 6, 8])
def test_variable_lengths_vs_reference(lengths, dtype, group):
    Hkv, D = 2, 64
    c, seqs = filled_cache(lengths, Hkv, D, 16, dtype, seed=len(lengths) + group)
    q = mx.random.normal((len(seqs), Hkv * group, D)).astype(dtype)
    out = np.asarray(paged_decode(c, seqs, q).astype(mx.float32))
    for i, s in enumerate(seqs):
        k, v = c.gather(s)
        want = ref.decode_attention(q[i:i + 1], k[None], v[None])[0]
        assert np.abs(out[i] - want).max() <= ATOL[dtype]
```]] <lst:pk3-varlen-test>]

Here the oracle is `reference.decode_attention`, the plain three-line softmax attention of Chapter 2, run separately
on each sequence's gathered K and V. The parameters are chosen to hit edges:

- *Lengths around the block size* ($"BS" = 16$): 1 (a single key, one slot of one block), 7, 16 (exactly one full
  block), 17 (one key spills into a second block), and 1000 (many blocks, last one partial).
- *Mixed lengths in one batch*: $(1, 2, 3)$, and $(5, 300, 4096, 33)$, where `max_len` $= 4096$ sets the split
  count, so the short sequences have many empty splits (@sec:pk3-empty).
- *Group sizes* 1, 4, 6, 8: one head chunk with 1 or 4 heads, and two chunks of 3 or 4 heads.
- *Three dtypes*, with tolerances `ATOL` (line 12) of $2 times 10^(-5)$ for float32, $2 times 10^(-3)$ for
  float16 and $1.6 times 10^(-2)$ for bfloat16, which keeps only 7 fraction bits (8 bits of precision, counting
  the implicit leading 1).

`test_many_sequences` (lines 55–62) adds a batch of 24 sequences with random lengths from 1 to 399.

== Forks and scattered blocks

Two tests check that the kernel follows the table wherever it leads. The first builds the situation of
#_sec("Sharing prefixes"):

#block(breakable: false)[#code-listing("tests/test_paged_attention.py", lines: "65–78")[
#numbered(65)[#show raw.where(block: true): set text(size: 7pt)
```python
def test_forked_sequences_attend_to_their_own_tokens():
    c = PagedKVCache(64, 16, 2, 64, mx.float32)
    root = c.new_sequence()
    c.append(root, mx.random.normal((2, 40, 64)), mx.random.normal((2, 40, 64)))
    a, b = c.fork(root), c.fork(root)
    c.append(a, mx.random.normal((2, 5, 64)), mx.random.normal((2, 5, 64)))     # COW of block 2
    c.append(b, mx.random.normal((2, 30, 64)), mx.random.normal((2, 30, 64)))
    seqs = [root, a, b]
    q = mx.random.normal((3, 8, 64))
    out = np.asarray(paged_decode(c, seqs, q))
    for i, s in enumerate(seqs):
        k, v = c.gather(s)
        assert np.abs(out[i] - ref.decode_attention(q[i:i + 1], k[None], v[None])[0]).max() <= 2e-5
    assert c.block_ids(a)[:2] == c.block_ids(root)[:2] == c.block_ids(b)[:2]   # prefix blocks shared
```]] <lst:pk3-fork-test>]

Let us trace the blocks by hand, using the LIFO free list of #_sec("PagedKVCache") (a fresh cache hands out
blocks 0, 1, 2, … in order). `root` gets 40 tokens: blocks 0 and 1 full, block 2 holding 8 tokens. Both forks share
$[0, 1, 2]$, so each of these blocks has reference count 3. Appending 5 tokens to `a` writes into slot 8 of the
shared partial block 2, so copy-on-write gives `a` a fresh block 3 (a copy of block 2) and drops block 2's count to
2; `a` is $[0, 1, 3]$. Appending 30 tokens to `b` does the same with block 4 (block 2's count drops to 1, owned by
`root` alone), fills its 8 free slots, then takes blocks 5 (16 tokens) and 6 (6 tokens): `b` is
$[0, 1, 4, 5, 6]$ with 70 tokens. One launch then serves three sequences of lengths 40, 45 and 70 whose first 32
tokens are *physically the same memory*. Line 78 checks the sharing; line 77 checks that each sequence nevertheless
sees exactly its own tokens.

The second, `test_scattered_blocks` (lines 81–94), makes the order of blocks in the pool disagree with their order
in the sequence. On a 32-block cache with $"BS" = 8$ it creates four one-block sequences (blocks 0, 1, 2, 3),
frees the second and the fourth (the free list's tail becomes $dots, 4, 1, 3$), and appends 20 tokens to a new
sequence. LIFO hands out 3, then 1, then 4: the new sequence's table is $[3, 1, 4]$, not sorted, and its first
block is physically *after* its second. The kernel's answer must still match the reference.

#check[
  Which of the tests above would still pass if line 58 of the kernel ignored the table and used
  `blk = l / BS` (pretending block $i$ of every sequence is physical block $i$)? (_Answer:_ for a single sequence
  in a fresh cache, the table *is* the identity $[0, 1, 2, dots]$, so the bitwise test and the single-sequence
  reference tests would pass. The fork test (sequence `b` lives in $[0, 1, 4, 5, 6]$), the scattered-blocks test
  and every multi-sequence test that checks values would fail. A test whose input makes the indirection trivial cannot test the
  indirection — the same reason the benchmark lays its blocks out backwards, @sec:pk3-results.)
]

== What the tests do not cover

Honesty about gaps is part of testing. None of the tests uses a sequence of length 0 (the smallest length is 1;
Exercise 4 shows what would happen). Every tested block size is a power of two. And all offsets in the kernel are
32-bit `uint`s, as in version 6: an fp16 pool with more than $2^32$ elements (8 GiB) would overflow them — not
reachable on our 8 GB machine, but a limit to remember on a bigger one.

= Results <sec:pk3-results>

Two experiments in `bench/decode_paged.py` answer the two questions a skeptic would ask: *what does the
indirection cost?* and *what does paging buy?* All numbers come from `results/decode_paged.json`, measured on AC
power with the hot-GPU protocol of Chapter 3. Its metadata records the working tree as `7abc061-dirty`: the M2
commit `7abc061` plus the then-uncommitted M3 and M4 code, which was committed as `a0b60be` and `b7849cf`; the
JSON itself was committed with the M4 code in `b7849cf`. (Git cannot reconstruct a dirty working tree, so that
link rests on the order of events, not on a check.) Between `b7849cf` and `1808ef2` — the commit this chapter
quotes — git shows the paged kernel, the wrapper, version 6, the merge kernel and the benchmark script unchanged;
only `PagedKVCache` gained the `_write` and `_copy_block` storage hooks, which are not on any timed path.

== The cost of the indirection <sec:pk3-overhead>

*Setup.* One sequence ($B = 1$) of length $L in {1024, 4096, 16384, 32768}$ on each of the three model shapes,
fp16. For each, the contiguous version 6 and the paged kernel with block sizes 8, 16, 32, 64, 128 and 256 run with
the *same* split count $S$ (`choose_splits(L, H_kv)`). Because $L$ is a power of two and $S$ is too, every chunk
$L \/ S$ is a multiple of every block size, so — by @sec:pk3-bitwise — the two kernels do *identical arithmetic*
and differ only in how they compute addresses. Whatever time difference we see is the price of the indirection
and nothing else. Each implementation is timed in 3 interleaved rounds (bug \#15 of Chapter 3); a round's number
is the median of 10 samples of 8 back-to-back calls; the reported time is the median of the three rounds. The
overhead is $t_"paged" \/ t_"contiguous" - 1$.

One more detail of the setup matters. `contiguous_to_paged` (below) lays the blocks out in the pool in *reversed*
order, and the table maps logical block $i$ to physical block $"NB" - 1 - i$:

#block(breakable: false)[#code-listing("bench/decode_paged.py", lines: "32–43")[
#numbered(32)[#show raw.where(block: true): set text(size: 7pt)
```python
def contiguous_to_paged(k, v, bs):
    """Lay a (1, Hkv, L, D) cache out as blocks in REVERSED pool order (so the
    block table really is an indirection, not the identity)."""
    _, Hkv, L, D = k.shape
    nb = -(-L // bs)
    pad = nb * bs - L
    kp = mx.pad(k[0], [(0, 0), (0, pad), (0, 0)]).reshape(Hkv, nb, bs, D).transpose(1, 0, 2, 3)[::-1]
    vp = mx.pad(v[0], [(0, 0), (0, pad), (0, 0)]).reshape(Hkv, nb, bs, D).transpose(1, 0, 2, 3)[::-1]
    table = mx.array([list(range(nb - 1, -1, -1))], dtype=mx.int32)
    kp, vp = mx.contiguous(kp), mx.contiguous(vp)
    mx.eval(kp, vp, table)
    return kp, vp, table
```]] <lst:pk3-reversed>]

Line 38 reshapes the $(H_"kv", L, D)$ cache into $(H_"kv", "nb", "bs", D)$, moves the block axis first to get the
pool layout, and `[::-1]` reverses the blocks; line 40 builds the matching table $["nb" - 1, dots, 1, 0]$. Why
not keep the identity order? Even with an identity table a KV head's rows are not contiguous across blocks —
head `kvh`'s block $i + 1$ starts $H_"kv" dot "BS" dot D$ elements after its block $i$, past the other heads'
rows — but every table entry would equal its own index, so a kernel that ignored the table would still produce
the right answer, and the benchmark could not tell. Reversing the blocks makes the table a real permutation and
makes consecutive logical blocks run backwards through memory.

#figure(
  placement: auto,
  image("../../results/plots/m4_paging_overhead.svg", width: 100%),
  caption: [Paging overhead: time of the paged kernel relative to the contiguous version 6 with the same split
    count, for block sizes 8–256 (log scale) and four context lengths, fp16, one sequence. Medians of 3
    interleaved rounds, `overhead` rows of `results/decode_paged.json`. Zero means "as fast as contiguous".],
) <fig:pk3-overhead>

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, center, right, right, right, right, right),
    table.header([Shape], [$L$], [$S$], [contig. (µs)], [contig. GB/s], [min], [median], [max]),
    [Llama-3.2-1B], [1024], [4], [79.7], [26.3], [+2.7%], [+4.0%], [+4.8%],
    [], [4096], [16], [174.9], [48.0], [+4.0%], [+5.0%], [+5.7%],
    [], [16384], [16], [453.5], [74.0], [+7.2%], [+8.1%], [+10.3%],
    [], [32768], [16], [846.6], [79.3], [+6.4%], [+7.5%], [+10.2%],
    [Qwen2.5-1.5B], [1024], [4], [73.5], [14.3], [−5.6%], [−5.1%], [+3.2%],
    [], [4096], [16], [115.3], [36.4], [+1.6%], [+2.5%], [+2.9%],
    [], [16384], [64], [285.8], [58.7], [+4.3%], [+5.2%], [+5.8%],
    [], [32768], [64], [481.1], [69.7], [+7.1%], [+8.7%], [+10.2%],
    [Llama-3-8B], [1024], [4], [94.4], [44.5], [+1.7%], [+2.8%], [+4.1%],
    [], [4096], [16], [256.7], [65.3], [+1.2%], [+1.6%], [+8.0%],
    [], [16384], [16], [819.7], [81.9], [+2.2%], [+2.9%], [+3.6%],
    [], [32768], [16], [1605.9], [83.6], [+1.3%], [+2.2%], [+3.5%],
  ),
  caption: [The data of @fig:pk3-overhead. "Contig." is version 6; "min", "median", "max" are the paging
    overhead over the six block sizes 8–256. GB/s is compulsory KV bytes $\/$ time, as in Chapter 3.],
) <tab:pk3-overhead>

*What the data say.* Of the 72 paged measurements (3 shapes $times$ 4 lengths $times$ 6 block sizes), 67 are
slower than contiguous and 5 are faster; the slowest is $+10.3%$ (Llama-3.2-1B, $L = 16384$, $"BS" = 8$), the
median over all 72 is $+3.8%$. Reading @tab:pk3-overhead row by row:

- *Llama-3-8B* pays least: $+1.2%$ to $+4.1%$ everywhere except one point ($+8.0%$ at $L = 4096$,
  $"BS" = 16$). At $L = 32768$ the paged kernel runs at 80.7–82.5 GB/s against the contiguous 83.6 GB/s — which
  happens to equal the 83.6 GB/s read roof measured in Chapter 0. A long-context decode step through a block
  table is within a few percent of the memory roof.
- *Llama-3.2-1B* and *Qwen2.5-1.5B* pay more as $L$ grows. Llama-3.2-1B's medians are $+4.0%$ and $+5.0%$ at
  $L = 1024$ and 4096, then $+8.1%$ and $+7.5%$ at 16384 and 32768; Qwen's rise from $+2.5%$ at 4096 to $+5.2%$
  and $+8.7%$.
- *The block size barely matters.* Within one (shape, $L$) the six block sizes span 1.3 to 3.7 percentage points
  in all but two cases (Llama-3-8B at 4096 and Qwen at 1024), and there is no consistent trend from 8 to 256:
  for Llama-3.2-1B at $L = 32768$, $"BS" = 8$ is the worst ($+10.2%$) but $"BS" = 256$ ($+8.3%$) is worse than
  16 ($+6.4%$). Fewer, larger blocks mean fewer *distinct* table entries, but every key still does one table
  load, so that is roughly what we should expect.

*The negative values.* At $L = 1024$ on Qwen, five of six block sizes are 3.5–5.6% *faster* than contiguous. It
would be tempting to explain this, and we will not: the data do not support any explanation. Look at the raw round
medians in the JSON. The contiguous kernel measured 68.6, 73.5 and 111.8 µs in its three rounds. Its median,
73.5 µs, is its middle round; the 111.8 µs round does not move it. What matters is that the two remaining rounds,
68.6 and 73.5 µs, differ by 7% — more than the 5.6% "speed-up". The paged kernel with $"BS" = 16$ measured 70.8,
69.4 and 68.1 µs; its median, 69.4 µs, is within 1 µs of the contiguous kernel's best round. (The paged rows have
outlier rounds too: 99.0 µs for $"BS" = 256$, 76.7 µs for $"BS" = 8$.) At $L = 1024$ the Qwen step reads only about
1 MiB of K and V and takes some 70 µs, deep in the overhead-bound regime of Chapter 3, where one disturbed round
moves a median by several percent. We treat these points as noise (or a cache effect we have not measured), and
read the honest conclusion off the rest of the figure: at short $L$ the paging overhead is too small to measure
with three rounds.

#key-idea[
  *Report spreads, not only medians.* A median of three rounds ignores one bad round, but it is no more precise
  than the disagreement of the other two. Here the baseline's two good rounds differ by 7%, so "paging is 5.6%
  faster" is not a finding. The JSON keeps
  `round_medians_s` for every row precisely so that a reader can check.
]

#aside("Checked again: interleaved A/B sessions")[
  A single three-round session leaves the size of a few-percent effect uncertain, so the overhead at the long end
  was re-measured later
  as an *interleaved A/B ratio*: in each of 15 rounds the paged kernel ($"BS" = 16$, reversed blocks) and the
  contiguous version 6 with the same split count are timed back to back (order alternating; 8 calls per evaluation;
  fp16, $B = 1$, batched timing), and the median of the per-round ratios $"time(paged)" \/ "time(contiguous)"$ is
  taken. This was repeated in 5 sessions about an hour apart on 2026-12-01, on AC power and a quiet machine
  (`results/ab_summary.json`). At $L = 32768$ the median of the 5 session medians is $+6.6%$ on Qwen2.5-1.5B
  (sessions $+4.8%$ to $+7.6%$) and $+0.8%$ on Llama-3-8B (sessions $+0.1%$ to $+2.4%$), against $+7.1%$ and
  $+1.9%$ for $"BS" = 16$ in the data of @tab:pk3-overhead. Paging was slower in every session on both shapes. So the
  ordering holds — a few percent on Qwen, about one percent on Llama-3-8B — and even the smaller cost is a real
  cost, not noise. Every such comparison in the book is in `results/ab_summary.json` (per-session files in
  `results/ab/`, figure `results/plots/ab_ratios.svg`); the script is `bench/ab_sessions.py`. Chapter 7, section “How sure are the headline claims?”, explains the method and reads every comparison.
]

== What the indirection costs, in numbers <sec:pk3-cost>

Let us put the largest consistent overhead into units we can reason about. Llama-3.2-1B at $L = 32768$:
the contiguous kernel takes 846.6 µs, the paged one with $"BS" = 8$ takes 932.7 µs, a difference of 86.0 µs.

- *Not bandwidth.* The table is $32768 \/ 8 = 4096$ entries, 16,384 bytes. Even if every byte came from DRAM
  once, at 83.6 GB/s that is $"16,384" \/ (83.6 times 10^9) = 0.196$ µs — 0.2% of the 86.0 µs we are
  explaining.
- *Per key.* This shape has $G = 32 \/ 8 = 4$, so one head chunk ($"NCH" = 1$): each key row of each KV head is
  processed by exactly one SIMD-group, which performs one table load for it. That is $H_"kv" dot L = 8 dot
  32768 = "262,144"$ SIMD-group key iterations per step. The extra time is $86.0 "µs" \/ "262,144" approx 0.33$
  ns per key iteration, against $846.6 "µs" \/ "262,144" approx 3.2$ ns per key iteration for the whole
  contiguous kernel.

So the indirection adds roughly a tenth to the cost of each key iteration of this shape. Why more here than on
Llama-3-8B, which also has $"NCH" = 1$? One plausible contributor is that Llama-3.2-1B has $D = 64$: each K or V
row is 128 bytes instead of 256, so the fixed per-key work (table load, address arithmetic, the dependency wait)
is spread over half as many bytes. But Qwen has $D = 128$ and still pays $+7$–$10%$ at $L = 32768$ (it differs
from Llama-3-8B in $H_"kv"$, in $"NCH" = 2$ and in $S = 64$ instead of 16). We have not run an experiment that
separates these factors, so we do not claim a cause; Exercise 8 asks you to design one.

== What paging buys: a mixed-length batch <sec:pk3-mixed>

*Setup.* Eight sequences with lengths 256, 512, 1024, 1500, 2048, 3000, 4096 and 8192 — a plausible snapshot of a
server's batch — on each shape, fp16. Three ways to run one decode step for all eight:

- *paged ($"BS" = 16$)*: a `PagedKVCache` holding exactly the real tokens, one launch of the paged kernel with
  per-sequence lengths;
- *contiguous, padded: ours v6*: a $(8, H_"kv", 8192, D)$ cache, every sequence padded to the longest, one launch of
  version 6 with $L = 8192$;
- *contiguous, padded: `mx.fast` SDPA*: the same padded cache through MLX's built-in attention.

The padded variants attend over all 8192 positions of every sequence; the benchmark fills the padding with random
numbers and applies no mask. That is not a correct attention for the short sequences — a real server would need a
mask or per-sequence lengths — but it is exactly the *work* a padded cache implies, and work is what we are
timing. Timing as before, with 4 calls per sample.

#figure(
  placement: auto,
  image("../../results/plots/m4_mixed_batch.svg", width: 96%),
  caption: [A batch of 8 sequences (256…8192 tokens), fp16. Left: time of one decode step. Right: KV memory
    allocated ($1 "MB" = 10^6$ bytes); the black line marks the bytes of the real tokens. `mixed_batch` rows of
    `results/decode_paged.json`.],
) <fig:pk3-mixed>

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right),
    table.header([Shape], [Implementation], [time (µs)], [vs paged], [KV MB], [GB/s read]),
    [Llama-3.2-1B], [paged, BS 16], [706.2], [1.00×], [42.27], [59.8],
    [], [padded, v6], [1719.3], [2.43×], [134.22], [78.1],
    [], [padded, SDPA], [1811.9], [2.57×], [134.22], [74.1],
    [Qwen2.5-1.5B], [paged, BS 16], [425.3], [1.00×], [21.14], [49.7],
    [], [padded, v6], [936.5], [2.20×], [67.11], [71.7],
    [], [padded, SDPA], [950.2], [2.23×], [67.11], [70.6],
    [Llama-3-8B], [paged, BS 16], [1124.4], [1.00×], [84.54], [75.1],
    [], [padded, v6], [3408.1], [3.03×], [268.44], [78.8],
    [], [padded, SDPA], [3275.8], [2.91×], [268.44], [81.9],
  ),
  caption: [The data of @fig:pk3-mixed. "vs paged" is time $\/$ paged time. "KV MB" is the allocated K+V
    memory ($1 "MB" = 10^6$ bytes). "GB/s read" divides the bytes each implementation actually reads (the real tokens for paged, the
    whole padded cache for the others) by its time.],
) <tab:pk3-mixed>

*Memory.* As computed in @sec:ch4-waste, the paged cache allocates within 0.06% of the real bytes (12 slack
slots in 20,640), while the padded cache allocates 3.18 times the real bytes, on all three shapes. This is the
padding waste of #_sec("The memory problem"), eliminated up to less than one block per sequence, exactly as
#_sec("The PagedAttention idea") promised.

*Time.* The paged step is 2.20–3.03 times faster than the padded version 6 and 2.23–2.91 times faster than padded
SDPA. Decode attention is memory-bound (Chapter 2), so the first-order model is: time $=$ bytes read $\/$
bandwidth. Paging reads 3.18 times fewer bytes. If it read them at the *same* bandwidth, it would be 3.18 times
faster. It is not quite, and the last column of @tab:pk3-mixed shows why: the decomposition

$ t_"padded" / t_"paged" = ("bytes"_"padded" / "bytes"_"paged") dot ("GB/s"_"paged" / "GB/s"_"padded") $

gives, for Llama-3-8B with v6, $3.18 dot 75.1 \/ 78.8 = 3.03$, and for Qwen, $3.18 dot 49.7 \/ 71.7 = 2.20$ —
exactly the measured ratios. (Strictly, the paged kernel reads the 20,628 real tokens, $"65,536" \/ "20,628" =
3.177$ times fewer than the padded kernels; the allocation ratio, 3.175, is a hair lower because of the 12 slack
slots, which are allocated but never read.) The paged kernel saves all the bytes but
reads its smaller working set at a lower bandwidth: 75.1 GB/s on Llama-3-8B, 59.8 on Llama-3.2-1B and 49.7 on Qwen.

Why lower? Here is an inference from the code, not a measurement. The split count is chosen from `max_len` $=
8192$ (@lst:pk3-wrapper, line 40), so the short sequences get mostly empty splits. On Qwen, `choose_splits` with
$L = 8192$ and 16 head units gives $S = 8$ with chunks of 1024 keys, and a sequence of $L_i$ tokens has only $ceil(L_i \/ 1024)$ non-empty
splits: $1 + 1 + 1 + 2 + 2 + 3 + 4 + 8 = 22$ per KV head, 44 of the 128 threadgroups. On the Llama shapes $S = 2$
with chunks of 4096: $1 + 1 + 1 + 1 + 1 + 1 + 1 + 2 = 9$ per KV head, 72 of 128 threadgroups, and the 16
threadgroups of the 8192-token sequence each walk 4096 keys while the 256-token sequence's walk 256. Fewer busy
threadgroups and uneven work per threadgroup are exactly the "supply" limit on occupancy of Chapter 3, and Qwen,
with the fewest busy threadgroups, has the lowest bandwidth. The padded kernel, by contrast, gives all 128
threadgroups the same work. Choosing $S$ from the *total* number of real tokens rather than from the longest
sequence might recover some of this; Exercise 5 asks you to think it through.

#pitfall[
  *Two benchmarks, two block layouts.* In the overhead experiment the blocks are reversed on purpose. In the mixed
  batch, the `PagedKVCache` is fresh and its LIFO free list hands out blocks 0, 1, 2, … in order, so each
  sequence's blocks are physically consecutive. The mixed-batch numbers therefore show what paging buys with a
  *tidy* pool. A pool fragmented by hours of allocation and freeing was not measured here; the reversed-order
  experiment of @sec:pk3-overhead suggests the indirection itself costs a few percent.
]

*How close to the hardware?* The relevant ceiling for a memory-bound kernel is the 83.6 GB/s read bandwidth
measured in Chapter 0. The single-sequence paged kernel reaches 80.7–82.5 GB/s on Llama-3-8B at $L = 32768$, i.e.
96–99% of it. In the mixed batch the paged kernel runs at 49.7–75.1 GB/s (59–90% of the roof) but moves only the
real tokens, so in wall-clock terms it beats padded kernels that run at 70.6–81.9 GB/s (84–98% of the roof):
running near the roof is worthless if most of the bytes are padding.

= Bugs and lessons <sec:pk3-bugs>

Every earlier chapter told the story of real bugs from `PROGRESS.md`. This one cannot, and we will not invent
any: the log records no bugs for Milestone 4. Its only entry for the milestone is the result — the paged kernel
"bitwise identical to contiguous v6 when splits align", paging overhead "+1…+10%", and the mixed-batch speed-up.
(Later interleaved A/B sessions put the overhead at $L = 32768$ at $+6.6%$ on Qwen and $+0.8%$ on Llama-3-8B,
@sec:pk3-overhead.) Bugs \#1–\#15 belong to Milestones 0–3, and \#16–\#18 to Milestone 6.

That is not luck, and the reasons are worth more than a bug story. Here are the design decisions that left no
room for bugs, and the general lessons behind them.

#lesson[Lesson 1: change a trusted kernel by the smallest possible diff.][
  The paged kernel was not written; it was *derived* from version 6, which had already passed the Milestone 3 test suite (632 tests, per `PROGRESS.md`) and survived the
  performance bugs of Chapter 3 (\#12 and \#14 among them). The diff is two small code changes, each small enough to verify
  by reading. In particular the head loop keeps its compile-time bound (line 68 says so in a comment), so bug
  \#14 — a runtime loop bound that pushed register arrays out of registers — could not come back. *Lesson:* the
  less new code, the fewer new bugs; when a new feature is a change of addressing, keep everything else
  literally identical.
]

#lesson[Lesson 2: make the strongest oracle available.][
  Because the diff does not touch the arithmetic, a bit-for-bit comparison with version 6 was *possible*, and
  `test_bitwise_identical_to_contiguous_when_splits_align` makes it so by choosing lengths and split counts whose
  chunks are whole blocks. A tolerance test alone could not tell a moved split boundary or a changed
  accumulation order from the intended computation (@sec:pk3-tests). *Lesson:* before choosing a tolerance, ask whether the test can be arranged so that no
  tolerance is needed.
]

#lesson[Lesson 3: make sure the experiment exercises what it claims to measure.][
  A freshly filled cache gives every sequence an identity block table. Benchmarking the indirection with such a
  table would have measured a table whose every entry equals its own index — a *fake indirection*: a kernel
  that ignored the table would pass and run the same addresses. `contiguous_to_paged` reverses the blocks so
  that the table is a real permutation, and the same idea appears in the tests (`test_scattered_blocks`, the fork test). *Lesson:*
  for every experiment, ask "what input would make this measurement trivially pass?" and make sure you are not
  using it.
]

#lesson[Lesson 4: compare like with like.][
  The overhead experiment forces the contiguous kernel to the same split count as the paged one and uses lengths
  where the chunks agree, so both do the same arithmetic. Without that, a difference in time could come from a
  different split count — which Chapter 3 showed can change time by large factors (bug \#11) — rather than from
  paging. *Lesson:* hold every variable fixed except the one you are measuring; here, the address computation.
]

#lesson[Lesson 5: read the spread before believing the median.][
  The Qwen $L = 1024$ points say paging is up to 5.6% faster; the baseline's two good rounds differ by 7%,
  more than the effect (@sec:pk3-overhead). Interleaved rounds, introduced after bug \#15 of Chapter 3, are what made this visible.
  *Lesson:* a result that contradicts the mechanism (an extra load making a kernel faster) is first a question
  about the measurement.
]

#lesson[Lesson 6: leave seams for the next milestone.][
  All of `PagedKVCache`'s bookkeeping — free list, reference counts, fork, copy-on-write — is independent of what
  a block *contains*. Two small methods, `_write` and `_copy_block` (#_sec("PagedKVCache")), are the only code
  that writes the pools. Milestone 5's quantized paged cache overrides those two (plus its constructor and the
  test helper `gather`) and inherits all the bookkeeping unchanged. *Lesson:* separate the policy (who owns which block) from the
  mechanism (how bytes are stored), and the next feature reuses the policy for free.
]

= Summary <sec:pk3-summary>

- *The problem.* A contiguous KV cache per sequence must reserve memory for the maximum length (internal
  fragmentation), leaves free memory in unusable pieces (external fragmentation), and must be copied to grow.
- *The idea.* Borrow virtual memory: split the cache into fixed-size *blocks* in a shared pool; each sequence
  owns a *block table* that maps its logical block $i$ to a physical block. Waste is less than one block per
  sequence.
- *The data structure.* `PagedKVCache` keeps a LIFO free list and a reference count per block. `fork` shares all
  blocks by incrementing counts; `append` copies a block only when it must write into a *shared, partially filled*
  last block (copy-on-write). Full shared blocks are never written, so they stay shared. The invariants:
  reference count $=$ number of sequences holding the block; free list $=$ blocks with count 0.
- *The kernel.* `decode_paged.metal` is version 6 plus two code changes — per-sequence lengths, and the address
  $(("table"[b, floor(ell \/ "BS")] dot H_"kv" + "kvh") dot "BS" + ell thick "mod" thick "BS") dot D$ through one
  dependent 4-byte load per key — and one new situation, empty splits, which the merge's identity element
  absorbs. The wrapper rounds
  chunks up to whole blocks.
- *Testing.* When split boundaries align, the paged kernel is *bitwise identical* to version 6 — a much stronger
  oracle than a tolerance. Reference tests cover variable lengths, block boundaries, group sizes, dtypes, forks
  with copy-on-write, and scattered blocks: 118 tests in all.
- *Cost.* With the same splits and a deliberately reversed block order, paging costs a median $+3.8%$ over 72
  points: $+1.2%$ to $+10.3%$ on the 67 points where it is slower, and between $-5.6%$ and $+3.2%$ at Qwen
  $L = 1024$, where the baseline's rounds were too noisy to resolve any difference. It is almost independent of
  the block size from 8 to 256. Interleaved A/B sessions at $L = 32768$, $"BS" = 16$ confirm it is a real cost:
  $+6.6%$ on Qwen and $+0.8%$ on Llama-3-8B (medians of 5 sessions), slower in every session. The table adds essentially no
  traffic; the cost is latency and instructions. Llama-3-8B at $L = 32768$ runs at 80.7–82.5 GB/s through the
  table.
- *Benefit.* For 8 sequences of 256–8192 tokens, the paged cache allocates 3.18 times less memory than a padded
  one and the decode step is 2.2–3.0 times faster than padded version 6 or padded SDPA.
- *Method.* Derive new kernels from trusted ones by minimal diffs; test with the strongest oracle you can arrange;
  make benchmarks exercise the feature for real; read spreads before medians.

= Exercises <sec:pk3-exercises>

Exercises marked *easy* check that you can apply a definition; *medium* ones need a short derivation, careful
reading of the code, arithmetic on our measurements, or a small piece of code; *hard* ones ask you to design a
mechanism or reason about code not covered in this chapter. Do not run
benchmarks while anything else is using the GPU (bug \#15 of Chapter 3). Full solutions are in Appendix A.

#exercise("easy")[
  *Fragmentation by hand.* A server reserves a contiguous buffer of 16 token slots for every sequence. Three
  sequences currently hold 3, 9 and 14 tokens. (a) How many slots are reserved, how many used, and what fraction
  is internal fragmentation? (b) The same sequences in a paged cache with block size 4: how many blocks, how many
  slots, how much waste? (c) Check your answer to (b) against the bound "less than one block per sequence".
  (d) What are the waste and the number of block-table entries with block size 1, and with block size 16?
]

#exercise("easy")[
  *Address translation.* Use @eq:ch4-pool-offset on the Llama-3.2-1B shape ($H_"kv" = 8$, $D = 64$) with
  $"BS" = 16$ and a sequence whose block-table row is $(3, 7, 1)$ and whose length is 37. (a) Compute the offset
  read by lane 5 of a SIMD-group serving KV head 6 for keys $ell = 0$ and $ell = 20$. (b) Which logical keys
  live in physical block 1, and in which slots? (c) For comparison, compute the contiguous offset of key 20 for
  the same lane and head in a $(1, 8, 37, 64)$ contiguous cache (version 6's formula). (d) With chunk $= 16$,
  which table entries does the key loop read in split 1, and in split 2?
]

#exercise("easy")[
  *Splits and chunks.* Using `choose_splits` (Chapter 3: `want` $= max(1, ceil(128 \/ n))$, result
  $max(1, min("want", ceil(L \/ 256)))$) and lines 40–43 of `ops/paged.py`: (a) give $S$ and the chunk for one
  Llama-3-8B sequence ($H_"kv" = 8$) of length 32768 with $"BS" = 16$. (b) Give $S$ and the chunk for one Qwen
  sequence of length 1000 with $"BS" = 16$ and `n_splits=4`; would the bitwise test pass for this case? (c) For
  the Qwen mixed batch of @sec:pk3-mixed ($B = 8$, $H_"kv" = 2$), give $S$, the chunk, and the number of
  threadgroups that receive no keys.
]

#exercise("medium")[
  *A sequence with no tokens.* `new_sequence()` creates a sequence of length 0, and nothing in
  `paged_decode_attention` prevents it from appearing in a batch next to longer ones (only `max_len >= 1` is
  asserted). (a) Trace what the paged kernel and `decode_merge.metal` compute for its heads. What value is
  written to the output? (b) Propose two different fixes, one in Python and one in the merge kernel, and say which
  you prefer.
]

#exercise("medium")[
  *Choosing the block size.* (a) For the mixed batch of @sec:pk3-mixed, compute the number of blocks, the wasted
  slots and the padded block-table size in bytes ($B dot M dot 4$, with $M$ the table width) for block sizes 16 and 256. On the
  Llama-3-8B shape, how many bytes of KV memory does each waste? (b) Assume a sequence's length modulo $"BS"$ is
  uniformly distributed. What is the expected waste per sequence, in slots? (c) What does @fig:pk3-overhead say
  about the *time* cost of each choice? (d) Give one reason not to choose a very small block size (say 1) and one
  not to choose a very large one (say 4096). (e) The mixed-batch analysis suggests choosing $S$ from the total
  number of real tokens rather than from `max_len`. Describe such a rule and what it would do on the Qwen mixed
  batch.
]

#exercise("medium")[
  *Copy-on-write by hand.* A fresh `PagedKVCache(8, 4, ...)` (8 blocks, block size 4). Execute: create `p` with `new_sequence()`; append 6 tokens to `p`; fork `c` from `p`; append 1 token to `c`; append 3 tokens to `p`;
  `free_sequence(p)`. After each step give the block lists of `p` and `c`, the reference counts of all blocks in
  use, and the free list (as a Python list, last element popped first). Which block would the next allocation
  return?
]

#exercise("medium")[
  *Invariants for a new operation.* A server wants to branch a conversation at an earlier point: a new method
  `fork_prefix`, called with a sequence `seq` and a count `n`, creates a child that shares only the first `n`
  tokens of `seq`. (a) Write it in the style of `fork`. (b) Using
  the invariants (I1)–(I4) of #_sec("Freeing"), prove that it preserves them. (c) Prove that after `fork_prefix`
  neither the parent's nor the child's later appends can change a token the other one can read — including when
  `n` is not a multiple of the block size and the parent already holds tokens beyond position `n` in the shared
  block.
]

#exercise("medium")[
  *Estimate the indirection overhead.* (a) For the Llama-3-8B shape at $L = 32768$ with $"BS" = 8$, compute the
  KV bytes, the table bytes, and the number of SIMD-group key iterations per decode step. (b) From
  @tab:pk3-overhead and the JSON (paged $"BS" = 8$: 1627.1 µs), compute the extra time per key iteration and
  compare with Llama-3.2-1B's 0.33 ns. (c) Qwen at $L = 32768$ has $G = 6$, so $"NCH" = 2$: how many table loads
  does it perform per key row, and per decode step? (d) Design an experiment, using only the existing kernels and
  benchmark scaffolding, that would tell whether $D$, $"NCH"$ or $S$ explains the larger overhead of the smaller
  shapes. What would each hypothesis predict?
]

#exercise("medium")[
  *Probing the bitwise test.* (a) A colleague changes line 42 of `ops/paged.py` to round the chunk *down* to
  whole blocks: `chunk = (chunk // BS) * BS`. Does `test_bitwise_identical_to_contiguous_when_splits_align` still
  pass? Find an input to `paged_decode_attention` for which the change crashes, and one for which it silently
  changes the split count. (b) Describe a kernel bug that the bitwise test would catch but that
  `test_variable_lengths_vs_reference` in float16 might miss, and explain why. (c) Describe a bug that *neither*
  test would catch.
]

#exercise("medium")[
  *Implement `truncate(seq, n)`.* Add a method to `PagedKVCache` that keeps only the first `n` tokens of a
  sequence (e.g. to discard rejected tokens in speculative decoding, or to backtrack). (a) Write it, releasing
  blocks that are no longer needed. (b) Argue that it works when the new last block is shared with another
  sequence, and when it holds stale tokens beyond position `n`. (c) Write two tests in the style of
  `tests/test_paged_cache.py`.
]

#exercise("hard")[
  *Prefix sharing by hashing.* `fork` shares a prefix only when the program *knows* two requests are related.
  Design a mechanism that discovers sharing automatically: when a new request arrives with prompt tokens
  $t_0, t_1, dots$, it should reuse any existing blocks that hold the same prefix. (a) What key would you hash, and
  why must the key of block $i$ depend on *all* tokens before it, not just the tokens in block $i$? (b) Why
  should only *full* blocks be shareable this way? (c) How do reference counts and the free list change? What
  should happen to a hashed block whose count drops to 0? (d) What happens on a hash collision, and how would you
  make it impossible to return wrong tokens? (e) Write the signatures of the new methods.
]

#exercise("hard")[
  *Paging other caches.* (a) Suppose each K or V row is stored not as $D$ fp16 numbers but compressed: `ROW_BYTES`
  bytes of small integer codes in one array, plus `NG` scale values and `NG` zero-point values per row in two
  further arrays (one pair per group of elements). In a contiguous cache of capacity `cap` tokens, all of these
  arrays are indexed by the same row number $(b dot H_"kv" + "kvh") dot "cap" + ell$. Which arrays must be
  paged, what is the paged row index, and which methods of `PagedKVCache` must a subclass override? (Milestone
  5's quantized cache is organized this way; lines 79–90 of `decode_quant.metal` at `1808ef2` show its answer.)
  (b) Another kind of attention keeps a single *latent* cache of shape $(B, L, C)$ shared by all heads — one row
  of $C$ numbers per token — and its kernel copies tiles of `TILE` consecutive rows into threadgroup memory before
  using them. Sketch the changes needed to read this cache through a block table. What relation between `TILE`
  and `BS` makes the staging copy simplest, and why?
]

= Glossary <sec:pk3-glossary>

#glossary(
  ([Address translation], [Turning a logical position (token $ell$ of a sequence) into a physical location: block
    $"table"[b, floor(ell \/ "BS")]$, slot $ell thick "mod" thick "BS"$.]),
  ([Beam search], [A decoding method that keeps several candidate continuations of one prompt; candidates share
    their common prefix and diverge later — a use of fork and copy-on-write.]),
  ([Bitwise identity], [Two computations producing results equal in every bit. Possible for floating point only
    when both perform the same operations in the same order on the same operands.]),
  ([Block], [A fixed-size piece of the KV pool holding `BS` consecutive tokens of every KV head of one sequence
    (or of several, when shared). Plays the role of a memory page.]),
  ([Block size (BS)], [The number of token slots per block; a compile-time constant of the paged kernel.]),
  ([Block table], [Per sequence, the list of physical block ids holding its logical blocks $0, 1, dots$; passed to
    the kernel as a $(B, M)$ int32 array padded with 0.]),
  ([Compaction], [Moving live buffers together so that free holes merge; a copy, with every pointer to a moved
    buffer updated.]),
  ([Copy-on-write (COW)], [Delaying the copy of shared data until someone writes to it; here, copying a shared,
    partially filled last block before appending to it.]),
  ([Dependent load], [A memory load whose address depends on the value returned by an earlier load; its latency
    cannot overlap with the earlier one.]),
  ([Empty split], [A split whose key range starts past its sequence's end; it reports the identity state
    $(-infinity, 0, bold(0))$, which the merge ignores.]),
  ([External fragmentation], [Free memory broken into pieces too small or scattered to satisfy a request, though
    their total would suffice.]),
  ([Fork], [Creating a new sequence that shares all of another's blocks, by copying its block table and
    incrementing reference counts.]),
  ([Free list], [The list of blocks with reference count 0. Ours is LIFO: the most recently freed block is reused
    first.]),
  ([Indirection], [Reaching data through a stored pointer or index instead of a computed address; the block table
    is one level of indirection.]),
  ([Invariant], [A property of a data structure's state that holds between operations; each operation is proved
    to preserve it.]),
  ([Internal fragmentation], [Memory reserved for an owner but not used by it, e.g. a buffer sized for the
    maximum length, or the unused slots of a sequence's last block.]),
  ([Logical vs physical block], [Logical block $i$ is a sequence's tokens $i dot "BS"$ to $(i+1) dot "BS" - 1$;
    the physical block is the pool block that stores them, found through the block table.]),
  ([Oracle], [A trusted way to obtain the correct answer in a test: here the contiguous kernel (bitwise) and the
    reference implementation (with a tolerance).]),
  ([Padding waste], [Memory and work spent on positions that hold no real token, as when a batch is padded to its
    longest sequence.]),
  ([Page, page table], [In an operating system, a fixed-size unit of virtual memory and the per-process map from
    virtual pages to page frames. The KV cache's block and block table are the analogues.]),
  ([Page frame], [A page-sized chunk of physical memory; the counterpart of a physical block in the pool.]),
  ([Parallel sampling], [Generating several completions of one prompt; all share the prompt's blocks.]),
  ([Pool], [The preallocated arrays `k_pool`, `v_pool` of shape $("NB", H_"kv", "BS", D)$ from which blocks are
    drawn.]),
  ([Prefix sharing], [Several sequences using the same physical blocks for a common beginning, such as a shared
    system prompt.]),
  ([Prefill], [The phase that processes a prompt's tokens before the first new token is generated.]),
  ([Reference count], [The number of sequences that hold a block. A block returns to the free list when its count
    reaches 0.]),
  ([Request], [A user's prompt plus generation settings sent to a server; it produces one sequence (or, with
    parallel sampling or beam search, several).]),
  ([Reservation waste], [Memory set aside for tokens a sequence has not produced (and may never produce).]),
  ([Sequence], [The tokens of a prompt followed by those generated so far; owns one block table.]),
  ([Serving], [Running a model to answer many users' requests at once, each a sequence that grows by one token per
    decode step.]),
  ([Slot], [One token's position inside a block, $ell thick "mod" thick "BS"$.]),
  ([Virtual vs physical address], [The address a program uses versus where the data actually is in memory;
    translation maps one to the other.]),
)

= Further reading <sec:pk3-further-reading>

- W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, I. Stoica. "Efficient Memory
  Management for Large Language Model Serving with PagedAttention." _SOSP_ 2023. arXiv:2309.06180. The paper that
  introduced paged KV caches and the vLLM serving system. It analyzes the fragmentation of contiguous caches,
  describes block tables, reference counting and copy-on-write, and discusses parallel sampling, beam search and
  shared prefixes — the ideas of this chapter, at the scale of a production server.
- R. H. Arpaci-Dusseau and A. C. Arpaci-Dusseau. _Operating Systems: Three Easy Pieces_. Arpaci-Dusseau Books,
  freely available online. The chapters on paging (introduction, faster translations with TLBs, smaller tables)
  explain address translation, page tables and their costs from first principles; the "free-space management"
  chapter covers fragmentation.
- R. E. Bryant and D. R. O'Hallaron. _Computer Systems: A Programmer's Perspective_, 3rd ed. Pearson, 2016.
  Chapter 9, "Virtual Memory": pages, page tables, address translation, and how `fork` uses copy-on-write to
  share a process's memory until one side writes — the same trick as `PagedKVCache.fork`.

#appendix[
= Solutions to exercises <sec:pk3-solutions>

#solution[
  (a) Reserved $3 dot 16 = 48$ slots, used $3 + 9 + 14 = 26$; internal fragmentation $22 \/ 48 = 45.8%$.

  (b) Blocks: $ceil(3 \/ 4) + ceil(9 \/ 4) + ceil(14 \/ 4) = 1 + 3 + 4 = 8$, i.e. 32 slots; waste
  $32 - 26 = 6$ slots ($1 + 3 + 2$), 18.8% of what is allocated.

  (c) Each sequence wastes at most $"BS" - 1 = 3$ slots: here 1, 3 and 2, all below 4. The total, 6, is below
  $3 dot 4 = 12$.

  (d) With block size 1: no waste at all, but 26 table entries (one per token), and every token is a separate
  "block" to look up. With block size 16: one block per sequence, 48 slots, the same 22 slots of waste as the
  contiguous reservation — a block as large as the maximum length *is* contiguous allocation, and only 3 table
  entries. Paging interpolates between the two extremes.
]

#solution[
  (a) $E = 64 \/ 32 = 2$, so lane 5 reads from element $5 dot 2 = 10$ of its row. Key 0: block number 0, slot 0,
  physical block 3: $((3 dot 8 + 6) dot 16 + 0) dot 64 + 10 = 480 dot 64 + 10 = 30730$. Key 20: block number
  $floor(20 \/ 16) = 1$, slot 4, physical block 7: $((7 dot 8 + 6) dot 16 + 4) dot 64 + 10 = 996 dot 64 + 10 =
  63754$.

  (b) Physical block 1 is logical block 2, i.e. keys 32–47; with length 37 only keys 32–36 exist, in slots 0–4.
  Slots 5–15 are allocated but unused (the sequence's internal fragmentation).

  (c) Version 6: `kv_base` $= "bkv" dot L dot D + "lane" dot E$ with $"bkv" = 0 dot 8 + 6 = 6$:
  $6 dot 37 dot 64 + 10 = 14218$; plus $20 dot 64 = 1280$: offset 15498. (Or with the header's formula,
  $((0 dot 8 + 6) dot 37 + 20) dot 64 + 10 = 242 dot 64 + 10 = 15498$.)

  (d) Split 1 covers keys $16, dots, 31$ ($ell_"begin" = 16$, $ell_"end" = min(37, 32) = 32$), all in logical
  block 1: it reads only entry 1 (physical block 7). Split 2 covers keys $32, dots, 36$ ($ell_"end" = min(37, 48)
  = 37$): only entry 2 (physical block 1). Because the chunk is a whole number of blocks, each split reads
  exactly one entry here.
]

#solution[
  (a) $n = B dot H_"kv" = 8$: want $= ceil(128 \/ 8) = 16$; $ceil(32768 \/ 256) = 128$; $S = 16$. Chunk
  $= 32768 \/ 16 = 2048$, a multiple of 16, unchanged; $S = 16$ again. ($8 times 16 = 128$ threadgroups.)

  (b) Forced $S = 4$: chunk $= ceil(1000 \/ 4) = 250$, rounded up to 256; $S = ceil(1000 \/ 256) = 4$. Splits
  start at 0, 256, 512, 768. Version 6 with `n_splits=4` uses chunk 250 and starts at 0, 250, 500, 750. The
  threadgroups combine different subsets of keys, so the partial sums round differently: the results agree to
  within rounding but not bitwise. The test would (most likely) fail, which is why it uses $L = 1024$.

  (c) $n = 8 dot 2 = 16$: want $= ceil(128 \/ 16) = 8$; $ceil(8192 \/ 256) = 32$; $S = 8$; chunk $= 1024$
  (a multiple of 16). Grid: $16 times 8 = 128$ threadgroups. Non-empty splits per KV head:
  $ceil(L_i \/ 1024) = 1, 1, 1, 2, 2, 3, 4, 8$ for the eight lengths, total 22; times 2 KV heads, 44. So
  $128 - 44 = 84$ threadgroups receive no keys.
]

#solution[
  (a) With `lengths[b]` $= 0$, every split has $ell_"end" = min(0, dots) = 0$, so no key loop runs. Every
  SIMD-group keeps $(-infinity, 0, bold(0))$; the team merge computes $M = -infinity$ and weights
  `rescale(-inf, -inf)` $= 0$ (the explicit test avoids $(-infinity) - (-infinity)$), so it writes
  $"part_m" = -infinity$, $"part_z" = 0$, $"part_acc" = bold(0)$ for every split. `decode_merge.metal` then computes
  $M = -infinity$, $Z = 0$, $o = bold(0)$ and writes $o \/ Z = 0 \/ 0$, which is NaN in IEEE arithmetic. The
  output for that sequence's heads is NaN. (Attention over zero keys is undefined, so there is no "right" number;
  NaN is at least loud.)

  (b) *Python:* in `paged_decode_attention`, reject such batches (`assert` all lengths $>= 1$ — requires reading
  `lengths`, which the wrapper avoids, so better in `paged_decode`, which knows the lengths as Python integers), or
  drop length-0 sequences from the batch and fill their outputs with zeros. *Kernel:* in the merge, write
  `Z > 0 ? o / Z : 0`. The Python check is preferable: a decode step for a sequence with no context is a bug in
  the caller, and silently returning zeros would hide it; but if a server legitimately batches empty sequences,
  the kernel guard is cheap.
]

#solution[
  (a) $"BS" = 16$: 1290 blocks, 20,640 slots, $20640 - 20628 = 12$ wasted slots; $M = 8192 \/ 16 = 512$, so the
  padded table is $8 dot 512 dot 4 = "16,384"$ bytes. $"BS" = 256$: blocks $1 + 2 + 4 + 6 + 8 + 12 + 16 + 32 =
  81$, 20,736 slots, 108 wasted ($1500 -> 1536$ wastes 36, $3000 -> 3072$ wastes 72); $M = 32$, table
  $8 dot 32 dot 4 = 1024$ bytes. On Llama-3-8B (4096 bytes per token): $12 dot 4096 = "49,152"$ bytes vs
  $108 dot 4096 = "442,368"$ bytes. Both negligible next to the 268.4 MB of the padded cache.

  (b) If the remainder $r = L thick "mod" thick "BS"$ is uniform on $0, dots, "BS" - 1$, the waste is
  $"BS" - r$ when $r > 0$ and 0 when $r = 0$. Its mean is $(1 \/ "BS") sum_(r=1)^("BS"-1) ("BS" - r) = ("BS" - 1)
  \/ 2$ slots — about half a block.

  (c) Almost nothing: within one shape and length, the six block sizes from 8 to 256 differ by a few percentage
  points without a consistent trend.

  (d) Very small: one table entry and one allocation per token, so every per-block cost is paid per token. Very
  large: the waste approaches the contiguous reservation ($("BS" - 1) \/ 2$ slots on average, about 2048 for
  $"BS" = 4096$), sharing happens only in whole huge blocks, and copy-on-write copies a huge block for one token.

  (e) For example: pick the number of threadgroups as before, but cut *every* sequence into chunks of a common
  length chosen from the total, $"chunk" approx ceil(sum_i L_i dot H_"kv" \/ 128)$ rounded to whole blocks, and
  launch $ceil("max_len" \/ "chunk")$ splits. On Qwen, $sum L_i = "20,628"$, so with 2 KV heads,
  $"20,628" dot 2 \/ 128 approx 322.3$, rounded up to whole blocks of 16: 336: the 8192-token sequence gets 25 splits, the
  256-token one 1, and busy threadgroups rise from 44 to about $2 dot sum_i ceil(L_i \/ 336) = 2 dot (1 + 2 + 4 + 5 +
  7 + 9 + 13 + 25) = 132$ — in a grid of $16 times 25 = 400$, most of which exit at once (launching only the busy
  (sequence, split) pairs would avoid that). Whether this is faster must be measured.
]

#solution[
  Initial free list `[7, 6, 5, 4, 3, 2, 1, 0]`; `pop()` takes from the end.

  *Append 6 to `p`:* slot 0 → allocate 0, write 4 tokens; slot 0 again → allocate 1, write 2. `p = [0, 1]`, length 6;
  counts $0: 1, 1: 1$; free `[7, 6, 5, 4, 3, 2]`.

  *`c = fork(p)`:* `c = [0, 1]`, length 6; counts $0: 2, 1: 2$; free unchanged.

  *Append 1 to `c`:* slot $6 thick "mod" thick 4 = 2 != 0$ and block 1 has count 2, so copy-on-write: allocate 2,
  copy block 1 into it, release block 1 (count 1), `c = [0, 2]`; write the token into slot 2 of block 2. Counts
  $0: 2, 1: 1, 2: 1$; free `[7, 6, 5, 4, 3]`.

  *Append 3 to `p`:* slot 2, block 1 has count 1 — no copy; write 2 tokens into slots 2–3 (length 8); slot 0 →
  allocate 3, write 1. `p = [0, 1, 3]`, length 9. Counts $0: 2, 1: 1, 2: 1, 3: 1$; free `[7, 6, 5, 4]`.

  *`free_sequence(p)`:* release 0 (count 1, stays in use by `c`), release 1 (count 0 → appended), release 3
  (count 0 → appended). Free `[7, 6, 5, 4, 1, 3]`; `c = [0, 2]` with counts $0: 1, 2: 1$.

  The next allocation pops 3 — the most recently freed block, as the LIFO comment intends.
]

#solution[
  (a)
  #block(breakable: false)[
  ```python
  def fork_prefix(self, seq: int, n: int) -> int:
      parent = self._seqs[seq]
      assert 0 <= n <= parent.length
      keep = -(-n // self.block_size)          # ceil(n / BS) blocks
      child = self.new_sequence()
      self._seqs[child] = _Seq(blocks=parent.blocks[:keep], length=n)
      for b in parent.blocks[:keep]:
          self._ref[b] += 1
      return child
  ```
  ]
  (b) *(I3)*: the child's table is a prefix of the parent's, which has no repeats. *(I1)*: by (I3) each block of
  that prefix occurs once in the child's table, so it gains exactly one holder, and the loop adds exactly one to its
  count; no other count changes. *(I2)*: every block in the prefix was held by the parent, so by (I1) its count was
  $>= 1$ and by (I2) it was not in $F$; it still has count $>= 2$ and is still not in $F$; $F$ is unchanged.
  *(I4)*: $|T_"child"| = "keep" = ceil(n \/ "BS")$. (I5) for the child follows because its token $ell < n$ is the
  parent's token $ell$, stored at $T_"parent" [floor(ell \/ "BS")] = T_"child" [floor(ell \/ "BS")]$.

  (c) `append` writes only into the sequence's *last* block, and only when that block is freshly allocated or has
  count 1 (otherwise it copies first). If $n$ is a multiple of `BS`, the child's next append starts a fresh block,
  and every shared block is full from the child's point of view. If not, the child's last block $x =
  T_"parent" ["keep" - 1]$ is shared, so $r(x) >= 2$ and the child's first append copies it (the parent's tokens
  beyond $n$ come along, but the child overwrites them before its length reaches them). The parent writes into $x$ only if $x$ is also *its* last block; then $r(x) >= 2$ and it copies too. Either way, after
  the copy the writer holds a block with count 1, which by (I1) no other sequence holds. Example with
  $"BS" = 4$: the parent holds 6 tokens in $[0, 1]$; `fork_prefix(p, 5)` gives the child $[0, 1]$ with length 5;
  block 1 has count 2, slot 1 holds the parent's token 5. The child's append (slot $5 thick "mod" thick 4 = 1$) and
  the parent's (slot 2) both copy block 1 first.
]

#solution[
  (a) KV bytes: $2 dot 8 dot 32768 dot 128 dot 2 = "134,217,728"$. Table: $32768 \/ 8 = 4096$ entries,
  16,384 bytes (0.012%). $G = 4$, $"NCH" = 1$: $8 dot 32768 = "262,144"$ SIMD-group key iterations.

  (b) $1627.1 - 1605.9 = 21.2$ µs extra, $21.2 "µs" \/ "262,144" approx 0.081$ ns per key iteration: a quarter of
  Llama-3.2-1B's 0.33 ns, against a contiguous $1605.9 "µs" \/ "262,144" approx 6.1$ ns ($D = 128$). Relative
  overhead: 1.3% vs 10.2%.

  (c) With $"NCH" = 2$, each key row of a KV head is processed by a team of 2 SIMD-groups, and each loads the table
  entry: 2 loads per key row, $2 dot H_"kv" dot L = 2 dot 2 dot 32768 = "131,072"$ per step.

  (d) Time paged vs contiguous at a fixed $L$ on synthetic shapes, varying one factor at a time: $D in {64, 128}$
  at fixed $H_"kv"$ and $G$ (if bytes per row matter, the overhead roughly halves at $D = 128$); $G = 4$ vs $G = 6$
  at fixed $D$ and $H_"kv"$ (if $"NCH"$ matters, it rises with two table loads per row); forced `n_splits` of 16 vs
  64 on one shape (if short chunks expose latency, it rises with $S$). Use interleaved rounds on an idle GPU and
  report the spread.
]

#solution[
  (a) For the test's inputs ($L = 1024$, $S in {1, 2, 4}$, $"BS" <= 128$) the chunk is already a multiple of
  $"BS"$, so rounding down changes nothing and the test passes — which is exactly why it cannot see this change.
  Crash: $L = 100$, $"BS" = 64$, `n_splits=4`: chunk $= 25$ rounds down to 0 and line 43 divides by zero
  (`ZeroDivisionError`). Silent change: $L = 1000$, $"BS" = 16$, `n_splits=4`: chunk $250 -> 240$, and
  $S = ceil(1000 \/ 240) = 5$ — five splits instead of four: still correct, just different.

  (b) Any change that keeps the mathematics but alters the rounding: say, keys handed to teams in a different
  order than version 6 (team $n_"team" - 1 - "team"$), or `acc` accumulated in `half` in one place. Outputs move by
  a few units in the last place of fp16 (more for `half`), which can stay below $2 times 10^(-3)$, but the bits flip. (A dropped key is a
  poor example: with random data it exceeds the tolerance, so both tests catch it.)

  (c) A bug shared by all three (e.g. the same wrong default `scale`), or one in a path neither test reaches: a
  length-0 sequence (Exercise 4), a non-power-of-two block size, a pool beyond $2^32$ elements.
]

#solution[
  (a)
  #block(breakable: false)[
  ```python
  def truncate(self, seq: int, n: int) -> None:
      """Keep only the first n tokens of seq."""
      s = self._seqs[seq]
      assert 0 <= n <= s.length
      keep = -(-n // self.block_size)        # blocks still needed: ceil(n / BS)
      for b in s.blocks[keep:]:
          self._release(b)
      del s.blocks[keep:]
      s.length = n
  ```
  ]
  (b) *Shared last block:* if block `keep - 1` is shared and $n$ is not a multiple of `BS`, the next `append` sees
  slot $n thick "mod" thick "BS" != 0$ and a count $> 1$, so it copies the block first: the other owner never sees
  the new tokens. If $n$ is a multiple of `BS`, the next append starts a fresh block anyway. (The chapter's
  statement "full shared blocks are never written" generalizes to "shared blocks are never written".) *Stale
  slots:* tokens beyond $n$ remain in the last block, but nothing reads them — the kernel and `gather` stop at
  `length` — and the next append overwrites them in order.

  (c) Test 1: append 10 tokens with $"BS" = 4$, truncate to 5, check `length == 5`, `len(block_ids) == 2`, the
  free count rose by 1, and `gather` equals the first 5 tokens; append 2 more and check `gather`. Test 2: append
  6, fork, truncate the child to 5, append 1 token to the child, and check that the parent's `gather` is unchanged
  (copy-on-write happened) and the child's is the first 5 tokens plus the new one.
]

#solution[
  (a) Hash block $i$ by the *entire prefix* up to its end, computed as a chain $h_i = H(h_(i-1), t_(i "BS"),
  dots, t_((i+1) "BS" - 1))$ with $h_(-1)$ a fixed seed. The K and V of a token depend on every earlier token
  (through attention in earlier layers), so two blocks with the same tokens but different prefixes hold different
  numbers; a key covering only block $i$'s tokens would share wrong data.

  (b) A partial block will still be written (appended to); sharing it would force copy-on-write on the next
  token, and its hash would change as it fills. Full blocks are immutable, so their hash is final.

  (c) Keep a dictionary `hash -> block id` for full blocks. On a new request, walk its prompt block by block; on a
  hit, append the block id to the new sequence's list and increment its count (exactly what `fork` does per
  block); at the first miss, allocate normally for the rest. When a block becomes full during `append`, insert
  its hash. When a hashed block's count reaches 0, either remove it from the dictionary and free it (simple), or
  keep it as a *cached* free block that can be revived by a later hit and is evicted (removed from the dictionary)
  only when the allocator needs it — e.g. least-recently-used first. The free list then holds two kinds of
  blocks, and `_alloc` must remove an evicted block's hash.

  (d) A collision would make two different prefixes share KV data — silently wrong output. Either use a
  cryptographic-strength hash so collisions are practically impossible, or store the block's tokens (or its
  parent's block id and its own tokens) with the entry and compare them on every hit.

  (e) For example: `lookup_prefix(tokens: list[int]) -> list[int]` (block ids of the longest cached full-block
  prefix), `new_sequence_with_prefix(tokens) -> tuple[int, int]` (sequence id and number of tokens already
  present), and a private `_register_full_block(seq, i)` called by `append` when a block fills.
]

#solution[
  (a) Paged, the row index becomes $("blk" dot H_"kv" + "kvh") dot "BS" + ell thick "mod" thick "BS"$ with
  $"blk" = "table"[b, floor(ell \/ "BS")]$ — the translation of @eq:ch4-pool-offset, but counting rows rather
  than elements, because a row is now `ROW_BYTES` bytes of codes plus `NG` scales and zeros. Everything indexed by
  row must be paged with the same layout and the same table: the K and V code arrays and the K and V scale and
  zero arrays, six arrays in all. A subclass must override `_write` and `_copy_block` (a copy-on-write must copy
  codes *and* their scales and zeros), the constructor (to build these pools), and `gather` (to dequantize);
  all the bookkeeping is inherited. Lines 82–88 of `decode_quant.metal` compute exactly this row index under its
  `PAGED` template flag.

  (b) Give the latent cache a pool of shape $("NB", "BS", C)$ (one shared "KV head") and a block table per
  sequence; pass `block_table`, `lengths` and `MB` as in the paged kernel; replace the row address
  $(b dot L + ell) dot C$ in the staging copy by $("blk" dot "BS" + ell thick "mod" thick "BS") dot C$. If
  `TILE` divides `BS` and every tile starts at a multiple of `TILE` (e.g. chunks of whole
  blocks, as in `ops/paged.py`), a tile never crosses a block boundary: its rows are contiguous in the pool, the
  cooperative copy needs one table lookup per tile instead of per row, and it can copy the tile as one contiguous
  run exactly as the contiguous kernel does.
]
]
