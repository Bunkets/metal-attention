// part2.typ — Chapter 4, second part: PagedKVCache line by line, fork and copy-on-write, the invariants
// (with proofs), and the kernel inputs (block table, lengths, gather).
// Listings: `git show 1808ef2:<path>`, verbatim, line ranges stated in each caption.
// Numbers: the mixed-batch rows of results/decode_paged.json (allocated_kv_bytes, real_kv_bytes, lengths),
// or arithmetic on those numbers and on the model shapes in bench/attention_shapes.py, shown in the text.
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
#import "@preview/cetz:0.4.2"

// One code size for every listing of the chapter (part 3 sets the same).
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

= `PagedKVCache`, line by line <sec:ch4-cache>

We now turn the idea of the previous sections into about 120 lines of Python: the class `PagedKVCache`, lines
37–157 of `src/metal_attention/kv_cache/paged.py`. It is the *bookkeeping* half of paging. It decides which physical block
holds which tokens, hands out and takes back blocks, and lets sequences share blocks. The *reading* half — the GPU
kernel that follows a block table — comes after it. All listings in this chapter are taken verbatim from commit
`1808ef2`.

Notice first what the class is *not*. It does no attention arithmetic and launches no kernels of its own. Apart
from the two lines that copy data into the pools, it is ordinary data-structure code over Python lists and
integers, of the kind you have written in a data structures course. Its job is to keep a few small tables
consistent, and @sec:ch4-invariants proves that it does.

One more point of scope. A real model has one KV cache per *layer*; the benchmarks in this book time a single
attention layer, and a `PagedKVCache` object is the cache of one layer. A server would keep one block table per
sequence and use it for every layer, but this repository does not yet build a whole model (that is Milestone 7).

== The state: two pools, a free list, and reference counts <sec:ch4-state>

@lst:ch4-state is the constructor together with the two tiny records it relies on.

#code-listing("src/metal_attention/kv_cache/paged.py", lines: "31–54")[
#numbered(31)[
```python
@dataclass
class _Seq:
    blocks: list[int] = field(default_factory=list)
    length: int = 0


class PagedKVCache:
    def __init__(self, num_blocks: int, block_size: int, n_kv_heads: int, head_dim: int,
                 dtype=mx.float16):
        assert num_blocks > 0 and block_size > 0
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        shape = (num_blocks, n_kv_heads, block_size, head_dim)
        self.k_pool = mx.zeros(shape, dtype=dtype)
        self.v_pool = mx.zeros(shape, dtype=dtype)
        # LIFO free list: the most recently freed block is reused first (it is
        # the most likely to still be in a cache).
        self._free: list[int] = list(range(num_blocks - 1, -1, -1))
        self._ref = [0] * num_blocks
        self._seqs: dict[int, _Seq] = {}
        self._next_id = 0
```]
] <lst:ch4-state>

*Lines 31–34.* A sequence is represented by a `_Seq` record with two fields: `blocks`, its block table as a Python
list of physical block ids, and `length`, the number of tokens it holds. Entry $j$ of `blocks` is the physical
block that holds the sequence's logical block $j$, that is, its tokens $j dot "BS", dots, (j + 1) dot "BS" - 1$,
where $"BS"$ is the block size. (`field(default_factory=list)` gives every record its *own* empty list; a plain
`= []` default would make all records share one list, a classic Python bug.)

*Lines 46–48* allocate the two *pools*, one for keys and one for values. Each is a single MLX array of shape

$ ("NB", H_"kv", "BS", D) = (#raw("num_blocks"), #raw("n_kv_heads"), #raw("block_size"), #raw("head_dim")), $

filled with zeros. This is the only allocation of KV memory the cache ever makes: from now on "allocating a
block" means choosing an unused *index* into the first dimension, not asking MLX for memory. That is exactly the
operating-system picture from the virtual-memory section: physical memory is set aside once and carved into
equal frames, and the allocator only keeps track of which frames are in use.

*Lines 51–54* are the bookkeeping state, all ordinary Python objects living on the CPU:

- `_free`, the *free list*: the ids of all blocks that no sequence holds, ready to be handed out.
- `_ref`, one *reference count* per block: the number of sequences whose block table contains that block. Zero
  means the block is free. Reference counts are new in this chapter; we need them because, from
  @sec:ch4-fork on, one block may appear in several block tables at once.
- `_seqs`, a dictionary from sequence id to `_Seq` record, and `_next_id`, a counter that produces fresh ids.

=== Why the pool has the shape $("NB", H_"kv", "BS", D)$

The order of the four dimensions decides where each number lives in memory. MLX arrays created this way are
*row-major* (Chapter 1): the last index varies fastest. So the element `pool[blk, kvh, slot, d]` sits at the
element offset given by @eq:ch4-pool-offset. Read that formula from the inside out, and two design decisions
appear (a third, one block id for all KV heads, was argued in @sec:ch4-paged-idea):

+ *The $D$ numbers of one (head, token) pair are contiguous.* For fixed block, head and slot, $d = 0, dots, D - 1$
  are consecutive addresses. This is the "row" that Chapter 3's kernel reads with one coalesced load per
  SIMD-group: 32 lanes, each taking $E = D \/ 32$ adjacent elements. Paging must not break that, and it does not.
+ *A block holds $"BS"$ consecutive tokens of one head back to back.* For fixed block and head, the $"BS"$ rows
  of $D$ elements form one contiguous run of $"BS" dot D$ elements. Consecutive keys of a sequence are therefore
  adjacent in memory within a block, and only at a block boundary does the next key jump somewhere else.

@fig:ch4-pool draws the layout for the small shape used throughout the unit tests: $H_"kv" = 2$ heads,
$"BS" = 4$, $D = 8$.

#figure(
  kind: image,
  placement: auto,
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let small(s, body) = text(size: s, body)
    let nb = 6
    let bw = 1.45
    let by = 3.1
    // the pool: six blocks in a row
    for i in range(nb) {
      let f = if i == 2 { accent-soft } else { rgb("#f3f2ee") }
      let st = if i == 2 { 0.9pt + accent } else { 0.5pt + ink-2 }
      rect((i * bw, by), ((i + 1) * bw - 0.1, by + 0.55), fill: f, stroke: st, radius: 1.5pt)
      content((i * bw + (bw - 0.1) / 2, by + 0.275), small(6.5pt)[block #i])
    }
    content((-0.15, by + 0.275), small(7pt, text(fill: ink-2)[pool]), anchor: "east")
    // the block table of one sequence
    let tx = 9.6
    content((tx - 0.15, by + 1.35), small(6.5pt, text(fill: ink-2)[block table]), anchor: "east")
    for (j, v) in ((0, "5"), (1, "2")).map(p => p) {
      rect((tx + j * 0.6, by + 1.1), (tx + (j + 1) * 0.6, by + 1.6), stroke: 0.6pt + ink-2,
        fill: if j == 1 { accent-soft } else { white })
      content((tx + j * 0.6 + 0.3, by + 1.35), small(7pt, v))
      content((tx + j * 0.6 + 0.3, by + 1.8), small(5.5pt, text(fill: ink-2)[#j]))
    }
    line((tx + 0.9, by + 1.1), (2 * bw + 0.65, by + 0.6), stroke: 0.7pt + accent, mark: (end: ">", size: 0.14))
    line((tx + 0.3, by + 1.1), (5 * bw + 0.65, by + 0.6), stroke: 0.5pt + ink-2, mark: (end: ">", size: 0.12))
    content((tx + 0.6, by + 2.2), small(6.5pt)[token $ell = 6$: entry $floor(6 \/ 4) = 1$, slot $6 mod 4 = 2$])
    // zoom of block 2
    let zy = 0.0
    let cw = 0.36
    let rh = 0.36
    let px = (1.3, 5.5)
    line((2 * bw, by), (px.at(0) - 0.85, zy + 4 * rh + 0.75), stroke: (paint: accent, thickness: 0.5pt, dash: "dashed"))
    line((3 * bw - 0.1, by), (px.at(1) + 8 * cw + 0.25, zy + 4 * rh + 0.75), stroke: (paint: accent, thickness: 0.5pt, dash: "dashed"))
    rect((px.at(0) - 0.85, zy - 0.85), (px.at(1) + 8 * cw + 0.25, zy + 4 * rh + 0.75), stroke: 0.8pt + accent,
      radius: 2pt)
    for h in range(2) {
      let x0 = px.at(h)
      content((x0 + 4 * cw, zy + 4 * rh + 0.38), small(6.5pt)[KV head #h])
      for s in range(4) {
        let y = zy + (3 - s) * rh
        for d in range(8) {
          let hit = h == 1 and s == 2
          rect((x0 + d * cw, y), (x0 + (d + 1) * cw, y + rh),
            fill: if hit { rgb("#fbd9c6") } else { white }, stroke: 0.3pt + rule-c)
        }
        rect((x0, y), (x0 + 8 * cw, y + rh), stroke: 0.5pt + ink-2)
        if h == 0 {
          content((x0 - 0.08, y + rh / 2), small(5.5pt, text(fill: ink-2)[slot #s]), anchor: "east")
        }
      }
      for d in range(8) {
        content((x0 + d * cw + cw / 2, zy - 0.16), small(4.8pt, text(fill: ink-2, str(d))))
      }
    }
    content((px.at(0) + 4 * cw, zy - 0.5), small(5.5pt, text(fill: ink-2)[$d$ (fastest index)]))
    content((px.at(1) + 4 * cw, zy - 0.5), small(5.8pt, text(fill: warn)[offset $((2 dot 2 + 1) dot 4 + 2) dot 8 = 176$]))
  }),
  caption: [The pool layout $("NB", H_"kv", "BS", D)$ for $H_"kv" = 2$, $"BS" = 4$, $D = 8$. Top: the pool is
    a row of equal blocks, and a sequence's block table (here $[5, 2]$) says which physical block holds each
    group of 4 logical tokens. Bottom: inside one block, head 0's four token rows come first, then head 1's; each
    row is $D$ contiguous elements. Token $ell = 6$ of KV head 1 is in block 2, slot 2 (shaded), at element
    offset 176 of the pool by @eq:ch4-pool-offset.],
) <fig:ch4-pool>

*Worked example.* Take the shape of @fig:ch4-pool and a sequence whose block table is $[5, 2]$. Where is key
$ell = 6$ of KV head 1? Its logical block is $floor(6 \/ 4) = 1$, so the physical block is entry 1 of the table,
$"blk" = 2$; its slot is $6 mod 4 = 2$. By @eq:ch4-pool-offset the row starts at element
$((2 dot 2 + 1) dot 4 + 2) dot 8 = 22 dot 8 = 176$. Check it by counting: each block holds $2 dot 4 dot 8 = 64$
elements, so block 2 starts at 128; head 1 starts $4 dot 8 = 32$ elements into the block, at 160; slot 2 is
$2 dot 8 = 16$ further, at 176. In fp16 (2 bytes per element) that is byte 352. The kernel performs exactly this
computation, with $"blk"$ read from the block table.

*How big is a block?* With the three model shapes of this book (from `bench/attention_shapes.py`) and the block
size $"BS" = 16$ used in the mixed-batch benchmark, one block of *one* pool holds $H_"kv" dot "BS" dot D dot 2$ bytes
of fp16:

#align(center, _tbl((auto, auto, auto, auto), align: (left, right, right, right),
  [*shape* ($H_"kv"$, $D$)], [*one row* ($D dot 2$ B)], [*one head, one block*], [*one block, all heads*],
  [Llama-3.2-1B (8, 64)], [128 B], [2,048 B], [16,384 B],
  [Qwen2.5-1.5B (2, 128)], [256 B], [4,096 B], [8,192 B],
  [Llama-3-8B (8, 128)], [256 B], [4,096 B], [32,768 B],
))

So a block is a few kilobytes per head: big enough that the kernel reads a long contiguous run before it must
consult the table again, small enough that the unused tail of a sequence's last block (at most $"BS" - 1 = 15$
tokens) is a small fraction of a long sequence.

=== Why a LIFO free list

*Line 51* builds the free list as the ids in *descending* order, $["NB" - 1, dots, 1, 0]$. The list is used as a
stack: `_alloc` takes a block with `pop()`, which removes the *last* element, and `_release` returns a block with
`append()`. A stack is *LIFO* ("last in, first out"): the block freed most recently is the first to be handed out
again. Both operations touch only the end of a Python list, so they take constant time (amortized, for
`append`), independent of the number of blocks.

Because the initial list is descending, the first `pop()` returns 0, the next 1, and so on: a fresh cache hands
out blocks in increasing order, which makes small examples easy to follow. For instance, with $"NB" = 4$:

#align(center, _tbl((auto, auto, auto), align: (left, left, left),
  [*operation*], [*returns*], [*`_free` afterwards*],
  [(start)], [], [`[3, 2, 1, 0]`],
  [`_alloc()`], [0], [`[3, 2, 1]`],
  [`_alloc()`], [1], [`[3, 2]`],
  [`_release(0)`], [], [`[3, 2, 0]`],
  [`_alloc()`], [0], [`[3, 2]`],
))

Block 0, freed last, is reused first. The comment on lines 49–50 gives the reason for preferring LIFO: a block
written recently is the one most likely to still sit in a cache. That is a design argument, not something this
repository measured; correctness does not depend on the order at all (@sec:ch4-invariants never uses it), and any
container with constant-time insert and remove would do.

== Allocating and releasing a block <sec:ch4-alloc>

#block(breakable: false)[#code-listing("src/metal_attention/kv_cache/paged.py", lines: "56–82")[
#numbered(56)[
```python
    # ------------------------------------------------------------ bookkeeping
    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    def length(self, seq: int) -> int:
        return self._seqs[seq].length

    def block_ids(self, seq: int) -> list[int]:
        return list(self._seqs[seq].blocks)

    def ref_count(self, block: int) -> int:
        return self._ref[block]

    def _alloc(self) -> int:
        if not self._free:
            raise MemoryError("PagedKVCache: out of blocks")
        b = self._free.pop()
        assert self._ref[b] == 0
        self._ref[b] = 1
        return b

    def _release(self, b: int) -> None:
        assert self._ref[b] > 0
        self._ref[b] -= 1
        if self._ref[b] == 0:
            self._free.append(b)
```]
] <lst:ch4-alloc>]

*Lines 57–68* are read-only accessors used by the tests. Note that `block_ids` returns a *copy* of the list
(`list(...)`), so a caller cannot change a block table behind the cache's back.

*Lines 70–76*, `_alloc`. If no block is free, the cache raises `MemoryError` *before changing anything*; a server
would react by waiting, or by evicting or pausing a sequence, which is policy this class leaves to its caller.
Otherwise it pops a block, checks that its reference count is 0, sets it to 1 (the caller is about to put the block
into exactly one block table), and returns it.

*Lines 78–82*, `_release`, is the reverse: one holder fewer. Only when the count drops to 0 does the block go back
on the free list. A block held by several sequences is therefore freed only when its *last* holder lets go.

The two `assert` statements are cheap run-time checks of the invariants we prove in @sec:ch4-invariants: a block on
the free list has count 0, and a block being released has count at least 1. If either ever fails, the bookkeeping
is already corrupt, and failing loudly at that point is far better than letting two sequences silently write into
the same block.

== Sequences: creating one and appending tokens <sec:ch4-append>

#code-listing("src/metal_attention/kv_cache/paged.py", lines: "85–89, 104–120")[
#numbered(85)[
```python
    def new_sequence(self) -> int:
        sid = self._next_id
        self._next_id += 1
        self._seqs[sid] = _Seq()
        return sid
```]
#numbered(104)[
```python
    def append(self, seq: int, k: mx.array, v: mx.array) -> None:
        """Append tokens: k, v of shape (Hkv, n, D) (or (Hkv, D) for one token)."""
        if k.ndim == 2:
            k, v = k[:, None, :], v[:, None, :]
        assert k.shape == v.shape and k.shape[0] == self.n_kv_heads and k.shape[2] == self.head_dim
        s = self._seqs[seq]
        n, done = k.shape[1], 0
        while done < n:
            slot = s.length % self.block_size
            if slot == 0:
                s.blocks.append(self._alloc())          # previous block is full
            elif self._ref[s.blocks[-1]] > 1:
                self._copy_on_write(s)                   # partially filled and shared
            take = min(self.block_size - slot, n - done)
            self._write(s.blocks[-1], slot, k[:, done:done + take, :], v[:, done:done + take, :])
            s.length += take
            done += take
```]
] <lst:ch4-append>

*Lines 85–89.* A new sequence gets the next unused id and an empty record: no blocks, length 0. Creating a
sequence allocates no memory at all — the first block is taken when the first token arrives. That is the
"allocate on demand" half of paging.

*Lines 104–108* accept the new keys and values of one or more tokens as arrays of shape $(H_"kv", n, D)$: for each
KV head, $n$ rows of $D$ numbers. During decoding a model produces one token at a time, of shape $(H_"kv", D)$;
lines 106–107 insert a middle axis of length 1 (`k[:, None, :]`) so that the rest of the method handles one token
and many tokens (for example a whole prompt, during *prefill*, the phase that processes the prompt before the first new token is generated) the same way. Line 108 checks the shapes.

*Lines 111–120* are the heart of the class: a loop that, in each iteration, writes as many of the remaining tokens
as fit into the sequence's last block. Each iteration does three things.

+ *Find the slot* (line 112). The next token goes to logical position $ell = $ `s.length`, so its slot within a
  block is $ell mod "BS"$.
+ *Make sure the last block may be written* (lines 113–116). There are three cases:
  - `slot == 0`: the length is a multiple of $"BS"$, so the last block (if any) is full, or the sequence is still
    empty. A new block is allocated and appended to the block table. This is the *only* place where a sequence
    grows by a block.
  - `slot > 0` and the last block's reference count exceeds 1: the block is partly filled *and* shared with
    another sequence. Writing into it would change what the other sequence sees, so the block is first copied
    (copy-on-write, @sec:ch4-fork).
  - `slot > 0` and the count is 1: the block is partly filled and ours alone. Nothing to do.
+ *Write a run of tokens* (lines 117–120). `take` is the number of tokens that go into this block: the free slots
  left in it, $"BS" - "slot"$, or the tokens still to write, $n - "done"$, whichever is smaller. The slice
  `k[:, done:done + take, :]` selects them for all heads at once, `_write` stores them starting at `slot`, and
  the two counters advance.

The loop terminates: `take` is at least 1 in every iteration, because $"slot" < "BS"$ and $"done" < n$.

*Worked example.* Let $"BS" = 4$, start from a fresh cache, and append 6 tokens to a new sequence in one call,
then 5 more in a second call. Columns show the state at the *start* of each iteration.

#align(center, _tbl((auto, auto, auto, auto, auto, auto), align: (center, center, center, left, center, left),
  [*call*], [*length*], [*slot*], [*action (lines 113–116)*], [*take*], [*writes*],
  [1], [0], [0], [allocate block 0], [$min(4, 6) = 4$], [tokens 0–3 → block 0, slots 0–3],
  [1], [4], [0], [allocate block 1], [$min(4, 2) = 2$], [tokens 4–5 → block 1, slots 0–1],
  [2], [6], [2], [block 1 has count 1: nothing], [$min(2, 5) = 2$], [tokens 6–7 → block 1, slots 2–3],
  [2], [8], [0], [allocate block 2], [$min(4, 3) = 3$], [tokens 8–10 → block 2, slots 0–2],
))

After both calls the block table is $[0, 1, 2]$ and the length is 11 $= 2 dot 4 + 3$: two full blocks and a last
block with one free slot. Appending the same 11 tokens one at a time gives byte-for-byte the same pools, because
every token lands in the same (block, slot); `test_token_by_token_equals_bulk` in `tests/test_paged_cache.py`
checks exactly that, and `test_append_and_gather_roundtrip` checks lengths 1, 3, 4, 5, 15, 16 and 17 — the values
just below, at, and just above multiples of $"BS" = 4$, where off-by-one errors live.

#pitfall[
  `append` is not *atomic*: it is not all-or-nothing. If the pool runs out in the middle of a multi-token append,
  `_alloc` raises `MemoryError` after the earlier iterations have already written their tokens and advanced
  `s.length`. The cache stays *consistent* — every invariant of @sec:ch4-invariants still holds, because `_alloc`
  fails before it changes anything — but the sequence now holds only part of what the caller passed. A caller that
  needs all-or-nothing behaviour must check `num_free_blocks` first; `test_out_of_blocks` checks only that the error
  is raised.
]

== Storage hooks <sec:ch4-hooks>

#code-listing("src/metal_attention/kv_cache/paged.py", lines: "122–132")[
#numbered(122)[
```python
    # Storage hooks: subclasses with a different pool format (e.g. quantized,
    # Milestone 5) override these two; all bookkeeping above is shared.
    def _write(self, block: int, slot: int, k: mx.array, v: mx.array) -> None:
        n = k.shape[1]
        k, v = k.astype(self.dtype), v.astype(self.dtype)
        self.k_pool[block, :, slot:slot + n, :] = k
        self.v_pool[block, :, slot:slot + n, :] = v

    def _copy_block(self, dst: int, src: int) -> None:
        self.k_pool[dst] = self.k_pool[src]
        self.v_pool[dst] = self.v_pool[src]
```]
] <lst:ch4-hooks>

Only these two methods write to the pools (the constructor creates them, and `gather` reads them for tests). `_write` converts the incoming tokens to the pool's dtype and assigns them
to the slice `pool[block, :, slot:slot + n, :]`: one block, every head, $n$ consecutive slots, every $d$. In terms
of @fig:ch4-pool it fills $n$ rows of *both* head panels. `_copy_block` copies a whole block, all heads and all
$"BS"$ slots, from `src` to `dst`.

Keeping all memory access in two small methods is a deliberate separation. Everything else in the class —
allocation, reference counts, forking, the slot arithmetic in `append` — is about *which* block and *which* slot,
never about what a block contains. That is why these hooks could be added at commit `1808ef2` for Milestone 5,
whose quantized cache stores each block in a compressed format: it overrides `_write` and `_copy_block` and reuses
all the bookkeeping unchanged. Before the hooks existed, the same two assignments sat inline in `append` and
`_copy_on_write`; moving them out changed no behaviour.

= Sharing prefixes: fork and copy-on-write <sec:ch4-fork>

So far each sequence has had its own blocks. @sec:ch4-sharing listed three situations in which sequences share
a prefix — a shared system prompt, parallel sampling and beam search — and showed why block tables make that
sharing almost free: two tables can simply list the same physical blocks. Here is the code that makes the sharing
safe.

== `fork`: share everything, copy nothing <sec:ch4-fork-op>

#code-listing("src/metal_attention/kv_cache/paged.py", lines: "95–102")[
#numbered(95)[
```python
    def fork(self, seq: int) -> int:
        """New sequence sharing all of ``seq``'s tokens (no copying yet)."""
        parent = self._seqs[seq]
        child = self.new_sequence()
        self._seqs[child] = _Seq(blocks=list(parent.blocks), length=parent.length)
        for b in parent.blocks:
            self._ref[b] += 1
        return child
```]
] <lst:ch4-fork>

To *fork* a sequence (the name comes from the Unix system call that duplicates a process) is to create a new
*child* sequence that holds exactly the same tokens as its *parent*. Line 99 gives the child a *copy of the parent's
block table* — a new list containing the same block ids — and the same length. Lines 100–101 increment the
reference count of every one of those blocks, because each now has one more holder. No key or value is copied: a
fork costs one list copy and one increment per block, whatever the block size.

Afterwards parent and child are independent sequences that happen to point at the same blocks. Either may be
appended to or freed, in any order. That is safe only if a write by one of them can never be seen by the other.
Ensuring this is the job of copy-on-write.

== Copy-on-write <sec:ch4-cow>

Recall copy-on-write (COW) from @sec:ch4-vm: shared data is copied only when one owner is about to modify it,
and only the piece being modified. Which blocks can a sequence ever write? `append` writes only into the *last* block of the sequence, and only
from position `slot` onward. Two cases follow.

- *A full shared block is never written again.* If the last block is full, `slot` is 0 and `append` allocates a
  fresh block (line 114). The full block stays in the block table, read-only from now on, shared for as long as
  its holders live.
- *A partially filled shared block must be copied.* If the last block has free slots and its reference count is
  above 1, the new tokens would go into slots that the other holders also see — or will write their *own* tokens
  into. So `append` first calls `_copy_on_write` (line 116).

#code-listing("src/metal_attention/kv_cache/paged.py", lines: "134–139")[
#numbered(134)[
```python
    def _copy_on_write(self, s: _Seq) -> None:
        old = s.blocks[-1]
        new = self._alloc()
        self._copy_block(new, old)
        self._release(old)
        s.blocks[-1] = new
```]
] <lst:ch4-cow>

The four steps: take a fresh block (count 1); copy all of the old block's contents into it, so the tokens already
there are preserved; give up this sequence's hold on the old block (its count drops by one, but stays at least 1,
since it was above 1); and point the last entry of this sequence's table at the copy. The other holders still
point at `old`, which nobody has modified. Back in `append`, the new tokens are then written into `new`, whose
count is 1.

The order of lines 136–138 is not arbitrary. `_alloc` comes first, so if the pool is exhausted the method raises
before anything has changed. And `_release(old)` cannot free `old` (its count was at least 2), so `_copy_block`
reading from `old` before the release, or after it, would both be correct here; copying first is simply the
order that is obviously right.

#key-idea[
  Sharing costs nothing until somebody writes, and then it costs at most *one block copy per sequence per fork*.
  Full blocks are immutable once full, so they stay shared forever; only a shared *partial* last block is ever
  copied, and after the copy the writer owns its last block outright, so it never copies again until it is forked
  again.
]

@fig:ch4-cow shows the situation of the unit test `test_fork_shares_blocks_and_cow_on_partial_block` before and
after the copy.

#figure(
  kind: image,
  placement: auto,
  cetz.canvas(length: 0.72cm, {
    import cetz.draw: *
    let small(s, body) = text(size: s, body)
    let shared = rgb("#e2e1dc")
    let pcol = rgb("#cfe0f5")
    let ccol = rgb("#fbd9c6")
    let freec = rgb("#f7f7f5")
    let sw = 0.55
    let bgap = 0.45
    let bwid = 4 * sw
    // one panel: tables and three blocks
    let panel(x0, title, ptab, ctab, blocks) = {
      content((x0 + 3.9, 5.15), small(8pt)[*#title*])
      // tables
      let tab(xl, name, entries, col) = {
        content((xl - 0.12, 4.05), small(7pt)[#name], anchor: "east")
        for (j, e) in entries.enumerate() {
          rect((xl + j * 0.6, 3.8), (xl + (j + 1) * 0.6, 4.3), fill: col, stroke: 0.6pt + ink-2)
          content((xl + j * 0.6 + 0.3, 4.05), small(7pt, str(e)))
        }
      }
      tab(x0 + 0.75, [P], ptab, pcol)
      tab(x0 + 5.0, [C], ctab, ccol)
      // blocks
      for (i, blk) in blocks.enumerate() {
        let bx = x0 + i * (bwid + bgap)
        let (cells, fill, label) = blk
        for (s, t) in cells.enumerate() {
          rect((bx + s * sw, 1.2), (bx + (s + 1) * sw, 1.8), fill: if t == "" { white } else { fill },
            stroke: 0.4pt + rule-c)
          content((bx + s * sw + sw / 2, 1.5), small(6.3pt, t))
        }
        rect((bx, 1.2), (bx + bwid, 1.8), stroke: 0.7pt + ink-2)
        content((bx + bwid / 2, 2.05), small(6.3pt, text(fill: ink-2)[block #i]))
        content((bx + bwid / 2, 0.85), small(6.3pt, label))
      }
      // arrows from table entries to blocks
      let tgt(i) = x0 + i * (bwid + bgap) + bwid / 2
      for (j, e) in ptab.enumerate() {
        line((x0 + 0.75 + j * 0.6 + 0.3, 3.8), (tgt(e) - 0.25, 2.3), stroke: 0.6pt + accent,
          mark: (end: ">", size: 0.12))
      }
      for (j, e) in ctab.enumerate() {
        line((x0 + 5.0 + j * 0.6 + 0.3, 3.8), (tgt(e) + 0.25, 2.3), stroke: 0.6pt + warn,
          mark: (end: ">", size: 0.12))
      }
    }
    panel(0, [Before: C = fork(P)], (0, 1), (0, 1), (
      (("t0", "t1", "t2", "t3"), shared, [ref 2 (full)]),
      (("t4", "t5", "", ""), shared, [ref 2 (partial)]),
      (("", "", "", ""), freec, text(fill: ink-2)[free (ref 0)]),
    ))
    line((8.55, 0.6), (8.55, 5.3), stroke: 0.5pt + rule-c)
    panel(9.1, [After: append(C, c6)], (0, 1), (0, 2), (
      (("t0", "t1", "t2", "t3"), shared, [ref 2 (full)]),
      (("t4", "t5", "", ""), pcol, [ref 1 (P only)]),
      (("t4", "t5", "c6", ""), ccol, [ref 1 (C only)]),
    ))
  }),
  caption: [Copy-on-write with $"BS" = 4$. Before: the parent P holds 6 tokens ($t_0, dots, t_5$) in blocks 0 and
    1, and its fork C shares both (reference count 2). After C appends one token $c_6$: block 1 was partially
    filled and shared, so C first copied it into a fresh block 2 (taking $t_4, t_5$ along), released its hold on
    block 1, and wrote $c_6$ into slot 2 of its copy. The full block 0 is still shared; P's view is unchanged.],
) <fig:ch4-cow>

== Worked example: a fork, step by step <sec:ch4-trace>

Let us trace the unit test that @fig:ch4-cow illustrates, and then continue it a few steps further by hand. The
test is reproduced in @lst:ch4-cow-test; the tokens are random fp16 vectors with $H_"kv" = 2$ and $D = 8$ (line 9 of
the test file, `H, D = 2, 8`), and `same` compares two arrays bit for bit.

#block(breakable: false)[#code-listing("tests/test_paged_cache.py", lines: "54–69")[
#numbered(54)[#show raw.where(block: true): set text(size: 7pt)
```python
def test_fork_shares_blocks_and_cow_on_partial_block():
    c = PagedKVCache(16, 4, H, D)
    p = c.new_sequence()
    k, v = tok(6, 0)  # blocks: [full(4), partial(2)]
    c.append(p, k, v)
    ch = c.fork(p)
    assert c.block_ids(ch) == c.block_ids(p)
    assert all(c.ref_count(b) == 2 for b in c.block_ids(p))
    free_before = c.num_free_blocks
    k2, v2 = tok(1, 99)
    c.append(ch, k2, v2)  # writes into the shared partial block -> copy-on-write
    assert c.block_ids(ch)[0] == c.block_ids(p)[0]          # full block still shared
    assert c.block_ids(ch)[1] != c.block_ids(p)[1]          # partial block copied
    assert c.num_free_blocks == free_before - 1
    assert same(c.gather(p)[0], k)                           # parent unchanged
    assert same(c.gather(ch)[0], mx.concatenate([k, k2], axis=1))
```]
] <lst:ch4-cow-test>]

The cache has 16 blocks of $"BS" = 4$ tokens. Steps 1–3 are the test; steps 4–7 are our continuation. "Refs" lists
the reference counts of blocks 0–3; every other block has count 0 throughout.

#align(center, _tbl((auto, auto, auto, auto, auto, auto), align: (center, left, left, left, left, center),
  [*step*], [*operation*], [*P: table, length*], [*C: table, length*], [*refs of 0, 1, 2, 3*], [*free*],
  [1], [`append(p, 6 tokens)`], [$[0, 1]$, 6], [—], [1, 1, 0, 0], [14],
  [2], [`ch = fork(p)`], [$[0, 1]$, 6], [$[0, 1]$, 6], [2, 2, 0, 0], [14],
  [3], [`append(ch, 1 token)`], [$[0, 1]$, 6], [$[0, 2]$, 7], [2, 1, 1, 0], [13],
  [4], [`append(p, 1 token)`], [$[0, 1]$, 7], [$[0, 2]$, 7], [2, 1, 1, 0], [13],
  [5], [`append(ch, 2 tokens)`], [$[0, 1]$, 7], [$[0, 2, 3]$, 9], [2, 1, 1, 1], [12],
  [6], [`free_sequence(p)`], [—], [$[0, 2, 3]$, 9], [1, 0, 1, 1], [13],
  [7], [`q`: new, `append(q, 1 token)`], [Q: $[1]$, 1], [$[0, 2, 3]$, 9], [1, 1, 1, 1], [12],
))

- *Step 1.* As in the earlier worked example: block 0 receives tokens 0–3, block 1 tokens 4–5.
- *Step 2.* `fork` copies the table $[0, 1]$ and raises both counts to 2. Nothing is allocated: the free count stays
  14 — this is the `free_before` of the test.
- *Step 3.* For C, $"slot" = 6 mod 4 = 2 != 0$ and block 1 has count $2 > 1$, so `_copy_on_write` runs: `_alloc`
  pops block 2 (the free list's top, since the cache is fresh), `_copy_block(2, 1)` copies $t_4, t_5$, `_release(1)`
  lowers block 1's count to 1, and C's table becomes $[0, 2]$. Then `take` $= min(4 - 2, 1) = 1$ and the new token
  goes to block 2, slot 2. One block was consumed: $14 - 1 = 13$, which is the test's `free_before - 1`. The test
  then checks that the first entries still agree (block 0 shared), the second differ (1 vs 2), the parent still
  gathers exactly its 6 original tokens, and the child gathers those 6 plus the new one.
- *Step 4.* Now P appends. $"slot" = 2$ again, but block 1 has count 1 — P is its only holder — so P writes in
  place, into slot 2 of block 1. No copy. Parent and child each now have a token at position 6, *different*
  tokens, in different blocks.
- *Step 5.* C appends two tokens. Its length is 7, so $"slot" = 3$ and block 2 has count 1: the first iteration
  writes one token in place (`take` $= min(1, 2) = 1$), filling block 2. The second iteration has $"slot" = 0$ and
  allocates block 3 for the last token.
- *Step 6.* Freeing P releases block 0 (count $2 -> 1$, C still holds it) and block 1 (count $1 -> 0$, so it goes
  back on the free list, at the top).
- *Step 7.* A new sequence Q appends one token. LIFO: the block just freed, 1, is handed out again. Q's token goes
  to slot 0 of block 1. Slots 1 and 2 of block 1 still contain P's old tokens $t_5$ and P's token 6; nothing
  erased them. They are harmless: Q's length is 1, and, as @sec:ch4-kernel-inputs shows, nothing ever reads a
  slot at or past a sequence's length.

The companion test `test_fork_at_block_boundary_needs_no_copy` (lines 72–80 of the test file) forks a parent of
8 tokens, two *full* blocks. The child's first append has $"slot" = 8 mod 4 = 0$, allocates a fresh block, and
copies nothing; the free count drops by exactly 1 and the child's first two table entries remain the parent's.

#check[
  A parent holds 10 tokens with $"BS" = 4$, and you fork it three times. Each child then appends 1 token. How many
  blocks are copied, and how many blocks are in use afterwards? _Answer:_ the parent holds $ceil(10 \/ 4) = 3$
  blocks, the last with 2 tokens. Each child's first append finds $"slot" = 2$ and a shared last block, so it
  copies: 3 copies. Blocks in use: the parent's 3 plus one copy per child, 6. Note that the third child also
  copies, even though by then the parent is the only *other* holder: its count is 2, not 1.
]

== How much does sharing save? <sec:ch4-sharing-saves>

The last test of the file, `test_many_sequences_fork_tree`, forks a 10-token root five times and appends $3 + i$
tokens to child $i$ ($i = 0, dots, 4$), with $"BS" = 4$. Let us count blocks by hand.

The root holds $ceil(10 \/ 4) = 3$ blocks: two full, one with 2 tokens. Each child shares the two full blocks,
copies the partial one on its first append, and allocates more as it grows. Child $i$ ends with $13 + i$ tokens,
i.e. $ceil((13 + i) \/ 4)$ blocks, of which 2 are shared:

#align(center, _tbl((auto, auto, auto, auto, auto, auto), align: center,
  [*child $i$*], [0], [1], [2], [3], [4],
  [length $13 + i$], [13], [14], [15], [16], [17],
  [blocks in its table], [4], [4], [4], [4], [5],
  [blocks it owns alone], [2], [2], [2], [2], [3],
))

Blocks in use: $3$ (root) $+ 2 + 2 + 2 + 2 + 3 = 14$. Without sharing, the root and the five children would each
need their own blocks: $3 + 4 + 4 + 4 + 4 + 5 = 24$. Sharing saved 10 blocks, exactly the two full prefix blocks
for each of the five children. The longer the shared prefix compared with what each child adds, the larger the
saving; with a prefix of hundreds of tokens and short continuations, most of the memory is the prefix.

The price of the copy is also visible: each child holds its own copy of the root's partial block, so the root's
tokens 8 and 9 are stored $1 + 5 = 6$ times. In general a fork duplicates at most $"BS" - 1$ tokens per child —
the same "less than one block" bound as the internal fragmentation of the last block.

= Freeing and the invariants <sec:ch4-invariants>

#code-listing("src/metal_attention/kv_cache/paged.py", lines: "91–93")[
#numbered(91)[
```python
    def free_sequence(self, seq: int) -> None:
        for b in self._seqs.pop(seq).blocks:
            self._release(b)
```]
] <lst:ch4-free>

Freeing a sequence removes its record from the dictionary and releases each of its blocks once. Blocks it shared
survive, with one holder fewer; blocks it alone held return to the free list. The test
`test_free_returns_blocks_only_when_unshared` checks this on an 8-block pool: a parent of 8 tokens holds 2 blocks
and leaves 6 free; after a fork and `free_sequence(parent)`, still 6 are free (the child holds both blocks); after
freeing the child, all 8 are free.

Now we can ask the question that matters most for code like this: *is it right?* Not "does it pass the tests" —
tests sample a few cases — but: can *any* sequence of calls make two sequences write into the same block, lose a
block forever, or make the kernel read the wrong token? We answer it the way one proves a data structure correct:
state *invariants*, properties of the state that hold whenever no operation is in progress, and prove that each
operation preserves them.

== The invariants <sec:ch4-inv-statement>

Write $cal(S)$ for the set of live sequences (the keys of `_seqs`), $T_s$ for the block table of sequence $s$ (the
list `_seqs[s].blocks`), $n_s$ for its length, $r(x)$ for the reference count of block $x$ (`_ref[x]`), $F$ for the
free list, and $N$ for `num_blocks`. Between operations the cache satisfies:

#block(inset: (left: 1em))[
  *(I1) Counting.* For every block $x$: $r(x) = |{s in cal(S) : x "occurs in" T_s}|$ — the reference count is the
  number of sequences holding the block.

  *(I2) Free list.* $F$ contains no block twice, and $x$ is in $F$ if and only if $r(x) = 0$.

  *(I3) No repeats.* No block occurs twice in the same table $T_s$.

  *(I4) Shape.* $|T_s| = ceil(n_s \/ "BS")$ for every $s$: a sequence holds exactly as many blocks as its tokens
  need.

  *(I5) Placement.* For every $s$ and every position $0 <= ell < n_s$, the key and value of token $ell$ of $s$ are
  stored in block $T_s [floor(ell \/ "BS")]$, slot $ell mod "BS"$ — and that block and slot are not changed by any
  operation on another sequence.
]

(I5) is the property the GPU kernel relies on; (I1)–(I4) are what make (I5) provable, and they give two further
guarantees directly. From (I2), every block is either on the free list or held by at least one sequence, never
both, so

$ |F| + |{x : r(x) > 0}| = N, $ <eq:ch4-conserve>

i.e. `num_free_blocks` is exactly the number of blocks nobody holds: no block is ever *leaked* (lost to both the
free list and every sequence). And from (I1) and (I2), a block that `_alloc` pops has $r(x) = 0$, so *no sequence
holds it*: a freshly allocated block is never already visible to someone else.

Two remarks on what "between operations" means. First, inside a method the invariants may be temporarily false:
in `_copy_on_write`, right after line 136, the new block has count 1 but is in no table yet, and after line 138 the
old block's count is one lower than the number of tables listing it. Line 139 repairs both at once. This is normal
— an invariant is a promise about the state the *caller* can observe — but it means one must check the state at
the end of each public method, not after each line. Second, the methods here are not safe to call from several
threads at once; they assume one caller at a time, which is how this repository uses them.

== The proofs <sec:ch4-inv-proofs>

We prove that the invariants hold initially and are preserved by each public operation. The read-only methods
(`num_free_blocks`, `length`, `block_ids`, `ref_count`, `block_table`, `gather`) change no state, so they preserve
everything trivially. Two facts about the private helpers will be used repeatedly:

- *`_alloc`* either raises without changing anything, or removes one block $x$ with $r(x) = 0$ from $F$ and sets
  $r(x) = 1$. Since $x$ appeared in $F$ only once (I2), it is no longer in $F$.
- *`_release(x)`* lowers $r(x)$ by one, and appends $x$ to $F$ exactly when the new count is 0. Since the old count
  was positive, $x$ was not in $F$ before (I2), so it is not in $F$ twice afterwards.

*Initially* (lines 46–54): $cal(S)$ is empty, every $r(x) = 0$, and $F = ["NB" - 1, dots, 0]$ lists every block
once. (I1) holds since both sides are 0; (I2) since every block has count 0 and is in $F$ once; (I3)–(I5) hold
vacuously, as there are no sequences.

*`new_sequence`* adds a sequence with $T_s = []$ and $n_s = 0$. It holds no blocks, so no count changes; (I3) is
trivial, (I4) reads $0 = ceil(0 \/ "BS")$, and (I5) is vacuous for $n_s = 0$.

*`fork(p)`* adds a child $c$ with $T_c$ a copy of $T_p$ and $n_c = n_p$, and adds 1 to $r(x)$ for each entry $x$ of
$T_p$. (I1): by (I3) for $p$, each block of $T_p$ occurs once in it, so each such block gains exactly one holder
($c$) and exactly one count; other blocks are unaffected. (I2): every block in $T_p$ had $r(x) >= 1$ by (I1), so it
was not on $F$ and its new count, at least 2, is still nonzero; $F$ is unchanged. (I3), (I4) for $c$ are inherited
from $p$. (I5) for $c$: it has the same table and length as $p$, so token $ell$ of $c$ is where token $ell$ of $p$
is.

*`free_sequence(s)`* removes $s$ from $cal(S)$ and calls `_release` once for each entry of $T_s$. (I1): by (I3),
each block of $T_s$ loses exactly one holder and exactly one count. (I2): a block whose count reaches 0 is appended
to $F$ once, by the `_release` fact; blocks whose count stays positive are not touched. The other sequences' tables
and lengths are unchanged, so (I3)–(I5) continue to hold for them. (No pool data is changed.)

*`append(s, ...)`* is the interesting case. We show that each iteration of the loop (lines 112–120) preserves the
invariants; the loop then preserves them by induction on the number of iterations. Let $n = n_s$ at the start of
the iteration and $"slot" = n mod "BS"$.

- *Case `slot == 0`* (line 114). By (I4), $|T_s| = n \/ "BS"$, an integer: all current blocks are full. `_alloc`
  returns a block $x$ with count 1, held by nobody, and line 114 appends it to $T_s$. Now $s$ is its one holder:
  (I1). It left $F$: (I2). It was held by nobody, so in particular it was not already in $T_s$: (I3).
- *Case `slot > 0`, count of the last block $> 1$* (line 116). `_copy_on_write` allocates $x'$ (count 1, held by
  nobody), copies the old last block $x$ into it, releases $x$ (count down by one, still $>= 1$, so $x$ stays off
  $F$), and replaces $x$ by $x'$ in $T_s$. Net effect: $x$ lost holder $s$ and one count; $x'$ gained holder $s$ and
  has count 1: (I1) and (I2). (I3): $x'$ was held by nobody, so not in $T_s$; and $x$ was in $T_s$ once, at the end,
  and has been replaced. $|T_s|$ is unchanged. (I5): $x'$ has the same contents as $x$, so every token of $s$ in its
  last block is still at the same slot, now in $T_s [-1] = x'$; the other holders of $x$ still find their tokens in
  $x$, which was not written.
- *Case `slot > 0`, count 1.* No bookkeeping changes.

In all three cases, the block written by `_write` at line 118, $T_s [-1]$, has *count 1* at that moment — it was
just allocated, just copied, or found to have count 1 — so by (I1) *$s$ is its only holder*. Writing it therefore
cannot change any token of any other sequence: this is the second half of (I5). The write fills slots
$"slot", dots, "slot" + "take" - 1$ of block $T_s [floor(n \/ "BS")]$ (the last block: in the first case
$|T_s| = n \/ "BS" + 1$, in the others $|T_s| = ceil(n \/ "BS") = floor(n \/ "BS") + 1$) with tokens
$n, dots, n + "take" - 1$. Since $"take" <= "BS" - "slot"$, all of them have $floor(ell \/ "BS") = floor(n \/ "BS")$
and $ell mod "BS" = "slot" + (ell - n)$: exactly the place (I5) demands. Finally, the length becomes
$n' = n + "take"$ with $1 <= "take" <= "BS" - "slot"$, so $n'$ lies in the same block as position $n$, and
$ceil(n' \/ "BS") = floor(n \/ "BS") + 1 = |T_s|$: (I4).

If `_alloc` raises inside an iteration, it does so before changing anything (and `_copy_on_write` calls it first),
so the state is that of the end of the previous iteration, where the invariants hold.

#key-idea[
  The one-sentence reason the cache is correct: *a sequence only ever writes into a block whose reference count is
  1*. Line 114 creates such a block, line 116 manufactures one by copying, and full blocks are never written. Every
  other property — no leaks, no aliasing, parents unchanged by children — follows by counting.
]

#check[
  Suppose `fork` forgot lines 100–101 (no reference counts incremented). Which invariant breaks first, and what
  goes wrong in the trace of @sec:ch4-trace? _Answer:_ (I1): blocks 0 and 1 are held by two sequences but have
  count 1. At step 3 the child finds count 1 on block 1 and writes *in place*, overwriting slot 2 — which the
  parent will also write at step 4, so one of them sees the other's token. Worse, freeing the parent would return
  blocks 0 and 1 to the free list while the child still uses them.
]

= Kernel inputs <sec:ch4-kernel-inputs>

The GPU kernel cannot call Python methods or walk Python lists. It needs the bookkeeping state packed into plain
arrays in GPU-visible memory: for every sequence in the batch, its block table and its length. @lst:ch4-table
produces them.

#code-listing("src/metal_attention/kv_cache/paged.py", lines: "141–157")[
#numbered(141)[#show raw.where(block: true): set text(size: 6.4pt)
```python
    # ------------------------------------------------------------ kernel inputs
    def block_table(self, seqs: list[int]) -> tuple[mx.array, mx.array]:
        """(len(seqs), max_blocks) int32 block table (padded with 0) and int32 lengths."""
        mb = max(1, max(len(self._seqs[s].blocks) for s in seqs))
        rows = [self._seqs[s].blocks + [0] * (mb - len(self._seqs[s].blocks)) for s in seqs]
        return mx.array(rows, dtype=mx.int32), mx.array([self._seqs[s].length for s in seqs], dtype=mx.int32)

    def gather(self, seq: int) -> tuple[mx.array, mx.array]:
        """Contiguous (Hkv, L, D) copies of one sequence's K and V (for tests/reference)."""
        s = self._seqs[seq]
        if s.length == 0:
            z = mx.zeros((self.n_kv_heads, 0, self.head_dim), dtype=self.dtype)
            return z, z
        idx = mx.array(s.blocks, dtype=mx.int32)
        k = self.k_pool[idx].transpose(1, 0, 2, 3).reshape(self.n_kv_heads, -1, self.head_dim)
        v = self.v_pool[idx].transpose(1, 0, 2, 3).reshape(self.n_kv_heads, -1, self.head_dim)
        return k[:, :s.length], v[:, :s.length]
```]
] <lst:ch4-table>

== The block table as a 2-D array

A batch's block tables have different lengths, but a GPU array is rectangular. *Line 144* finds the longest table;
its length is the table width $M$ (`mb` here, `MB` in the kernel; the `max(1, ...)` keeps at least one column even
if every sequence is empty), and *line 145* pads every shorter row with zeros up to that width. *Line 146* converts
the rows to an int32 array of shape $(B, M)$, where $B$ is the number of sequences in the batch, together with an
int32 array of the $B$ lengths. The kernel finds the physical block of token $ell$ of batch entry $b$ at
`block_table[b * MB + l / BS]`: the dependent load of @sec:ch4-cost.

*Worked example* (`test_block_table_padding_and_lengths`, lines 102–111 of the test file). A fresh 16-block cache
with $"BS" = 4$; sequence $a$ gets 9 tokens, then sequence $b$ gets 2. Blocks are handed out in order, so
$T_a = [0, 1, 2]$ and $T_b = [3]$. Then

$ "block_table" = mat(0, 1, 2; 3, 0, 0), quad "lengths" = (9, 2), $

and the test checks the shape $(2, 3)$, the dtype, the lengths, and that each row starts with the sequence's real
block ids.

#pitfall[
  The padding value 0 is a *real block id*. In the example, block 0 belongs to sequence $a$: if the kernel ever
  read entry $[1, 1]$ of the table it would silently fetch $a$'s keys and attend to them as if they were $b$'s.
  Padding is safe only because the kernel never looks at an entry past the sequence's own blocks. That must be
  *proved* for the kernel, not assumed — and the proof is short, below. A padding value like $-1$ would not help:
  read by mistake, it would turn into an out-of-range address instead of a wrong one.
]

Why is the padding never read? For batch entry $b$, the kernel visits only positions $ell$ with
$ell < L = "lengths"[b]$: each threadgroup reads its own length $L$ from `lengths`, ends its key loop at $L$, and
reads the block table only inside that loop (lines 39–41 and 56–59 of `decode_paged.metal`, listed in full in
@lst:pk3-paged-range and @lst:pk3-paged-addr of the next section).

For $ell < n_s$, the table index is $floor(ell \/ "BS") <= floor((n_s - 1) \/ "BS") = ceil(n_s \/ "BS") - 1 = |T_s| - 1$ by
(I4): always one of the sequence's real entries, never padding. And by (I5) that entry, together with slot
$ell mod "BS"$, is exactly where token $ell$ was written. The kernel's offset (line 59) is @eq:ch4-pool-offset,
with $d$ the lane's offset `lane * E` within the row. So the invariants proved in @sec:ch4-invariants are precisely the kernel's
preconditions — and they also explain why stale data in a reused block (step 7 of @sec:ch4-trace) is never seen:
those slots lie at or past the owner's length.

== Sizes for the mixed batch

How large are these inputs in practice? The mixed-batch benchmark (`results/decode_paged.json`, rows
`mixed_batch`) stores 8 sequences of lengths 256, 512, 1024, 1500, 2048, 3000, 4096 and 8192 tokens with
$"BS" = 16$. Their tables have $ceil(n \/ 16)$ entries: 16, 32, 64, 94, 128, 188, 256 and 512, in total 1290
blocks, and $M = 512$. The block table is therefore an $8 times 512$ int32 array: $8 dot 512 dot 4 = 16,384$
bytes, of which $1290 dot 4 = 5,160$ bytes are real entries and the rest padding; the lengths add $8 dot 4 = 32$
bytes.

Compare that with the pools. For the Llama-3-8B shape the JSON records `allocated_kv_bytes` $= 84,541,440$ for the
paged cache, which is exactly $1290$ blocks $times 2$ pools $times 32,768$ bytes per block (from the block-size
table in @sec:ch4-state). The block table is $16,384 \/ 84,541,440 approx 0.02%$ of that: a negligible amount of
extra memory, even with its padding. (The pool's own slack, 12 slots, was counted in @sec:ch4-waste.)

== `gather`: back to a contiguous array, for testing

`gather` (*lines 148–157*) is the inverse of paging, used only by tests and reference computations: it rebuilds a
sequence's keys and values as ordinary contiguous arrays of shape $(H_"kv", n_s, D)$. It indexes the pool with the
whole block table at once, `k_pool[idx]`, giving shape $(|T_s|, H_"kv", "BS", D)$ — the sequence's blocks in logical
order. `transpose(1, 0, 2, 3)` moves the head axis to the front, $(H_"kv", |T_s|, "BS", D)$, so that for each head
the blocks' token rows are adjacent; `reshape` merges the two middle axes into $|T_s| dot "BS"$ token rows; and the
final slice keeps the first $n_s$, dropping the unused tail of the last block.

For sequence $a$ of the example above ($n_a = 9$, $T_a = [0, 1, 2]$, $H_"kv" = 2$, $D = 8$): $(3, 2, 4, 8) ->
(2, 3, 4, 8) -> (2, 12, 8) -> (2, 9, 8)$. The empty sequence is handled separately on lines 151–153; this is a
shortcut that avoids building an empty index array (on MLX 0.32.4 the general path would also return shape
$(H_"kv", 0, D)$).

`gather` is what turns the kernel's correctness into a checkable statement. The tests run the paged kernel on a
cache, `gather` the same sequences into contiguous arrays, run the contiguous kernel (or the reference
implementation) on those, and compare — bit for bit, in the strongest test, as the next section explains.

Finally, `src/metal_attention/ops/paged.py` provides a convenience wrapper that connects the cache to the kernel:

#code-listing("src/metal_attention/ops/paged.py", lines: "59–63")[
#numbered(59)[
```python
def paged_decode(cache: PagedKVCache, seqs: list[int], q: mx.array, **kw) -> mx.array:
    """Convenience: decode attention for ``seqs`` (one query each) from ``cache``."""
    table, lengths = cache.block_table(seqs)
    return paged_decode_attention(q, cache.k_pool, cache.v_pool, table, lengths,
                                  max(cache.length(s) for s in seqs), **kw)
```]
] <lst:ch4-paged-decode>

It builds the table and lengths, and passes the pools themselves — no copy of any key or value. Note the last
argument: the longest length is computed in Python, from the bookkeeping, and passed as a plain integer. The
launcher needs it to choose the number of splits, and reading it back from the `lengths` array on the GPU would
force the CPU to wait for the GPU (Chapter 1), which the docstring of `paged_decode_attention` (lines 22–24 of the
same file) explicitly avoids. How the launcher turns that length into splits made of whole blocks is part of the
next section.
