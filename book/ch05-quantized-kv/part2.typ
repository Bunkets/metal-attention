// part2.typ — Chapter 5, second part: the quantized cache (quant.py, QuantKVCache, QuantPagedKVCache), fusing
// dequantization into attention (decode_quant.metal, with a diagram of one lane decoding its codes), testing,
// and accuracy on synthetic data.
// Listings: `git show 8b8b894:<path>`, verbatim, line ranges stated in each caption.
// Numbers: the "accuracy" and "memory" entries of results/decode_quant.json, or arithmetic on them and on the
// shapes in the code, shown in the text. No timing numbers appear in this part (speed is part 3).
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
#import "@preview/cetz:0.4.2"

// One code size for every listing of this part.
#show raw.where(block: true): set text(size: 7pt)
// Keep the unit "GB/s" on one line.
#show "GB/s": it => box(it)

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

// Cross-reference to a level-1 section of parts 1 and 3 by the start of its title (their labels are chosen by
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

= The quantized cache <sec:q2-cache>

#ref(<sec:ch5-formats>, supplement: [Sections])–#ref(<sec:ch5-packing>, supplement: none) built the mathematics: a group of $G$ numbers is stored as integer codes $c$ plus one
scale $s$ and one zero point $z$, each number decodes as $c dot s + z$, and the decoding error is at most half a
step, $s \/ 2$ (#_sec("Quantization from first principles")). Two 4-bit codes share a byte, element $2i$ in the
low nibble and element $2i + 1$ in the high nibble (#_sec("Bit packing")). We now turn that into code. Three
files carry the idea, in the order in which data flows through them:

+ `src/metal_attention/kv_cache/quant.py` — two pure functions, `quantize` and `dequantize`;
+ `src/metal_attention/kv_cache/quant_cache.py` — two caches that store codes instead of fp16 numbers: a
  contiguous one (`QuantKVCache`) and a paged one (`QuantPagedKVCache`, built on Chapter 4's `PagedKVCache`);
+ `src/metal_attention/kernels/decode_quant.metal` — the attention kernel that reads the codes
  (@sec:q2-fused).

All listings are verbatim from commit `8b8b894`.

== `quantize`: from numbers to codes <sec:q2-quantize>

#code-listing("src/metal_attention/kv_cache/quant.py", lines: "24–53")[
#numbered(24)[
```python
@dataclass
class QTensor:
    """Quantized rows: ``data`` (..., D * bits / 8) uint8, ``scale``/``zero`` (..., D / group) float16."""

    data: mx.array
    scale: mx.array
    zero: mx.array
    bits: int
    group_size: int


def quantize(x: mx.array, bits: int, group_size: int) -> QTensor:
    assert bits in (4, 8)
    *lead, D = x.shape
    assert D % group_size == 0 and (bits == 8 or group_size % 2 == 0)
    g = x.astype(mx.float32).reshape(*lead, D // group_size, group_size)
    lo = g.min(axis=-1, keepdims=True)
    hi = g.max(axis=-1, keepdims=True)
    levels = (1 << bits) - 1
    # Store scale/zero in fp16 FIRST and quantize with the stored values, so
    # that dequantization is exactly consistent with what we stored.
    scale = ((hi - lo) / levels).astype(mx.float16)
    zero = lo.astype(mx.float16)
    s32 = mx.where(scale == 0, 1.0, scale.astype(mx.float32))   # constant group: any scale works
    c = mx.clip(mx.round((g - zero.astype(mx.float32)) / s32), 0, levels).astype(mx.uint8)
    c = c.reshape(*lead, D)
    if bits == 4:
        c = c.reshape(*lead, D // 2, 2)
        c = c[..., 0] | (c[..., 1] << 4)
    return QTensor(c, scale[..., 0], zero[..., 0], bits, group_size)
```]
] <lst:q2-quantize>

`QTensor` (lines 24–32) is a plain record: the packed codes `data`, one `scale` and one `zero` per group, and the
two parameters needed to interpret them. Its docstring states the shapes, and shapes are the best way to read
`quantize`. The function accepts any array whose *last* axis is a row of $D$ numbers; everything in front of it
(`*lead`, Python's "all the remaining items" pattern) is carried along untouched. For the cache, the input is the
new keys or values, of shape $(B, H_"kv", n, D)$ for $n$ new tokens.

Let us trace one call by shape, for one new token ($B = n = 1$) of the Llama-3-8B layer shape ($H_"kv" = 8$,
$D = 128$), int4, group size $G = 32$:

#_tbl((auto, auto, 1fr), align: (left, left, left),
  [*line*], [*value*], [*shape*],
  [39], [`g`, the input regrouped], [$(1, 8, 1, 4, 32)$: 4 groups of 32 per row],
  [40–41], [`lo`, `hi` (with `keepdims`)], [$(1, 8, 1, 4, 1)$: one minimum and one maximum per group],
  [45–46], [`scale`, `zero` in fp16], [$(1, 8, 1, 4, 1)$],
  [48], [`c`, one code per element], [$(1, 8, 1, 4, 32)$, `uint8`, values $0, dots, 15$],
  [49], [`c` flattened back to rows], [$(1, 8, 1, 128)$],
  [51–52], [`c` packed, two codes per byte], [$(1, 8, 1, 64)$],
  [53], [`scale[..., 0]`, `zero[..., 0]`], [$(1, 8, 1, 4)$: the size-1 axis is dropped],
)

The `reshape` on line 39 moves no data, because the input is row-major (Chapter 1): elements $d = 0, dots, 31$ of
a row become group 0, $d = 32, dots, 63$ group 1, and so on. *Groups always lie inside one row*, that is, inside
one token of one KV head. This small fact has a large consequence that we will use twice below: quantizing a
token depends only on that token's own $D$ numbers, never on its neighbours.

Lines 42–48 are the affine map of @sec:ch5-quant, in the order @sec:ch5-fp16-params insisted on. The scale
$(max - min) \/ (2^b - 1)$ and the zero point $min$ are rounded to fp16 *first* (lines 45–46); the codes are then
computed with these stored values, converted back to fp32 (line 48). The decoder will only ever see the stored
fp16 values, so the encoder must aim at the grid those values define. Two details guard the edges:

- *Constant groups.* Line 47 divides by 1 instead of by a zero scale, as @sec:ch5-bound explained; the stored
  scale stays 0, and every element decodes to $z$.
- *Clipping.* The rounded zero and scale can leave the true minimum or maximum just outside the grid
  (@sec:ch5-fp16-params), so `round` can produce $-1$ or $2^b$. `mx.clip` (line 48) pins the code into
  $[0, 2^b - 1]$, and only then is it converted to `uint8`. Converting first would rely on how MLX converts
  out-of-range floats to bytes, which we should not depend on; worse, an int4 code of 16 would survive as the
  byte 16 and, once packed, set the lowest bit of the neighbouring high nibble. Clipping first makes the result
  well defined.

Lines 50–52 pack the int4 codes exactly as @lst:ch5-pack showed. The shift happens in `uint8` and cannot
overflow: the largest code is $15$, and $15 dot 2^4 = 240 lt.eq 255$.

== `dequantize` and the bytes per token <sec:q2-dequantize>

#code-listing("src/metal_attention/kv_cache/quant.py", lines: "56–72")[
#numbered(56)[
```python
def dequantize(qt: QTensor, dtype=mx.float32) -> mx.array:
    c = qt.data
    if qt.bits == 4:
        lo = c & 0xF
        hi = c >> 4
        c = mx.stack([lo, hi], axis=-1).reshape(*c.shape[:-1], c.shape[-1] * 2)
    *lead, D = c.shape
    g = c.astype(mx.float32).reshape(*lead, D // qt.group_size, qt.group_size)
    x = g * qt.scale.astype(mx.float32)[..., None] + qt.zero.astype(mx.float32)[..., None]
    return x.reshape(*lead, D).astype(dtype)


def bytes_per_token_per_head(D: int, bits: int | None, group_size: int = 32) -> int:
    """KV storage for ONE of K or V. ``bits=None`` means fp16."""
    if bits is None:
        return 2 * D
    return D * bits // 8 + 2 * 2 * (D // group_size)
```]
] <lst:q2-dequantize>

`dequantize` runs `quantize` backwards. For int4, lines 59–61 split each byte into its low nibble (`c & 0xF`,
"keep the 4 lowest bits") and its high nibble (`c >> 4`); `mx.stack(..., axis=-1)` puts them side by side as a
new last axis of length 2, and the `reshape` merges that axis into the row, so the low nibble of byte $i$ becomes
element $2i$ and the high nibble element $2i + 1$ — the inverse of lines 51–52. On byte 1 of the by-hand
example, $mono("0x6F") = 111$: `111 & 0xF` $= 15$ and `111 >> 4` $= 6$. Line 64 is the decode
$hat(x) = c dot s + z$, with `[..., None]` re-inserting
the size-1 group axis so each group's scale and zero broadcast over its $G$ codes. All arithmetic is fp32; the
caller picks the output type (`dtype`). The `QuantKVCache` methods below and the tests call it with the default,
fp32, the precision in which the kernel will also decode.

`bytes_per_token_per_head` is the storage formula of @lst:ch5-bytes, for *one* of $K$ or $V$; @tab:ch5-bytes
lists its values for every format of this chapter.

== The pool: codes, scales and zeros <sec:q2-pool>

A cache does not hold a `QTensor` per token; it holds one large preallocated array per field and writes new
tokens into it. `_QPool` is that triple of arrays, for one of $K$ or $V$:

#code-listing("src/metal_attention/kv_cache/quant_cache.py", lines: "11–22")[
#numbered(11)[
```python
class _QPool:
    """Codes + per-group scale/zero for one of K or V. Rows are addressed by a
    leading index tuple; the last axis is the row's bytes / groups."""

    def __init__(self, lead: tuple, D: int, bits: int, group_size: int):
        self.bits, self.group_size, self.D = bits, group_size, D
        self.data = mx.zeros((*lead, D * bits // 8), dtype=mx.uint8)
        self.scale = mx.zeros((*lead, D // group_size), dtype=mx.float16)
        self.zero = mx.zeros((*lead, D // group_size), dtype=mx.float16)

    def qtensor(self) -> QTensor:
        return QTensor(self.data, self.scale, self.zero, self.bits, self.group_size)
```]
] <lst:q2-qpool>

The leading axes `lead` are whatever indexes a *row* (one token of one KV head): $(B, H_"kv", "cap")$ for the
contiguous cache, $("NB", H_"kv", "BS")$ for the paged one. The last axis is the row itself: $D b \/ 8$ code bytes
in `data`, $D \/ G$ fp16 numbers in `scale` and in `zero`. Because the three arrays share their leading axes, a
row has the *same row index* in all three; the kernel will exploit this by computing one number `row` and using
it to address codes, scales and zeros alike. @fig:q2-layout draws one row for int8, $D = 128$, $G = 32$.

#figure(
  kind: image,
  placement: auto,
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let t(s, body) = text(size: s, body)
    let tints = (accent-soft, ok-soft, warn-soft, rgb("#efe9f7"))
    let W = 8.8
    let rh = 0.42
    let sx = 9.9
    let zx = 12.5
    let cw = 0.55
    content((W / 2, 2.0 + rh + 0.38), t(6.8pt)[`data[b, kvh, ·, :]` — 128 code bytes per row (int8, $D = 128$)])
    content((sx + 2 * cw, 2.0 + rh + 0.38), t(6.8pt)[`scale` (fp16)])
    content((zx + 2 * cw, 2.0 + rh + 0.38), t(6.8pt)[`zero` (fp16)])
    for (i, lab) in ((0, $ell - 1$), (1, $ell$), (2, $ell + 1$)) {
      let y = 2.0 - i * rh
      let hit = i == 1
      for g in range(4) {
        let f = if hit { tints.at(g) } else { white }
        rect((g * W / 4, y), ((g + 1) * W / 4, y + rh), fill: f, stroke: 0.4pt + ink-2)
        rect((sx + g * cw, y), (sx + (g + 1) * cw, y + rh), fill: f, stroke: 0.4pt + ink-2)
        rect((zx + g * cw, y), (zx + (g + 1) * cw, y + rh), fill: f, stroke: 0.4pt + ink-2)
        if hit {
          content((g * W / 4 + W / 8, y + rh / 2), t(6pt)[group #g: $d = #(32 * g)..#(32 * g + 31)$])
          content((sx + g * cw + cw / 2, y + rh / 2), t(6pt)[$s_#g$])
          content((zx + g * cw + cw / 2, y + rh / 2), t(6pt)[$z_#g$])
        }
      }
      content((-0.12, y + rh / 2), t(6.5pt)[row #lab], anchor: "east")
    }
    content((W / 2, 2.0 - 2 * rh - 0.3), t(6pt, text(fill: ink-2)[bytes $0..127$ of the row; row $r$ starts at byte $128 r$]))
    content((sx + 2 * cw, 2.0 - 2 * rh - 0.3), t(6pt, text(fill: ink-2)[$4 times 2$ B; at $4 r + g$]))
    content((zx + 2 * cw, 2.0 - 2 * rh - 0.3), t(6pt, text(fill: ink-2)[$4 times 2$ B; at $4 r + g$]))
  }),
  caption: [Three rows of one `_QPool` (int8, $D = 128$, group size 32). A row is one token of one KV head. Its
    128 code bytes fall into 4 groups of 32; group $g$ decodes with its own scale $s_g$ and zero $z_g$, stored
    in two separate fp16 arrays at the same row index (same tint = same group). One row costs
    $128 + 8 + 8 = 144$ bytes, against 256 bytes in fp16.],
) <fig:q2-layout>

== `QuantKVCache`: quantize on append <sec:q2-contig>

#code-listing("src/metal_attention/kv_cache/quant_cache.py", lines: "25–62")[
#numbered(25)[
```python
class QuantKVCache:
    """Contiguous quantized cache for B sequences of equal length, preallocated to ``capacity``.

    Layout per pool: (B, Hkv, capacity, D * bits / 8) codes and (B, Hkv, capacity, D / group) scales/zeros.
    """

    def __init__(self, batch: int, n_kv_heads: int, head_dim: int, capacity: int,
                 bits: int = 8, group_size: int = 32, v_bits: int | None = None):
        """``bits`` for keys; ``v_bits`` for values (default: same as keys)."""
        self.B, self.Hkv, self.D, self.cap = batch, n_kv_heads, head_dim, capacity
        self.bits, self.group_size = bits, group_size
        self.v_bits = bits if v_bits is None else v_bits
        lead = (batch, n_kv_heads, capacity)
        self.k = _QPool(lead, head_dim, bits, group_size)
        self.v = _QPool(lead, head_dim, self.v_bits, group_size)
        self.length = 0

    def append(self, k: mx.array, v: mx.array) -> None:
        """k, v: (B, Hkv, n, D) new tokens; quantized here, once (quantize-on-append)."""
        n = k.shape[2]
        assert self.length + n <= self.cap, "QuantKVCache: capacity exceeded"
        sl = slice(self.length, self.length + n)
        for pool, x in ((self.k, k), (self.v, v)):
            qt = quantize(x, pool.bits, self.group_size)
            pool.data[:, :, sl, :] = qt.data
            pool.scale[:, :, sl, :] = qt.scale
            pool.zero[:, :, sl, :] = qt.zero
        self.length += n

    def dequantized(self) -> tuple[mx.array, mx.array]:
        """(B, Hkv, L, D) float32 K and V exactly as the kernel will see them."""
        L = self.length
        def dq(p):
            return dequantize(QTensor(p.data[:, :, :L], p.scale[:, :, :L], p.zero[:, :, :L], p.bits, self.group_size))
        return dq(self.k), dq(self.v)

    def nbytes(self) -> int:
        return sum(a.nbytes for p in (self.k, self.v) for a in (p.data, p.scale, p.zero))
```]
] <lst:q2-contig>

*Construction* (lines 31–40) allocates two pools of `capacity` rows per (sequence, head) — the same
"reserve the maximum length up front" layout as the fp16 contiguous cache of Chapters 2 and 3, with all of
Chapter 4's objections to it. Keys and values may use different widths: `bits` for keys and `v_bits` for values,
defaulting to the same. This parameter exists because of a measurement — #_sec("Accuracy on a real model") shows that on a real model
keys need 8 bits while values survive 4 (bug \#20) — and it is why the kernel has two template constants,
`KBITS` and `VBITS`, rather than one.

*Appending* (lines 42–52) is where quantization happens, and the only place. Each call receives $n$ new tokens
in full precision, quantizes them (line 48), and writes codes, scales and zeros into rows
$"length", dots, "length" + n - 1$ of the pools (lines 49–51). We call this design *quantize-on-append*: every
token is quantized exactly once, on its way into the cache, and from then on only its codes exist. Three
properties make it the natural choice:

+ *Each token is touched once.* Decode step $t$ appends one token and then reads all $t$ cached tokens. Work
  done at append time is paid once per token; work done at read time would be paid once per token *per step*,
  that is, $t$ times over.
+ *It is local.* Because groups lie inside one row (@sec:q2-quantize), quantizing token $ell$ needs neither the
  tokens before nor those after it. Appending one token at a time or a prompt of 777 at once yields the same
  codes, because each row is quantized on its own; the tests rely on this indirectly (appending in four pieces,
  and paged versus contiguous storage, must give the same attention output; @sec:q2-testing).
+ *Nothing else changes.* The attention kernel never sees a full-precision cached key; it sees codes, and
  decoding them is its job (@sec:q2-fused).

Quantize-on-append is not free, though: lines 48–51 launch several small MLX operations for each of $K$ and $V$,
in every layer, at every step. #_sec("Speed") measures what that costs in a real model (bug \#22).

*`dequantized`* (lines 54–59) decodes the first `length` rows of both pools into ordinary fp32 arrays. Nothing in
the decode path calls it. It exists for the tests: its docstring promises "K and V exactly as the kernel will see
them", which is what makes it the right input for a reference implementation (@sec:q2-testing). *`nbytes`* sums
the six arrays.

*How much smaller is it?* For one layer of the Llama-3-8B shape ($H_"kv" = 8$, $D = 128$) with capacity 4096 and
$B = 1$, int8, $G = 32$, `nbytes` adds up, per pool,
$ underbrace(8 dot 4096 dot 128, "data") + underbrace(2 dot (8 dot 4096 dot 4 dot 2), "scale, zero")
  = 4194304 + 524288 = 4718592 "bytes," $
and twice that, $9437184$ bytes (9 MiB), for $K$ and $V$. The fp16 cache of the same capacity holds
$2 dot 8 dot 4096 dot 128 dot 2 = 16777216$ bytes (16 MiB). The ratio $9 \/ 16 = 0.5625$ is exactly
$144 \/ 256$: the per-token formula scales up without any overhead, because the pools hold nothing but rows.

#check[
  A `QuantKVCache` with $K$ int8, $V$ int4, $G = 32$, $D = 128$, $H_"kv" = 2$ (the Qwen2.5-1.5B shape), $B = 1$,
  capacity 1000. What are the shapes of `k.data`, `v.data` and `v.scale`, and what does `nbytes()` return?

  _Answer:_ $(1, 2, 1000, 128)$, $(1, 2, 1000, 64)$ and $(1, 2, 1000, 4)$. Per token per head the cache stores
  $144 + 80 = 224$ bytes, so `nbytes()` is $224 dot 2 dot 1000 = 448000$.
]

== `QuantPagedKVCache`: reusing the bookkeeping of Chapter 4 <sec:q2-paged>

Chapter 4 separated the *bookkeeping* of a paged cache (free list, reference counts, block tables, fork and
copy-on-write) from its *storage*, and confined all writes to the pools to two small methods, `_write` and
`_copy_block` (Section 4.7.4, "Storage hooks"). The point of that separation was this subclass:

#code-listing("src/metal_attention/kv_cache/quant_cache.py", lines: "65–101")[
#numbered(65)[
```python
class QuantPagedKVCache(PagedKVCache):
    """PagedKVCache whose blocks hold int8/int4 codes + scales instead of fp16."""

    def __init__(self, num_blocks: int, block_size: int, n_kv_heads: int, head_dim: int,
                 bits: int = 8, group_size: int = 32):
        self.bits, self.group_size = bits, group_size
        super().__init__(num_blocks, block_size, n_kv_heads, head_dim, dtype=mx.float16)
        lead = (num_blocks, n_kv_heads, block_size)
        self.kq = _QPool(lead, head_dim, bits, group_size)
        self.vq = _QPool(lead, head_dim, bits, group_size)
        # The fp16 pools of the parent class are not used: free them.
        self.k_pool = self.v_pool = None

    def _write(self, block: int, slot: int, k: mx.array, v: mx.array) -> None:
        n = k.shape[1]
        for pool, x in ((self.kq, k), (self.vq, v)):
            qt = quantize(x, self.bits, self.group_size)
            pool.data[block, :, slot:slot + n, :] = qt.data
            pool.scale[block, :, slot:slot + n, :] = qt.scale
            pool.zero[block, :, slot:slot + n, :] = qt.zero

    def _copy_block(self, dst: int, src: int) -> None:
        for pool in (self.kq, self.vq):
            pool.data[dst] = pool.data[src]
            pool.scale[dst] = pool.scale[src]
            pool.zero[dst] = pool.zero[src]

    def gather(self, seq: int) -> tuple[mx.array, mx.array]:
        """Dequantized contiguous (Hkv, L, D) float32 K and V of one sequence."""
        s = self._seqs[seq]
        idx = mx.array(s.blocks, dtype=mx.int32)
        out = []
        for pool in (self.kq, self.vq):
            qt = QTensor(pool.data[idx], pool.scale[idx], pool.zero[idx], self.bits, self.group_size)
            x = dequantize(qt).transpose(1, 0, 2, 3).reshape(self.n_kv_heads, -1, self.head_dim)
            out.append(x[:, :s.length])
        return out[0], out[1]
```]
] <lst:q2-paged>

The constructor (lines 68–76) lets the parent build all of its bookkeeping, then creates two `_QPool`s whose
leading axes are the parent's pool axes $("NB", H_"kv", "BS")$ — so block `blk`, head `kvh`, slot `j` is the same
row in the quantized pools as it was in the fp16 ones — and drops the parent's fp16 pools, which nothing will use.
In this class keys and values share one width, `bits`; the separate value width exists only in the contiguous
`QuantKVCache` at this commit.

The two hooks are the fp16 versions with "store the numbers" replaced by "quantize, then store codes, scales and
zeros". `_write` receives the slice of tokens that `PagedKVCache.append` has already decided belongs in slots
`slot`, ..., `slot + n - 1` of `block`; it neither knows nor cares whether that block was just allocated or
just copied on write. `_copy_block` copies all three arrays of a block, which is all copy-on-write needs: a block
is self-contained, because every row carries its own scales and zeros. Here locality pays off a second time. If
a quantization group spanned several tokens, a block boundary could cut a group in half, and copying a block, or
appending to a partly filled one, would require re-quantizing its neighbours. With row-local groups, neither
hook ever looks outside the rows it writes.

`gather` is the parent's test helper with a `dequantize` inserted: it picks the sequence's blocks in table order
(`pool.data[idx]`, shape $(n_"blocks", H_"kv", "BS", dots)$), decodes them, moves the head axis first, and
concatenates the blocks into one $(H_"kv", n_"blocks" dot "BS", D)$ array, of which the first `length` tokens are
real. Like `dequantized`, it returns the cache "as the kernel will see it".

#key-idea[
  A storage format and the bookkeeping that decides *where* things are stored are independent concerns. Because
  Chapter 4 kept them apart, the quantized paged cache is 37 lines: allocation, reference counts, `fork`,
  copy-on-write and the block table are inherited unchanged. Quantizing each token's row on its own (groups
  never cross tokens) is what makes the format compatible with appending and with paging.
]

= Fusing dequantization into attention <sec:q2-fused>

== Why the decoded numbers must never reach memory <sec:q2-why-fuse>

We have a cache of codes. The simplest way to run attention over it would reuse everything we already have: a
small kernel first decodes the whole cache into an fp16 array, and Chapter 3's version 6 then runs on that array.
Count the bytes per token per KV head, $K$ plus $V$, at $D = 128$, int8, $G = 32$:

#_tbl((1fr, auto), align: (left, right),
  [*plan*], [*bytes moved per token per KV head*],
  [fp16 cache, version 6], [read 512],
  [decode to fp16 first, then version 6], [read 288 + write 512 + read 512 $= 1312$],
  [decode inside the attention kernel], [read 288],
)

The two-kernel plan moves $1312 \/ 512 approx 2.6$ times the bytes of the uncompressed cache. Decode attention is
memory-bound (Chapter 2, Section 2.8): its time is set by the bytes it moves, so this plan would be about
2.6 times *slower* than not quantizing at all. The only plan that can win is the third: each thread reads codes,
decodes them in its registers, and uses the resulting numbers immediately, in the dot product with the query and
in the weighted sum of values. The decoded numbers live for a few instructions in registers and are never
written anywhere. This is called *fused dequantization*: the dequantization is fused into the consumer of its
output, in the same way that Chapter 3 fused the softmax into the pass over the keys.

The hypothesis of this chapter (#_sec("Motivation")) is that the fused kernel moves $288 \/ 512 = 56%$ of the
bytes and therefore takes about 56% of the time. That rests on an assumption the kernel's own header comment
makes explicit — "the extra arithmetic is free" — and #_sec("Speed") tests it.

== What changed compared with version 6 <sec:q2-diff>

`decode_quant.metal` is not a new algorithm. It is version 6 of Chapter 3 — online softmax (Section 3.4), split-K
with a merge kernel (Section 3.9), all query heads of a KV head served by one threadgroup in head chunks
(Section 3.12.4), compile-time head loops (bug \#14), and the per-sequence lengths and block-table addressing of
Chapter 4's paged kernel (Section 4.11). Its header says what is different:

#code-listing("src/metal_attention/kernels/decode_quant.metal", lines: "1–26")[
#numbered(1)[
```cpp
// decode_quant.metal — split-K decode attention over an int8/int4 KV cache,
// with dequantization FUSED into the attention loop.
//
// Algorithm and thread layout: exactly version 6 of Chapter 3 (online
// softmax, split-K, GQA head chunks inside one threadgroup). The only change
// is what a lane does when it "loads its E elements of row l": instead of
// reading E half-precision numbers it reads E integer CODES (E bytes for
// int8, E/2 bytes for int4) plus the float16 scale and zero of the group
// those elements belong to, and computes  x = code * scale + zero  in
// registers. The decoded floats never touch memory. That is the point:
// decode attention is memory-bound (Ch. 2), so reading 2-3.5x fewer bytes
// should make it up to 2-3.5x faster, while the extra arithmetic is free.
//
// Row addressing (one "row" = one token of one KV head):
//   contiguous (PAGED = false): row = (b * Hkv + kvh) * cap + l
//   paged      (PAGED = true):  row = (block_table[b][l / BS] * Hkv + kvh) * BS + l % BS
// data[row * ROW_BYTES + byte], scale/zero[row * NG + group].
//
// Keys and values may use DIFFERENT widths (KBITS, VBITS): measured on a real
// model (Ch. 5), keys need 8 bits while values survive 4 (bug #20).
//
// Template: T (q/out dtype), D, GROUP, HPT, KBITS, VBITS (8 or 4), QG (quant group size,
//           a multiple of E so one lane's E elements share one group), PAGED, BS.
// Inputs:  q (B, Hq, D); kq (rows, D*KBITS/8), vq (rows, D*VBITS/8) uint8; ks, kz, vs, vz (rows, D/QG) half;
//          block_table (B, MB) int32; lengths (B,) int32; Hq, MB, cap, chunk (int); scale (float)
// Outputs: part_m, part_z (B*Hq, S); part_acc (B*Hq, S, D) — merged by decode_merge.metal
```]
] <lst:q2-header>

The "2–3.5×" in line 11 is the byte ratio for groups of 32: $512 \/ 288 approx 1.8$ for int8 and
$512 \/ 160 = 3.2$ for int4. With $G = 128$, int4 reaches $512 \/ 136 approx 3.8$. The comment is a loose
summary: the exact range is 1.8× to 3.8×. The inputs grew from
two arrays (`k_pool`, `v_pool` in Chapter 4) to six: codes `kq`, `vq` and four fp16 arrays `ks`, `kz`, `vs`,
`vz` (key scale, key zero, value scale, value zero). The template grew by four constants: `KBITS`, `VBITS`, `QG`
(the quantization group size $G$; the name `GROUP` was already taken by the GQA group size $H_q \/ H_"kv"$ of
Chapter 2) and `PAGED`.

Mechanically, comparing the body (lines 59–141) with `decode_paged.metal` line by line: lines 60–61 and 65–93
(setup, query load, state initialisation) are identical to `decode_paged.metal` lines 25–55; lines 107–141 (the
per-head update and the merge of the SIMD-group states) are identical to its lines 68–102, apart from one
comment. What is new is three constants (lines 62–64), the helper `dequant_slice` (lines 37–57), and the first
thirteen lines of the key loop (94–106). We take them in that order.

== Row addresses and the `PAGED` flag <sec:q2-rows>

#code-listing("src/metal_attention/kernels/decode_quant.metal", lines: "60–64, 94–106")[
#numbered(60)[
```cpp
constexpr int E = D / 32;
constexpr uint NCH = (GROUP + HPT - 1) / HPT;
constexpr uint KROW_BYTES = D * KBITS / 8;
constexpr uint VROW_BYTES = D * VBITS / 8;
constexpr uint NG = D / QG;                      // quant groups per row
```]
#v(-0.4em)
#align(left, pad(left: 1.1em, text(size: 7pt, fill: ink-2)[⋮]))
#v(-0.4em)
#numbered(94)[
```cpp
uint d0 = lane * E;
uint qgrp = d0 / QG;
for (uint l = l_begin + team; l < l_end; l += n_team) {
    uint row;
    if (PAGED) {
        uint blk = uint(block_table[b * uint(MB) + l / BS]);
        row = (blk * Hkv + kvh) * BS + l % BS;
    } else {
        row = (b * Hkv + kvh) * uint(cap) + l;
    }
    float kk[E], vv[E];
    dequant_slice<KBITS, E>(kq, row * KROW_BYTES, d0, float(ks[row * NG + qgrp]), float(kz[row * NG + qgrp]), kk);
    dequant_slice<VBITS, E>(vq, row * VROW_BYTES, d0, float(vs[row * NG + qgrp]), float(vz[row * NG + qgrp]), vv);
```]
] <lst:q2-rows>

Recall the thread layout of Chapter 3 (Section 3.7.1): the 32 lanes of a SIMD-group split one row of $D$ numbers,
lane `lane` owning the $E = D \/ 32$ consecutive elements starting at $d_0 = "lane" dot E$ (line 94). For
$D = 128$, $E = 4$. Lines 62–64 fix, at compile time, the bytes per code row of $K$ and of $V$ and the number of
quantization groups per row, `NG`; for int8 keys, int4 values, $D = 128$, $G = 32$: `KROW_BYTES` $= 128$,
`VROW_BYTES` $= 64$, `NG` $= 4$.

Line 95 computes, *once, before the loop*, which quantization group the lane's elements belong to:
$"qgrp" = floor(d_0 \/ G)$. One group for all $E$ elements is a promise, and the wrapper enforces the condition
that makes it true (`qg % (D // 32) == 0`, i.e. $E$ divides $G$). Proof: group boundaries are the multiples of
$G$; since $E$ divides $G$, they are also multiples of $E$. The lane's elements $d_0, dots, d_0 + E - 1$ start at
a multiple of $E$ and contain no further multiple of $E$, hence no group boundary after their first element. So
$floor(d_0 \/ G) = floor((d_0 + E - 1) \/ G)$. For $D = 128$, $G = 32$: lanes 0–7 use group 0, lanes 8–15 group 1,
lanes 16–23 group 2, lanes 24–31 group 3.

Lines 97–103 compute the *row index* of key `l`: the position of its row in the leading axes of the pools,
counted in rows rather than bytes. The two formulas are the fp16 addresses of Chapters 3 and 4 with the final
"$dot D$" removed: contiguous rows are laid out $(B, H_"kv", "cap")$, so row $(b dot H_"kv" + "kvh") dot "cap" + ell$;
paged rows are $("NB", H_"kv", "BS")$, so row $("blk" dot H_"kv" + "kvh") dot "BS" + ell mod "BS"$ with `blk` read
from the block table, exactly as in Chapter 4. From the row index, each of the six arrays is addressed by its own
row length: byte `row * KROW_BYTES` in `kq`, byte `row * VROW_BYTES` in `vq`, element `row * NG + qgrp` in the four
scale and zero arrays (lines 105–106). This is where the shared leading axes of `_QPool` (@sec:q2-pool) pay off:
one integer addresses three arrays of different widths.

`PAGED` is a template constant, like `D`. The `if (PAGED)` on line 98 is therefore decided when the kernel is
compiled, and each of the two compiled versions contains only one branch: no run-time cost, and one source file
instead of the two (`decode_split_gqa_tg.metal`, `decode_paged.metal`) that Chapters 3 and 4 needed. The
contiguous version still receives a `block_table` and `MB` (the wrapper passes a dummy table), because both variants are
instantiated from one `mx.fast.metal_kernel` object, whose list of inputs is fixed (MLX binds every listed
input, used or not); the contiguous kernel simply never reads them.

== `dequant_slice`: one lane decodes its codes <sec:q2-dequant-slice>

#code-listing("src/metal_attention/kernels/decode_quant.metal", lines: "32–57")[
#numbered(32)[
```cpp
// Decode E elements of one row, starting at element d0, into floats.
// The E codes of one lane are contiguous (E bytes for int8, E/2 for int4),
// so they are fetched with ONE vector load instead of E (or E/2) byte loads:
// with tiny codes, the number of load INSTRUCTIONS, not bytes, is the cost
// (Ch. 5, bug #21).
template <int BITS, int E>
inline void dequant_slice(const device uchar* data, uint row_bytes_off, uint d0,
                          float s, float z, thread float* out) {
    if (BITS == 8) {
        vec<uchar, E> c = *reinterpret_cast<const device vec<uchar, E>*>(data + row_bytes_off + d0);
        for (int e = 0; e < E; ++e) out[e] = float(c[e]) * s + z;
    } else if (E == 4) {
        // Two bytes = four 4-bit codes: element 2i in the low nibble, 2i+1 in the high.
        ushort w = *reinterpret_cast<const device ushort*>(data + row_bytes_off + d0 / 2);
        out[0] = float(w & 0xF) * s + z;
        out[1] = float((w >> 4) & 0xF) * s + z;
        out[2] = float((w >> 8) & 0xF) * s + z;
        out[3] = float(w >> 12) * s + z;
    } else {
        for (int e = 0; e < E; e += 2) {
            uchar byte = data[row_bytes_off + (d0 + e) / 2];
            out[e]     = float(byte & 0xF) * s + z;
            out[e + 1] = float(byte >> 4) * s + z;
        }
    }
}
```]
] <lst:q2-dequant-slice>

`dequant_slice` is a C++ function template: `BITS` and `E` are compile-time constants, so each
instantiation keeps only one of the three branches. Its arguments are the code array, the byte offset of the row,
the lane's first element $d_0$, the group's scale and zero (already converted to fp32 by the caller), and a
pointer to the lane's $E$ output registers (`thread float*`: memory private to this thread, in practice
registers, since the array is small and indexed with compile-time indices after unrolling). @fig:q2-lane shows
what one lane does in the two cases that matter for $D = 128$.

#figure(
  kind: image,
  placement: auto,
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let t(s, body) = text(size: s, body)
    let x0 = 0.6
    let hi-f = accent-soft
    let hi-s = 0.9pt + accent
    let lo-s = 0.4pt + ink-2
    // ---------------------------------------------------------------- (a) int8
    let ya = 7.0
    let ch = 0.45
    let cwa = 0.55
    content((0, ya + 1.25), t(7.5pt)[*(a) int8* (`BITS = 8`, $E = 4$): lane 9 reads bytes $36..39$ of the row as one `uchar4`], anchor: "west")
    content((x0 - 0.15, ya + ch / 2), t(7pt)[…], anchor: "east")
    content((x0 + 16 * cwa + 0.15, ya + ch / 2), t(7pt)[…], anchor: "west")
    for i in range(16) {
      let hit = i >= 4 and i < 8
      rect((x0 + i * cwa, ya), (x0 + (i + 1) * cwa, ya + ch), fill: if hit { hi-f } else { white },
        stroke: if hit { hi-s } else { lo-s })
      if hit { content((x0 + i * cwa + cwa / 2, ya + ch / 2), t(6pt)[$c_#(i - 4)$]) }
      content((x0 + i * cwa + cwa / 2, ya - 0.15), t(4.8pt, text(fill: ink-2, str(32 + i))))
    }
    for j in range(4) {
      let xa = x0 + 4 * j * cwa
      line((xa + 0.05, ya + ch + 0.12), (xa + 4 * cwa - 0.05, ya + ch + 0.12), stroke: 0.5pt + ink-2)
      content((xa + 2 * cwa, ya + ch + 0.32), t(6pt, text(fill: if j == 1 { accent } else { ink-2 })[lane #(8 + j)]))
    }
    content((x0 + 8 * cwa, ya - 0.42), t(5.5pt, text(fill: ink-2)[byte offset within the row (`d0 = 36` for lane 9)]))
    // scale / zero arrays of the row
    let sx = 10.7
    let scw = 0.6
    for (k, (nm, yy)) in (("ks", ya), ("kz", ya - 0.8)).enumerate() {
      content((sx - 0.12, yy + ch / 2), t(6.5pt, raw(nm)), anchor: "east")
      for g in range(4) {
        let hit = g == 1
        rect((sx + g * scw, yy), (sx + (g + 1) * scw, yy + ch), fill: if hit { hi-f } else { white },
          stroke: if hit { hi-s } else { lo-s })
        content((sx + g * scw + scw / 2, yy + ch / 2), t(6pt)[#if k == 0 [$s_#g$] else [$z_#g$]])
      }
    }
    content((sx + 2 * scw, ya + ch + 0.32), t(6pt, text(fill: ink-2)[row $r$: index $4r + g$]))
    // result registers
    let ry = 5.35
    rect((1.2, ry), (8.6, ry + 0.55), stroke: 0.6pt + accent, radius: 2pt)
    content((4.9, ry + 0.275), t(6.8pt)[`kk[e] = float(c[e]) * s + z`, $e = 0..3$ $arrow.r$ elements $36..39$, registers only])
    line((x0 + 6 * cwa, ya - 0.55), (x0 + 6 * cwa, ry + 0.58), stroke: 0.7pt + accent, mark: (end: ">", size: 0.13))
    line((sx + 1.5 * scw, ya - 0.8), (8.65, ry + 0.4), stroke: 0.6pt + accent, mark: (end: ">", size: 0.12))
    content((sx + 1.5 * scw + 0.2, ya - 1.25), t(6pt)[`qgrp = 36 / 32 = 1`], anchor: "west")
    // ---------------------------------------------------------------- (b) int4
    let yb = 3.2
    let cwb = 1.1
    content((0, yb + 1.25), t(7.5pt)[*(b) int4* (`BITS = 4`, $E = 4$): lane 9 reads bytes $18, 19$ of the row as one `ushort`], anchor: "west")
    content((x0 - 0.15, yb + ch / 2), t(7pt)[…], anchor: "east")
    content((x0 + 8 * cwb + 0.15, yb + ch / 2), t(7pt)[…], anchor: "west")
    let bytes-txt = ("", "", "0x3A", "0xF0", "", "", "", "")
    for i in range(8) {
      let hit = i == 2 or i == 3
      rect((x0 + i * cwb, yb), (x0 + (i + 1) * cwb, yb + ch), fill: if hit { hi-f } else { white },
        stroke: if hit { hi-s } else { lo-s })
      if hit { content((x0 + i * cwb + cwb / 2, yb + ch / 2), t(6.5pt, raw(bytes-txt.at(i)))) }
      content((x0 + i * cwb + cwb / 2, yb - 0.15), t(4.8pt, text(fill: ink-2, str(16 + i))))
    }
    for j in range(4) {
      let xa = x0 + 2 * j * cwb
      line((xa + 0.05, yb + ch + 0.12), (xa + 2 * cwb - 0.05, yb + ch + 0.12), stroke: 0.5pt + ink-2)
      content((xa + cwb, yb + ch + 0.32), t(6pt, text(fill: if j == 1 { accent } else { ink-2 })[lane #(8 + j)]))
    }
    // the 16-bit word w, most significant nibble on the left
    let wx = 2.0
    let wy = 1.55
    let nw = 1.3
    let fields = (("15–12", "F", "w >> 12", "39", "15", "2.25"), ("11–8", "0", "(w >> 8) & 0xF", "38", "0", "−1.5"),
      ("7–4", "3", "(w >> 4) & 0xF", "37", "3", "−0.75"), ("3–0", "A", "w & 0xF", "36", "10", "1.0"))
    content((wx - 0.15, wy + ch / 2), t(7pt)[`w`], anchor: "east")
    for (i, f) in fields.enumerate() {
      rect((wx + i * nw, wy), (wx + (i + 1) * nw, wy + ch), fill: hi-f, stroke: hi-s)
      content((wx + i * nw + nw / 2, wy + ch / 2), t(7pt, raw(f.at(1))))
      content((wx + i * nw + nw / 2, wy + ch + 0.14), t(4.8pt, text(fill: ink-2)[bits #f.at(0)]))
      content((wx + i * nw + nw / 2, wy - 0.17), t(4.8pt, text(fill: ink-2)[code #f.at(4)]))
      // decoded value
      let oy = 0.35
      line((wx + i * nw + nw / 2, wy - 0.3), (wx + i * nw + nw / 2, oy + 0.62), stroke: 0.5pt + ink-2,
        mark: (end: ">", size: 0.1))
      rect((wx + i * nw + 0.05, oy), (wx + (i + 1) * nw - 0.05, oy + 0.6), stroke: 0.6pt + accent, radius: 1.5pt)
      content((wx + i * nw + nw / 2, oy + 0.42), t(5.8pt, raw("out[" + str(3 - i) + "]")))
      content((wx + i * nw + nw / 2, oy + 0.17), t(6pt)[$#f.at(5)$])
      content((wx + i * nw + nw / 2, oy - 0.17), t(5pt, text(fill: ink-2)[element #f.at(3)]))
    }
    // little-endian: byte 18 -> bits 0-7 (right half), byte 19 -> bits 8-15 (left half)
    line((x0 + 2.5 * cwb, yb - 0.3), (wx + 3 * nw, wy + ch + 0.27), stroke: 0.7pt + accent, mark: (end: ">", size: 0.12))
    line((x0 + 3.5 * cwb, yb - 0.3), (wx + 1 * nw, wy + ch + 0.27), stroke: 0.7pt + accent, mark: (end: ">", size: 0.12))
    content((8.0, 2.55), t(6pt)[byte 18 $arrow.r$ bits $0..7$, byte 19 $arrow.r$ bits $8..15$], anchor: "west")
    content((8.0, 2.2), t(6pt)[(little-endian): `w = 0xF03A`], anchor: "west")
    content((8.0, 1.25), t(6pt)[illustrative group values:], anchor: "west")
    content((8.0, 0.9), t(6pt)[$s = 0.25$, $z = -1.5$ (`vs`, `vz` at $4r + 1$)], anchor: "west")
    content((8.0, 0.55), t(6pt)[`out[e] = code * s + z`], anchor: "west")
  }),
  caption: [One lane decoding its codes ($D = 128$, $E = 4$, group size 32). Lane 9 owns elements
    $d_0 = 36$ to 39, which lie in quantization group 1. (a) int8: the four codes are bytes 36–39 of the row,
    fetched with one 4-byte vector load; the lane's scale and zero are entry $4r + 1$ of `ks` and `kz`. (b) int4:
    the four codes are the nibbles of bytes $d_0 \/ 2 = 18$ and 19, fetched as one 16-bit `ushort`. On a
    little-endian machine byte 18 becomes the low 8 bits, so the nibbles from least to most significant are
    elements 36, 37, 38, 39 — the order `quantize` packed them in. The byte values and $s, z$ are an
    illustration; the arithmetic is worked in the text.],
) <fig:q2-lane>

*The int8 branch* (lines 40–42) reinterprets the address of the lane's first code as a pointer to a vector of
$E$ bytes (`vec<uchar, E>`, i.e. `uchar4` for $E = 4$) and loads it in one instruction: the same trick as
version 6's `half4` loads (Section 3.13), but on half as many bytes: $E$ one-byte codes instead of $E$
two-byte halves. Each code is then converted to float and decoded with one multiply and one add.

*The int4 branch for $E = 4$* (lines 43–49) needs $E \/ 2 = 2$ bytes, starting at byte $d_0 \/ 2$ of the row
(two codes per byte). It loads them as one 16-bit unsigned integer `w` and peels off the four nibbles with
shifts and masks. Which nibble is which depends on how two bytes in memory become one 16-bit number. Apple's
GPUs, like the CPUs, are *little-endian*: the byte at the lower address becomes the less significant half. So
bits 0–7 of `w` are byte $d_0 \/ 2$, holding elements $d_0$ (low nibble) and $d_0 + 1$ (high nibble), and bits
8–15 are byte $d_0 \/ 2 + 1$, holding elements $d_0 + 2$ and $d_0 + 3$. Reading `w` from its least significant
nibble upward therefore yields elements $d_0, d_0 + 1, d_0 + 2, d_0 + 3$ in order — which is why `out[0]` is
`w & 0xF` and `out[3]` is `w >> 12`. The int4 tests at $D = 128$ check this chain end to end: with the opposite
byte order, elements would be swapped in pairs and the kernel would disagree with `dequantize`.

*Worked by hand* (@fig:q2-lane b). Suppose bytes 18 and 19 of a value row hold $mono("0x3A")$ and $mono("0xF0")$,
and group 1 of that row has $s = 0.25$, $z = -1.5$ (both exactly representable in fp16). Then
$w = mono("0xF0") dot 256 + mono("0x3A") = mono("0xF03A")$, and

#align(center, _tbl((auto, auto, auto, auto), align: (left, left, center, left),
  [*register*], [*expression*], [*code*], [*decoded* $c dot s + z$],
  [`out[0]`], [`w & 0xF`], [$mono("A") = 10$], [$10 dot 0.25 - 1.5 = 1.0$],
  [`out[1]`], [`(w >> 4) & 0xF`], [$3$], [$3 dot 0.25 - 1.5 = -0.75$],
  [`out[2]`], [`(w >> 8) & 0xF`], [$0$], [$0 dot 0.25 - 1.5 = -1.5$],
  [`out[3]`], [`w >> 12`], [$mono("F") = 15$], [$15 dot 0.25 - 1.5 = 2.25$],
))

Check against the packing rule of `quantize`: byte 18 should be $c_(36) + 16 c_(37) = 10 + 16 dot 3 = 58 = mono("0x3A")$,
and byte 19 should be $c_(38) + 16 c_(39) = 0 + 16 dot 15 = 240 = mono("0xF0")$. Both match. Note also the range:
codes 0 and 15 decode to $z = -1.5$ and $z + 15 s = 2.25$, the minimum and maximum of the group.

*The general int4 branch* (lines 50–56) handles other even $E$ one byte, two nibbles, at a time. For $D = 64$
($E = 2$) it runs once and is again a single load (one byte). For $D = 64$ the int8 branch loads a `uchar2`.
The Metal Shading Language specification defines vector types with 2, 3 or 4 components, so the int8 branch
is only guaranteed for $E lt.eq 4$, i.e. $D lt.eq 128$ — the head dimensions of our three benchmark shapes,
and the ones the tests exercise. The general int4 branch needs no vector type and works for any even $E$.

*Alignment.* A vector load reads $k$ bytes at once, and the natural expectation of such a load is an address that
is a multiple of $k$. Both loads satisfy that: the int8 offset is $128 r + 4 dot "lane"$, a multiple of 4; the
int4 offset is $64 r + 2 dot "lane"$, a multiple of 2 (for $D = 128$; the pools themselves are separate,
freshly allocated arrays). This is not luck: it follows from rows having a whole number of vectors' worth of
bytes and lanes starting at multiples of $E$.

The comment on lines 33–36 records a piece of history. An earlier version of this helper loaded each code byte
separately — $E$ one-byte loads for int8. The suspicion behind the change, that "the number of load
INSTRUCTIONS, not bytes, is the cost", came from the speed results of #_sec("Speed") (bug \#21); the vector loads
helped only a little, and that section explains what the real limit turned out to be.

== The rest of the loop is version 6 <sec:q2-rest>

After lines 105–106, `kk` and `vv` hold the lane's $E$ elements of key $ell$ and value $ell$ as fp32, exactly as
they did in version 6 after its `half4` loads and conversions. Everything that follows — lines 107–118, identical
to the corresponding lines of `decode_paged.metal` — is unchanged: for each of the `HPT` query heads this lane
serves, a partial dot product over its $E$ elements (`part += qv[g][e] * kk[e]`), a `simd_sum` across the 32
lanes to get the full score, and the online-softmax update of Chapter 3 (Section 3.4.3), whose last line
accumulates `acc[g][e] * c + p * vv[e]`. The decoded key enters only the dot product and the decoded value only
the weighted sum. Neither is stored. Then the SIMD-groups of a threadgroup merge their states through threadgroup
memory, and `decode_merge.metal` merges the splits, both unchanged.

== What fusion costs: the extra work per key <sec:q2-extra-work>

Fusion removes bytes but adds instructions. Counting from the code, per key and per lane, int8 keys and values,
$E = 4$, compared with version 6:

#_tbl((1fr, auto, auto), align: (left, center, center),
  [*per key, per lane*], [*version 6 (fp16)*], [*`decode_quant` (int8)*],
  [vector loads of $K$, $V$ elements], [2 (`half4`)], [2 (`uchar4`)],
  [scale and zero loads (lines 105–106)], [0], [4 (`ks`, `kz`, `vs`, `vz`)],
  [conversions to float], [8], [8 (+4 for the scales and zeros)],
  [decode multiply-adds $c dot s + z$], [0], [8],
  [per-head work (lines 107–117), per query head], [unchanged], [unchanged],
)

The scale and zero loads cost few *bytes* — eight lanes read the same fp16 number, so a row's scales and zeros
are 16 bytes in all — but they are four more load instructions per key. The 8 multiply-adds are cheap next to
what the loop already does per key: one `simd_sum`, one `exp` and a rescale *per query head* (`HPT` of them, up
to 4). Whether "cheap" means "free" depends on what limits the kernel. If the kernel waits on memory, extra
arithmetic hides under the wait; if it is already limited by the work per key, any addition shows. The kernel
header assumed the first; #_sec("Speed") measures which is true for each model shape.

== The wrapper <sec:q2-wrapper>

#code-listing("src/metal_attention/ops/quant.py", lines: "28–45, 54–68")[
#numbered(28)[
```python
    group = Hq // Hkv
    nch = -(-group // MAX_HEADS_PER_THREADGROUP)
    hpt = -(-group // nch)
    assert (threadgroup // 32) % nch == 0 and threadgroup // 32 <= 8
    S = n_splits or choose_splits(max_len, B * Hkv)
    chunk = -(-max_len // S)
    if paged:
        chunk = -(-chunk // bs) * bs
    S = -(-max_len // chunk)
    part_m, part_z, part_acc = _quant(
        inputs=[q, kpool.data, vpool.data, kpool.scale, kpool.zero, vpool.scale, vpool.zero, table, lengths,
                Hq, table.shape[1], cap, chunk, scale],
        template=[("T", q.dtype), ("D", D), ("GROUP", group), ("HPT", hpt), ("KBITS", kpool.bits),
                  ("VBITS", vpool.bits), ("QG", qg),
                  ("PAGED", paged), ("BS", bs)],
        grid=(B * Hkv * threadgroup, S, 1), threadgroup=(threadgroup, 1, 1),
        output_shapes=[(B * Hq, S), (B * Hq, S), (B * Hq, S, D)], output_dtypes=[mx.float32] * 3,
    )
```]
#v(-0.4em)
#align(left, pad(left: 1.1em, text(size: 7pt, fill: ink-2)[⋮]))
#v(-0.4em)
#numbered(54)[
```python
def quant_decode(cache: QuantKVCache, q: mx.array, scale: float | None = None, threadgroup: int = 256,
                 n_splits: int | None = None) -> mx.array:
    """q (B, Hq, D) attends to all ``cache.length`` tokens of the contiguous quantized cache."""
    B = q.shape[0]
    lengths = mx.full((B,), cache.length, dtype=mx.int32)
    table = mx.zeros((B, 1), dtype=mx.int32)  # unused when PAGED = false
    return _launch(q, cache.k, cache.v, table, lengths, cache.length, cache.Hkv, cache.bits, cache.group_size,
                   False, 1, cache.cap, scale, threadgroup, n_splits, B)


def quant_paged_decode(cache: QuantPagedKVCache, seqs: list[int], q: mx.array, scale: float | None = None,
                       threadgroup: int = 256, n_splits: int | None = None) -> mx.array:
    table, lengths = cache.block_table(seqs)
    return _launch(q, cache.kq, cache.vq, table, lengths, max(cache.length(s) for s in seqs), cache.n_kv_heads,
                   cache.bits, cache.group_size, True, cache.block_size, 0, scale, threadgroup, n_splits, len(seqs))
```]
] <lst:q2-wrapper>

Lines 28–36 are Chapter 3's launch arithmetic (head chunks, split count, chunk length) with Chapter 4's rounding of
the chunk to whole blocks in the paged case. The new part is lines 38–42: the six pool arrays go in as inputs, and
the pools' own `bits` fields become the template constants `KBITS` and `VBITS`. The width of a cache is thus
baked into the compiled kernel: an int8 cache and an int4 cache run different pipelines, each with only its own
`dequant_slice` branch. `quant_decode` gives the contiguous kernel a lengths array filled with `cache.length` and a
$(B, 1)$ table of zeros it will never read; `quant_paged_decode` passes the real block table and lengths of
Chapter 4, and `cap = 0`, which the paged branch never reads.

#check[
  For the Qwen2.5-1.5B shape ($H_q = 12$, $H_"kv" = 2$, $D = 128$), an int8-key, int4-value contiguous cache with
  $G = 32$: which template values does the wrapper pass? Which branch of `dequant_slice` does each call on lines
  105–106 compile to? What is the byte offset of lane 31's key codes in row 5?

  _Answer:_ `GROUP` $= 6$, `HPT` $= 3$ (two head chunks of 3, since `MAX_HEADS_PER_THREADGROUP` is 4),
  `KBITS` $= 8$, `VBITS` $= 4$, `QG` $= 32$, `PAGED` $=$ `false`. Keys: the `uchar4` branch; values: the
  `ushort` branch ($E = 4$). Lane 31 has $d_0 = 124$, so its key codes are at byte $5 dot 128 + 124 = 764$ of `kq`
  (and its value codes at byte $5 dot 64 + 62 = 382$ of `vq`).
]

= Testing <sec:q2-testing>

== Two sources of error, two oracles <sec:q2-oracles>

The output of `quant_decode` differs from exact attention over the original keys and values for two unrelated
reasons:

+ *Quantization error*: the cache holds $c dot s + z$ instead of $x$. This is a property of the *format*, not of
  any code; it would be there with a perfect kernel.
+ *Kernel error*: a bug (a wrong nibble, a wrong row, a wrong group index) or floating-point rounding in the
  kernel's arithmetic.

A test that compares the kernel against exact attention on the *original* data sees the sum of the two, and
cannot tell them apart. Worse, it needs a tolerance large enough to absorb the quantization error — for int4,
large enough to hide many bugs. The tests therefore split the question. The *kernel* is compared with the fp64
reference of Chapter 2 (Section 2.9) applied to the *dequantized* cache, the numbers `dequantized()` and
`gather()` return. Those are exactly the numbers the kernel is supposed to decode, so the only difference left is
kernel error. Quantization error is then studied separately, without the kernel (@sec:q2-synthetic and #_sec("Accuracy on a real model")).

#key-idea[
  When an approximation and an implementation are stacked, test each against its own oracle. Compare the kernel
  with a reference that applies the *same* approximation (here: attention on the dequantized cache), and the
  tolerance can stay as tight as for an exact kernel. Measure the approximation on its own. By the triangle
  inequality, $|"kernel" - "exact"| lt.eq |"kernel" - "ref"("dequant")| + |"ref"("dequant") - "exact"|$: the
  two separately measured errors bound the total.
]

== The kernel sweep <sec:q2-sweep>

#code-listing("tests/test_quant.py", lines: "12–13, 63–86")[
#numbered(12)[
```python
# Kernel vs fp64 attention on the DEQUANTIZED cache: only fp16-output rounding remains.
KERNEL_ATOL = 2e-3
```]
#v(-0.4em)
#align(left, pad(left: 1.1em, text(size: 7pt, fill: ink-2)[⋮]))
#v(-0.4em)
#numbered(63)[
```python
# ----------------------------------------------------------------- contiguous kernel
def _check_contig(B, Hq, Hkv, L, D, bits, G, dtype=mx.float16, chunks=(1,)):
    mx.random.seed(L + D + bits + G)
    c = QuantKVCache(B, Hkv, D, capacity=L + 5, bits=bits, group_size=G)
    k, v = mx.random.normal((B, Hkv, L, D)), mx.random.normal((B, Hkv, L, D))
    bounds = np.linspace(0, L, len(chunks) + 1).astype(int)
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            c.append(k[:, :, a:b], v[:, :, a:b])
    q = mx.random.normal((B, Hq, D)).astype(dtype)
    kd, vd = c.dequantized()
    got = np.asarray(quant_decode(c, q).astype(mx.float32))
    assert np.abs(got - ref.decode_attention(q, kd, vd)).max() <= KERNEL_ATOL


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("G", [32, 64, 128])
@pytest.mark.parametrize("L", [1, 7, 128, 1000, 4096])
@pytest.mark.parametrize("group", [1, 4, 6])
@pytest.mark.parametrize("D", [64, 128])
def test_kernel_matches_dequantized_reference(D, group, L, G, bits):
    if G > D:
        pytest.skip("group larger than head dim")
    _check_contig(1, 2 * group, 2, L, D, bits, G)
```]
] <lst:q2-sweep>

`_check_contig` builds a cache with a little spare capacity (`L + 5`, so the kernel must respect `length`, not
`cap`), appends random keys and values in `len(chunks)` pieces, and compares the kernel with
`ref.decode_attention` on `c.dequantized()`. The sweep crosses both widths, three group sizes, five context
lengths, three GQA group sizes and two head dimensions: $2 dot 3 dot 5 dot 3 dot 2 = 180$ combinations, of which the
30 with $G = 128 > D = 64$ are skipped, leaving 150 kernel runs. Each axis targets a way the kernel can go wrong:

- *`bits`* selects the `dequant_slice` branch; *`D`* selects $E$ (2 or 4) and with it the vector types — at
  $D = 64$, int4 takes the general byte-wise branch, at $D = 128$ the `ushort` branch.
- *`G`* changes `NG` and the lane-to-group map: with $G = 128$ every lane uses group 0, with $G = 32$ the
  group changes every 8 lanes (at $D = 128$). A wrong `qgrp` would decode with a neighbour's scale.
- *`L`* $in {1, 7, 128, 1000, 4096}$ covers a single key, fewer keys than SIMD-groups, and lengths that are not
  multiples of the split chunk; *`group`* $in {1, 4, 6}$ covers MHA, one head chunk of 4, and two chunks
  of 3 (the Qwen case).

*Why $2 dot 10^(-3)$?* The comment on line 12 says it: once quantization error is removed, the remaining
difference is mostly the rounding of the *output* to fp16 (the query is fp16, so the output is too), plus fp32
accumulation error. An attention output is a weighted average of value rows, so its magnitude is at most that of
the largest value element. With standard-normal values, outputs above 4 in magnitude are already rare (and an
average over many keys is far smaller). fp16 has 10 fraction bits, so in $[2, 4)$ its spacing is $2^(-9)$ and the
rounding error at most $2^(-10) approx 0.98 dot 10^(-3)$; in $[4, 8)$ at most $2^(-9) approx 1.95 dot 10^(-3)$.
The tolerance thus admits correct fp16 rounding of outputs up to magnitude 8 and nothing coarser. A decoding bug
would be far larger: a wrong nibble or a wrong scale moves a value by whole quantization steps — $s$ is about
$1 \/ 15$ of a group's range for int4 — not by $10^(-3)$. Chapter 2 (Section 2.11.2) made the same argument for
the fp16 kernels.

Two more tests reuse `_check_contig`: `test_append_in_chunks_and_batch` appends 777 tokens in four pieces (194, 194, 194 and 195
tokens; `_check_contig` uses only the number of entries in `chunks`)
to a batch of 3 sequences (exercising the slicing in `append` and the batch index in the row formula), and
`test_query_dtypes` runs fp32 and bf16 queries, which change the template type `T`.

== Testing the quantizer <sec:q2-quantizer-tests>

The kernel tests take `quantize` and `dequantize` on trust: if both had the same bug (say, swapped nibbles in both),
kernel and reference would agree. So the quantizer gets its own tests, against properties that come from the
mathematics rather than from the code.

#code-listing("tests/test_quant.py", lines: "17–25, 35–41")[
#numbered(17)[
```python
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("G", [32, 64, 128])
def test_roundtrip_error_within_half_step(bits, G):
    x = mx.random.normal((3, 7, 128)) * 3
    qt = quantize(x, bits, G)
    err = np.abs(np.asarray(dequantize(qt)) - np.asarray(x)).reshape(3, 7, 128 // G, G)
    step = np.asarray(qt.scale.astype(mx.float32))[..., None]
    # half a step, plus slack for float16 rounding of scale and zero
    assert (err <= 0.5 * step * 1.01 + 1e-3).all()
```]
#v(-0.4em)
#align(left, pad(left: 1.1em, text(size: 7pt, fill: ink-2)[⋮]))
#v(-0.4em)
#numbered(35)[
```python
def test_int4_nibble_order():
    # group = [0, 1, ..., 15, 0, 1, ...]: min 0, max 15, scale 1 -> code == value
    x = mx.array([[float(i % 16) for i in range(32)]])
    qt = quantize(x, 4, 32)
    b = np.asarray(qt.data)[0]
    assert b[0] == (0 | (1 << 4)) and b[1] == (2 | (3 << 4))   # element 2i low, 2i+1 high
    assert np.array_equal(np.asarray(dequantize(qt)), np.asarray(x))
```]
] <lst:q2-quantizer-tests>

*The error bound* (lines 17–25) checks the theorem of @sec:ch5-bound, $|x - hat(x)| lt.eq s \/ 2$, element by element with
each group's own stored step, on 21 rows of 128 numbers drawn with standard deviation 3, for both widths and
three group sizes. In exact arithmetic the theorem holds for every element that lies on the span of the grid,
$[z, z + (2^b - 1) s]$. Two effects of finite precision can push an element a hair past the bound: fp32 rounding
in `(g - zero) / s32` and in `c * scale + zero` (relative size about $10^(-7)$), and elements that fall just
outside the span because $z$ and $s$ were rounded to fp16 (the clip decodes such an element to the nearest end of
the grid, so its error is its distance to it). The slack — $1%$ of the bound plus $10^(-3)$ — covers both, yet a
real bug, such as an off-by-one code or another group's scale, would exceed the bound by a whole step.

*The nibble order* (lines 35–41) uses a group designed so that the codes equal the values: the 32 numbers
$0, 1, dots, 15, 0, 1, dots, 15$ have minimum 0 and maximum 15, so $s = 15 \/ 15 = 1$ and $z = 0$, both exact in
fp16, and the code of $x$ is $x$. Byte 0 must then be $0 + 16 dot 1 = 16$ and byte 1 must be
$2 + 16 dot 3 = 50$ — element $2i$ low, $2i + 1$ high, the convention the kernel's `ushort` branch decodes. The
round trip must be *exact* (`array_equal`), because every value is on the grid. This test pins the convention
independently of the kernel; the kernel tests then check that the kernel follows it.

The remaining quantizer tests check edge cases: a constant group decodes exactly (the `scale == 0` path of line
47 of `quant.py`); in random int8 groups the minimum gets code 0 and the maximum code 254 or 255 (the comment
allows one code lost to fp16 rounding of the scale); the shapes and dtypes of `QTensor`; and the bytes-per-token
formula on four cases, including $D = 128$, int4, $G = 128$: $64 + 4 dot (128 \/ 128) = 68$.

== Paged versus contiguous, forks, and mixed widths <sec:q2-paged-tests>

#code-listing("tests/test_quant.py", lines: "117–130")[
#numbered(117)[
```python
@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("bs", [8, 16, 64])
def test_paged_quant_matches_contiguous_quant(bits, bs):
    L = 513
    k, v = mx.random.normal((1, 2, L, 128)), mx.random.normal((1, 2, L, 128))
    c = QuantKVCache(1, 2, 128, capacity=L, bits=bits, group_size=32)
    c.append(k, v)
    pc = QuantPagedKVCache(-(-L // bs) + 2, bs, 2, 128, bits, 32)
    s = pc.new_sequence()
    pc.append(s, k[0], v[0])
    q = mx.random.normal((1, 12, 128)).astype(mx.float16)
    a = np.asarray(quant_decode(c, q).astype(mx.float32))
    b = np.asarray(quant_paged_decode(pc, [s], q).astype(mx.float32))
    assert np.abs(a - b).max() <= 1e-3
```]
] <lst:q2-paged-test>

This test uses the contiguous kernel as the oracle for the paged one, as Chapter 4 did (Section 4.12.1). The same
513 tokens go into a contiguous cache in one append and into a paged cache that `PagedKVCache.append` cuts into
blocks of 8, 16 or 64 — 513 is one more than a multiple of all three, so the last block holds a single token.
Because quantization is row-local, both caches hold identical codes, scales and zeros; only their addresses
differ. Unlike Chapter 4, the test does not demand identical bits, and allows $10^(-3)$: the paged wrapper rounds
the chunk length up to whole blocks (line 35 of `ops/quant.py`), so the split boundaries — and with them the
order in which the floating-point sums are formed — can differ between the two launches.

`test_paged_quant_variable_lengths_and_fork` (lines 133–148) builds three sequences of 40, 49 and 3 tokens in
blocks of 16, where the second is a fork of the first that then appends 9 tokens. The fork shares the first
sequence's partly filled third block (tokens 32–39), so the first append to the child triggers copy-on-write
through `_copy_block`. Each sequence's output is compared with the fp64 reference on its own `gather()`. Finally,
`test_mixed_key_value_bits` (lines 151–160) checks both mixed formats, $K$ int8 with $V$ int4 and the reverse:
that the two pools have rows of $128 dot 8 \/ 8 = 128$ and $128 dot 4 \/ 8 = 64$ bytes as appropriate, and that
the kernel, now compiled with `KBITS` $eq.not$ `VBITS`, still matches the reference on the dequantized cache.
Without this test, a kernel that accidentally used `KROW_BYTES` for the values would pass every other test,
since everywhere else the two widths are equal.

== A sanity check against the unquantized cache <sec:q2-sanity>

One test, `test_accuracy_vs_unquantized` (lines 105–113), compares the kernel with the fp64 reference on the
*original* keys and values (2048 random tokens, $G = 32$). Its comment is careful to call it "sanity, not a spec".
Its tolerances, $10^(-2)$ for int8 and $10^(-1)$ for int4, are not derived from anything; they only catch gross
failures, such as a format that destroys the data entirely. What a quantized cache does to attention is a
question of measurement, and it is the subject of the next section.

== What the tests do not cover <sec:q2-not-covered>

- *Head dimensions other than 64 and 128.* $D = 256$ is untested: its int8 branch would need an 8-component
  vector load (`vec<uchar, 8>`), outside the 2-to-4 components the specification defines, while the int4
  general branch would still apply. Nothing in the wrapper rejects $D = 256$.
- *Real data.* All inputs are standard-normal random numbers. Real keys are not (#_sec("Accuracy on a real model")),
  and the quantizer tests would not notice a format that is correct but useless on real data.
- *Speed.* Nothing in the test suite measures time; that is the benchmark's job (#_sec("Speed")).

= Accuracy on synthetic data <sec:q2-synthetic>

The tests establish that the kernel computes attention over exactly the numbers the cache stores. The remaining
question is how much those numbers differ from the originals *in effect*: not "how far is $hat(x)$ from $x$?" (at most
$s \/ 2$, by @sec:ch5-bound) but "how far is the attention output from what it would have been?". The benchmark
`bench/decode_quant.py` answers that on synthetic data; #_sec("Accuracy on a real model") answers it on a real model.

== The experiment <sec:q2-acc-setup>

#code-listing("bench/decode_quant.py", lines: "85–113")[
#numbered(85)[
```python
def accuracy() -> dict:
    mx.random.seed(0)
    Hq, Hkv, D, L = 32, 8, 128, 4096
    out = {"setup": {"Hq": Hq, "Hkv": Hkv, "D": D, "L": L, "queries": 16,
                     "note": "SYNTHETIC data; fp16 cache output is the reference"}, "rows": []}
    q = mx.random.normal((16, Hq, D)).astype(mx.float16)
    base_k = mx.random.normal((1, Hkv, L, D))
    v = mx.random.normal((1, Hkv, L, D)).astype(mx.float16)
    outlier = mx.ones((D,)).at[mx.arange(0, D, D // 8)].multiply(10.0)
    datasets = {"iid_normal": base_k.astype(mx.float16),
                "k_outlier_channels": (base_k * outlier).astype(mx.float16)}

    def attn(kk, vv):
        return np.asarray(att.decode_attention(q, mx.broadcast_to(kk, (16, Hkv, L, D)),
                                               mx.broadcast_to(vv, (16, Hkv, L, D)),
                                               variant="split_gqa_tg_vec").astype(mx.float32))

    for dname, k in datasets.items():
        ref16 = attn(k, v)
        for bits, G in FORMATS:
            kq = dequantize(quantize(k, bits, G), mx.float16)
            vq = dequantize(quantize(v, bits, G), mx.float16)
            for which, (kk, vv) in {"both": (kq, vq), "k_only": (kq, v), "v_only": (k, vq)}.items():
                e = np.abs(attn(kk, vv) - ref16)
                out["rows"].append({"data": dname, "bits": bits, "group": G, "quantized": which,
                                    "max_abs_err": float(e.max()), "mean_abs_err": float(e.mean()),
                                    "output_rms": float(np.sqrt((ref16 ** 2).mean()))})
            print(dname, bits, G, {r["quantized"]: f"{r['max_abs_err']:.2e}" for r in out["rows"][-3:]})
    return out
```]
] <lst:q2-acc>

The shape is Llama-3-8B's ($H_q = 32$, $H_"kv" = 8$, $D = 128$) at $L = 4096$ tokens, with 16 independent random
queries attending to one shared cache (`broadcast_to` repeats it without copying). Each configuration therefore
produces $16 dot 32 dot 128 = 65536$ output numbers, over which the maximum and the mean absolute error are taken.
Four features of the design matter for reading the results:

+ *The reference is the fp16 cache*, run through Chapter 3's version 6 (`split_gqa_tg_vec`), not exact fp64
  attention. The question is "what does quantizing *the fp16 cache we would otherwise have* cost?".
+ *The quantized runs use the same kernel* on `dequantize(quantize(·))`, decoded to fp16. Quantizing and
  immediately decoding, so that the rest of the pipeline sees ordinary numbers that carry the quantization error,
  is called *fake quantization*. It isolates the format from the fused kernel; the tests of @sec:q2-testing are
  what connect the two.
+ *$K$ and $V$ are quantized separately* (`k_only`, `v_only`) and together (`both`), so their contributions can be
  told apart.
+ *Two datasets.* In `iid_normal`, every key element is an independent standard-normal number. In
  `k_outlier_channels`, 8 of the 128 key channels (dimensions $d = 0, 16, 32, dots, 112$, every sixteenth) are
  multiplied by 10. The bench's docstring calls this "the pattern real LLM keys are reported to show"; #_sec("Accuracy on a real model")
  measures it on a real model. The values are the *same* standard-normal array in both datasets.

Each group of 32 key channels ($d = 0..31$, $32..63$, ...) thus contains two outlier channels; a group of 128
contains all eight. This benchmark measures no time, so the power state of the machine (see @sec:ch5-motivation) does not
affect it.

== The numbers <sec:q2-acc-numbers>

@tab:q2-acc lists all 24 rows of the `accuracy` entry of `results/decode_quant.json`. To make errors comparable
across datasets we divide by the *output RMS* (root mean square: $sqrt("mean of the squares")$) of the fp16
reference, recorded in the same rows: $0.0259$ for `iid_normal` and $0.220$ for `k_outlier_channels`. The
percentages are that division.

#figure(
  kind: table,
  caption: [Attention-output error of fake-quantized caches on synthetic data (Llama-3-8B shape, $L = 4096$, 16
    queries; reference: the fp16 cache through version 6). Mean absolute error in units of $10^(-3)$, with the
    error relative to the output RMS in parentheses; last column: maximum absolute error with both $K$ and $V$
    quantized. From the `accuracy` rows of `results/decode_quant.json`.],
  block(breakable: false, table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else if y == 5 { (top: 0.4pt + rule-c) } else { none },
    inset: (x: 5pt, y: 3pt),
    [*data*], [*format*], [*both*], [*$K$ only*], [*$V$ only*], [*max, both*],
    [iid normal], [int8, $G = 32$], [0.135 (0.52%)], [0.095 (0.37%)], [0.095 (0.37%)], [0.0009],
    [], [int8, $G = 128$], [0.170 (0.66%)], [0.122 (0.47%)], [0.120 (0.47%)], [0.0011],
    [], [int4, $G = 32$], [2.30 (8.9%)], [1.63 (6.3%)], [1.63 (6.3%)], [0.0139],
    [], [int4, $G = 128$], [2.92 (11.3%)], [2.06 (8.0%)], [2.04 (7.9%)], [0.0174],
    [$K$ outlier], [int8, $G = 32$], [3.00 (1.4%)], [2.90 (1.3%)], [0.68 (0.31%)], [0.063],
    [channels], [int8, $G = 128$], [5.63 (2.6%)], [5.53 (2.5%)], [0.87 (0.40%)], [0.146],
    [], [int4, $G = 32$], [49.9 (22.7%)], [48.1 (21.8%)], [11.4 (5.2%)], [0.803],
    [], [int4, $G = 128$], [97.4 (44.3%)], [95.4 (43.3%)], [14.8 (6.7%)], [1.859],
  )),
) <tab:q2-acc>

== Reading the table: four regularities <sec:q2-acc-read>

*1. The error is proportional to the step.* Going from 8 to 4 bits at fixed $G$ makes the step
$s = "range" \/ (2^b - 1)$ larger by $255 \/ 15 = 17$. On iid data the mean error grows by $1.626 \/ 0.0952 = 17.1$
($V$ only, $G = 32$) and by $1.628 \/ 0.0953 = 17.1$ ($K$ only). On the outlier data the ratios are 16.8 ($V$) and
16.6 ($K$). An error that scales exactly with the size of the perturbation is the signature of the *linear
regime*: the perturbation is small enough that the output responds to it like a linear function. The int4 rows of
the outlier data, where the errors are no longer small, bend away from 17 a little.

*2. Larger groups cost a little.* Going from $G = 32$ to $G = 128$ raises every iid error by a factor of about 1.26
(for example $0.120 \/ 0.0952$ for $V$ at int8). A group of 128 numbers has a wider range than a group of 32 drawn
from the same distribution — its extremes are more extreme — and the step is proportional to the range. In
exchange $G = 128$ stores a quarter of the scales and zeros: 132 instead of 144 bytes per row at int8.

*3. Errors from $K$ and $V$ add in quadrature.* On iid data, the `both` column is $sqrt(2)$ times the single
columns: $0.1348 \/ 0.0953 = 1.414$ at int8, $G = 32$, and $2.303 \/ 1.627 = 1.415$ at int4. In general, `both` is
close to $sqrt(K^2 + V^2)$; on the outlier data at int8, $G = 32$: $sqrt(2.902^2 + 0.679^2) = 2.98$ against a
measured 3.00. Quadrature is what independent random errors do — their variances add — and it means that the
larger of the two dominates: when keys are bad, quantizing values better buys almost nothing.

*4. On iid data, $K$ and $V$ matter equally; with outlier channels, $K$ is far worse.* On iid data the $K$-only
and $V$-only columns agree to within 2% in every row. With outlier key channels, the $K$-only error grows to
$1.3%$ of the output at int8 and $21.8%$ at int4 ($G = 32$), while the $V$-only error stays where it was in
relative terms, $0.31%$ and $5.2%$. The next two subsections explain both halves of this observation.

== A model of how cache errors reach the output <sec:q2-model>

Write the attention output for one query head as $bold(o) = sum_ell p_ell bold(v)_ell$, with weights
$p_ell = e^(t_ell) \/ sum_j e^(t_j)$ and scores $t_ell = bold(q) dot bold(k)_ell \/ sqrt(D)$ (Chapter 2). Model
each rounding error as an independent random number, uniform on $[-s \/ 2, s \/ 2]$. Its variance is
$ sigma_epsilon^2 = 1 / s integral_(-s\/2)^(s\/2) x^2 dif x = s^2 / 12. $ <eq:q2-uniform>

*Value errors.* Replace $bold(v)_ell$ by $bold(v)_ell + bold(epsilon)_ell$. The output changes by
$sum_ell p_ell bold(epsilon)_ell$: an average of independent errors, whose variance per coordinate is
$sigma_epsilon^2 sum_ell p_ell^2$. Define the *effective number of keys*
$ N_"eff" = 1 / (sum_ell p_ell^2). $ <eq:q2-neff>
If all $L$ weights are equal, $N_"eff" = L$; if one key takes all the weight, $N_"eff" = 1$. So the value error
has RMS $sigma_epsilon \/ sqrt(N_"eff")$: averaging over many keys averages the errors away.

*The output itself.* The values are independent standard-normal numbers, independent of the weights, so by the same
computation each output coordinate has variance $sum_ell p_ell^2 = 1 \/ N_"eff"$: the output RMS is
$1 \/ sqrt(N_"eff")$. This lets us read $N_"eff"$ off the results file. For `iid_normal`,
$N_"eff" approx 1 \/ 0.02585^2 approx 1496$ of the 4096 keys; for `k_outlier_channels`,
$N_"eff" approx 1 \/ 0.2202^2 approx 21$. Multiplying 8 key channels by 10 makes the scores far more spread out, so
the softmax concentrates on a few dozen keys instead of about fifteen hundred. The *relative* value error is then
$ (sigma_epsilon \/ sqrt(N_"eff")) / (1 \/ sqrt(N_"eff")) = sigma_epsilon, $
independent of how concentrated the attention is. That is why the $V$-only percentages hardly move between the
two datasets (0.37% versus 0.31% at int8, $G = 32$): the values, and therefore their groups and steps, are the same
arrays in both.

*Key errors.* Replace $bold(k)_ell$ by $bold(k)_ell + bold(epsilon)_ell$. The score moves by
$delta_ell = bold(q) dot bold(epsilon)_ell \/ sqrt(D)$, with variance $sigma_epsilon^2 |bold(q)|^2 \/ D$. For a
standard-normal query $|bold(q)|^2 approx D$, so $sigma_delta approx sigma_epsilon$. To first order (using
$e^delta approx 1 + delta$), a weight becomes $p_ell (1 + delta_ell - overline(delta))$ with
$overline(delta) = sum_j p_j delta_j$, and the output changes by
$sum_ell p_ell (delta_ell - overline(delta)) bold(v)_ell$. With $overline(delta)$ small (an average of many
independent zero-mean terms), this is again a weighted sum of independent errors times unit-variance values: RMS
$approx sigma_delta \/ sqrt(N_"eff") approx sigma_epsilon \/ sqrt(N_"eff")$. *The model predicts that, on iid data,
quantizing $K$ and quantizing $V$ with the same format hurt equally* — which is regularity 4, to within 2%.

*A numerical check.* For a Gaussian error the mean absolute value is $sqrt(2 \/ pi)$ times the RMS. Combining
with @eq:q2-uniform, the model predicts a relative mean error of
$sqrt(2 \/ pi) dot s \/ sqrt(12) approx 0.2303 s$. Inverting it on the iid $V$-only rows gives the step and hence
the typical range of a group, $s dot (2^b - 1)$:

#_tbl((auto, auto, auto, auto), align: (left, right, right, right),
  [*format*], [*relative mean error*], [*implied step $s$*], [*implied range $s(2^b - 1)$*],
  [int8, $G = 32$], [0.00368], [0.0160], [4.08],
  [int4, $G = 32$], [0.0629], [0.273], [4.10],
  [int8, $G = 128$], [0.00466], [0.0202], [5.16],
  [int4, $G = 128$], [0.0790], [0.343], [5.15],
)

Two independent measurements per group size, at 8 and at 4 bits, imply the same range (4.08 and 4.10; 5.16 and
5.15), and the ranges are of the right size: about 4 standard deviations for 32 standard-normal samples, a little
more for 128. You can check those two ranges directly with a few lines of NumPy, drawing groups of 32 and 128
standard-normal numbers and averaging $max - min$ (the benchmark does not record them). A model with no fitted
parameter that reproduces four measurements this closely is probably capturing what happens.

#check[
  Using the model, predict the `both` error relative to the output RMS for int8, $G = 32$ on iid data, from the
  $K$-only and $V$-only entries (0.37% each). Then predict what happens to the absolute $V$-only error (not the
  relative one) if the softmax were perfectly uniform over all 4096 keys.

  _Answer:_ independent errors add in quadrature, so $sqrt(0.37^2 + 0.37^2) approx 0.52%$, as measured.
  With uniform weights $N_"eff" = 4096$ instead of about 1496, so the absolute error would shrink by
  $sqrt(4096 \/ 1496) approx 1.65$ — and so would the output RMS, leaving the relative error unchanged.
]

== Outlier channels: keys suffer, values do not <sec:q2-outliers>

Now the outlier dataset. Every group of 32 key channels contains two channels whose numbers are 10 times larger
than the other 30. The group's range, and with it its step, is set by those two; the 30 ordinary channels are
quantized with a step sized for numbers ten times their own. @sec:ch5-groups called this the outlier problem; here it is
in numbers. Relative to the output, the $K$-only error grows from 0.37% to 1.32% at int8, $G = 32$ — a factor of
3.6 — and from 6.3% to 21.8% at int4. With $G = 128$, every group contains all eight outlier channels and the
damage is larger still: 2.5% at int8 and 43% at int4, with a worst output off by 1.86 when the typical output is
0.22 in size. At that point the first-order model no longer applies: the score errors are large enough to change
*which* keys the softmax picks, and the output is not a slightly perturbed version of the right answer but, for
some heads, a different answer.

If we push the model anyway, it attributes the 3.6× to a 3.6× larger key step, i.e. a typical key-group range of
about $0.0132 \/ 0.2303 dot 255 approx 14.6$ instead of 4.1. We did not record group ranges, so this is an
inference, not a measurement; and the model is less accurate under such concentrated attention ($N_"eff" approx 21$
violates "many independent terms"): applied to the $V$-only row of the same dataset it implies a value range of
3.4, where the values are exactly the iid arrays whose range we found to be 4.1. Treat the 14.6 as "roughly
three to four times wider", which is what two outliers of ten times the usual size in a group of 32 should do.

The values, meanwhile, are untouched by the outliers — they are the same arrays — and their relative error stays at
0.31–0.40% (int8) and 5.2–6.7% (int4). Their *absolute* error grew (0.095 to 0.68 $dot 10^(-3)$ at int8,
$G = 32$) only because the output itself grew, from RMS 0.026 to 0.22, as attention concentrated on fewer keys.

#pitfall[
  Do not compare raw error numbers across experiments whose outputs differ in size. The $V$-only absolute error
  is seven times larger on the outlier dataset, although nothing about the values or their quantization changed;
  relative to the output it is slightly *smaller*. Always ask "error relative to what?" before concluding that
  a format got worse.
]

== What the synthetic experiment tells us, and what it cannot <sec:q2-acc-limits>

The synthetic results support three conclusions. First, *int8 is accurate* in every configuration we tried:
under 1.5% mean relative error with $G = 32$ even with outlier channels. Second, *int4 is a different regime*: on
iid data it costs 6–8% of the output per tensor, and with outlier keys more than 20%. Third, *keys and values are
not symmetric* once keys have outlier channels: the same int4 format that costs the values 5.2% costs the keys
21.8%, so a format with more bits for keys than for values is worth considering.

What synthetic data cannot tell us is whether any of these errors *matter*. A mean error of 5% of the output RMS
might change nothing a language model cares about, or it might derail every prediction; the answer depends on
the real distribution of keys and values, on all layers at once, and on how errors accumulate through a forward
pass. Nor does it tell us how large real outliers are. Both questions need a real model, and that is where
#_sec("Accuracy on a real model") begins.
