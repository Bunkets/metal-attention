// part1.typ — Chapter 5, first part: learning objectives, prerequisites, motivation (bytes per token and the
// speed hypothesis), number formats (fp32/fp16/bf16 bit layouts with encodings by hand; integers; range vs
// precision; why bf16 exists), quantization from first principles (affine map, symmetric vs asymmetric, the
// half-step error bound with proof, a by-hand int4 example, group-wise scales and the outlier problem, storing
// scale/zero in fp16), and bit packing (nibble order, a byte by hand, the bytes-per-token formula and table).
// Measured numbers: results/decode_quant.json (metadata.power_source; memory rows; the speed rows of
// llama3-8b at L = 32768: fp16_v6, int8_g32, int4_g32, k8v4_g32, fields median_s, round_medians_s, bytes_read,
// gbps_on_bytes_read, pct_of_peak_read; peak_read_gbps_used; AC re-run of 2026-12-01),
// results/battery-2026-11-26/comparison.json (decode_quant summary of the battery-vs-AC comparison),
// results/bandwidth.json summary
// (peak_read_gbps, peak_read_range_gbps; recall). Every other number is arithmetic shown in the text.
// Listings: `git show 8b8b894:src/metal_attention/kv_cache/quant.py`, lines 50–52 and 68–72, verbatim.
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
#import "@preview/cetz:0.4.2"
// Keep the unit "GB/s" on one line (a line may otherwise break after the slash).
#show "GB/s": it => box(it)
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
#let _ink = rgb("#52514e")
#let _grey = rgb("#f3f2ee")

= Learning objectives

#objectives(
  [Read the bit layouts of *fp32*, *fp16* and *bf16*, encode and decode a number in each by hand, and explain
    the trade between *dynamic range* and *precision* that the three formats make differently.],
  [Define *quantization* and *dequantization* with a *code*, a *scale* and a *zero point*; quantize and
    dequantize a group of numbers by hand at 4 and 8 bits, in the *asymmetric* scheme our cache uses and in the
    *symmetric* one it does not.],
  [Prove that our quantizer's error is at most *half a step*, explain why the scale and zero point must be
    rounded to fp16 *before* the codes are computed, and show by example why one *outlier* ruins the accuracy
    of its whole group.],
  [Pack 4-bit codes two to a byte in the order our code uses, and compute the bytes per token of any format
    from one formula.],
  [Read our quantized caches line by line, including *quantize-on-append*, and explain how the paged version
    reuses the storage hooks of Chapter 4 unchanged.],
  [Read the decode kernel with *fused dequantization*, name exactly what changed from Chapter 3's version 6, and
    explain how the tests separate kernel bugs from quantization error.],
  [Explain, from measurements on a real model, why 4-bit *keys* destroy the model while 4-bit *values* are
    almost harmless, and choose a format accordingly.],
  [Explain why reading 1.8 to 3.8 times fewer bytes made our kernel faster in only one corner of our measurements,
    using the roofline.],
)

= Prerequisites and where this fits <sec:ch5-prereq>

As in Chapter 4, nothing from the earlier chapters is taught again here; we point back to the exact section
whenever we lean on something.

From *Chapter 0* you need the *roofline* (Section 0.7), the idea that a kernel's speed is capped either by
arithmetic or by memory traffic, and our machine's measured bandwidth roof, a median of 83.6 GB/s for large
reads (`results/bandwidth.json`, `summary.peak_read_gbps`, Section 0.7.3).

From *Chapter 1* you need to know that a floating-point number keeps a fixed number of significant bits and
rounds every result (Section 1.6.4), and the discipline that our kernels load data in whatever type it is
stored in but compute in fp32 (Section 1.12.5). This chapter opens up the floating-point formats themselves,
bit by bit, in @sec:ch5-formats.

From *Chapter 2* you need the *KV cache* (Section 2.7.4), its layout and its size of
$2 dot H_"kv" dot D dot "itemsize"$ bytes per token per layer (Section 2.7.4.2), our three benchmark shapes
(Section 2.6.4), and the central argument of that chapter: decode attention reads every key and value once and
does very little arithmetic per byte, so it is *memory-bound* and its time is bounded below by bytes divided by
bandwidth (Sections 2.8 and 2.8.5).

From *Chapter 3* you need *version 6* of the decode kernel (Section 3.13), with split-K (Section 3.9), GQA head
chunks in one threadgroup (Section 3.12.4) and the register cliff (Section 3.12.2). From *Chapter 4* you need the
paged cache and in particular its *storage hooks* (Section 4.7.4), the two methods through which every byte of
a block is written and copied, and the paged kernel (Section 4.11).

You do not need any background in numerical analysis or signal processing. Everything about number formats and
rounding that we use is built up in #ref(<sec:ch5-formats>, supplement: [Sections])–#ref(<sec:ch5-packing>, supplement: none).

*Where this fits.* M0 measured the machine. M1 built elementwise kernels, reductions and softmax. M2 defined
attention and wrote a first decode kernel; M3 made decode fast, reading the KV cache at close to the bandwidth
roof for long contexts; M4 stored the cache in fixed-size blocks so that a batch of sequences of different
lengths wastes almost no memory. In all of those chapters every key and value was stored as a 16-bit
floating-point number. *M5 (this chapter)* stores them in 8 or 4 bits instead. That attacks the same two
resources from a different side: memory *capacity* (how many tokens fit) and memory *traffic* (how many bytes a
decode step reads). M6 implements multi-head latent attention, a model architecture that shrinks the cache by
changing what is stored, and M7 runs our kernels inside a real model; this chapter already borrows M7's model
integration to measure quality (#_sec("Accuracy on a real model")).

= Motivation <sec:ch5-motivation>

In Chapter 2 we counted the bytes of the KV cache, and in Chapter 3 we learned to read them almost as fast as
the memory system allows. One question remains: *must there be that many bytes?* A key or value element is
stored as an fp16 number, 16 bits. Suppose we could store each element in 8 bits, or in 4, plus a little
bookkeeping. One KV head of one token holds $D = 128$ key elements and as many value elements. With the
formats this chapter builds (all with one scale and one zero point per *group* of 32 elements, terms defined
in @sec:ch5-quant), the bytes per token per KV head would be:

#align(center)[
  #_tbl((auto, auto, auto, auto), align: (left, right, right, right),
    table.header([*Format*], [*one of K or V*], [*K + V*], [*vs. fp16*]),
    [fp16 (Chapters 2–4)], [256 B], [512 B], [100%],
    [int8, group 32], [144 B], [288 B], [56%],
    [int4, group 32], [80 B], [160 B], [31%],
    [k8v4: keys int8, values int4], [—], [224 B], [44%],
  )
]

(The K + V column is the `memory` table of `results/decode_quant.json` for $D = 128$; @sec:ch5-packing derives
every entry by hand.) The last format, *k8v4*, quantizes keys and values differently. Why anyone would want
that is one of the main findings of this chapter (#_sec("Accuracy on a real model")); for now take it as one
more point on the menu.

*The hypothesis.* Fewer bytes means more tokens fit in memory; that part is arithmetic and is certainly true
(#_sec("Memory")). The more interesting claim is about *speed*. Decode attention is memory-bound (Section
2.8), so its time should be about bytes divided by bandwidth. If we read 3.2 times fewer bytes and do the
extra arithmetic of decoding the small numbers "for free", the kernel should run up to 3.2 times faster.

Here is the strongest case for that claim in our measurements. For the Llama-3-8B shape ($H_q = 32$,
$H_"kv" = 8$, $D = 128$) at context length $L = 32768$, Chapter 3's version 6 reads the fp16 cache of one layer,
#[134,217,728] bytes, in a median of 1674.5 µs, which is 80.2 GB/s, 95.8% of the 83.6 GB/s roof
(`results/decode_quant.json`, row `llama3-8b`, $L = 32768$, `fp16_v6`). The kernel is within 5% of the roof; it
cannot read fp16 much faster. If the int8 and int4 versions also ran at the roof, they would take

$ #[75,497,472] "B" / (83.6 "GB/s") approx 903 "µs" quad "and" quad #[41,943,040] "B" / (83.6 "GB/s") approx 502 "µs", $

speedups of $#[134,217,728] \/ #[75,497,472] approx 1.78$ and $#[134,217,728] \/ #[41,943,040] = 3.2$ (the byte
counts are the `bytes_read` fields of the same file; they count K and V only). This chapter builds the formats
and the kernel needed to test the prediction, and then tests it, together with a second question the
prediction ignores: *is a model that reads a 4-bit cache still accurate?*

We will find that compression is not speed: the prediction holds only where the kernel's other work per key is
small enough to stay below the fp16 time once the bytes shrink. Being at the roof makes that likely but does not
guarantee it, and only one of our three model shapes passes the test (#_sec("Speed")). And we will find that keys and values
are not alike: 4-bit values cost a real model almost nothing, while 4-bit keys destroy it (#_sec("Accuracy on a real model")). Both lessons generalize far beyond this project.

*A note on the measurements.* The speed results of this chapter were first measured on *battery power*
(2026-11-26), because the charger was not delivering power at the time. They were then re-run on AC power on a
quiet machine (`bench/harness.py` waits for 300 s without keyboard or mouse input and a 1-minute load average of
at most 4.0); the file this chapter quotes, `results/decode_quant.json`, is that re-run (`metadata.power_source`
is `"AC"`, timestamp 2026-12-01). The battery files are kept in `results/battery-2026-11-26/`, and
`bench/compare_battery.py` compares them row by row: over the 76 speed rows, the battery median divided by the AC
median has a median of 1.035 and ranges from 0.95 to 2.22, and 72% of rows agree within ±10%. The rows that
moved most were the short $L = 1024$ rows (the largest, Qwen fp16, is discussed in #_sec("Speed")) and the
Llama-3.2-1B rows at $L = 32768$: there the battery fp16 time, 1044.7 µs, was only 77% of the roof, against
823.3 µs and 97% on AC, and the quantized formats moved by 1.33–1.51×. The battery data would have told us that
this shape was well below the roof; it is not. The accuracy and memory results are deterministic and identical in both runs. For the row above, the five
round medians of the AC run range from 1594.7 to 1701.5 µs.

*The plan.* Three ideas carry the chapter, and we name them now so that you can watch for them:

- *Quantization* (@sec:ch5-quant) maps each group of real numbers onto a small grid of evenly spaced values and
  stores only the position on the grid, a small integer.
- *Quantize-on-append* (#_sec("The quantized cache")): a token's keys and values are quantized once, at the
  moment they are appended to the cache, and never rewritten, so the cache holds only the small integers.
- *Fused dequantization* (#_sec("Fusing dequantization")): the attention kernel reads the small integers and
  turns them back into floats *in registers*, inside the same loop that computes attention. The decoded floats
  are never written to memory, so the bytes saved in storage are also saved in traffic.

Before we can quantize anything we need to know exactly what we are quantizing *from*: a 16-bit float.

= Number formats <sec:ch5-formats>

A *number format* is a rule that assigns a meaning to each pattern of a fixed number of bits. With $n$ bits
there are exactly $2^n$ patterns, so *any* #box[$n$-bit] format can represent at most $2^n$ distinct numbers. The
formats differ only in *which* numbers they choose. That is the whole subject of this section, and it is also
the whole idea of quantization: if we are allowed only $2^4 = 16$ patterns, we had better spend them on the 16
numbers that matter most.

== Floating point: sign, exponent, mantissa

Every floating-point format in this book follows the IEEE 754 pattern. A number is stored as three fields of
bits: a *sign* bit $S$, an *exponent field* $E$ of $e$ bits read as an unsigned integer, and a *mantissa* (or
fraction) field $M$ of $m$ bits, also read as an unsigned integer. For a *normal* number, one whose exponent
field is neither all zeros nor all ones, the value is

$ x = (-1)^S times (1 + M / 2^m) times 2^(E - "bias"), quad "bias" = 2^(e - 1) - 1. $ <eq:ch5-float>

The factor $1 + M\/2^m$, the *significand*, lies in $[1, 2)$: in binary it is "1." followed by the $m$
mantissa bits. The leading 1 is not stored (it is always there for a normal number), so the significand has
$m + 1$ significant bits for the price of $m$; this is the "11-bit significand" of fp16 we met in Section
1.6.4. The exponent $E - "bias"$ says by which power of two to scale it. The two reserved exponent patterns
encode the special cases: all zeros encodes zero and the *subnormal* numbers, tiny values below the smallest
normal number; all ones encodes $plus.minus infinity$ and NaN ("not a number"). We will not need the special
cases except to know where the range ends.

Three formats matter to us. They differ only in $e$ and $m$:

#figure(
  _tbl((auto, auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right, right),
    table.header([*Format*], [*bits*], [*sign*], [*exponent* $e$], [*mantissa* $m$], [*bias*],
      [*significant bits*]),
    [fp32 (single)], [32], [1], [8], [23], [127], [24],
    [fp16 (half)], [16], [1], [5], [10], [15], [11],
    [bf16 (bfloat16)], [16], [1], [8], [7], [127], [8],
  ),
  caption: [Field widths of the three floating-point formats our code uses. fp32 and fp16 are defined by IEEE
  754; bf16 is fp32 with the 16 least significant mantissa bits removed.],
) <tab:ch5-fields>

== Encoding a number by hand

Let us encode $x = -6.5$ in all three formats.

+ *Sign.* $x < 0$, so $S = 1$.
+ *Binary.* $6.5 = 4 + 2 + 0.5 = 110.1_2$.
+ *Normalize.* Move the binary point until one 1 is left of it: $110.1_2 = 1.101_2 times 2^2$. The exponent is
  2 and the bits after the point are $101$.
+ *Exponent field.* Add the bias. fp16: $2 + 15 = 17 = 10001_2$. fp32 and bf16: $2 + 127 = 129 = 10000001_2$.
+ *Mantissa field.* The bits after the point, $101$, padded with zeros on the right to $m$ bits.

@fig:ch5-bits shows the result. Grouping fp16's bits in fours, $1100 thick 0110 thick 1000 thick 0000$, gives the
hexadecimal pattern `0xC680`; fp32 is `0xC0D00000`; bf16 is `0xC0D0`. Notice that bf16 is exactly the *upper
half* of fp32. Converting fp32 to bf16 means keeping the top 16 bits (and rounding by the bits thrown away);
no field has to move, which is one reason bf16 is cheap to use alongside fp32.

#let _bits-fig = cetz.canvas(length: 1cm, {
  import cetz.draw: *
  let w = 0.39
  let h = 0.42
  let rows = (
    ("fp32", "1", "10000001", "10100000000000000000000", "0xC0D00000"),
    ("fp16", "1", "10001", "1010000000", "0xC680"),
    ("bf16", "1", "10000001", "1010000", "0xC0D0"),
  )
  for (r, row) in rows.enumerate() {
    let (name, s, e, m, hex) = row
    let y = -r * 1.15
    content((-0.15, y), anchor: "east", text(size: 7.5pt, weight: "bold")[#name])
    let bits = (s + e + m).clusters()
    for (i, b) in bits.enumerate() {
      let col = if i < 1 { _orange } else if i < 1 + e.len() { _blue } else { _green }
      rect((i * w, y - h / 2), ((i + 1) * w, y + h / 2), fill: col.lighten(82%), stroke: 0.4pt + col)
      content((i * w + w / 2, y), text(size: 6.5pt, font: "Menlo", b))
    }
    let el = e.len()
    let ml = m.len()
    content((w / 2, y - 0.4), text(size: 6.5pt, fill: _orange)[$S$])
    content(((1 + el / 2) * w, y - 0.4), text(size: 6.5pt, fill: _blue)[exponent, #el bits])
    content(((1 + el + ml / 2) * w, y - 0.4), text(size: 6.5pt, fill: _green)[mantissa, #ml bits])
    content((bits.len() * w + 0.2, y), anchor: "west", text(size: 7pt, font: "Menlo", hex))
  }
})

#figure(
  _bits-fig,
  caption: [The number $-6.5 = -1.101_2 times 2^2$ in fp32, fp16 and bf16. Orange: sign; blue: exponent field
  (the true exponent 2 plus the bias, 127 or 15); green: mantissa (the bits after the binary point). Bits are
  written most significant first. bf16 is the upper half of fp32.],
) <fig:ch5-bits>

*Decoding* runs the steps backwards with @eq:ch5-float. For example, the fp16 pattern `0x4500` is
$0 thick 10001 thick 0100000000$: sign $+$, exponent $17 - 15 = 2$, significand $1 + 256\/1024 = 1.25$, so the
value is $1.25 times 4 = 5$.

*A number that does not fit.* $-6.5$ was kind: its binary expansion stops after three bits. Most numbers' do
not. Take $x = 0.3$, which will reappear in @sec:ch5-quant as a quantization scale. In binary,
$0.3 = 0.0100110011001..._2$ with "0011" repeating forever, so $0.3 = 1.2 times 2^(-2)$ and the mantissa must
encode $0.2$, which is not a finite sum of powers of two. With $m$ mantissa bits we store the nearest integer
to $0.2 times 2^m$:

- *fp16* ($m = 10$): $0.2 times 1024 = 204.8$, which rounds to $205$. The stored value is
  $(1 + 205\/1024) times 2^(-2) = 0.300048828125$, too large by about $4.9 times 10^(-5)$.
- *bf16* ($m = 7$): $0.2 times 128 = 25.6$, which rounds to $26$. The stored value is
  $(1 + 26\/128) times 2^(-2) = 0.30078125$, too large by about $7.8 times 10^(-4)$.
- *fp32* ($m = 23$): $0.2 times 2^23 = #[1677721.6]$, which rounds to $#[1677722]$; the stored value is
  $0.300000011920928955078125$.

How large can such a rounding error be? Rounding the mantissa to the nearest integer changes it by at most
$1\/2$, that is, changes the significand by at most $2^(-m-1)$. Since the significand is at least 1, the
*relative* error is at most

$ abs(hat(x) - x) / abs(x) <= 2^(-(m + 1)) = u, $ <eq:ch5-unit-roundoff>

where $hat(x)$ is the stored value. The number $u$ is called the *unit roundoff* of the format: $2^(-24)
approx 6.0 times 10^(-8)$ for fp32, $2^(-11) approx 4.9 times 10^(-4)$ for fp16 and $2^(-8) approx 3.9 times
10^(-3)$ for bf16. Check it on the examples: fp16 stored $0.3$ with relative error $4.9 times 10^(-5) \/ 0.3
approx 1.6 times 10^(-4) <= 4.9 times 10^(-4)$, and bf16 with $2.6 times 10^(-3) <= 3.9 times 10^(-3)$.
(@eq:ch5-unit-roundoff holds for every normal number; subnormals have fewer significant bits.)

#check[
  (a) Encode $1.0$ and $-0.75$ in fp16 and give the hexadecimal patterns. (b) What number is the fp16 pattern
  `0x3800`? (c) The fp16 pattern `0x7BFF` has exponent field $11110_2$ and all mantissa bits set. What is it?

  _Answers:_ (a) $1.0 = 1.0 times 2^0$: $S = 0$, $E = 15 = 01111_2$, $M = 0$, so `0x3C00`.
  $-0.75 = -1.1_2 times 2^(-1)$: $S = 1$, $E = 14 = 01110_2$, $M = 1000000000_2$, so
  $1011 thick 1010 thick 0000 thick 0000$ = `0xBA00`. (b) $0 thick 01110 thick 0000000000$: $1.0 times 2^(14 - 15)
  = 0.5$. (c) $(1 + 1023\/1024) times 2^(30 - 15) = 65504$, the largest finite fp16 number.
]

== Dynamic range versus precision

A floating-point format spends its bits on two different things. The *exponent* bits buy *dynamic range*: how
far apart the largest and the smallest representable magnitudes are. The *mantissa* bits buy *precision*: how
finely the numbers are spaced *relative to their own size*, which is $u$ of @eq:ch5-unit-roundoff. With 16
bits you cannot have much of both, and fp16 and bf16 split them differently (@tab:ch5-range).

#figure(
  _tbl((auto, auto, auto, auto), align: (left, right, right, right),
    table.header([*Format*], [*largest finite*], [*smallest positive normal*], [*unit roundoff* $u$]),
    [fp32], [$(2 - 2^(-23)) dot 2^127 approx 3.40 times 10^38$], [$2^(-126) approx 1.18 times 10^(-38)$],
      [$2^(-24) approx 6.0 times 10^(-8)$],
    [fp16], [$(2 - 2^(-10)) dot 2^15 = 65504$], [$2^(-14) approx 6.1 times 10^(-5)$],
      [$2^(-11) approx 4.9 times 10^(-4)$],
    [bf16], [$(2 - 2^(-7)) dot 2^127 approx 3.39 times 10^38$], [$2^(-126) approx 1.18 times 10^(-38)$],
      [$2^(-8) approx 3.9 times 10^(-3)$],
  ),
  caption: [Range and precision. The largest exponent field that encodes a finite number is all ones minus
  one ($254$ for an 8-bit field, $30$ for a 5-bit one); the smallest normal one is 1. Each line follows from
  @eq:ch5-float.],
) <tab:ch5-range>

fp16 has the better precision, about three decimal digits, but a narrow range: anything above 65504 overflows
to infinity, and anything much below $10^(-5)$ loses bits as a subnormal or becomes zero. We met the top of that
range in Chapter 1's softmax, where $e^12 > 65504$ is too large for fp16 (Sections 1.12.2 and 1.12.5). bf16 has fp32's whole range, from $10^(-38)$
to $10^38$, with only two to three decimal digits of precision.

*Why bf16 exists.* Many computations in machine learning tolerate low precision well (a weight that is off by
$0.4%$ hardly changes the result) but not overflow (a single infinity poisons every sum it enters). For such
computations, range is worth more than precision, and bf16 makes exactly that trade. It has two further
conveniences: any fp32 value that is not too precise converts to bf16 without risk of overflow, since the
exponent field is the same, and the conversion is just dropping the lower 16 bits with rounding, as
@fig:ch5-bits showed. Our kernels accept bf16 queries and outputs (the quantized decode kernel is tested with
fp32 and bf16 queries, `tests/test_quant.py`), and the synthetic benchmark of this chapter (`bench/decode_quant.py`) generates its
keys and values as fp16 before quantizing them.

== Integers

An #box[$n$-bit] *unsigned integer* reads its bits as $sum_i b_i 2^i$ and represents $0, 1, ..., 2^n - 1$: $0$ to
$255$ for 8 bits, $0$ to $15$ for 4 bits. A *signed* integer in *two's complement* gives the top bit the weight
$-2^(n-1)$ instead of $+2^(n-1)$ and represents $-2^(n-1), ..., 2^(n-1) - 1$: $-128$ to $127$ for int8, $-8$ to
$7$ for int4. Integer formats have no exponent at all, so they have the least dynamic range possible, and their
values are spaced *uniformly*, exactly 1 apart, whatever their size.

That uniform spacing is the key difference from floats. In a float format, the gap between neighbouring
values grows with their magnitude (the gap is about $2u abs(x)$); in an integer format the gap is always 1. An
8-bit integer can tell apart $3$ from $4$, but it cannot represent $0.3$ at all, nor $300$. To use small
integers for real-valued keys and values we need a way to *place* their uniform grid where the data is. That is
what quantization does.

#key-idea[
  An #box[$n$-bit] format can represent only $2^n$ numbers; formats differ in *which* ones. Floating point spends
  exponent bits so that every element carries its own scale, which buys enormous range. Quantization does the
  opposite: it gives a whole group of elements *one shared* scale and offset, and spends almost every bit on
  resolution inside that group's range.
]

= Quantization from first principles <sec:ch5-quant>

*Quantization* is the mapping of values from a large set onto a small, finite set of representatives. Here the
large set is the real numbers (in practice, fp16 values) and the small set is a grid of $2^b$ evenly spaced
real numbers, where $b$, the *bit width*, is 8 or 4. A quantized element is stored as its *code*, the integer
index of its grid point, from $0$ to $2^b - 1$. *Dequantization* is the reverse map, from a code back to its
grid point. Quantization loses information (many inputs share one code); dequantization loses nothing more.

== The affine map

The simplest evenly spaced grid is described by two real numbers: where it starts and how far apart its
points are. Call them the *zero point* $z$ and the *scale* $s > 0$. Grid point number $c$ is
$c dot s + z$, so the grid is $z, z + s, z + 2s, ..., z + (2^b - 1) s$. Dequantization is the *affine map*
(a linear map plus an offset)

$ hat(x) = c dot s + z, $ <eq:ch5-dequant>

and quantization picks the nearest grid point:

$ c = op("clip")(op("round")((x - z) / s), thin 0, thin 2^b - 1), $ <eq:ch5-quantize>

where $op("round")$ rounds to the nearest integer and $op("clip")(t, a, b)$ replaces $t$ by $a$ if $t < a$ and by
$b$ if $t > b$. Read @eq:ch5-quantize from the inside out: $x - z$ is the distance from the start of the grid,
dividing by $s$ measures it in steps, rounding picks the nearest step, and clipping keeps the result a valid
code. The grid has $2^b - 1$ *steps* of size $s$ between its $2^b$ points; for $b = 4$ that is 15 steps
between 16 points, for $b = 8$, 255 steps between 256 points.

How should $s$ and $z$ be chosen? Our cache uses the choice that wastes no grid points: stretch the grid
*exactly* over the data. For a set of numbers $x_1, ..., x_G$ (we will soon call it a group) let
$"lo" = min_i x_i$ and $"hi" = max_i x_i$, and set

$ z = "lo", quad s = ("hi" - "lo") / (2^b - 1). $ <eq:ch5-params>

Then the first grid point is $"lo"$ and the last is $z + (2^b - 1) s = "hi"$: the smallest element gets code
$0$, the largest gets code $2^b - 1$, and every grid point lies inside the data's range. This is the scheme
described at the top of `quant.py`: zero $= min("group")$, scale $= (max - min) \/ (2^"bits" - 1)$.

== Symmetric and asymmetric quantization

The scheme of @eq:ch5-params is called *asymmetric*, because the grid's range $["lo", "hi"]$ need not be
centred on zero. The alternative is *symmetric* quantization: drop the zero point, use signed codes centred on
zero, and set the scale by the largest magnitude,

$ hat(x) = c dot s, quad s = (max_i abs(x_i)) / (2^(b-1) - 1), quad c = op("round")(x / s) in {-(2^(b-1) - 1), ..., 2^(b-1) - 1}. $ <eq:ch5-symmetric>

(Two's complement offers one more negative code, $-2^(b-1)$; symmetric schemes usually leave it unused so that
the grid is the same on both sides of zero.) Symmetric quantization is simpler: one parameter per group instead
of two, and dequantization is a multiplication without an addition. It also represents $0$ exactly. Its cost
is range: the grid always covers $[-max abs(x), max abs(x)]$, so if the data is lopsided (say, all values in
$[-1.5, 2.25]$), the grid points between $-2.25$ and $-1.5$ are wasted, and the step is larger than it needs to
be. The worked example below measures that cost. Our cache uses the asymmetric scheme for both keys and values.
There are other ways to write the asymmetric map; one common variant stores the zero point as an integer code
rather than as a real number. Ours stores $z$ as a real number (an fp16 value), which is the most direct form of
@eq:ch5-dequant.

== The error bound: at most half a step <sec:ch5-bound>

How far can a dequantized value $hat(x)$ be from the original $x$? The answer is the most important fact about
quantization, and its proof is three lines.

*Theorem.* Let $x_1, ..., x_G$ be real numbers with $"lo" < "hi"$, let $z$ and $s$ be given by
@eq:ch5-params, and quantize each $x_i$ with @eq:ch5-quantize. Then every code lies in ${0, ..., 2^b - 1}$
without clipping, and every element is reconstructed with *quantization error*

$ abs(hat(x)_i - x_i) <= s / 2 = ("hi" - "lo") / (2 (2^b - 1)). $ <eq:ch5-bound>

*Proof.* Fix $i$ and let $t = (x_i - z)\/s$ be the element's exact position on the grid, measured in steps.

+ *$t$ lies in $[0, 2^b - 1]$.* Because $"lo" <= x_i <= "hi"$, subtracting $z = "lo"$ and dividing by $s > 0$
  gives $0 <= t <= ("hi" - "lo")\/s = 2^b - 1$.
+ *Rounding stays in range, so clipping does nothing.* Let $c = op("round")(t)$. Rounding to the nearest
  integer moves $t$ by at most $1\/2$: $abs(c - t) <= 1\/2$. Moreover, $c$ is either $floor(t)$ or $ceil(t)$, and
  because $0$ and $2^b - 1$ are integers, $0 <= t$ implies $floor(t) >= 0$ and $t <= 2^b - 1$ implies
  $ceil(t) <= 2^b - 1$. So $c$ lies in ${0, ..., 2^b - 1}$ and the clip leaves it unchanged.
+ *The error is $s$ times the rounding error.* Since $x_i = t s + z$ and $hat(x)_i = c s + z$,
  $ hat(x)_i - x_i = (c s + z) - (t s + z) = s (c - t), $
  so $abs(hat(x)_i - x_i) = s abs(c - t) <= s\/2$. $square$

If all elements are equal ($"lo" = "hi"$), @eq:ch5-params gives $s = 0$ and @eq:ch5-quantize would divide by
zero. Then every element equals $z$, so *any* code decodes exactly as long as the stored scale is $0$; our code
divides by $1$ instead of $0$ in that case (every element then gets code $0$) and stores $s = 0$
(`quant.py`, line 47), and `tests/test_quant.py` checks that a constant group is reconstructed exactly.

Three remarks make the theorem useful.

- *The bound is tight.* An element whose $t$ is exactly halfway between two integers, $t = k + 1\/2$, has error
  exactly $s\/2$. In general there is no better worst-case guarantee.
- *Each bit halves the error.* The step is the range divided by $2^b - 1$. For int8 the worst error is
  $1\/510$ of the group's range; for int4 it is $1\/30$, 17 times larger. Equivalently, every bit removed
  roughly doubles the worst error.
- *The typical error is smaller.* If the fractional parts of the $t$ values are spread evenly over $[0, 1)$,
  as they are for "random-looking" data, then $abs(c - t)$ is spread evenly over $[0, 1\/2]$ and the *average*
  error is $s\/4$, half the worst case.

#key-idea[
  Asymmetric quantization with $z = min$ and $s = (max - min)\/(2^b - 1)$ never needs to clip, and it
  reconstructs every element to within *half a step*, $s\/2$. The error is set by the *range of the group*,
  not by the size of the element: a small element in a group with a large range gets a large error.
]

== A group of eight numbers, by hand <sec:ch5-by-hand>

Let us quantize eight numbers to int4 ($b = 4$, so codes $0$ to $15$ and 15 steps):

$ x = (0.30, thin -1.50, thin 2.25, thin 0.00, thin -0.40, thin 1.10, thin -0.90, thin 0.80). $

*Parameters.* $"lo" = -1.50$ and $"hi" = 2.25$, so $z = -1.50$ and $s = (2.25 - (-1.50))\/15 = 3.75\/15 =
0.25$. Both are exactly representable in fp16 (they are $-1.1_2 times 2^0$ and $1.0_2 times 2^(-2)$), which keeps
the arithmetic clean; the next subsection deals with scales that are not.

*Codes.* For each element compute $t = (x - z)\/s = (x + 1.5)\/0.25 = 4(x + 1.5)$, round it, and decode with
$hat(x) = 0.25 c - 1.5$:

#align(center)[
  #_tbl((auto, auto, auto, auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right,
    right, right, right, right),
    table.header([$i$], [0], [1], [2], [3], [4], [5], [6], [7]),
    [$x_i$], [0.30], [−1.50], [2.25], [0.00], [−0.40], [1.10], [−0.90], [0.80],
    [$t = 4(x_i + 1.5)$], [7.2], [0], [15], [6], [4.4], [10.4], [2.4], [9.2],
    [code $c_i$], [*7*], [*0*], [*15*], [*6*], [*4*], [*10*], [*2*], [*9*],
    [$hat(x)_i = 0.25 c_i - 1.5$], [0.25], [−1.50], [2.25], [0.00], [−0.50], [1.00], [−1.00], [0.75],
    [error $abs(hat(x)_i - x_i)$], [0.05], [0], [0], [0], [0.10], [0.10], [0.10], [0.05],
  )
]

The largest error is $0.10$, within the bound $s\/2 = 0.125$ of @eq:ch5-bound. The minimum and the maximum are
reconstructed exactly, as they always are when the scale is exact: they sit on the first and last grid points.
The eight elements are now stored as eight 4-bit codes, $(7, 0, 15, 6, 4, 10, 2, 9)$, plus two fp16 numbers for
the whole group, $s = 0.25$ and $z = -1.5$. @fig:ch5-grid (a) draws the grid and where each element landed.
(In the real cache the inputs are fp16 numbers, so $0.30$ is really $0.300048828125$, the nearest fp16 value; no
$t$ above is close to a rounding tie, so the codes are the same.)

*The same group, symmetric.* With @eq:ch5-symmetric and $b = 4$, the codes run from $-7$ to $7$ and
$s = max abs(x_i) \/ 7 = 2.25\/7 approx 0.3214$. The codes are $op("round")(x_i\/0.3214) = (1, -5, 7, 0, -1, 3,
-3, 2)$, the reconstructions $(0.32, -1.61, 2.25, 0, -0.32, 0.96, -0.96, 0.64)$, and the largest error is
$abs(0.64 - 0.80) approx 0.16$, against $0.10$ for the asymmetric grid. The codes $-7$ and $-6$ (values near
$-2.25$ and $-1.93$) are never used, because no element is below $-1.5$: that is the range symmetric
quantization wastes on lopsided data.

#let _grid-fig = cetz.canvas(length: 1cm, {
  import cetz.draw: *
  // Panel (a): z = -1.5, s = 0.25; panel (b): z = -1.5, s = 0.9. Both: 16 grid points 0.8 cm apart.
  let dx = 0.8
  let panel(y0, s, xs, codes, labels, title) = {
    let X(v) = (v + 1.5) / s * dx
    content((-0.3, y0 + 1.05), anchor: "west", text(size: 7.5pt, weight: "bold", title))
    line((-0.2, y0), (15 * dx + 0.2, y0), stroke: 0.6pt + _ink)
    for c in range(16) {
      let used = codes.contains(c)
      line((c * dx, y0 - 0.1), (c * dx, y0 + 0.1), stroke: if used { 0.9pt + _blue } else { 0.5pt + _ink })
      content((c * dx, y0 - 0.28), text(size: 5.5pt, fill: if used { _blue } else { _ink })[#c])
    }
    for (i, v) in xs.enumerate() {
      let c = codes.at(i)
      circle((X(v), y0 + 0.62), radius: 0.06, fill: _orange, stroke: none)
      line((X(v), y0 + 0.55), (c * dx, y0 + 0.13), stroke: 0.5pt + _orange, mark: (end: ">", size: 0.1))
      if labels.at(i) != none {
        content((X(v), y0 + 0.82), text(size: 5.5pt, fill: _orange, labels.at(i)))
      }
    }
  }
  panel(0, 0.25, (0.30, -1.50, 2.25, 0.00, -0.40, 1.10, -0.90, 0.80), (7, 0, 15, 6, 4, 10, 2, 9),
    ("0.30", "−1.50", "2.25", "0.00", "−0.40", "1.10", "−0.90", "0.80"),
    [(a) $z = -1.5$, $s = 0.25$: grid from $-1.5$ to $2.25$])
  content((15 * dx + 0.35, 0), anchor: "west", text(size: 5.5pt, fill: _ink)[code])
  panel(-2.0, 0.9, (0.30, -1.50, 2.25, 0.00, -0.40, 1.10, -0.90, 12.0), (2, 0, 4, 2, 1, 3, 1, 15),
    (none, none, none, none, none, none, none, "12.0"),
    [(b) the last element replaced by $12.0$: $z = -1.5$, $s = 0.9$, grid from $-1.5$ to $12$])
  content((15 * dx + 0.35, -2.0), anchor: "west", text(size: 5.5pt, fill: _ink)[code])
})

#figure(
  _grid-fig,
  caption: [Int4 quantization of one group of eight numbers. Orange dots: the elements at their true
  positions; arrows: the grid point (code) each one is rounded to; blue ticks: codes in use. (a) The grid
  stretched exactly over the data uses 8 of its 16 points, and every error is at most $s\/2 = 0.125$. (b) One
  outlier stretches the grid by a factor of 3.6; the seven ordinary elements are crowded onto codes 0 to 4, and
  their errors grow to up to $0.30$. From left to right its dots are $-1.50, -0.90, -0.40, 0.00, 0.30, 1.10, 2.25$
  and $12.0$, rounded to codes $0, 1, 1, 2, 2, 3, 4, 15$.],
) <fig:ch5-grid>

#check[
  Quantize the group $(1.0, 2.0, 4.0, 2.5)$ to int4 by hand. _Answer:_ $z = 1.0$, $s = 3.0\/15 = 0.2$;
  $t = (x - 1)\/0.2 = (0, 5, 15, 7.5)$. The last is a tie: our code uses `mx.round`, which rounds ties to the
  even integer, so $c = (0, 5, 15, 8)$ and $hat(x) = (1.0, 2.0, 4.0, 2.6)$. The tie has error $0.1 = s\/2$
  exactly: the bound is attained. (In fp16 the scale is stored as $0.199951...$, not $0.2$, which moves $t$
  slightly off the tie, to $7.5018$; the code is still 8. The next subsections explain why the stored value is
  the one to use.)
]

== Groups, and the outlier problem <sec:ch5-groups>

So far "the data" was one set of eight numbers. Which numbers should share one scale and zero point in a
real KV cache? The answer is a design choice, and it decides both the accuracy and the overhead.

*Group-wise quantization.* Our cache cuts every *row*, the $D$ elements of one token's key (or value) in one
KV head, into consecutive *groups* of $G$ elements, and gives each group its own scale and zero point. $G$ is
the *group size*; this chapter uses $G = 32$ and, for comparison, $G = 128$. With $D = 128$, a row has
$128\/32 = 4$ groups at $G = 32$, or a single group at $G = 128$. The quantizer of @eq:ch5-params is applied to
each group separately, so @eq:ch5-bound holds per group, with that group's own range.

Why groups *within a row*? Because of how the cache is filled. Each decode step appends one new token's row
and never changes the old ones. If every group lies inside one row, the new row can be quantized on its own,
at the moment it is appended, with no need to revisit old rows; this is the *quantize-on-append* design of
#_sec("The quantized cache"). Groups that run along the token axis (one scale for, say, element $d$ of 32
consecutive tokens) are possible too, but then a group's scale is not known until all its tokens have
arrived. #_sec("Accuracy on a real model") returns to this alternative.

*The size trade-off.* A smaller group follows the data more closely: its range is the range of fewer
numbers, hence never larger and usually smaller, and so is its step. But every group costs two fp16 numbers,
32 bits, so a group of $G$ elements stores

$ b + 32 / G "bits per element", $ <eq:ch5-bits-per-elem>

which is $b + 1$ at $G = 32$ and $b + 0.25$ at $G = 128$. At $b = 4$, $G = 32$ costs 25% more storage than
the codes alone. #_sec("Accuracy on synthetic data") and #_sec("Accuracy on a real model") measure what the
extra bits buy.

*The outlier problem.* The error bound depends on the range of the group, and a range is decided by its two
most extreme elements. One unusually large element, an *outlier*, therefore damages *every* element of its
group. Replace the last element of our by-hand group, $0.80$, by $12.0$. Now $"hi" = 12$, so
$s = (12 - (-1.5))\/15 = 0.9$, 3.6 times the old step.

#block(breakable: false)[
Re-quantizing with the new step:

#align(center)[
  #_tbl((auto, auto, auto, auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right,
    right, right, right, right),
    table.header([$i$], [0], [1], [2], [3], [4], [5], [6], [7]),
    [$x_i$], [0.30], [−1.50], [2.25], [0.00], [−0.40], [1.10], [−0.90], [12.0],
    [$t = (x_i + 1.5)\/0.9$], [2.00], [0], [4.17], [1.67], [1.22], [2.89], [0.67], [15],
    [code $c_i$], [*2*], [*0*], [*4*], [*2*], [*1*], [*3*], [*1*], [*15*],
    [$hat(x)_i = 0.9 c_i - 1.5$], [0.30], [−1.50], [2.10], [0.30], [−0.60], [1.20], [−0.60], [12.0],
    [error], [0], [0], [0.15], [0.30], [0.20], [0.10], [0.30], [0],
  )
]
]

The seven ordinary elements now share codes 0 to 4, only five of the sixteen (@fig:ch5-grid (b)); $0.00$ and
$0.30$ have become indistinguishable, and so have $-0.40$ and $-0.90$. The worst error among them tripled,
from $0.10$ to $0.30$, although they did not change at all. Ten codes, 5 to 14, sit in the empty interval
between $2.25$ and $12$ where no element lives.

An outlier that strikes one group at random is bad luck. The real trouble is *systematic* outliers. A
*channel* is one coordinate $d$ of the head vector, the same position in every token's row. In trained
language models it is common for a few channels of the keys to be consistently much larger in magnitude
than the others, for every token; we call such a coordinate an *outlier channel*. With groups along the row,
every row contains the outlier channels, so the groups that contain them get a large range in *every* token.
#_sec("Accuracy on a real model") measures how large the outlier channels of a real model's keys and values
are, and shows that this one effect explains why 4-bit keys fail while 4-bit values work.

#pitfall[
  Averaged statements like "int4 has 16 levels, so the error is about 1/30 of the range" hide the real
  question: *which* range? The range of a group is set by its most extreme element. If a group contains an
  outlier, every other element in it is quantized coarsely. Always ask what the largest element of a group is
  compared to a typical one.
]

== Storing the scale and zero point in fp16 <sec:ch5-fp16-params>

The theorem assumed that $s$ and $z$ are exact real numbers. Our cache stores them in fp16, two bytes each,
and fp16 cannot represent most real numbers exactly (recall $0.3$ in @sec:ch5-formats). This creates a subtle
choice, and `quant.py` makes it deliberately (lines 43–48, walked through in #_sec("The quantized cache")):
*round the scale and zero to fp16 first, then compute the codes with the rounded values.* Write $tilde(s)$ and
$tilde(z)$ for the stored fp16 values.

*Why the order matters.* The decoder can only ever use $tilde(s)$ and $tilde(z)$; those are what is in memory.
Suppose instead we computed the codes with the exact $s$ and $z$. A code $c$ would then decode to $c tilde(s) +
tilde(z)$ instead of $c s + z$, adding an error of up to $c abs(tilde(s) - s) + abs(tilde(z) - z)$ on top of the
rounding error. The first term grows with the code: by @eq:ch5-unit-roundoff, $abs(tilde(s) - s) <= u s$ with
$u = 2^(-11)$, so for int8 a code near 255 picks up an extra error of up to $255 dot 2^(-11) s approx 0.12 s$,
and the clean guarantee of @eq:ch5-bound is gone. Computing the codes with $tilde(s)$ and $tilde(z)$ instead
quantizes each element onto *the grid the decoder will actually use*, and the proof of @eq:ch5-bound applies to
that grid word for word:

$ abs(hat(x) - x) <= tilde(s) / 2 quad "for every element with" tilde(z) <= x <= tilde(z) + (2^b - 1) tilde(s). $ <eq:ch5-bound-stored>

*What happens at the ends.* The stored grid is not quite the exact grid: its endpoints $tilde(z)$ and
$tilde(z) + (2^b - 1) tilde(s)$ can differ from $"lo"$ and $"hi"$ by a few fp16 rounding errors, so the
smallest or largest element can fall just *outside* it. Then $t$ is slightly below $0$ or slightly above
$2^b - 1$, the clip in @eq:ch5-quantize does real work (this is why `quant.py` keeps it), and the element is
decoded to the end of the grid. Its error is the small distance to that end, at most
$abs("lo" - tilde(z)) + (2^b - 1) abs(s - tilde(s))$, a few multiples of $u$ times the size of the numbers;
this is the reason `test_roundtrip_error_within_half_step` in `tests/test_quant.py` allows a little slack beyond
half a step ("plus slack for float16 rounding of scale and zero"). Rounding the zero point *up* ($tilde(z) > "lo"$), possibly together with a slightly larger stored scale,
can leave the largest element just below the last code: `test_extremes_hit_end_codes` accepts a maximum code
of 254 instead of 255 for int8 ("fp16 scale rounding may cost one code"). This is a conservative allowance:
a stored scale that is too *small* only pushes $t$ for the maximum above $2^b - 1$, where the clip returns the
last code anyway, and fp16 rounding of the scale alone moves $t$ for the maximum by at most
$255 dot 2^(-11) approx 0.12$ of a code. When the cache's inputs are already fp16 values, as in our
synthetic benchmark, $"lo"$ is itself an fp16 number and $tilde(z) = "lo"$ exactly.

You can see the effect in the outlier example. There $s = 0.9$, but fp16 stores $tilde(s) = 0.89990234375$
(0.9 is not a finite binary fraction either). With the stored scale, $12.0$ has $t = 13.5\/0.89990234375
approx 15.0016$, so its code is still 15, and it decodes to $15 tilde(s) - 1.5 approx 11.9985$, an error of
$0.0015$: tiny, and entirely due to the stored scale. The other elements move by less than $0.0005$.

#pitfall[
  Rounding parameters *after* computing codes looks harmless, since each parameter changes only in its fourth
  significant digit. But the code multiplies the scale error: at code 255 it is magnified 255 times. Whatever
  the decoder will use, the encoder must use too.
]

= Bit packing <sec:ch5-packing>

Memory is addressed in bytes. An int8 code is exactly one byte, so an int8 row of $D$ codes is simply $D$
bytes. A 4-bit code is half a byte, and no machine can load half a byte on its own. So we *pack* two codes into
each byte. Half a byte is called a *nibble*: the *low nibble* is bits 0 to 3 (weights $1, 2, 4, 8$) and the
*high nibble* is bits 4 to 7 (weights $16, ..., 128$).

== The packing rule

Our rule, stated in the docstring of `quant.py` and fixed by a test, is:

#align(center)[*element $2i$ goes in the low nibble of byte $i$; element $2i+1$ goes in the high nibble.*]

In integer arithmetic, $"byte"_i = c_(2i) + 16 dot c_(2i+1)$, which in code is `c[2i] | (c[2i+1] << 4)`: shift
the odd element left by 4 bits and combine with bitwise OR (the two codes occupy disjoint bits, so OR and $+$
agree). Unpacking reverses it: the low nibble is `byte & 0xF` (keep bits 0 to 3) and the high nibble is
`byte >> 4` (shift bits 4 to 7 down; the bits shifted in are zeros because the byte is unsigned). Here is the
packing step of `quantize`, which runs on a whole tensor of codes at once:

#code-listing("src/metal_attention/kv_cache/quant.py", lines: "50–52")[
#numbered(50)[
````python
    if bits == 4:
        c = c.reshape(*lead, D // 2, 2)
        c = c[..., 0] | (c[..., 1] << 4)
````
]
] <lst:ch5-pack>

*Line 51* views each row of $D$ codes as $D\/2$ consecutive *pairs*, so that `c[..., 0]` is element $2i$ and
`c[..., 1]` element $2i + 1$ of pair $i$. *Line 52* is the rule. The result has $D\/2$ bytes per row.
`dequantize` undoes it with `c & 0xF` and `c >> 4` and interleaves the two halves back into order (lines
59–61); the kernel decodes the same nibbles in registers (#_sec("Fusing dequantization")).

== One group by hand

#block(breakable: false)[
Pack the eight codes of our by-hand example, $(7, 0, 15, 6, 4, 10, 2, 9)$:

#align(center)[
  #_tbl((auto, auto, auto, auto, auto), align: (left, center, center, center, center),
    table.header([*byte* $i$], [0], [1], [2], [3]),
    [low nibble $= c_(2i)$], [$c_0 = 7 = 0111_2$], [$c_2 = 15 = 1111_2$], [$c_4 = 4 = 0100_2$],
      [$c_6 = 2 = 0010_2$],
    [high nibble $= c_(2i+1)$], [$c_1 = 0 = 0000_2$], [$c_3 = 6 = 0110_2$], [$c_5 = 10 = 1010_2$],
      [$c_7 = 9 = 1001_2$],
    [byte $= c_(2i) + 16 c_(2i+1)$], [$7$], [$15 + 96 = 111$], [$4 + 160 = 164$], [$2 + 144 = 146$],
    [bits (high, low)], [`0000 0111`], [`0110 1111`], [`1010 0100`], [`1001 0010`],
    [hex], [`0x07`], [`0x6F`], [`0xA4`], [`0x92`],
  )
]
]

Eight codes became four bytes, `07 6F A4 92`. Check the unpacking on byte 2: `164 & 0xF` is $4 = c_4$ and `164 >> 4` is $10 = c_5$.

#let _pack-fig = cetz.canvas(length: 1cm, {
  import cetz.draw: *
  let codes = (7, 0, 15, 6, 4, 10, 2, 9)
  let bin(v) = {
    let s = ""
    for k in (3, 2, 1, 0) { s += if calc.rem(calc.quo(v, calc.pow(2, k)), 2) == 1 { "1" } else { "0" } }
    s
  }
  let cw = 1.0
  let pitch = 1.25
  let bw = 0.28
  let ytop = 1.7
  for (j, c) in codes.enumerate() {
    let x = j * pitch
    let col = if calc.rem(j, 2) == 0 { _blue } else { _purple }
    rect((x, ytop - 0.25), (x + cw, ytop + 0.25), fill: col.lighten(85%), stroke: 0.5pt + col)
    content((x + cw / 2, ytop + 0.07), text(size: 6.5pt)[$c_#j = #c$])
    content((x + cw / 2, ytop - 0.13), text(size: 5.5pt, font: "Menlo", bin(c)))
  }
  for i in range(4) {
    let x0 = i * 2 * pitch + (2 * pitch - 0.25 - 8 * bw) / 2
    let hi = bin(codes.at(2 * i + 1))
    let lo = bin(codes.at(2 * i))
    for (k, b) in (hi + lo).clusters().enumerate() {
      let col = if k < 4 { _purple } else { _blue }
      rect((x0 + k * bw, -0.2), (x0 + (k + 1) * bw, 0.2), fill: col.lighten(85%), stroke: 0.4pt + col)
      content((x0 + k * bw + bw / 2, 0), text(size: 6pt, font: "Menlo", b))
    }
    content((x0 + 2 * bw, -0.38), text(size: 6.5pt, fill: _purple)[high])
    content((x0 + 6 * bw, -0.38), text(size: 6.5pt, fill: _blue)[low])
    content((x0 + 4 * bw, -0.7), text(size: 6.5pt)[byte #i])
    // code 2i -> low nibble (right half), code 2i+1 -> high nibble (left half)
    let xa = (2 * i) * pitch + cw / 2
    let xb = (2 * i + 1) * pitch + cw / 2
    line((xa, ytop - 0.3), (x0 + 6 * bw, 0.25), stroke: 0.5pt + _blue, mark: (end: ">", size: 0.1))
    line((xb, ytop - 0.3), (x0 + 2 * bw, 0.25), stroke: 0.5pt + _purple, mark: (end: ">", size: 0.1))
  }
  content((-0.15, ytop), anchor: "east", text(size: 6.5pt, fill: _ink)[codes])
  content((-0.15, 0), anchor: "east", text(size: 6.5pt, fill: _ink)[bytes])
})

#figure(
  _pack-fig,
  caption: [Packing the eight int4 codes of the by-hand example into four bytes. Even elements (blue) go to the
  low nibble, odd elements (purple) to the high nibble. Because bits are written most significant first, the
  *second* element of each pair appears on the *left* of its byte, and the arrows cross.],
) <fig:ch5-pack>

#pitfall[
  Writing bytes most-significant-bit first, as everyone does, makes "element $2i$ first" look like "element
  $2i$ on the right". Any two components that exchange packed data, here the Python quantizer and the Metal
  kernel, must agree on the nibble order, and a swapped order produces no crash, only wrong numbers that are
  each within the group's range. That is why the order is pinned by its own test, `test_int4_nibble_order`,
  which quantizes the group $0, 1, ..., 15, 0, 1, ...$ (for which $s = 1$ and the code *is* the value) and
  checks that byte 0 is $0 + 16 dot 1$ and byte 1 is $2 + 16 dot 3$.
]

== Bytes per token

Everything is now in place to count bytes. One row (one token, one KV head, one of K or V) of $D$ elements at
$b$ bits with group size $G$ stores $D b \/ 8$ bytes of codes and $D\/G$ groups, each with an fp16 scale and an
fp16 zero point, $2 + 2 = 4$ bytes:

$ "bytes per row" = (D b) / 8 + 4 dot D / G. $ <eq:ch5-bytes-row>

The repository computes exactly this:

#code-listing("src/metal_attention/kv_cache/quant.py", lines: "68–72")[
#numbered(68)[
````python
def bytes_per_token_per_head(D: int, bits: int | None, group_size: int = 32) -> int:
    """KV storage for ONE of K or V. ``bits=None`` means fp16."""
    if bits is None:
        return 2 * D
    return D * bits // 8 + 2 * 2 * (D // group_size)
````
]
] <lst:ch5-bytes>

*Line 71* is fp16, 2 bytes per element. *Line 72* is @eq:ch5-bytes-row, with the 4 bytes per group written as
$2 dot 2$: two parameters of two bytes each. Work it for $D = 128$:

- int8, $G = 32$: $128 dot 8\/8 + 4 dot 128\/32 = 128 + 16 = 144$ bytes.
- int8, $G = 128$: $128 + 4 = 132$ bytes.
- int4, $G = 32$: $128 dot 4\/8 + 16 = 64 + 16 = 80$ bytes.
- int4, $G = 128$: $64 + 4 = 68$ bytes.

A token stores a key row and a value row per KV head, so a format with $b_K$-bit keys and $b_V$-bit values
costs the sum of two rows. @tab:ch5-bytes collects all the formats of this chapter. Its K + V column is,
entry for entry, the `memory` table recorded in `results/decode_quant.json`.

#figure(
  _tbl((auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right),
    table.header([*Format*], [$D$], [*key row*], [*value row*], [*K + V per token per KV head*],
      [*vs. fp16*]),
    [fp16], [64], [128], [128], [256 B], [100%],
    [int8, $G = 32$], [64], [72], [72], [144 B], [56.3%],
    [int4, $G = 32$], [64], [40], [40], [80 B], [31.3%],
    [k8v4, $G = 32$], [64], [72], [40], [112 B], [43.8%],
    table.hline(stroke: 0.4pt + rule-c),
    [fp16], [128], [256], [256], [512 B], [100%],
    [int8, $G = 32$], [128], [144], [144], [288 B], [56.3%],
    [int8, $G = 128$], [128], [132], [132], [264 B], [51.6%],
    [int4, $G = 32$], [128], [80], [80], [160 B], [31.3%],
    [int4, $G = 128$], [128], [68], [68], [136 B], [26.6%],
    [k8v4, $G = 32$], [128], [144], [80], [224 B], [43.8%],
  ),
  caption: [Bytes per token per KV head (per layer) for every format in this chapter, from
  @eq:ch5-bytes-row. The K + V column equals the `memory` rows of `results/decode_quant.json`. Multiply by
  $H_"kv"$ for the bytes per token per layer (Section 2.7.4.2) and by $H_"kv" L$ for the bytes one decode step
  reads.],
) <tab:ch5-bytes>

Three things are worth noticing.

- *Neither format reaches its nominal ratio.* int8 is "half of fp16" and int4 "a quarter", but the group
  parameters add one bit per element at $G = 32$ (@eq:ch5-bits-per-elem), so the true ratios are $9\/16 =
  56.25%$ and $5\/16 = 31.25%$. At $G = 128$ they approach the nominal ones: $8.25\/16 approx 51.6%$ and
  $4.25\/16 approx 26.6%$.
- *The ratios do not depend on $D$.* Every term of @eq:ch5-bytes-row is proportional to $D$, so halving $D$
  halves every entry: the $D = 64$ rows are exactly half the $D = 128$ ones.
- *The traffic of one decode step follows directly.* For the Llama-3-8B shape at $L = 32768$ the cache has
  $H_"kv" L = 8 dot 32768 = #[262,144]$ rows of K and as many of V, so int4 with $G = 32$ reads
  $#[262,144] dot 160 = #[41,943,040]$ bytes, the figure we used in @sec:ch5-motivation and the `bytes_read`
  field of that row of `decode_quant.json`.

#check[
  (a) How many bytes per token per KV head would a format with int8 keys and int4 values take at $D = 128$ and
  $G = 128$? (b) What group size would make int4 cost exactly 4.5 bits per element? (c) How many bytes of codes
  and how many bytes of parameters does an int4, $G = 32$ row of the Llama-3.2-1B shape ($D = 64$) contain?

  _Answers:_ (a) $132 + 68 = 200$ bytes ($39.1%$ of fp16). (b) $32\/G = 0.5$, so $G = 64$. (c) $64 dot 4\/8 =
  32$ bytes of codes and $2$ groups $times 4 = 8$ bytes of parameters, 40 bytes in all, as in @tab:ch5-bytes.
]

We now have a format: codes packed into bytes, plus an fp16 scale and zero point for every group of 32 (or 128)
elements, with an error we can bound. #_sec("The quantized cache") builds a KV cache that stores it.
