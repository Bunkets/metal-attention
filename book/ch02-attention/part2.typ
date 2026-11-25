// part2.typ — Chapter 2, part 2: generation, the KV cache, why decode is memory-bound, the reference code.
// Sections: Generating text one token at a time; Why decode is memory-bound; The reference implementation.
// Every listing is verbatim from commit 7abc061 (line ranges stated in each caption). Every measured number
// comes from results/decode_naive.json (batched rows unless stated), results/bandwidth.json
// summary.peak_read_gbps (83.6 GB/s) or results/compute.json summary.matmul_best_tflops_fp16 (3.16 TFLOP/s),
// or is arithmetic on those numbers shown in the text.
#import "../template.typ": *
#import "@preview/cetz:0.4.2"

// A small causal-mask grid: rows are queries, columns are keys; allowed cells are shaded.
#let ch2-mask-grid(Lq, Lk) = {
  let off = Lk - Lq
  table(
    columns: (1.9em,) + (1.7em,) * Lk,
    align: center + horizon,
    inset: 3.5pt,
    stroke: 0.4pt + rgb("#d4d3ce"),
    fill: (x, y) => if x > 0 and y > 0 and (x - 1) <= (y - 1) + off { rgb("#e8f1fb") } else { none },
    table.header([], ..range(Lk).map(j => text(size: 7.5pt, fill: rgb("#52514e"))[$k_#j$])),
    ..range(Lq).map(i => (
      text(size: 7.5pt, fill: rgb("#52514e"))[$q_#i$],
      ..range(Lk).map(j => if j <= i + off { text(size: 8pt)[✓] } else { text(size: 8pt, fill: rgb("#c4561f"))[$-infinity$] }),
    )).flatten(),
  )
}

= Generating text one token at a time <sec:ch2-generation>

So far attention has been a function: give it $Q$, $K$ and $V$, get back a weighted mix of values. This
section asks how that function is *used* when a language model writes text. The answer decides exactly which
attention problem our kernels must solve, which shapes matter, and, in the next section, which hardware
resource limits the speed.

== The autoregressive loop

A language model, seen from the outside, is a function from a sequence of tokens $x_1, x_2, dots, x_t$ to a
probability distribution over the *next* token $x_(t+1)$: one probability for every entry of its vocabulary.
To generate text, we pick a token from that distribution (for example the most likely one), append it to the
sequence, and call the model again on the longer sequence. In Python-like pseudocode (a sketch, not code from
the repository):

#block(width: 100%, breakable: false, fill: rgb("#f7f7f5"), stroke: 0.5pt + rule-c, inset: 8pt, radius: 2pt)[
```python
tokens = prompt                  # the user's text, already split into tokens
while not finished(tokens):
    probs = model(tokens)        # distribution over the next token
    tokens.append(pick(probs))   # e.g. the most likely one
```
]

This is *autoregressive generation*: each output is fed back in as part of the next input ("auto" = self,
"regressive" = predicting from earlier values). Notice the shape of the loop. Token $t + 1$ cannot be computed
before token $t$ exists, so the steps form a chain of dependent operations, Chapter 0's "Job B", the kind of
work no amount of parallel hardware can shorten. Whatever parallelism we find must come from *inside* one step.

Inside one call of `model`, every position's hidden vector passes through a stack of transformer layers, and in
every layer the attention step matches each position's query against the keys of the positions it may look at
(as defined earlier in this chapter). That inner attention step is what this book makes fast.

== Prefill and decode <sec:ch2-prefill-decode>

A generation request has two phases with very different shapes.

*Prefill.* When the request arrives, the whole prompt of $L_p$ tokens ($p$ for "prompt") is known at once.
The model processes all $L_p$ positions in a single pass: in every layer and every head, attention runs with
$L_q = L_k = L_p$. $Q$ is an $L_p times D$ matrix,
so $Q K^top$ is a genuine matrix--matrix product with plenty of parallel work. Prefill ends by producing the
first new token.

*Decode.* Every later step adds exactly *one* token. Its query is a single row, $L_q = 1$, but it must be
matched against the keys of *all* tokens so far, $L_k = L$, where $L$ is the *context length*, the number of
tokens in the sequence including the new one. $q K^top$ is now a matrix--vector product. Decode runs once per
generated token, so a long answer means hundreds or thousands of decode steps for every one prefill.

A tiny example fixes the bookkeeping. Take a prompt of $L_p = 4$ tokens $x_1, dots, x_4$ and generate three
tokens:

#align(center, table(
  columns: (auto, auto, auto, auto, auto),
  align: (left, center, center, left, left),
  stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
  inset: (x: 6pt, y: 3.5pt),
  table.header([*Step*], [$L_q$], [$L_k$], [*New input*], [*Output*]),
  [prefill], [4], [4], [$x_1, x_2, x_3, x_4$], [$x_5$],
  [decode 1], [1], [5], [$x_5$], [$x_6$],
  [decode 2], [1], [6], [$x_6$], [$x_7$],
))

This book's milestones are about *decode*, and our benchmarks use the decode shape throughout: batch size
$B = 1$ (a single user's sequence), one query token, and context lengths from $L = 128$ to $L = 32768$
(`CONTEXT_LENGTHS` in `bench/attention_shapes.py`).

== The causal mask <sec:ch2-causal>

During prefill all $L_p$ positions are computed at the same time, yet the result at position $i$ must be exactly
what it would have been if it had been computed when only tokens $1, dots, i$ existed. The model was trained to
predict each next token from the *past* alone; if position $i$ could look at position $i + 1$, it would be
reading the answer, and its output during prefill would differ from its output during generation, when
position $i + 1$ does not exist yet. So a query may only attend to keys at its own position or earlier.

This rule is enforced by a *causal mask*. Before the softmax, every score $s_(i j)$ whose key position $j$ lies
in the query's future is replaced by $-infinity$:

$ tilde(s)_(i j) = cases(s_(i j) & "if key" j "is not after query" i, -infinity & "otherwise.") $ <eq:ch2-mask>

Because $e^(-infinity) = 0$, a masked key receives weight exactly zero, and since softmax divides by the sum of
the *remaining* exponentials, the allowed weights still add up to 1. The mask removes the future without
any other change.

*By hand.* Suppose a query at position 1 (counting from 0) sees raw scores $(2, 1, 5)$ against keys $0, 1, 2$.
Key 2 is in its future, so the masked row is $(2, 1, -infinity)$. Then
$e^2 approx 7.389$, $e^1 approx 2.718$, $e^(-infinity) = 0$, the sum is $10.107$, and the attention weights are
$(0.731, thin 0.269, thin 0)$. Without the mask, the large score 5 would have taken almost all the weight
($e^5 approx 148.4$, giving key 2 a weight of about $0.936$): the future would have dominated the present.

=== Where the queries sit: lower-right alignment

"Not after query $i$" needs the *absolute* position of query $i$, and that depends on the shape. In prefill,
$L_q = L_k$ and query $i$ is at position $i$, so the allowed keys are $j <= i$: the lower triangle of a square.
But a call can also have fewer queries than keys: decode ($L_q = 1$), or a prompt processed in chunks, where
the earlier chunks' keys are already cached. In those calls the queries are the *last* $L_q$ positions of the
sequence, so query $i$ sits at absolute position $L_k - L_q + i$, and the rule becomes

$ "query" i "may attend key" j quad <==> quad j <= i + (L_k - L_q). $ <eq:ch2-lower-right>

This is called *lower-right alignment*: draw the $L_q times L_k$ grid of (query, key) pairs and the last query
lines up with the last key, in the lower-right corner (@fig:ch2-mask). Our reference implementation uses
exactly @eq:ch2-lower-right (its lines 76–79, @sec:ch2-reference), and so does MLX: the docstring of
`mx.fast.scaled_dot_product_attention` in MLX 0.32.4 states that its `"causal"` mask "uses lower-right
alignment where the last query aligns with the last key."

#figure(
  kind: image,
  grid(
    columns: (auto, auto),
    column-gutter: 2.2em,
    align: bottom,
    [#ch2-mask-grid(5, 5) #v(2pt) #align(center, text(size: 8.5pt)[(a) prefill, $L_q = L_k = 5$])],
    [#ch2-mask-grid(2, 5) #v(2pt) #align(center, text(size: 8.5pt)[(b) $L_q = 2$, $L_k = 5$])],
  ),
  caption: [The causal mask with lower-right alignment, @eq:ch2-lower-right. Shaded cells (✓) are the
  (query, key) pairs that keep their score; the others are set to $-infinity$. In (b) the two queries are the
  last two positions of the sequence (absolute positions 3 and 4), so $q_0$ sees keys 0–3 and $q_1$ sees all five.
  With $L_q = 1$ (decode) the single row would be all ✓.],
) <fig:ch2-mask>

Two consequences matter for the rest of the book:

+ *Decode needs no mask.* With $L_q = 1$ the single query is at position $L_k - 1$, the newest token, and
  @eq:ch2-lower-right allows every key $j <= L_k - 1$, i.e. all of them. A decode kernel simply attends to the
  whole cache. Our naive kernel (next part of this chapter) has no mask logic for exactly this reason.
+ *Prefill rows agree with decode.* The last row of a causal prefill is the same computation as one decode step
  over the same keys. One of the reference tests checks exactly this (@sec:ch2-ref-tests).

#pitfall[
  Two conventions for a non-square causal mask exist: lower-right (@eq:ch2-lower-right) and "top-left",
  $j <= i$, which ignores the offset $L_k - L_q$. *They agree whenever $L_q = L_k$*, so a test that only uses
  square masks cannot tell them apart. With top-left alignment a decode step ($L_q = 1$) would let the new token
  see only key 0, a silently wrong answer of the right shape. When you combine a mask with a cache, check the
  alignment with a non-square test.
]

== The KV cache <sec:ch2-kv-cache>

Look again at decode step 2 in the example above. To process $x_6$, every layer needs the keys and values of
positions $1, dots, 6$. But keys and values for positions $1, dots, 5$ were already computed, in the prefill and
in decode step 1. Can we reuse them, or have they changed now that $x_6$ exists?

They have not changed. In a layer, the key and value at position $j$ are the projections $W_K$ and $W_V$ of
that layer's hidden vector at position $j$. That hidden vector was produced by the earlier layers, whose
attention was causal, so it depends only on tokens $x_1, dots, x_j$. Appending tokens *after* $j$ cannot
change it, hence cannot change the key and value at $j$. They can be computed once and stored.

The store is called the *KV cache*: for every layer, the keys and values of all tokens seen so far. A decode step
then does, in every layer:

+ compute the query, key and value of the *one* new token (three small projections);
+ append the new key and value to the layer's cache;
+ attend the new query against the *entire* cache, keys $0, dots, L - 1$.

#figure(
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let hl = rgb("#2a78d6")
    let hl-soft = rgb("#e8f1fb")
    let grey = rgb("#f3f2ee")
    let ink = rgb("#52514e")
    let w = 0.72
    let h = 0.5
    let steps = (
      ([prefill], (1, 2, 3, 4), 4, 5),
      ([decode 1], (5,), 5, 6),
      ([decode 2], (6,), 6, 7),
    )
    content((3.45, 0.75), text(size: 7pt, fill: ink)[new input tokens])
    content((7.55, 0.75), text(size: 7pt, fill: ink)[KV cache after the step (one layer)])
    content((11.85, 0.75), text(size: 7pt, fill: ink)[output])
    for (s, st) in steps.enumerate() {
      let (lab, ins, n, outp) = st
      let y = -s * 1.15
      content((0.95, y), anchor: "east", text(size: 7.5pt, weight: "bold")[#lab])
      // inputs, right-aligned in their region
      for (k, t) in ins.enumerate() {
        let x = 4.9 - (ins.len() - k) * w
        rect((x, y - h / 2), (x + w - 0.06, y + h / 2), fill: hl-soft, stroke: 0.5pt + hl)
        content((x + (w - 0.06) / 2, y), text(size: 7.5pt)[$x_#t$])
      }
      line((5.0, y), (5.35, y), mark: (end: ">"), stroke: 0.5pt + ink)
      // cache cells
      for j in range(n) {
        let x = 5.45 + j * w
        let new = j >= n - ins.len()
        rect((x, y - h / 2), (x + w - 0.06, y + h / 2),
          fill: if new { hl-soft } else { grey },
          stroke: 0.5pt + if new { hl } else { ink })
        content((x + (w - 0.06) / 2, y), text(size: 6.5pt)[$k,v_#(j + 1)$])
      }
      let xe = 5.45 + n * w
      line((xe, y), (11.3, y), mark: (end: ">"), stroke: 0.5pt + ink)
      content((11.85, y), text(size: 7.5pt)[$x_#outp$])
    }
    // legend
    rect((5.45, -3.15), (5.85, -2.85), fill: hl-soft, stroke: 0.5pt + hl)
    content((5.95, -3.0), anchor: "west", text(size: 6.5pt)[written this step])
    rect((8.2, -3.15), (8.6, -2.85), fill: grey, stroke: 0.5pt + ink)
    content((8.7, -3.0), anchor: "west", text(size: 6.5pt)[reused from earlier steps (read again)])
  }),
  caption: [Generation with a KV cache for the example of @sec:ch2-prefill-decode (prompt $x_1 dots x_4$, three
  generated tokens). Prefill writes the keys and values of all four prompt tokens; each decode step computes and
  appends only one new key/value pair, but its query attends to *every* cached entry. Shown for one layer; every
  layer has its own cache.],
) <fig:ch2-kv-cache>

*What the cache saves.* Without a cache, producing each new token means running the model over the whole
sequence again. In the example, the three calls process $4 + 5 + 6 = 15$ positions; with the cache they process
$4 + 1 + 1 = 6$. In general, generating $N$ tokens after an $L_p$-token prompt processes
$sum_(t=L_p)^(L_p+N-1) t$ positions without a cache, which grows like $N^2$, versus $L_p + (N - 1)$ with it.

*What the cache costs.* Two things, and the second is the subject of the next section. The cache must be
*stored*, and it must be *read in full at every decode step*: the new query has to be compared with every key
and must mix every value. Decode trades recomputation for memory traffic.

=== Layout

We store the keys of one layer as a 4-D array of shape $(B, H_"kv", L, D)$, and the values in a second array of
the same shape. This is the convention of MLX and of mlx-lm (the Python package that runs language models on
top of MLX, which we integrate in Milestone 7), and the one in our reference code's header comment
(@lst:ch2-ref-conventions, line 49). For an array stored *row-major* (the last index varies fastest, as in NumPy
and MLX by default), element $(b, h, j, d)$ lives at offset

$ "offset"(b, h, j, d) = ((b dot H_"kv" + h) dot L + j) dot D + d $ <eq:ch2-kv-offset>

elements from the start. Two facts follow and will matter when we write kernels. First, the key of token $j$ in
head $h$ is a row of $D$ *contiguous* elements. Second, the whole cache of one KV head is one contiguous slab of
$L dot D$ elements, and consecutive tokens' keys are $D$ elements apart. Note also that the cache has
$H_"kv"$ heads, not $H_q$: with grouped-query attention only the *shared* key/value heads are stored. That is
the entire point of GQA. (Real inference code typically allocates the cache with spare room and fills it as
tokens arrive; this changes the strides of the array, a detail we return to in a later milestone.)

=== How big is it?

Each token stores one key and one value ($2$) per KV head ($H_"kv"$), each $D$ elements of "itemsize" bytes
(itemsize $= 2$ for fp16, the type our benchmarks use). So, per token and per layer,

$ "KV bytes per token per layer" = 2 dot H_"kv" dot D dot "itemsize", $ <eq:ch2-kv-per-token>

and a whole cache of $L$ tokens for a batch of $B$ sequences holds

$ Q_"KV" = 2 dot B dot H_"kv" dot L dot D dot "itemsize" "bytes per layer." $ <eq:ch2-kv-bytes>

The benchmark code computes exactly this quantity; it is the "compulsory traffic" of one decode step, a phrase
the next section makes precise:

#code-listing("bench/attention_shapes.py", lines: "17–19")[
#numbered(17)[
````python
def kv_bytes(Hkv: int, L: int, D: int, itemsize: int, B: int = 1) -> int:
    """Compulsory DRAM traffic of one decode step: read all of K and V once."""
    return 2 * B * Hkv * L * D * itemsize
````
]
] <lst:ch2-kv-bytes>

Work @eq:ch2-kv-per-token by hand for our three shapes in fp16 (itemsize $= 2$):

- *Llama-3.2-1B shape* ($H_"kv" = 8$, $D = 64$): $2 dot 8 dot 64 dot 2 = 2048$ bytes $= 2$ KiB per token per layer.
- *Qwen2.5-1.5B shape* ($H_"kv" = 2$, $D = 128$): $2 dot 2 dot 128 dot 2 = 1024$ bytes $= 1$ KiB.
- *Llama-3-8B shape* ($H_"kv" = 8$, $D = 128$): $2 dot 8 dot 128 dot 2 = 4096$ bytes $= 4$ KiB.

The cache grows *linearly* with $L$: every new token adds the same number of bytes. @tab:ch2-kv-sizes
multiplies out the shortest and longest contexts we benchmark; the $L = 32768$ column equals the `kv_bytes`
field recorded in `results/decode_naive.json` for that context length, and it agrees with our arithmetic
(e.g. $2048 times 32768 = #[67,108,864]$ bytes $= 64$ MiB). The last column shows what the same model would need
with ordinary multi-head attention ($H_"kv" = H_q$): GQA shrinks the cache by the group size $H_q \/ H_"kv"$,
a factor of 4, 6 and 4.

#figure(
  {
    set text(size: 8.6pt)
    table(
      columns: (auto, auto, auto, auto, auto, auto),
      align: (left, center, right, right, right, right),
      stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
      inset: (x: 5pt, y: 3.5pt),
      table.header([*Shape*], [$H_q \/ H_"kv"$, $D$], [*per token*], [$L = 128$], [$L = 32768$],
        [*MHA*, $L = 32768$]),
      [Llama-3.2-1B], [32 / 8, 64], [2 KiB], [256 KiB], [64 MiB], [256 MiB],
      [Qwen2.5-1.5B], [12 / 2, 128], [1 KiB], [128 KiB], [32 MiB], [192 MiB],
      [Llama-3-8B], [32 / 8, 128], [4 KiB], [512 KiB], [128 MiB], [512 MiB],
    )
  },
  caption: [KV-cache size per layer in fp16, @eq:ch2-kv-bytes with $B = 1$. "MHA" is the hypothetical size
  if every query head had its own key/value head ($H_"kv" = H_q$). The $L = 128$ and $L = 32768$ sizes equal the
  `kv_bytes` values in `results/decode_naive.json`.],
) <tab:ch2-kv-sizes>

These sizes are *per layer*. A full model has a separate cache in every one of its layers, so the cache of a
whole model is this number times the number of layers (and times $B$ for a batch). On a machine with 8 GB of
unified memory shared by the CPU, the GPU, the operating system and the model's own weights, long contexts fill
memory quickly. Exercise-style questions about whole models appear at the end of the chapter.

#check[
  (a) What is the per-layer KV cache of the Qwen2.5-1.5B shape at $L = 4096$ in fp16? (b) By what factor would
  it grow in fp32? (c) A sequence grows from $L$ to $L + 1$: how many bytes does the Llama-3-8B-shaped cache of one
  layer gain?

  _Answers:_ (a) $1024 times 4096 = #[4,194,304]$ bytes $= 4$ MiB (the `kv_bytes` value in the results file for
  that row). (b) itemsize doubles, so the cache doubles. (c) $4096$ bytes, one token's worth, whatever $L$ is.
]

= Why decode is memory-bound <sec:ch2-memory-bound>

Chapter 0 gave us a tool for predicting which resource limits a kernel: count its floating-point work $W$ and its
unavoidable memory traffic $Q_"KV"$ (Chapter 0 wrote $Q$; the subscript keeps $Q$ free for the query matrix),
divide to get the arithmetic intensity $I = W \/ Q_"KV"$, and compare with the ridge
point of the roofline. We now do this for one decode step of attention. The result is short and striking: the
intensity is simply the group size $H_q \/ H_"kv"$.

Throughout, consider one layer, one sequence ($B = 1$), and one decode step over a cache of length $L$.

== Counting the work

Fix one query head $h$ with query vector $q$ (length $D$). Its attention output takes three steps.

+ *Scores.* $L$ dot products $s_j = q dot k_j$, each of length $D$: $D$ multiplies and $D$ adds, which is $D$
  fused multiply-adds (FMAs) or $2D$ FLOPs. Total $2 L D$ FLOPs. (As in Chapter 0 and `results/compute.json`,
  an FMA counts as 2 FLOPs.)
+ *Softmax.* Scale each score, take the maximum, exponentiate, sum, divide: a handful of operations per score,
  so a few times $L$ in total.
+ *Weighted sum.* $o = sum_j p_j v_j$: for each of the $L$ values, $D$ multiply-adds. Total $2 L D$ FLOPs.

Every one of the $H_q$ query heads does this, so

$ W approx 4 dot H_q dot L dot D "FLOPs." $ <eq:ch2-decode-flops>

What we ignored: the softmax and the scaling. They cost a few operations per *score*, while the two products
cost $4D$ per score. Even if we generously charge 5 operations per score, that adds $5 \/ (4 dot 64) approx 2%$
to $W$ for $D = 64$ and half that for $D = 128$. (Exponentials are more expensive than FMAs on real hardware,
but as we will see, $W$ is not what limits us anyway.)

== Counting the bytes

The minimum traffic, the *compulsory* bytes, is what must cross between DRAM and the GPU even with a perfect
kernel. Every key and every value in the cache must be read at least once, because each contributes to the
output. That is @eq:ch2-kv-bytes:

$ Q_"KV" = 2 dot H_"kv" dot L dot D dot "itemsize" "bytes." $ <eq:ch2-decode-bytes>

What we ignored: reading $q$ and writing $o$, $H_q dot D$ elements each. Relative to the cache that is
$(2 H_q D) \/ (2 H_"kv" L D) = H_q \/ (H_"kv" L)$, which for the Llama shapes is $4 \/ L$: about 3% at
$L = 128$ and about 0.01% at $L = 32768$. Also absent: the scores. A good kernel keeps the $L$ scores per head in
on-chip memory, so they are not compulsory DRAM traffic (the naive kernel in the next part of this chapter does
write them to device memory, which is *extra* traffic on top of $Q_"KV"$).

Notice one assumption hidden in @eq:ch2-decode-bytes: each KV head is read *once*, even though it is used by
$H_q \/ H_"kv"$ query heads. A kernel achieves that only if the query heads of a group share what is fetched.
A kernel in which every query head fetches its own copy of $K$ and $V$ from DRAM would move up to
$H_q \/ H_"kv"$ times more bytes than $Q_"KV"$; how much of that repetition the GPU's caches absorb is a question for
the measurements.

== The intensity is the group size

Divide:

$ I = W / Q_"KV" = (4 dot H_q dot L dot D) / (2 dot H_"kv" dot L dot D dot "itemsize")
  = (2 H_q) / (H_"kv" dot "itemsize") quad =^("itemsize" = 2) quad H_q / H_"kv" " FLOP/byte." $ <eq:ch2-intensity>

$L$ and $D$ cancel, and so would $B$ (each sequence has its own cache, so a batch multiplies $W$ and $Q_"KV"$ alike).
For fp16 the arithmetic intensity of decode attention is *exactly the GQA group size*.

Chapter 0's preview of decode (Example 4 in Section 0.7.4) found 1 FLOP/byte because it counted one head reading
its own keys and values, which is MHA, $G = 1$. Sharing a KV head among $G$ query heads multiplies the intensity
by $G$; the two chapters agree.

There is a second way to see this that explains *why*. Take one fp16 key element $k_(j d)$: 2 bytes. Which
operations use it? One multiply-add in the score $q dot k_j$ of every query head that reads KV head $h$, and
there are $H_q \/ H_"kv"$ such heads. So the 2 bytes feed $(H_q \/ H_"kv")$ FMAs $= 2 H_q \/ H_"kv"$ FLOPs, and the
same holds for every value element. Two bytes in, $2 H_q \/ H_"kv"$ FLOPs out: intensity $H_q \/ H_"kv"$. Contrast
Chapter 0's matrix multiply, where each element of $A$ is used $n$ times and intensity grows with $n$. In decode,
each byte of the cache is used only as many times as there are query heads sharing it, no matter how long the
context.

*By hand.* Take $H_q = 4$, $H_"kv" = 2$, $L = 3$, $D = 2$, fp16. Per query head: 3 dot products of length 2
($3 times 4 = 12$ FLOPs) and a weighted sum of 3 two-element values ($3 times 2 times 2 = 12$ FLOPs), so 24 FLOPs;
times 4 heads, $W = 96$. Bytes: $K$ has $2 times 3 times 2 = 12$ elements, 24 bytes; $V$ the same; $Q_"KV" = 48$.
$I = 96 \/ 48 = 2 = 4 \/ 2$. #sym.checkmark

For our shapes:

#align(center, table(
  columns: (auto, auto, auto, auto),
  align: (left, center, center, left),
  stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
  inset: (x: 6pt, y: 3.5pt),
  table.header([*Attention type*], [$H_q$], [$H_"kv"$], [*Intensity (fp16)*]),
  [Llama-3.2-1B and Llama-3-8B shapes (GQA)], [32], [8], [4 FLOP/byte],
  [Qwen2.5-1.5B shape (GQA)], [12], [2], [6 FLOP/byte],
  [MHA, any $H_q$], [$H_q$], [$H_q$], [1 FLOP/byte],
  [MQA], [$H_q$], [1], [$H_q$ FLOP/byte],
))

== Placing decode on the roofline

Chapter 0 measured the two roofs of our M2: read bandwidth $beta = 83.6$ GB/s
(`results/bandwidth.json`, `summary.peak_read_gbps`) and fp16 compute $pi = 3.16$ TFLOP/s, the best matrix
multiply (`results/compute.json`, `summary.matmul_best_tflops_fp16`). Their ratio is the fp16 ridge point,

$ I^* = pi / beta = (3.16 times 10^12) / (83.6 times 10^9) approx 37.8 "FLOP/byte." $

Decode attention sits at $I = 4$ or $6$: a factor of $37.8 \/ 4 approx 9.5$ (respectively $37.8 \/ 6 approx 6.3$)
to the *left* of the ridge, deep in the memory-bound region. The roofline ceiling there is $beta dot I$:

$ "Perf" <= 83.6 "GB/s" times 4 "FLOP/byte" approx 334 "GFLOP/s" quad "(Llama shapes)," $
$ "Perf" <= 83.6 "GB/s" times 6 "FLOP/byte" approx 502 "GFLOP/s" quad "(Qwen shape)," $

which is only $334 \/ 3160 approx 10.6%$ and $502 \/ 3160 approx 15.9%$ of the GPU's arithmetic peak. Even a
perfect decode kernel leaves roughly nine-tenths of the arithmetic units idle. And no realistic amount of sharing
changes the verdict: multi-query attention with all 32 query heads sharing a single KV head would have $I = 32$,
still below $37.8$. The measured roofline with our kernels on it appears in the Results section later in this
chapter.

#key-idea[
  Decode attention reads the whole KV cache to do only $H_q \/ H_"kv"$ FLOPs per byte (fp16), far below the
  ridge point of about 38 FLOP/byte. Its speed is therefore set by *how fast the KV cache can be streamed from
  memory*, not by arithmetic. Every optimization in this book's decode chapters is, at bottom, a way to move the
  cache faster or to move fewer bytes.
]

== Lower bounds <sec:ch2-lower-bounds>

#block(breakable: false)[
A memory-bound kernel can be no faster than its compulsory bytes divided by the bandwidth (Chapter 0):

$ T >= Q_"KV" / beta. $ <eq:ch2-tmin>
]

This gives a concrete target for every shape. At $L = 32768$, from @tab:ch2-kv-sizes:

$ T_"Llama-3.2-1B" >= (#[67,108,864] "B") / (83.6 times 10^9 "B/s") approx 802.7 "µs", quad
  T_"Qwen2.5-1.5B" >= #[33,554,432] / (83.6 times 10^9) approx 401.4 "µs", $
$ T_"Llama-3-8B" >= #[134,217,728] / (83.6 times 10^9) approx 1605.5 "µs". $

For comparison, the arithmetic alone would take $W \/ pi$: for Llama-3-8B, $W = 4 dot 32 dot 32768 dot 128 =
#[536,870,912]$ FLOPs, and $#[536,870,912] \/ (3.16 times 10^12) approx 169.9$ µs, about $9.5 times$ less than the
memory time, the same factor $I^* \/ I$ as above. @tab:ch2-bounds collects both bounds for our three shapes.

#figure(
  {
    set text(size: 8.6pt)
    table(
      columns: (auto, auto, auto, auto, auto),
      align: (left, right, right, right, right),
      stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
      inset: (x: 5pt, y: 3.5pt),
      table.header([*Shape*, $L = 32768$], [$Q_"KV"$], [$Q_"KV" \/ beta$], [$W \/ pi$],
        [*ratio*]),
      [Llama-3.2-1B], [64 MiB], [802.7 µs], [84.9 µs], [9.5],
      [Qwen2.5-1.5B], [32 MiB], [401.4 µs], [63.7 µs], [6.3],
      [Llama-3-8B], [128 MiB], [1605.5 µs], [169.9 µs], [9.5],
    )
  },
  caption: [Lower bounds for one decode step of one layer at $L = 32768$ (fp16, $B = 1$): the
  compulsory-traffic bound $Q_"KV" \/ beta$ with $beta = 83.6$ GB/s, and the arithmetic time $W \/ pi$ with
  $pi = 3.16$ TFLOP/s. The ratio of the two is $I^* \/ I$: memory time dominates for every shape.],
) <tab:ch2-bounds>

A lower bound is a floor, not a prediction. It says nothing about fixed per-call costs, which dominate when the
cache is small: at $L = 128$, $Q_"KV" \/ beta$ is only $#[262,144] \/ (83.6 times 10^9) approx 3.1$ µs for the
Llama-3.2-1B shape. @sec:dn-results compares these bounds with two real implementations, our naive kernel and
MLX's built-in attention.

#check[
  Compute both bounds, $Q_"KV" \/ beta$ and $W \/ pi$, for the Llama-3.2-1B shape at $L = 8192$.

  _Answer:_ $Q_"KV" = 2048 times 8192 = #[16,777,216]$ bytes, so $Q_"KV" \/ beta = #[16,777,216] \/ (83.6 times
  10^9) approx 200.7$ µs. $W = 4 dot 32 dot 8192 dot 64 = #[67,108,864]$ FLOPs, so $W \/ pi approx 21.2$ µs,
  again a factor $I^* \/ I approx 9.5$ below the memory bound.
]

= The reference implementation <sec:ch2-reference>

Before writing any GPU code we need a definition of the right answer that we trust more than any kernel. As in
Chapter 1, that is a deliberately simple NumPy function in `src/metal_attention/reference.py`. It is slow on
purpose: every design choice below trades speed for obviousness and accuracy. All listings in this section are
from commit `7abc061`.

== Getting the inputs into float64

#code-listing("src/metal_attention/reference.py", lines: "13–22")[
#numbered(13)[
````python
def _np(x, dtype=np.float64) -> np.ndarray:
    # mx.array -> numpy goes through float32 for half/bfloat16 inputs.
    try:
        import mlx.core as mx

        if isinstance(x, mx.array):
            x = np.asarray(x.astype(mx.float32))
    except ImportError:  # pragma: no cover
        pass
    return np.asarray(x, dtype=dtype)
````
]
] <lst:ch2-ref-np>

Every reference function first passes its inputs through `_np`, which accepts an MLX array or anything NumPy
understands and returns a float64 NumPy array. An MLX array is first converted to float32 (line 19), which loses
nothing: every fp16 and bf16 value is exactly representable in fp32, which has at least as many exponent bits and
more mantissa bits than either. Line 22 then widens to float64.

Why float64? A reference should be so much more accurate than the thing under test that its own rounding error
is invisible. Float64 carries about 16 significant decimal digits; the test tolerances for our kernels range from
$2 times 10^(-5)$ (fp32) to $1.6 times 10^(-2)$ (bf16), so the reference's error is many orders of magnitude
below any tolerance. The reference's `softmax` (lines 37–42 of the same file) is the max-subtracted softmax of
Chapter 1, computed in float64.

== `attention`: the whole definition in 26 lines

#code-listing("src/metal_attention/reference.py", lines: "56–81")[
#numbered(56)[#show raw.where(block: true): set text(size: 7pt)
````python
def attention(q, k, v, scale: float | None = None, causal: bool = False) -> np.ndarray:
    """softmax(q k^T * scale [+ causal mask]) v, computed in float64.

    With ``causal=True`` the queries are taken to be the LAST Lq positions of
    the sequence (positions Lk - Lq ... Lk - 1), so query i may attend keys
    0 ... Lk - Lq + i. This covers both prefill (Lq == Lk) and decode with a
    KV cache (Lq == 1: the single new token attends everything).
    """
    q, k, v = _np(q), _np(k), _np(v)
    B, Hq, Lq, D = q.shape
    _, Hkv, Lk, _ = k.shape
    assert k.shape == v.shape[:3] + (D,) and v.shape[:3] == (B, Hkv, Lk)
    assert Hq % Hkv == 0, "query heads must be a multiple of KV heads"
    group = Hq // Hkv
    if scale is None:
        scale = 1.0 / np.sqrt(D)
    # Expand KV heads so every query head has its own (shared) copy.
    k = np.repeat(k, group, axis=1)
    v = np.repeat(v, group, axis=1)
    scores = np.einsum("bhqd,bhkd->bhqk", q, k) * scale
    if causal:
        qpos = np.arange(Lq)[:, None] + (Lk - Lq)
        kpos = np.arange(Lk)[None, :]
        scores = np.where(kpos <= qpos, scores, -np.inf)
    p = softmax(scores, axis=-1)
    return np.einsum("bhqk,bhkd->bhqd", p, v)
````
]
] <lst:ch2-ref-attention>

The header comment just above the function (lines 45–53, shown as @lst:ch2-ref-conventions) fixes the shapes
we use everywhere: queries $(B, H_q, L_q, D)$, keys and values $(B, H_"kv", L_k, D)$, output with the query's
shape. The docstring states the lower-right causal convention of @eq:ch2-lower-right in words. We walk through
the body in six blocks.

*Lines 64–69: shapes and checks.* After conversion, the four dimensions are unpacked from $q$ and two more from
$k$. Line 67 checks that $k$ and $v$ agree in their first three dimensions, that the key width equals the query
width $D$, and that the batch sizes of $q$ and $k$ match. (The *value* width is not checked: the final product
would work for any value width, a generality we never use.) Line 68 enforces the GQA requirement that $H_"kv"$
divides $H_q$, and line 69 computes the group size $H_q \/ H_"kv"$.

*Lines 70–71: the scale.* If the caller does not pass one, the scale is $1 \/ sqrt(D)$, the variance-preserving
choice derived earlier in this chapter. Tests that need a different scale (for example a huge one, to stress the
softmax) pass it explicitly.

*Lines 73–74: GQA by copying.* `np.repeat(k, group, axis=1)` repeats each KV head `group` times *consecutively*
along the head axis. With $H_"kv" = 2$ and group 4, the heads come out in the order
$0, 0, 0, 0, 1, 1, 1, 1$: expanded head $h$ is a copy of KV head $floor(h \/ "group")$, which is exactly the index
map `h // (Hq // Hkv)` of the comment on line 51 (@lst:ch2-ref-conventions). After these two lines, $k$ and $v$ have $H_q$ heads and the rest
of the function is plain multi-head attention. The price is memory: the copies are `group` times the size of the
cache, which is fine for a test-sized reference and exactly what a kernel must *not* do (it computes the KV-head
index instead and reads the shared head in place).

*Line 75: all scores at once.* `np.einsum` evaluates a sum described by index letters. In
`"bhqd,bhkd->bhqk"`, the letter `d` appears in both inputs but not in the output, so it is summed over:

$ "scores"[b, h, i, j] = "scale" dot sum_(d=0)^(D-1) q[b, h, i, d] dot k[b, h, j, d]. $

For each batch entry and head this is $Q K^top$ scaled, an $L_q times L_k$ matrix of scores, computed exactly as in
the definition of scaled dot-product attention.

*Lines 76–79: the causal mask.* `qpos` is a column vector of shape $(L_q, 1)$ holding each query's absolute
position $i + (L_k - L_q)$, and `kpos` is a row vector $(1, L_k)$ holding $0, dots, L_k - 1$. Comparing them
*broadcasts* both to an $L_q times L_k$ boolean matrix whose entry $(i, j)$ is `True` exactly when
@eq:ch2-lower-right allows the pair. `np.where` keeps the score where the matrix is `True` and puts $-infinity$
elsewhere; the same $L_q times L_k$ pattern is applied to every batch entry and head. For $L_q = 2$, $L_k = 5$:
`qpos` $= [[3], [4]]$, `kpos` $= [[0, 1, 2, 3, 4]]$, and `kpos <= qpos` is

$ mat(1, 1, 1, 1, 0; 1, 1, 1, 1, 1), $

panel (b) of @fig:ch2-mask.

*Lines 80–81: softmax and the weighted sum.* The softmax runs along the last axis, over the keys, so every
query's weights sum to 1. The second `einsum`, `"bhqk,bhkd->bhqd"`, sums over the key index `k`:
$"out"[b, h, i, d] = sum_j p[b, h, i, j] dot v[b, h, j, d]$, which is $P V$ for each batch entry and head.

#pitfall[
  `attention` does not check that $L_q <= L_k$. If a caller passed more queries than keys with `causal=True`,
  the first rows would have *every* key masked. The stable softmax then computes
  $-infinity - (-infinity)$, which is NaN in IEEE arithmetic, and the output rows are NaN. (We confirmed this
  NumPy behaviour on a one-row example.) Every call in this repository's tests has $L_q = L_k$ or $L_q = 1$,
  so the case never arises, but it is worth knowing when you extend the code, for instance in the
  sliding-window exercise at the end of the chapter.
]

== `decode_attention`: one query per sequence

#block(breakable: false)[#code-listing("src/metal_attention/reference.py", lines: "84–87")[
#numbered(84)[#show raw.where(block: true): set text(size: 7pt)
````python
def decode_attention(q, k, v, scale: float | None = None) -> np.ndarray:
    """One new token per sequence: q (B, Hq, D), k/v (B, Hkv, L, D) -> (B, Hq, D)."""
    q = _np(q)
    return attention(q[:, :, None, :], k, v, scale=scale)[:, :, 0, :]
````
]
] <lst:ch2-ref-decode>]

Decode is attention with $L_q = 1$, and the reference says exactly that. A decode query arrives as
$(B, H_q, D)$ (one vector per head, no sequence axis). Indexing with `None` inserts a new axis of length 1, giving
$(B, H_q, 1, D)$; `attention` runs; and `[:, :, 0, :]` removes the axis again. The call does not pass
`causal=True`, and by the first consequence of @eq:ch2-lower-right it does not need to: a single query at the last
position may attend every key. This is the function every decode kernel in this book is tested against.

== Tests that pin the reference <sec:ch2-ref-tests>

A reference is only useful if it is right, so the reference itself is tested, against MLX and against
properties that must hold by definition:

#code-listing("tests/test_attention.py", lines: "25–50")[
#numbered(25)[#show raw.where(block: true): set text(size: 7pt)
````python
def test_reference_matches_mlx_sdpa_prefill_causal():
    q = mx.random.normal((2, 8, 9, 32))
    k = mx.random.normal((2, 2, 9, 32))
    v = mx.random.normal((2, 2, 9, 32))
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / math.sqrt(32), mask="causal")
    assert np.allclose(ref.attention(q, k, v, causal=True), np.asarray(want), atol=1e-5)


def test_reference_decode_is_last_row_of_causal_prefill():
    q = mx.random.normal((1, 4, 6, 16))
    k = mx.random.normal((1, 4, 6, 16))
    v = mx.random.normal((1, 4, 6, 16))
    full = ref.attention(q, k, v, causal=True)
    dec = ref.decode_attention(q[:, :, -1, :], k, v)
    assert np.allclose(full[:, :, -1, :], dec)


def test_reference_single_key_returns_value():
    q, k, v = make(1, 4, 2, 1, 8, mx.float32)
    assert np.allclose(ref.decode_attention(q, k, v), np.repeat(np.asarray(v), 2, axis=1)[:, :, 0, :])


def test_reference_gqa_equals_mha_with_repeated_kv():
    q, k, v = make(1, 8, 2, 20, 16, mx.float32)
    kr, vr = mx.repeat(k, 4, axis=1), mx.repeat(v, 4, axis=1)
    assert np.allclose(ref.decode_attention(q, k, v), ref.decode_attention(q, kr, vr))
````
]
] <lst:ch2-ref-tests>

(`make(B, Hq, Hkv, L, D, dtype)`, defined on lines 16–21 of the same file, draws a random query of shape
$(B, H_q, D)$ and random keys and values of shape $(B, H_"kv", L, D)$.)

*Lines 25–30: agreement with MLX.* A causal prefill with GQA ($B = 2$, $H_q = 8$, $H_"kv" = 2$, $L_q = L_k = 9$,
$D = 32$) is computed by the reference and by MLX's fused SDPA with `mask="causal"`. They must agree to
$10^(-5)$ absolutely. The inputs are float32, so MLX computes in float32 while the reference uses float64; the
tolerance leaves room for float32 rounding and nothing more. This single test pins the scale, the GQA head
mapping and the causal mask to an independent implementation.

*Lines 33–39: decode equals the last row of prefill.* This is the KV-cache argument of @sec:ch2-kv-cache turned
into a test: attending the newest query against all cached keys must give exactly what a full causal prefill
computes in its last row.

*Lines 42–44: one key returns its value.* With $L = 1$ the softmax has a single entry, whose weight is
$e^0 \/ e^0 = 1$, so the output must be the value itself. With $H_q = 4$ and $H_"kv" = 2$, each value is
expected in two consecutive query heads, hence the `np.repeat(..., 2, axis=1)`.

*Lines 47–50: GQA is MHA with copied heads.* Giving the reference 2 KV heads, or the same heads explicitly
repeated 4 times (8 KV heads, ordinary MHA), must give the same answer. This is the *definition* of GQA, checked
directly.

#check[
  Suppose someone deleted `+ (Lk - Lq)` from line 77, turning the mask into top-left alignment. Which of the four
  tests would fail?

  _Answer:_ none of them. The first test has $L_q = L_k$, where the offset is zero. The second compares against
  `decode_attention`, which never passes `causal=True`, and a square causal prefill's last row sees every key
  under either convention. The other two do not use the mask. So the lower-right offset, though documented in the
  docstring and in MLX's own documentation, is not yet exercised by any test that applies the causal mask with $L_q < L_k$.
  This is exactly the trap described in the pitfall of @sec:ch2-causal, and a good reason to add such a test
  before any kernel relies on a non-square causal mask.
]

With a trusted reference in hand and a clear target (stream the KV cache at close to $beta$), we are ready to
write a first decode kernel.
