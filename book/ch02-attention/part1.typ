// Chapter 2, part 1: objectives, prerequisites, motivation, attention as a soft
// dictionary lookup (3-token worked example), scaled dot-product attention and the
// 1/sqrt(D) scale, and MHA / GQA / MQA.
// Every measured number below comes from results/decode_naive.json (batched rows),
// results/bandwidth.json (summary.peak_read_gbps = 83.6) or is arithmetic shown in
// the text. The worked examples were checked with NumPy (float64).
// Listings are verbatim from commit 7abc061.
#import "../template.typ": *
#import "@preview/cetz:0.4.2"

= Learning objectives

#objectives(
  [Explain attention as a *soft dictionary lookup*: a *query* is compared with every *key* by a dot product,
    a softmax turns the scores into *attention weights*, and the output is the weighted mix of the *values*.
    Compute it by hand for a few tokens.],
  [Write *scaled dot-product attention* in matrix form, $"softmax"(Q K^top \/ sqrt(D)) V$, give the shape of
    every intermediate, and derive why the scale is $1 \/ sqrt(D)$ from a variance argument.],
  [Describe *multi-head*, *grouped-query* and *multi-query attention* (MHA, GQA, MQA), and map any query
    head to the key/value head it reads with $h_"kv" = floor(h \/ (H_q \/ H_"kv"))$.],
  [Explain *autoregressive* generation, the difference between *prefill* and *decode*, the *causal mask*,
    and why a *KV cache* exists; size the cache for a given model shape and context length.],
  [Derive the *arithmetic intensity* of decode attention ($H_q \/ H_"kv"$ FLOP per byte in float16), place
    it on Chapter 0's roofline, and turn the bandwidth ceiling into a lower bound on decode time.],
  [Read a NumPy *reference implementation* of attention and a first, deliberately naive Metal decode
    kernel line by line, and test the kernel against the reference with sensible tolerances.],
  [Diagnose why the naive kernel reaches only a fraction of the memory bandwidth, and explain why short
    GPU kernels must be timed on a GPU that is already busy ("hot") rather than idle ("cold").],
)

= Prerequisites and where this fits <sec:ch2-prereq>

From Chapter 0 you need the Metal execution model (threads, threadgroups, 32-lane SIMD-groups; Section 0.5),
coalescing (Section 0.6), arithmetic intensity and the roofline (Section 0.7), and the rules for timing GPU
code, in particular the difference between a *single-dispatch* timing and a *batched* one, in which several
calls share one evaluation (Section 0.8). From Chapter 1 you need the mechanics of `mx.fast.metal_kernel`
(Section 1.4), the reductions, including the `threadgroup_reduce` helper in `reduce_common.metal`
(Sections 1.6–1.10), and above all *softmax*: its definition, why we subtract the maximum before
exponentiating, and how to compute it by hand (Section 1.12). We will use softmax constantly and will not
re-derive it.

From mathematics you need vectors and matrices: the dot product $bold(a) dot bold(b) = sum_i a_i b_i$, the
matrix product, and the transpose. In @sec:ch2-sdpa we also use two facts about the *variance* of random
variables, which we state when we need them. *You do not need to know any machine learning.* This chapter
builds attention from nothing, starting with a three-token example small enough to do with pencil and paper.

*Where this fits.* The project builds attention kernels for Apple Silicon in eight milestones. M0 measured
the machine: our M2 reads memory at a median of 83.6 GB/s (`results/bandwidth.json`,
`summary.peak_read_gbps`). M1 wrote the toolbox: an elementwise kernel, reductions, and softmax. *M2 (this
chapter)* defines attention precisely, writes a slow-but-obviously-correct NumPy reference that every later
kernel is tested against, and writes a first, deliberately naive Metal kernel for the most important case,
*decode attention*. M3 makes that kernel fast by splitting each head's keys across many threadgroups and merging the partial results (a design called *flash decoding*); M4
stores the cache in fixed-size pages; M5 compresses it to fewer bits; M6 implements multi-head latent
attention; M7 runs our kernels inside a small language model. Every one of those milestones is a variation on
the computation this chapter defines, so it pays to understand it exactly.

#key-idea[
  Chapter 1 summed up attention in one sentence: "attention is a softmax over dot products". This chapter makes that
  sentence precise: which dot products, over what, of which shapes, and why the computation that matters
  most in practice reads a great deal of memory and does very little arithmetic with it.
]

= Motivation <sec:ch2-motivation>

A *language model* generates text one small piece at a time. Each new piece requires, in every layer of the
model, an *attention* computation in which the newest position looks back at everything that came before it.
To do that it must read a stored record of all the earlier positions, called the *KV cache*. We define all of
these terms carefully in this chapter (the cache in @sec:ch2-kv-cache); for now, it is enough to know that the
cache grows with the length of the text so far, the *context length* $L$, and that every generated token
reads all of it.

Here is what that costs on our machine. Consider one attention layer with the head shape of a model we call
`llama3-8b` in our benchmarks (32 query heads, 8 key/value heads, 128 numbers per head; @sec:ch2-heads
explains what these are). At $L = 32768$ tokens, its float16 KV cache for that one layer is

$ 2 times 8 times 32768 times 128 times 2 "bytes" = "134,217,728" "bytes" = 128 "MiB", $

and a decode step has to read all of it. We timed two implementations of that step (batched timings,
`results/decode_naive.json`):

- MLX's built-in `mx.fast.scaled_dot_product_attention` (we will call it *SDPA*) took a median of
  1594 µs, an effective bandwidth of 84.2 GB/s: essentially our measured read ceiling of 83.6 GB/s (the Results section explains
  how it can land slightly above it). Reading 128 MiB at
  83.6 GB/s takes $"134,217,728" \/ (83.6 times 10^9) "s" approx 1605$ µs, so SDPA is doing essentially
  nothing but streaming the cache from memory.
- The naive kernel we write in this chapter took 6709 µs, an effective bandwidth of 20.0 GB/s: about
  $6709 \/ 1594 approx 4.2$ times slower.

That is one layer and one generated token. A model stacks many layers, each with its own cache, and repeats
the whole computation for every token it generates, so these microseconds are paid over and over. Across all
three of our benchmark shapes and every context length from 2048 to 32768 tokens, the naive kernel stays
between 18.3 and 32.9 GB/s, while SDPA climbs with $L$ and reaches between 69.6 and 84.2 GB/s at $L = 32768$.

These numbers raise the questions this chapter answers. Why is the time of decode attention governed by
*bytes read* rather than by arithmetic? Why are those bytes laid out the way they are? What exactly is a
"key/value head", and why do models have fewer of them than query heads? And why does a straightforward
kernel, which does the right arithmetic, use only between a fifth and two-fifths of the memory bandwidth? We start with the
first question you should ask of any computation: what does it compute?

= Attention as a soft dictionary lookup <sec:ch2-soft-lookup>

== Text as a sequence of vectors

A language model does not see characters. Its input text is first cut into *tokens*: short pieces of text,
each a whole word, a piece of a word, or a punctuation mark, drawn from a fixed vocabulary (commonly tens of thousands of entries or
more). Each token is then replaced by a vector of real numbers, its *embedding*. The
model's job, layer after layer, is to transform these vectors. At any layer we call the current vector of a
token its *hidden vector* and write it $bold(x)_j$ for the token at position $j$ ($j = 0, 1, 2, dots$). All
hidden vectors in a model have the same length, the *model width* $d_"model"$.

A *transformer layer* (the kind of layer every model in this book is built from) updates every hidden vector
in two steps. The second step works on each token on its own. The first step, *attention*, is the only place
in the layer where information moves *between* positions: it lets the vector of one token be updated with
information gathered from the vectors of other tokens. That is the step this book is about. We need nothing
else about transformers.

How should one token "gather information" from others? Think of how you would look something up in a
dictionary.

== From a hard lookup to a soft one

A Python dictionary, a Java `HashMap` and an OCaml `Hashtbl` all do a *hard lookup*: you present a *query*,
it is compared with the stored *keys*, and you get back the *value* stored under the one key that matches
exactly. If no key matches, you get nothing (or an exception).

Attention replaces each part of this with something continuous:

- Keys, values and the query are vectors of real numbers rather than strings or integers.
- Instead of "does the query equal this key?", attention asks "*how similar* is the query to this key?",
  and measures similarity with the dot product $bold(q) dot bold(k)$. Two vectors pointing in roughly the
  same direction have a large positive dot product; perpendicular vectors have zero; opposite vectors have a
  negative one. We call these numbers *scores*.
- Instead of returning the value of the single best key, attention returns a *weighted average of all the
  values*, in which a value's weight grows with its key's score. The weights are produced by a softmax, so
  they are positive and sum to one (Section 1.12.1). They are called the *attention weights*.

Written out for one query $bold(q)$ and $L$ stored key/value pairs $(bold(k)_j, bold(v)_j)$, $j = 1, dots, L$:

$ s_j = bold(q) dot bold(k)_j, quad quad
  p_j = e^(s_j) / (sum_(i=1)^L e^(s_i)), quad quad
  bold(o) = sum_(j=1)^L p_j bold(v)_j. $ <eq:ch2-soft-lookup>

The output $bold(o)$ is a vector of the same length as the values. If one score is much larger than all the
others, its weight is close to 1 and $bold(o)$ is close to that key's value: the soft lookup becomes a hard
one. If all scores are equal, every weight is $1 \/ L$ and $bold(o)$ is the plain average of the values. Real
attention lives between these extremes, and @eq:ch2-soft-lookup is *differentiable* in every input, which is
what allows a model to learn good queries, keys and values by gradient descent. (How models are trained is not
our concern; our kernels only ever evaluate @eq:ch2-soft-lookup.)

== Where queries, keys and values come from

In a transformer layer, every token plays all three roles at once. From the hidden vector $bold(x)_j$ of
token $j$, the layer computes three new vectors by multiplying with three matrices:

$ bold(q)_j = bold(x)_j W_Q, quad quad bold(k)_j = bold(x)_j W_K, quad quad bold(v)_j = bold(x)_j W_V. $
<eq:ch2-projections>

Here $bold(x)_j$ is a row vector of length $d_"model"$, and the *projection matrices* $W_Q$, $W_K$, $W_V$ are
fixed for a given layer of a given model: they are part of what the model learned in training, and at the
time our kernels run they are just numbers. Each has $d_"model"$ rows and $D$ columns, so each projection maps
a hidden vector of length $d_"model"$ to a shorter vector of length $D$, the *head dimension* (the reason for
the word "head" appears in @sec:ch2-heads). Intuitively, the key of a token advertises "what I contain", its
value is "what I hand over if you attend to me", and the query of a token asks "what am I looking for?". The
attention output for token $j$ is @eq:ch2-soft-lookup with $bold(q) = bold(q)_j$, taken over the keys and
values of the tokens that token $j$ is allowed to see. (Which tokens those are is the subject of the causal
mask in @sec:ch2-causal; until then, every query sees every key.)

The matrix products of @eq:ch2-projections happen in the model *before* attention, as ordinary matrix
multiplications. The kernels in this book receive $bold(q)$, $bold(k)$ and $bold(v)$ already computed. So from
here on, queries, keys and values are simply our inputs.

#pitfall[
  The dot-product score $bold(q) dot bold(k)$ is *not* a cosine similarity. It is not divided by the vector
  lengths, so a long key can win against a better-aligned short one. That is by design: the model controls
  the lengths through $W_Q$ and $W_K$. When you compute scores by hand, do not normalize the vectors.
]

== A worked example by hand <sec:ch2-worked>

Take $L = 3$ tokens and $D = 2$, so every vector has two components and we can draw them
(@fig:ch2-lookup-geometry). The keys and values of the three tokens, and one query, are

$ & "keys:" quad && bold(k)_1 = (1, 0), quad && bold(k)_2 = (0, 1), quad && bold(k)_3 = (-1, 0), \
  & "values:" quad && bold(v)_1 = (10, 0), quad && bold(v)_2 = (0, 10), quad && bold(v)_3 = (10, 10), \
  & "query:" quad && bold(q) = (2, 1). $

#figure(
  cetz.canvas(length: 1.05cm, {
    import cetz.draw: *
    let ink = rgb("#52514e")
    let hl = rgb("#2a78d6")
    let wr = rgb("#c4561f")
    // axes
    line((-1.8, 0), (2.8, 0), stroke: 0.4pt + rule-c, mark: (end: ">"))
    line((0, -0.6), (0, 1.8), stroke: 0.4pt + rule-c, mark: (end: ">"))
    // grid ticks
    for x in (-1, 1, 2) {
      line((x, -0.06), (x, 0.06), stroke: 0.4pt + ink)
      content((x, -0.3), text(size: 7pt, fill: ink, str(x)))
    }
    line((-0.06, 1), (0.06, 1), stroke: 0.4pt + ink)
    content((-0.25, 1), text(size: 7pt, fill: ink, "1"))
    // keys
    let arr(c) = (mark: (end: ">"), stroke: 1pt + c)
    line((0, 0), (1, 0), ..arr(ink))
    content((1.0, 0.28), text(size: 8pt, fill: ink)[$bold(k)_1$])
    line((0, 0), (0, 1), ..arr(ink))
    content((0.3, 1.15), text(size: 8pt, fill: ink)[$bold(k)_2$])
    line((0, 0), (-1, 0), ..arr(ink))
    content((-1.0, 0.28), text(size: 8pt, fill: ink)[$bold(k)_3$])
    // query
    line((0, 0), (2, 1), ..arr(hl))
    content((2.25, 1.2), text(size: 8pt, fill: hl)[$bold(q)$])
    // score annotations
    content((5.3, 1.3), anchor: "west", text(size: 8pt)[$bold(q) dot bold(k)_1 = 2 dot 1 + 1 dot 0 = 2$])
    content((5.3, 0.75), anchor: "west", text(size: 8pt)[$bold(q) dot bold(k)_2 = 2 dot 0 + 1 dot 1 = 1$])
    content((5.3, 0.2), anchor: "west", text(size: 8pt)[$bold(q) dot bold(k)_3 = 2 dot (-1) + 1 dot 0 = -2$])
    content((5.3, -0.45), anchor: "west", text(size: 7.5pt, fill: ink)[$bold(q)$ points mostly along $bold(k)_1$,
      partly along $bold(k)_2$,])
    content((5.3, -0.85), anchor: "west", text(size: 7.5pt, fill: ink)[and away from $bold(k)_3$.])
  }),
  caption: [The query and keys of the worked example, drawn in the plane ($D = 2$). The scores are the dot
  products on the right: large when the query points the same way as a key, negative when it points away.],
) <fig:ch2-lookup-geometry>

*Step 1: scores.* $s_1 = bold(q) dot bold(k)_1 = 2$, $s_2 = bold(q) dot bold(k)_2 = 1$,
$s_3 = bold(q) dot bold(k)_3 = -2$, as computed in @fig:ch2-lookup-geometry.

*Step 2: softmax.* Following Section 1.12, subtract the maximum $m = 2$ first, giving the shifted scores
$(0, -1, -4)$, then exponentiate:

$ e^0 = 1, quad e^(-1) approx 0.36788, quad e^(-4) approx 0.01832, quad "sum" approx 1.38620. $

Dividing each term by the sum gives the attention weights

$ (p_1, p_2, p_3) approx (1 / 1.38620, thin 0.36788 / 1.38620, thin 0.01832 / 1.38620)
  approx (0.7214, thin 0.2654, thin 0.0132). $

Check: $0.7214 + 0.2654 + 0.0132 = 1.0000$. Token 1, whose key best matches the query, gets almost three
quarters of the weight; token 3, whose key points the other way, gets about one percent.

*Step 3: weighted sum of values.*

$ bold(o) & = 0.7214 dot (10, 0) + 0.2654 dot (0, 10) + 0.0132 dot (10, 10) \
  & = (7.214 + 0.132, thin 2.654 + 0.132) = (7.346, thin 2.786). $

The output is mostly $bold(v)_1 = (10, 0)$, pulled a little towards $bold(v)_2$, with a trace of
$bold(v)_3$. A hard lookup with the best-matching key would have returned exactly $(10, 0)$; the soft lookup
returns a blend. (We checked all of these numbers in float64 with NumPy; to four decimal places they agree.)

#check[
  Keep the keys and values above but use the query $bold(q) = (0, 2)$. Compute the three scores, the weights
  and the output. Which token dominates, and why do tokens 1 and 3 receive exactly the same weight? (Answer:
  scores $(0, 2, 0)$; shifted $(-2, 0, -2)$; weights $approx (0.1065, 0.7870, 0.1065)$; output
  $approx (2.130, 8.935)$. Tokens 1 and 3 tie because $bold(q)$ is perpendicular to both keys.)
]

= Scaled dot-product attention, precisely <sec:ch2-sdpa>

@eq:ch2-soft-lookup is almost what real models compute. Two things are missing: a *scale factor* applied to
the scores, and a compact matrix notation that handles many queries at once. We add the notation first, then
the scale, and then explain where the particular scale comes from.

== Matrix form

Stack the $L_k$ keys as the rows of a matrix $K$ and the values as the rows of a matrix $V$, and stack $L_q$
queries as the rows of a matrix $Q$. (We write $L_q$ and $L_k$ because the number of queries and the number of
keys need not be equal; in decode, $L_q = 1$.) Then all the scores at once are the entries of one matrix
product: entry $(i, j)$ of $Q K^top$ is the dot product of row $i$ of $Q$ with row $j$ of $K$, which is
$bold(q)_i dot bold(k)_j$. *Scaled dot-product attention* is

$ "Attention"(Q, K, V) = "softmax"((Q K^top) / sqrt(D)) V, $ <eq:ch2-sdpa>

where the softmax is applied to each *row* separately, exactly as our Chapter 1 kernels did. It is three
steps, and it is worth knowing the shape of every intermediate by heart:

#figure(
  table(
    columns: (auto, auto, auto, 1fr),
    align: (left, left, left, left),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt + rule-c) } else { none },
    inset: (x: 6pt, y: 4pt),
    table.header([*Step*], [*Formula*], [*Shape*], [*Meaning*]),
    [inputs], [$Q$; $K$, $V$], [$L_q times D$; $L_k times D$], [one row per query; one row per key/value],
    [1. scores], [$S = Q K^top \/ sqrt(D)$], [$L_q times L_k$], [$S_(i j)$: how well query $i$ matches key $j$],
    [2. weights], [$P = "softmax"_"row"(S)$], [$L_q times L_k$], [each row positive, sums to 1],
    [3. output], [$O = P V$], [$L_q times D$], [row $i$: weighted average of value rows],
  ),
  caption: [The three steps of scaled dot-product attention for one head, and the shape of each result.
  Row $i$ of the output depends only on row $i$ of $Q$, so the queries are independent of one another.],
) <tab:ch2-sdpa-steps>

Notice what the table says about cost. Step 1 is a matrix product with $L_q L_k$ outputs, each a dot product of
length $D$; step 3 is another with $L_q D$ outputs, each a sum of $L_k$ products. Counting a multiply and an
add as two floating-point operations, each step costs $2 L_q L_k D$ FLOP, so about $4 L_q L_k D$ in total
(the softmax adds only a few operations per score). For decode, with $L_q = 1$, this is tiny compared with the
amount of data read, which is the theme of @sec:ch2-memory-bound.

*The worked example in matrix form.* With the scale, the example of @sec:ch2-worked becomes
($D = 2$, so $sqrt(D) approx 1.41421$):

$ Q = mat(2, 1), quad quad K = mat(1, 0; 0, 1; -1, 0), quad quad V = mat(10, 0; 0, 10; 10, 10), $

$ S = (Q K^top) / sqrt(2) = mat(2, 1, -2) / sqrt(2) approx mat(1.41421, 0.70711, -1.41421). $

Subtracting the maximum gives $(0, -0.70711, -2.82843)$; the exponentials are $(1, 0.49307, 0.05911)$ with sum
$1.55217$; so

$ P & approx mat(0.6443, 0.3177, 0.0381), \
  O & = P V approx (6.443 + 0.381, thin 3.177 + 0.381) = mat(6.824, 3.558). $

(Computed exactly in float64, $O = (6.8234, 3.5574)$; the last digit above differs only because we rounded
$P$ first.) Compare with the unscaled result: the weights $(0.7214, 0.2654, 0.0132)$ have become
$(0.6443, 0.3177, 0.0381)$. Dividing the scores by $sqrt(2)$ shrank the gaps between them, and smaller gaps
mean a *flatter* softmax. That is the whole effect of the scale: it controls how peaked the weights are.

Adding a second query row costs nothing new: with $Q = mat(2, 1; 0, 2)$, the second row of $S$ is
$(0, 2, 0) \/ sqrt(2)$, its weights are $approx (0.1636, 0.6728, 0.1636)$, and the second row of $O$ is
$approx (3.272, 8.364)$. The first row is unchanged, as @tab:ch2-sdpa-steps promised.

== Why divide by $sqrt(D)$? <sec:ch2-scale>

Why that particular number? The argument, which is how the original transformer paper (Vaswani et al.,
2017; see Further reading) motivates the scale, is about how large the scores typically are, and it needs two
facts from probability. For random variables $X$ and $Y$ with means $bb(E)[X]$, $bb(E)[Y]$, and the
*variance* $"Var"(X) = bb(E)[X^2] - bb(E)[X]^2$ (the average squared distance from the mean; its square root
is the *standard deviation*, the typical size of a deviation):

+ If $X$ and $Y$ are *independent*, then $bb(E)[X Y] = bb(E)[X] bb(E)[Y]$.
+ If $X_1, dots, X_D$ are independent, then $"Var"(X_1 + dots + X_D) = "Var"(X_1) + dots + "Var"(X_D)$.
  Also, $"Var"(c X) = c^2 "Var"(X)$ for a constant $c$.

*The model.* Suppose the components $q_1, dots, q_D$ of a query and $k_1, dots, k_D$ of a key are $2D$
independent random variables, each with mean 0 and variance 1. (Real queries and keys do not obey this
exactly. The point is to see how the size of a score depends on $D$ when nothing special is going on.)

*Step 1: one term.* Let $X_i = q_i k_i$. By fact 1, $bb(E)[X_i] = bb(E)[q_i] bb(E)[k_i] = 0 dot 0 = 0$.
Its variance is

$ "Var"(X_i) = bb(E)[q_i^2 k_i^2] - bb(E)[X_i]^2 = bb(E)[q_i^2] thin bb(E)[k_i^2] - 0 = 1 dot 1 = 1. $

The middle step uses fact 1 again ($q_i^2$ and $k_i^2$ are independent because $q_i$ and $k_i$ are), and the
last uses $bb(E)[q_i^2] = "Var"(q_i) + bb(E)[q_i]^2 = 1 + 0 = 1$, and the same for $k_i$.

*Step 2: the sum.* The score is $bold(q) dot bold(k) = X_1 + dots + X_D$. The terms are independent of one
another, because $X_i$ depends only on $q_i$ and $k_i$, and different terms use disjoint sets of independent
variables. So by fact 2,

$ bb(E)[bold(q) dot bold(k)] = 0, quad quad "Var"(bold(q) dot bold(k)) = sum_(i=1)^D "Var"(X_i) = D. $
<eq:ch2-var-D>

The standard deviation of a raw score is therefore $sqrt(D)$: *scores grow like the square root of the head
dimension*.

*Step 3: the fix.* By the scaling rule in fact 2,

$ "Var"((bold(q) dot bold(k)) / sqrt(D)) = (1 / sqrt(D))^2 dot D = 1. $

Dividing by $sqrt(D)$ makes the typical score size the same, about 1, whatever the head dimension. That is
the sole purpose of the factor in @eq:ch2-sdpa.

*What goes wrong without it.* Softmax depends only on the *differences* between scores (shift invariance,
Section 1.12.3), and the ratio of two weights is $p_i \/ p_j = e^(s_i - s_j)$. Take $D = 128$, the head
dimension of two of our benchmark shapes, so the raw-score standard deviation is $sqrt(128) approx 11.31$.
Two keys whose raw scores differ by just one standard deviation then receive weights in the ratio
$e^(11.31) approx 8.2 times 10^4$; after scaling, the same two keys differ by 1 and their weights are in the
ratio $e^1 approx 2.7$. Unscaled, a gap that is entirely typical turns the softmax into an almost hard
maximum: nearly all the weight lands on one key, and the outputs of the softmax change hardly at all when
the scores change a little. We say the softmax *saturates*. For training this is harmful, because a function
that barely responds to its inputs gives the learning procedure almost no signal about how to improve them.
The scale keeps the softmax in its responsive range whatever $D$ is, so that a model's designers can change
the head dimension without retuning everything else.

#pitfall[
  Saturation is *not* the same as overflow, and the scale is *not* what prevents overflow. Our kernels
  subtract the row maximum before exponentiating (Section 1.12.3), so even huge scores cannot overflow. The
  scale is part of the *definition* of the function: leave it out, or apply it twice, and the kernel
  computes a different (and wrong) answer, with no NaN to warn you. In this repository the default is always
  $1 \/ sqrt(D)$: both the NumPy reference (`reference.py`, lines 70–71) and the naive kernel's wrapper
  (`ops/attention.py`, lines 44–45) set `scale = 1.0 / sqrt(D)` when the caller passes `None`, and the
  benchmark passes `scale=1 / math.sqrt(D)` to MLX's SDPA explicitly. For our head dimensions the scale is
  $1 \/ sqrt(64) = 0.125$ and $1 \/ sqrt(128) approx 0.08839$.
]

#check[
  (a) Under the model above, what is the standard deviation of a raw score when $D = 64$? (b) Two keys get raw
  scores that differ by one standard deviation. What is the ratio of their attention weights without and with
  the scale? (Answer: (a) $sqrt(64) = 8$. (b) $e^8 approx 2981$ unscaled; $e^1 approx 2.7$ scaled.)
]

= Many heads: MHA, GQA, MQA <sec:ch2-heads>

== Why more than one head

One attention computation produces, for each query, a single weighted average, and that average reflects a
single notion of similarity, the one built into $W_Q$ and $W_K$. A token may need several kinds of information
at once from different places in the text. Transformers therefore run several attention computations side by
side in each layer, each with its own projection matrices, and each called a *head*. Head $h$ has its own
$W_Q^((h))$, $W_K^((h))$, $W_V^((h))$, produces its own queries, keys and values of length $D$ (this is why
$D$ is called the *head dimension*), and computes @eq:ch2-sdpa independently of every other head. The
$H$ head outputs of a token, each of length $D$, are then laid end to end into one vector of length $H D$ and
multiplied by one more learned matrix, the *output projection* $W_O$, to bring the result back to width
$d_"model"$. Like the input projections, that last product is an ordinary matrix multiplication outside our
kernels.

This is *multi-head attention* (MHA). For the kernels, the important consequence is simple: *the heads are
independent*. A layer with $H$ heads is $H$ separate instances of @eq:ch2-sdpa, which is good news for a GPU,
since independent problems can run in parallel. And since a kernel usually processes several sequences
(several users' texts, say) at once, there is one more independent dimension, the *batch* $B$: the number of
sequences. In this book's benchmarks $B = 1$, a single user.

== Sharing keys and values between heads

In MHA every head has its own keys and values, so the KV cache stores $H$ key vectors and $H$ value vectors per
token per layer. @sec:ch2-memory-bound will show that reading this cache is what decode time is made of. That suggests an
idea: let several query heads *share* one set of keys and values. Each query head keeps its own $W_Q^((h))$
and therefore its own queries, so it can still look for its own kind of information, but the cache shrinks.

- *Grouped-query attention* (GQA) uses $H_q$ query heads and a smaller number $H_"kv"$ of *KV heads* (each one
  a key head together with a value head). $H_q$ must be a multiple of $H_"kv"$, and the query heads are split
  into $H_"kv"$ *groups* of $G = H_q \/ H_"kv"$ consecutive heads; every head in group $g$ uses KV head $g$.
  $G$ is called the *group size*.
- *Multi-head attention* is the special case $H_"kv" = H_q$ ($G = 1$): every query head has its own KV head.
- *Multi-query attention* (MQA) is the other extreme, $H_"kv" = 1$ ($G = H_q$): all query heads share a single
  KV head.

#figure(
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let ink = rgb("#52514e")
    let hl = rgb("#2a78d6")
    let fills = (rgb("#e8f1fb"), rgb("#fcefe8"), rgb("#e7f5ee"), rgb("#f3f2ee"),
                 rgb("#fbf3d5"), rgb("#efe8fb"), rgb("#e3f4f6"), rgb("#fbe6ee"))
    let pitch = 1.45
    let bw = 1.15
    let bh = 0.5
    let panel(y0, title, nkv) = {
      let g = int(8 / nkv)
      content((-0.35, y0 + 1.05), anchor: "east", box(width: 2.6cm, align(right, text(size: 7.5pt, title))))
      for h in range(8) {
        let x = h * pitch
        let kv = int(h / g)
        rect((x, y0 + 0.8), (x + bw, y0 + 0.8 + bh), fill: fills.at(kv), stroke: 0.5pt + ink, radius: 0.05)
        content((x + bw / 2, y0 + 0.8 + bh / 2), text(size: 7pt)[$q_#h$])
      }
      for j in range(nkv) {
        let first = j * g
        let last = (j + 1) * g - 1
        let cx = ((first * pitch) + (last * pitch + bw)) / 2
        let w = if g == 1 { bw } else { calc.min(1.9, (last - first) * pitch + bw) }
        rect((cx - w / 2, y0 - 0.55), (cx + w / 2, y0 - 0.55 + bh), fill: fills.at(j),
          stroke: 0.8pt + ink, radius: 0.05)
        content((cx, y0 - 0.55 + bh / 2), text(size: 7pt)[KV #j])
        for h in range(first, last + 1) {
          line((h * pitch + bw / 2, y0 + 0.8), (cx, y0 - 0.05), stroke: 0.5pt + ink)
        }
      }
    }
    panel(5.0, [*MHA*\ $H_q = H_"kv" = 8$\ $G = 1$], 8)
    panel(2.5, [*GQA*\ $H_q = 8, H_"kv" = 2$\ $G = 4$], 2)
    panel(0.0, [*MQA*\ $H_q = 8, H_"kv" = 1$\ $G = 8$], 1)
    content((7 * pitch + bw + 0.3, 5.0 + 1.05), anchor: "west", text(size: 7pt, fill: ink)[query heads])
    content((7 * pitch + bw + 0.3, 5.0 - 0.3), anchor: "west", text(size: 7pt, fill: ink)[KV heads])
  }),
  caption: [Which KV head each of 8 query heads reads. Each KV head has its own colour, shared by the query heads that read it. In the middle panel (GQA with
  $H_q = 8$, $H_"kv" = 2$), query heads 0–3 share KV head 0 and heads 4–7 share KV head 1, as given by
  $h_"kv" = floor(h \/ 4)$. MHA and MQA are the two extremes of the same rule. The KV cache stores only the
  bottom row of each panel, so GQA's cache is a quarter of MHA's, and MQA's an eighth.],
) <fig:ch2-heads>

== The index map

Which KV head does query head $h$ read? Heads are numbered from 0, groups are runs of $G$ consecutive heads,
and so

$ h_"kv" = floor(h / G) = floor(h / (H_q \/ H_"kv")), quad quad h = 0, 1, dots, H_q - 1. $ <eq:ch2-kvh>

For the middle panel of @fig:ch2-heads, $G = 8 \/ 2 = 4$: query head 5 reads KV head $floor(5 \/ 4) = 1$, and
query head 3 reads KV head $floor(3 \/ 4) = 0$. With integer division this is `h // G` in Python and `h / G`
on unsigned integers in Metal. The repository states this convention once, at the top of the attention part
of the reference implementation:

#code-listing("src/metal_attention/reference.py", lines: "45–53")[#numbered(45)[
````python
# --------------------------------------------------------------------------
# Attention (Milestone 2)
#
# Shapes follow MLX / mlx-lm conventions:
#   q: (B, Hq,  Lq, D)     k, v: (B, Hkv, Lk, D)     out: (B, Hq, Lq, D)
# Grouped-query attention (GQA): Hq is a multiple of Hkv; query head h reads
# KV head h // (Hq // Hkv). Hkv == Hq is ordinary multi-head attention (MHA),
# Hkv == 1 is multi-query attention (MQA).
# --------------------------------------------------------------------------
````
]] <lst:ch2-ref-conventions>

Line 49 fixes the *layout* of the four-dimensional arrays (in NumPy and MLX terms, their shapes, outermost
dimension first): a batch of $B$ sequences, then heads, then positions, then the $D$ components of one
vector. So `q[b, h]` is the $L_q times D$ matrix $Q$ of @eq:ch2-sdpa for sequence $b$ and head $h$, and
`k[b, h_kv]` and `v[b, h_kv]` are its $K$ and $V$. Note that the query and output arrays have $H_q$ heads
while the key and value arrays have only $H_"kv"$: sharing is not done by storing copies, but by *indexing*
with @eq:ch2-kvh. @sec:ch2-reference walks through the reference function itself, and @sec:dn-kernel shows the same
formula in the kernel (`uint kvh = h / uint(GROUP);`, where the template constant `GROUP` is $G$).

#pitfall[
  It is tempting to write `h % Hkv` instead of `h // G`. Both produce a number between 0 and $H_"kv" - 1$,
  and both give every KV head the same number of query heads, so a quick test with random data and a
  hand-rolled reference may even agree with itself. But they are different maps: with $H_q = 8$ and
  $H_"kv" = 2$, `h % 2` sends heads 0, 2, 4, 6 to KV head 0, whereas the convention used by MLX and by our
  reference sends heads 0, 1, 2, 3 there. A kernel with the wrong map computes a perfectly plausible-looking,
  wrong answer for every model with $1 < H_"kv" < H_q$. This is one reason the reference itself is tested
  against MLX's own SDPA on a GQA shape with 8 query heads and 2 KV heads (@sec:ch2-ref-tests).
]

== Our benchmark shapes

Every decode benchmark in this book uses the three head shapes defined in `bench/attention_shapes.py`
(@lst:ch2-shapes). The repository names each shape after the open model whose attention heads it is meant to
match; its docstring notes that the shapes are to be checked against the models' published configuration files
when we integrate a real model in M7. For this chapter, what matters is that they are realistic and
different from one another.

#code-listing("bench/attention_shapes.py", lines: "8–14")[#numbered(8)[
````python
SHAPES = {
    # name: (Hq, Hkv, D)
    "llama3.2-1b": (32, 8, 64),
    "qwen2.5-1.5b": (12, 2, 128),
    "llama3-8b": (32, 8, 128),
}
CONTEXT_LENGTHS = [128, 512, 1024, 2048, 4096, 8192, 16384, 32768]
````
]] <lst:ch2-shapes>

@tab:ch2-shapes collects the quantities we derive from them. All three use GQA. The column $H_"kv" D$ is the
number of key components (and, separately, of value components) stored per token per layer; it is what the
KV cache is made of, and we turn it into bytes in @sec:ch2-kv-cache.

#figure(
  table(
    columns: 8,
    align: (left, right, right, right, right, right, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt + rule-c) } else { none },
    inset: (x: 6pt, y: 4pt),
    table.header([*Shape*], [$H_q$], [$H_"kv"$], [$D$], [$G = H_q \/ H_"kv"$], [$H_q D$], [$H_"kv" D$],
      [$1 \/ sqrt(D)$]),
    [`llama3.2-1b`], [32], [8], [64], [4], [2048], [512], [0.125],
    [`qwen2.5-1.5b`], [12], [2], [128], [6], [1536], [256], [0.08839],
    [`llama3-8b`], [32], [8], [128], [4], [4096], [1024], [0.08839],
  ),
  caption: [The three attention shapes used in every decode benchmark (`bench/attention_shapes.py`), with
  derived quantities. $H_q D$ is the length of one token's queries across all heads; $H_"kv" D$ the length of
  its keys (equally, of its values) across all KV heads. Batch $B = 1$; context lengths $L$ from 128 to
  32768 (@lst:ch2-shapes, line 14).],
) <tab:ch2-shapes>

Two things stand out. First, `llama3.2-1b` and `llama3-8b` have the same head counts and differ only in $D$, so
comparing them isolates the effect of the head dimension. Second, `qwen2.5-1.5b` shares each KV head among 6
query heads, the largest group in the table, and has the fewest KV heads; in @sec:ch2-memory-bound we will see that the
group size $G$ is exactly the arithmetic intensity of decode attention in float16, so this is the shape with
the most arithmetic per byte.

#check[
  (a) For `qwen2.5-1.5b`, which KV head does query head 7 read? Which query heads share KV head 0?
  (b) If a model with $H_q = 32$ switched from MHA to the GQA shape of `llama3-8b`, by what factor would its
  KV cache shrink? (Answer: (a) $G = 6$, so $floor(7 \/ 6) = 1$; KV head 0 serves query heads 0–5.
  (b) From 32 KV heads to 8: a factor of 4.)
]

#key-idea[
  Attention for a whole layer is $B dot H_q$ independent instances of @eq:ch2-sdpa, one per (sequence, query
  head) pair. GQA and MQA do not change the arithmetic of any instance; they change *which stored keys and
  values each instance reads*, so that $G$ query heads read the same KV head. Fewer KV heads means a smaller
  cache, and, as the rest of this chapter shows, a smaller cache means faster decode.
]
