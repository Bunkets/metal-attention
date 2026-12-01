// part3.typ — Chapter 5, third part: accuracy on a real model (perplexity, fake-quantization isolation, outlier
// channels, why keys differ from values, the k8v4 format), speed (bug #21 analysis, AC re-run and A/B ratios), memory,
// bugs & lessons, summary, exercises, glossary, further reading, and the appendix with full solutions.
// Numbers: results/kv_quant_quality.json (real model), results/decode_quant.json (speed, memory, synthetic
// accuracy; AC re-run of 2026-12-01), results/ab_summary.json (int8_vs_fp16, k8v4_vs_fp16 at L32768),
// results/bandwidth.json summary.peak_read_gbps (83.6 GB/s, recall only), results/e2e.json (bug #22 only,
// labelled; AC re-run of 2026-12-01), results/battery-2026-11-26/comparison.json (e2e summary, bug #22 only;
// battery e2e.json for the three battery tokens/s), or arithmetic on those numbers shown in the text.
// Listings: `git show 8b8b894:<path>`, line ranges stated in each caption.
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
// Keep the unit "GB/s" on one line.
#show "GB/s": it => box(it)

// Keep short callouts on one page (a callout split after its title reads badly).
#let key-idea(body) = block(breakable: false, width: 100%, _key-idea(body))
#let pitfall(body) = block(breakable: false, width: 100%, _pitfall(body))
#let check(body) = block(breakable: false, width: 100%, _check(body))
// Shaded box for the short, unnumbered code of the solutions (same look as a listing, no caption).
#let _solcode(body) = block(width: 100%, fill: rgb("#f7f7f5"), stroke: 0.5pt + rgb("#d4d3ce"), inset: 8pt,
  radius: 2pt, { set text(size: 7.6pt); body })

// A bug story: symptom → diagnosis → fix → lesson.
#let bug(title, symptom, diagnosis, fix, lesson) = block(
  width: 100%,
  breakable: true,
  above: 1.1em,
  below: 0.9em,
  [
    #set par(justify: true)
    #text(font: sans-font, weight: "bold", size: 9.5pt)[#title]
    #v(-2pt)
    *Symptom.* #symptom

    *Diagnosis.* #diagnosis

    *Fix.* #fix

    *Lesson.* #lesson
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

= Accuracy on a real model <sec:q3-real>

The synthetic experiment of #_sec("Accuracy on synthetic data") told us how far the attention *output* moves when
the cache is quantized. It cannot tell us whether that movement matters. A language model is a long chain of
layers, each feeding on the previous one's output, and an error of 0.01 in one attention output may vanish or may
snowball. The only way to know is to run a real model with a quantized cache and measure what it predicts. This
section does that, finds a disaster, takes the disaster apart, and ends with a format that works.

== The experiment <sec:q3-setup>

*The model.* `mlx-community/Qwen2.5-1.5B-Instruct-4bit`, the same Qwen2.5-1.5B shape we have used since Chapter 2
($H_q = 12$ query heads, $H_"kv" = 2$ KV heads, $D = 128$). The statistics below list 28 layers. As the name says,
its *weights* are already stored in 4 bits; that is the model we start from, and everything below measures what
quantizing the *KV cache* adds on top of it.

*The text.* The first 1024 tokens of this repository's `PROJECT_SPEC.md` — fixed, so every run sees the same input.
It is a technical document in Markdown, not ordinary prose, so the absolute perplexity values below are not
comparable to numbers published for standard benchmarks; only the *differences* between our variants matter.

*Teacher forcing.* The model first processes the first 64 tokens in one go (the prefill), then the remaining tokens
one at a time, as in real decoding — with one difference. A real generator feeds back the token *it* chose; we feed
back the token that is *actually in the text*, whatever the model predicted. This is called *teacher forcing*. It
guarantees that every cache variant sees identical inputs at every position, so we can compare their predictions
position by position. (If each variant fed back its own choices, one early disagreement would send the two runs
down different texts, and every later comparison would be meaningless.)

At each step the model outputs one *logit* per vocabulary entry: a real number whose softmax is the predicted
probability of that token being next. @lst:q3-run shows the loop and how the logits become a score.

#block(breakable: false)[#code-listing("bench/kv_quant_quality.py", lines: "65–76")[
#numbered(65)[#show raw.where(block: true): set text(size: 7pt)
```python
    def run(cache):
        out = [model(x[:, :PREFILL], cache=cache)[:, -1, :]]
        for t in range(PREFILL, len(ids) - 1):
            out.append(model(x[:, t:t + 1], cache=cache)[:, -1, :])
            if t % 64 == 0:
                mx.eval(out)
        lg = mx.concatenate(out).astype(mx.float32)
        mx.eval(lg)
        return lg

    def nll(lg):
        return mx.mean(mx.logsumexp(lg, -1) - mx.take_along_axis(lg, tgt[:, None], -1)[:, 0]).item()
```]] <lst:q3-run>]

Line 66 is the prefill: it keeps only the logits of the *last* prefill position, the prediction of token 64.
Lines 67–68 feed tokens 64, 65, …, 1022 one at a time, each producing the prediction of the following token. That
is $1 + 959 = 960$ predictions, compared against the targets `tgt` $=$ tokens 64…1023. (Line 69 forces MLX to
evaluate every 64 steps, so its lazy graph does not grow without bound.)

*Perplexity.* Line 76 computes, for each position $t$, $log sum_j e^(ell_(t,j)) - ell_(t, y_t)$, where
$ell_(t,j)$ are the logits and $y_t$ is the correct next token. That expression is exactly
$-log p_t (y_t)$, the *negative log-likelihood* (NLL) of the correct token under the model's softmax:
$
  -log p_t (y_t) = -log (e^(ell_(t, y_t)) / (sum_j e^(ell_(t,j)))) = log sum_j e^(ell_(t,j)) - ell_(t, y_t).
$ <eq:q3-nll>
The mean NLL over the $N = 960$ positions is the model's average surprise, measured in *nats* per token (the unit you get when the logarithm is the natural log, $ln$; with
$log_2$ the unit would be bits). *Perplexity* is its
exponential:
$
  "PPL" = exp(1/N sum_(t=1)^N -log p_t (y_t)) = (product_(t=1)^N p_t (y_t))^(-1 \/ N).
$ <eq:q3-ppl>
The second form gives the intuition: perplexity is the reciprocal of the *geometric mean* probability the model gave
to the right answers. A perplexity of 22.59 means "on geometric average, the correct token got probability
$1 \/ 22.59 approx 0.044$" — as if the model were choosing uniformly among about 23 equally likely candidates. Lower
is better; a perfect model scores 1.

#check[
  A model assigns probabilities 0.5, 0.25 and 0.125 to the correct tokens at three positions. What is its
  perplexity? _(Answer: the geometric mean is $(2^(-1) dot 2^(-2) dot 2^(-3))^(1\/3) = 2^(-2)$, so the perplexity is
  4.)_
]

Two more measures compare each variant with the unmodified ("stock") run position by position:
*top-1 agreement*, the fraction of the 960 positions where both runs put the highest logit on the same token, and the
maximum and mean absolute *logit difference*. The variants are:

- `stock` — mlx-lm's own fp16 cache and attention: the reference.
- `ours_fp16` — our decode kernels on an fp16 cache (Chapter 7 describes how they are plugged into mlx-lm).
- `ours_int8_g32`, `ours_int8_g128`, `ours_int4_g32`, `ours_int4_g128`, `ours_k8v4_g32` — our quantized cache
  and the fused-dequantization kernel of #_sec("Fusing dequantization"). The suffix gives the bits and the group
  size; `k8v4` stores keys in 8 bits and values in 4 (more on it in @sec:q3-k8v4).
- `fake_*` variants, explained in @sec:q3-fake.

This experiment measures accuracy only; no time is taken, so the power source (the run, of 2026-11-25, was on battery)
does not affect any number in this section. The JSON's metadata records the working tree as
`1808ef2-dirty`; that code was committed as `7c1c62d`. Between `7c1c62d` and `8b8b894`, the commit this chapter
quotes, git shows that the only change to the quantized kernel is *how* codes are loaded (one vector load instead
of several byte loads; @sec:q3-speed). The loaded codes and the arithmetic on them are the same.

== Results: int8 is fine, int4 collapses <sec:q3-results>

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.header([Variant], [Perplexity], [vs stock], [Top-1 agree], [max $|Delta "logit"|$], [mean $|Delta "logit"|$]),
    [`stock`], [22.59], [—], [960/960], [0], [0],
    [`ours_fp16`], [22.60], [+0.01%], [956/960], [0.066], [0.005],
    [`ours_int8_g32`], [22.72], [+0.55%], [932/960], [5.12], [0.053],
    [`ours_int8_g128`], [22.97], [+1.65%], [911/960], [9.65], [0.108],
    [`ours_k8v4_g32`], [22.77], [+0.77%], [905/960], [4.75], [0.119],
    [`ours_int4_g32`], [3280.48], [×145], [45/960], [25.74], [2.276],
    [`ours_int4_g128`], [53641.10], [×2374], [12/960], [37.99], [2.721],
    [`fake_k_int4_g32`], [3653.65], [×162], [38/960], [25.76], [2.330],
    [`fake_v_int4_g32`], [22.74], [+0.65%], [906/960], [1.87], [0.108],
    [`fake_kv_int4_g32`], [3305.47], [×146], [40/960], [26.09], [2.294],
    [`fake_k_int8_g32`], [22.76], [+0.75%], [926/960], [5.55], [0.058],
  ),
  caption: [Qwen2.5-1.5B-Instruct-4bit, teacher-forced on 1024 tokens (960 scored predictions). "vs stock" is
  the relative change of perplexity (a factor for the collapsed variants). Top-1 agreement is stored as a
  fraction; times 960 it gives the whole counts shown. Logit differences are against `stock`, maximum and mean
  over all positions and vocabulary entries. From `results/kv_quant_quality.json`.],
) <tbl:q3-quality>

#figure(
  placement: auto,
  image("../../results/plots/m5_quant_quality.svg", width: 92%),
  caption: [The perplexities of @tbl:q3-quality on a log scale; the dotted line is the stock cache (22.59).
  Green: within 2% of stock. Red: collapsed. Generated by `bench/plot_m5.py` from
  `results/kv_quant_quality.json`.],
) <fig:q3-quality>

@tbl:q3-quality and @fig:q3-quality tell a two-part story.

*Our fp16 path is faithful.* `ours_fp16` differs from stock by 0.003 in perplexity and agrees on 956 of 960 top-1
choices. The tiny logit differences (at most 0.066) come from a different order of floating-point additions in
our kernel and MLX's: floating-point addition is not associative (Chapters 1 and 3), so two correct
implementations rarely agree to the last bit. Since no logit moved by more than 0.066, each of the 4 disagreements must be a position where the
top two candidates were within about $2 dot 0.066 approx 0.13$ of each other, essentially a tie; the file does not
record which positions these were. This row is our *noise floor*: differences of this size say nothing about quantization.

*int8 costs about half a percent; int4 destroys the model.* With 8-bit codes and groups of 32, perplexity rises by
0.55% and the top choice changes at 28 of 960 positions. Groups of 128 cost three times as much (+1.65%) — a first
hint that group size matters (we will see why). With 4-bit codes, perplexity jumps from 22.59 to 3280.48: the
geometric-mean probability of the correct token drops by a factor of $3280.48 \/ 22.59 approx 145$, and the model
agrees with stock on only 45 of 960 positions. In terms of @eq:q3-ppl, the mean NLL rose from
$ln 22.59 approx 3.12$ to $ln 3280.48 approx 8.10$ nats per token. The model is producing near-garbage.

This is the bug logged as \#20 in `PROGRESS.md` (@sec:q3-bugs). Before we can fix it, we must find out *where* the
damage comes from.

== Isolating the damage: fake quantization <sec:q3-fake>

There are three suspects. (1) Our fused kernel could be wrong in the int4 path — a nibble swapped, a scale read
from the wrong group. (2) Quantizing the *keys* to 4 bits could be harmful. (3) Quantizing the *values* could be. A
good experiment separates them, one variable at a time.

Suspect 1 is tested by taking our kernel out of the picture. It uses the *fake quantization* of
@sec:q2-acc-setup: quantize a tensor and immediately dequantize it, then hand the result — ordinary floating-point numbers, carrying exactly the
rounding error that quantization introduces — to the *unmodified* stock attention. If fake quantization shows the
same collapse, our kernel is innocent: the damage is in the numbers, not in the code that reads them.
@lst:q3-fake is the whole mechanism.

#block(breakable: false)[#code-listing("bench/kv_quant_quality.py", lines: "42–54")[
#numbered(42)[#show raw.where(block: true): set text(size: 7pt)
```python
class FakeQuantKVCache(KVCache):
    """Stores quantize->dequantize(K and/or V) in mlx-lm's normal cache; stock SDPA reads it."""

    def __init__(self, k_bits=None, v_bits=None, group=32):
        super().__init__()
        self.kb, self.vb, self.g = k_bits, v_bits, group

    def update_and_fetch(self, keys, values):
        if self.kb:
            keys = dequantize(quantize(keys, self.kb, self.g), keys.dtype)
        if self.vb:
            values = dequantize(quantize(values, self.vb, self.g), values.dtype)
        return super().update_and_fetch(keys, values)
```]] <lst:q3-fake>]

The class subclasses mlx-lm's `KVCache` and overrides the one method through which new keys and values enter the
cache. Lines 50–53 replace the incoming keys and/or values by their quantize→dequantize round trip, using the same
`quantize` and `dequantize` functions as our real cache (#_sec("The quantized cache")); line 54 stores the result
in the normal fp16 cache, where mlx-lm's stock attention reads it. Because `k_bits` and `v_bits` are independent, the
same class tests suspects 2 and 3 separately.

The three fake rows of @tbl:q3-quality settle the question:

- `fake_kv_int4_g32` (both quantized, stock attention): 3305.47, against 3280.48 for our kernel. The collapse is
  reproduced *without our kernel*. Suspect 1 is cleared. (The two numbers are not identical because the fake path
  rounds the dequantized values back to the model's dtype and uses a different attention implementation; at a
  perplexity in the thousands, a 1% difference is meaningless.)
- `fake_v_int4_g32` (values only): 22.74, +0.65%. Values tolerate 4 bits.
- `fake_k_int4_g32` (keys only): 3653.65. *Keys alone cause the whole collapse.*

#key-idea[
  To find which component causes an error, change one component at a time while everything else stays at the
  trusted reference. Fake quantization keeps the reference attention and changes only the *numbers* in the cache,
  and only for K, or only for V. One experiment cleared the kernel and convicted the keys.
]

The last fake row, `fake_k_int8_g32` (22.76, +0.75%), is a sanity check in the other direction: with 8 bits the
keys are fine. Notice that it is slightly *worse* than `ours_int8_g32` (22.72), which quantizes keys *and*
values. That is not a paradox to explain; it is a reminder of the noise floor. The two paths differ in more than
the quantized tensors (the fake path rounds dequantized keys back to the model's dtype before the stock attention
reads them; our kernel decodes into 32-bit floats in registers), and differences of a few hundredths of a
perplexity point between them should not be read as effects.

== Where the outliers are <sec:q3-outliers>

Why would keys and values, two tensors of the same shape computed by the same kind of projection, react so
differently to 4 bits? Recall from #_sec("Quantization from first principles") that a group's step is
$s = ("max" - "min") \/ (2^b - 1)$: *one* large value in a group stretches the step for every element of the group.
So the question becomes: do keys contain a few very large values?

The benchmark measures this directly (@lst:q3-stats). After the stock run, it takes each layer's cache and,
for each of the $H_"kv" dot D = 2 dot 128 = 256$ channels (channels as in @sec:ch5-groups, here counted per KV
head), computes the channel's largest absolute value.

#block(breakable: false)[#code-listing("bench/kv_quant_quality.py", lines: "107–114")[
#numbered(107)[#show raw.where(block: true): set text(size: 7pt)
```python
    for i, c in enumerate(stock_cache):
        k, v = c.keys[..., : c.offset, :], c.values[..., : c.offset, :]
        for nm, t in (("K", k), ("V", v)):
            ch = mx.max(mx.abs(t.astype(mx.float32)), axis=(0, 2))           # (Hkv, D): per-channel max |x|
            ch = np.asarray(ch).reshape(-1)
            stats.append({"layer": i, "tensor": nm, "max_channel_absmax": float(ch.max()),
                          "median_channel_absmax": float(np.median(ch)),
                          "outlier_ratio": float(ch.max() / np.median(ch))})
```]] <lst:q3-stats>]

The cache tensors have shape $(B, H_"kv", L, D)$. Line 110 takes $|x|$ and the maximum over axes 0 and 2 (batch and
tokens), leaving one number per (head, channel). Line 114 divides the largest of those 256 numbers by their median.
We call this the *outlier ratio*: 1 means every channel reaches the same magnitude; 50 means one channel reaches 50
times the magnitude of a typical one. Recall (@sec:ch5-groups) that an outlier channel is one whose values are
consistently much larger than the others'.

#figure(
  placement: auto,
  image("../../results/plots/m5_channel_outliers.svg", width: 88%),
  caption: [Outlier ratio (max over channels of the channel's max $|x|$, divided by the median over channels) for
  keys and values in each of the 28 layers of Qwen2.5-1.5B, log scale. From the `channel_stats` of
  `results/kv_quant_quality.json`, collected on the stock cache after the 1024-token run.],
) <fig:q3-outliers>

@fig:q3-outliers is the smoking gun. For *values*, the ratio stays between 1.77 and 3.76 in every layer: all
channels have roughly comparable magnitudes. For *keys*, the ratio is at least 2.63 everywhere, has a median of
4.35 over the 28 layers, and spikes to 10.3 (layer 7), 15.3 (layer 15), 24.9 (layer 1) and 71.9 in layer 0, where
the largest key channel reaches $|k| = 321$ while the median channel reaches 4.47.

Now do the arithmetic of quantization by hand on numbers of that size. Take one group of 32 key elements from layer
0 that contains the outlier channel at its maximum, 321, and whose other 31 elements lie in $[-4.47, 4.47]$ (the
median channel's range). This is an illustration built from the measured magnitudes — the statistics record
per-channel maxima, not individual rows — but it shows the mechanism exactly.

*int4* ($2^4 - 1 = 15$ steps): zero $z = -4.47$, step $s = (321 + 4.47) \/ 15 = 325.47 \/ 15 approx 21.70$. An
ordinary element $x in [-4.47, 4.47]$ gets the code
$
  c = "round"((x - z) / s) = "round"((x + 4.47) / 21.70), quad (x + 4.47) / 21.70 in [0, 0.41],
$
so *every* ordinary element gets code 0 and decodes to $z = -4.47$. The 31 ordinary channels of the group carry no
information at all after quantization; an element that was $+4.47$ comes back as $-4.47$, an error of 8.94. The
error bound of #_sec("Quantization from first principles") is respected ($s \/ 2 approx 10.85$), but the bound is
larger than the data.

*int8* (255 steps): $s = 325.47 \/ 255 approx 1.276$. Now $(x + 4.47) \/ 1.276 in [0, 7.0]$, so ordinary elements
get codes 0 to 7: eight distinct levels survive, with error at most $s \/ 2 approx 0.64$. Coarse, but the
information is still there — which is why int8 costs only half a percent.

*Group size.* With groups of 128 (one group per row, since $D = 128$), the outlier flattens all 127 other elements of
the row instead of 31. That is why `ours_int4_g128` (53641) is even worse than `ours_int4_g32` (3280), and why
`ours_int8_g128` (+1.65%) is worse than `ours_int8_g32` (+0.55%).

#pitfall[
  Synthetic data with independent normal entries has no outlier channels, and on it int4 looks merely "17 times
  less precise than int8" (#_sec("Accuracy on synthetic data")). Real activations are not i.i.d.: their structure —
  here, a few huge key channels — decides what a number format can survive. Always measure quantization on the
  real data it will hold.
]

== Why keys and values differ <sec:q3-why>

Outliers explain why int4 keys lose information. But the 4-bit values also carry rounding error (`fake_v_int4`
changes the top-1 token at 54 positions), yet the model barely notices. @sec:q2-model showed that on iid data,
key and value errors of the same step hurt the output equally. That is the first-order regime, where the score
error $Delta$ is small and $e^Delta approx 1 + Delta$. Here we ask what happens when the score error is no longer
small, which is exactly what outlier channels cause. Let us follow an error through one attention head, with the
names of @sec:q2-model.

For one query $bold(q)$ and keys $bold(k)_1, dots, bold(k)_L$, the scores, weights and output are (unlike
@sec:q2-model, we fold the $1 \/ sqrt(D)$ scale into $bold(q)$ here, as our kernels do)
$
  t_ell = bold(q) dot bold(k)_ell, quad p_ell = e^(t_ell) / (sum_j e^(t_j)), quad bold(o) = sum_ell p_ell bold(v)_ell .
$
*Errors in the values are averaged.* Replace $bold(v)_ell$ by $bold(v)_ell + bold(epsilon)_ell$, where each
component of $bold(epsilon)_ell$ is at most $s_v \/ 2$ in absolute value ($s_v$: the value step). The output
changes by
$
  bold(o)' - bold(o) = sum_ell p_ell bold(epsilon)_ell, quad "so" quad |o'_d - o_d| <= sum_ell p_ell |epsilon_(ell,d)| <= max_ell |epsilon_(ell,d)| <= s_v / 2,
$ <eq:q3-v-err>
because the $p_ell$ are non-negative and sum to 1. The output error is a *weighted average* of the value errors:
never larger than the largest one, and, when the errors have mixed signs, much smaller. Nothing amplifies it.

*Errors in the keys are exponentiated.* Replace $bold(k)_ell$ by $bold(k)_ell + bold(epsilon)_ell$, now with
$|epsilon_(ell,d)| <= s_k \/ 2$ ($s_k$: the key step). Each score moves by
$
  Delta_ell = bold(q) dot bold(epsilon)_ell, quad |Delta_ell| <= sum_d |q_d| |epsilon_(ell,d)| <= norm(bold(q))_1 dot s_k / 2,
$ <eq:q3-score-err>
a sum of $D = 128$ products: the error of every channel can contribute. Let $Delta = max_ell |Delta_ell|$. The
new weights are $p'_ell = e^(t_ell + Delta_ell) \/ sum_j e^(t_j + Delta_j)$, and their ratio to the old ones is
$
  p'_ell / p_ell = e^(Delta_ell) dot (sum_j e^(t_j)) / (sum_j e^(t_j) e^(Delta_j)) .
$
The first factor lies in $[e^(-Delta), e^Delta]$. In the second, every $e^(Delta_j)$ lies in
$[e^(-Delta), e^Delta]$, so the denominator lies between $e^(-Delta)$ and $e^Delta$ times the numerator, and the
factor lies in $[e^(-Delta), e^Delta]$. Multiplying,
$
  e^(-2 Delta) <= p'_ell / p_ell <= e^(2 Delta).
$ <eq:q3-softmax-ratio>
For $Delta << 1$ the bound $e^(2 Delta) approx 1 + 2 Delta$ is linear, which is the regime of @sec:q2-model. The
asymmetry appears only when the key step, and with it $Delta$, becomes large: then an additive score error of
$Delta$ becomes a *multiplicative* weight error of up to $e^(2 Delta)$. A score error of 1 can change a weight by
a factor of up to $e^2 approx 7.4$, and a score error of 5 by a factor of up to $e^(10) approx 22000$.

*A two-key example by hand.* Scores $(2, 0)$ give weights $(e^2, 1) \/ (e^2 + 1) = (0.881, 0.119)$. Suppose the
second key's error shifts its score by $+1$: scores $(2, 1)$, weights $(e, 1) \/ (e + 1) = (0.731, 0.269)$. The
second weight more than doubled ($0.269 \/ 0.119 approx 2.26$, inside the bound $e^2$), and the output moved by
$0.150 dot (bold(v)_2 - bold(v)_1)$ — a full 15% of the distance between the two values. Compare a value error: if
instead $bold(v)_2$ is off by $epsilon$, the output moves by $0.119 epsilon$.

#key-idea[
  Value errors are *averaged* by the softmax weights (@eq:q3-v-err): bounded by one half-step, no matter what.
  Key errors are *summed* over the $D$ channels of a dot product (@eq:q3-score-err) and then *exponentiated* by the
  softmax (@eq:q3-softmax-ratio). For small errors the exponential is nearly linear and the two hurt alike;
  outlier channels make $s_k$, and hence the score error, large enough for the exponential to matter, and then
  keys are the tensor that needs the bits.
]

*An idea we did not implement.* The outliers live in *channels*, i.e. along the $D$ axis, while our groups also run
along the $D$ axis — the worst possible match, since every group that contains an outlier channel is ruined. A
different layout gives each key *channel* its own scale and zero, computed over a group of consecutive *tokens*: an
outlier channel then stretches only its own step. Published KV-cache quantization methods have used this
per-channel layout for keys while keeping per-token groups for values. It complicates quantize-on-append (a group
of tokens must be complete before it can be quantized), and Exercise 11 asks you to design it.

== The k8v4 format <sec:q3-k8v4>

The diagnosis suggests the fix: give keys and values *different* widths. The kernel already had both widths as
compile-time parameters `KBITS` and `VBITS` (#_sec("Fusing dequantization")), and `QuantKVCache` takes a separate
`v_bits`. With 8-bit keys and 4-bit values, groups of 32:

- *Accuracy* (@tbl:q3-quality): perplexity 22.77, +0.77% over stock — within a quarter of a percent of the all-int8
  cache, and close to what fake int4 values alone cost (+0.65%).
- *Memory*: per token and KV head at $D = 128$, keys take $128 + 4 dot 4 = 144$ bytes and values
  $64 + 16 = 80$ bytes, so $224$ bytes in all against $2 dot 2 dot 128 = 512$ for fp16: 44% of the fp16 cache,
  versus 56% for int8 (288 bytes).

That is the best trade-off we measured: three quarters of the int8 memory for almost the same accuracy. Its top-1
agreement (905 of 960) is a little lower than int8's (932); keep that in mind if your application cares about exact
greedy outputs rather than probabilities.

== What this experiment does not show <sec:q3-limits>

Measurements deserve a statement of their range of validity. This one has a single model, a single text of 1024
tokens of technical Markdown, and teacher forcing. It does not measure long contexts (1024 tokens is short
compared with the 32768 of our speed tests), other model families (Llama-type models may have outliers of
different sizes), or generation quality judged by people. One more detail: during the prefill, our quantized cache
hands the *unquantized* keys and values of the first 64 tokens to the prefill attention (only later decode steps
read the quantized copies), so the first of the 960 predictions is essentially unaffected by quantization. With
959 other positions, this does not change the conclusions. The conclusions that do transfer are the mechanisms:
outlier channels in keys, and the asymmetry between averaging and exponentiating errors.

= Speed <sec:q3-speed>

The hypothesis of #_sec("Motivation") was simple: decode attention is memory-bound (Chapter 2), so reading
1.8–3.8 times fewer bytes should make it up to 1.8–3.8 times faster, and the dequantization arithmetic should be
free. This section tests it. The answer is "mostly no", and the reason is the most instructive result of the
chapter.

== Setup and a caveat about power <sec:q3-speed-setup>

`bench/decode_quant.py` times one decode step ($B = 1$) on the three model shapes of Chapter 3 at
$L in {1024, 4096, 16384, 32768}$, for: our fp16 kernel (version 6 of Chapter 3), MLX's built-in
`mx.fast.scaled_dot_product_attention` on the same fp16 cache, and our fused-dequantization kernel on int8 and int4
caches with groups of 32 and 128, plus `k8v4` with groups of 32. Groups of 128 are skipped for Llama-3.2-1B, whose
rows have only $D = 64$ elements. The keys and values are random; the kernel's speed does not depend on their
values. All formats are timed in 5 interleaved rounds; a round's number is the median of 10 samples of 8
back-to-back calls; the reported time is the median of the 5 rounds. The *speed-up* is the time of our fp16
kernel divided by the time of the format. "Bytes read" counts what the kernel must read: codes, scales and zeros.

*Power.* The numbers below are the AC re-run of 2026-12-01 on a quiet machine (@sec:ch5-motivation tells
the history: the first run was on battery). We still quote the range of round medians where it matters, and we
compare formats only *within* this file (all measured in the same interleaved rounds), never against the times
of earlier chapters.

== Results <sec:q3-speed-results>

#figure(
  placement: auto,
  image("../../results/plots/m5_quant_speedup.svg", width: 100%),
  caption: [Speed-up of each format over our fp16 kernel (version 6) for one decode step, $B = 1$, three model
  shapes, $L = 2^(10) dots 2^(15)$. Above 1 is faster. Medians of 5 interleaved rounds, measured on AC power;
  `speed` rows of `results/decode_quant.json`, plotted by `bench/plot_m5.py`. Of the quantized formats, only Llama-3-8B at
  $L >= 4096$ rises above 1; MLX's SDPA on the fp16 cache (dashed) does at $L <= 16384$ on the two small shapes.],
) <fig:q3-speedup>

#figure(
  placement: auto,
  {
    set text(size: 8.6pt)
    _tbl(
      (auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto),
      align: (left, right, right, right, right, right, right, right, right, right, right),
      table.header([Shape], [$L$], [fp16 (µs)], [rounds (µs)], [roof], [SDPA], [i8 g32], [i8 g128],
        [i4 g32], [i4 g128], [k8v4]),
      [Llama-3.2-1B], [1024], [81.7], [73.7–143.8], [31%], [1.20], [0.95], [—], [0.92], [—], [0.97],
      [], [4096], [172.7], [171.4–176.9], [58%], [1.08], [0.92], [—], [0.97], [—], [0.94],
      [], [16384], [472.8], [449.6–514.8], [85%], [1.05], [0.93], [—], [0.99], [—], [0.97],
      [], [32768], [823.3], [818.7–851.5], [97%], [0.96], [0.88], [—], [0.92], [—], [0.91],
      [Qwen2.5-1.5B], [1024], [63.0], [61.6–64.0], [20%], [1.24], [0.85], [0.85], [0.83], [0.85], [0.85],
      [], [4096], [111.3], [110.3–112.6], [45%], [1.11], [0.90], [0.90], [0.87], [0.88], [0.87],
      [], [16384], [281.0], [278.8–282.6], [71%], [1.01], [0.93], [0.93], [0.89], [0.90], [0.89],
      [], [32768], [476.9], [475.6–609.7], [84%], [0.96], [0.91], [0.92], [0.87], [0.85], [0.88],
      [Llama-3-8B], [1024], [91.6], [89.1–95.7], [55%], [0.95], [0.96], [0.96], [0.96], [0.94], [0.95],
      [], [4096], [257.7], [254.9–301.5], [78%], [0.97], [1.11], [1.13], [1.13], [1.13], [1.11],
      [], [16384], [808.0], [801.8–856.5], [99%], [0.92], [1.25], [1.27], [1.24], [1.25], [1.25],
      [], [32768], [1674.5], [1594.7–1701.5], [96%], [0.96], [1.30], [1.31], [1.36], [1.38], [1.28],
    )
  },
  caption: [The data of @fig:q3-speedup. "fp16" is our version 6 (median of 5 rounds); "rounds" the smallest and
  largest of its 5 round medians; "roof" its bandwidth on the bytes it reads as a percentage of the 83.6 GB/s read
  roof (`pct_of_peak_read`). The other columns are speed-ups over fp16 (above 1 is faster): MLX SDPA on the same
  fp16 cache, then the quantized formats.],
) <tbl:q3-speed>

Read @tbl:q3-speed in three passes.

*First, the noise.* On AC power most medians are steady, but not all. For five of the twelve fp16 rows the five
round medians lie within 5% of each other, and for three more (Llama-3-8B at $L = 1024$, 16384 and 32768) within
8%. Four rows contain one or two clearly slow rounds: Llama-3.2-1B at $L = 1024$ (73.7–143.8 µs) and at 16384
(449.6–514.8 µs), Llama-3-8B at 4096 (254.9–301.5 µs), and Qwen2.5-1.5B at 32768 (475.6–609.7 µs). A median of
five ignores one or two outliers, which is why we report it. The first, battery-powered run (@sec:ch5-motivation) had been far worse in one place, and the
lesson is worth keeping. There, the Qwen fp16 baseline at $L = 1024$ had round medians from 69.9 to 274.2 µs, its
median fell on a slow round, and every quantized format appeared 1.4–1.6 times *faster*. Comparing only the quiet
rounds, the first edition of this section called that speed-up an artifact and predicted that quantization was
slower there too. The AC run confirms it: fp16 63.0 µs, the quantized formats 73.7–75.7 µs, speed-ups 0.83–0.85.
This row is the one whose time moved most between the two runs (battery median divided by AC median: 2.22). (At
$L = 1024$ the step is so short that the reading is dominated by fixed costs anyway: the fp16 kernel moves bytes at
20% of the roof.)

*Second, the pattern.* The quantized formats are 1–12% *slower* than fp16 on Llama-3.2-1B (speed-ups 0.88–0.99)
and 7–17% slower on Qwen2.5-1.5B (0.83–0.93), at every length, and 4–6% slower on Llama-3-8B at $L = 1024$. Only
Llama-3-8B at $L >= 4096$ gains: 1.11–1.13× at 4096, 1.24–1.27× at 16384 and 1.28–1.38× at 32768.

*How sure is the sign?* @tbl:q3-speed is one run. `bench/ab_sessions.py` measured the two decisive comparisons
again as *interleaved A/B ratios*: in each round the quantized kernel and the fp16 kernel are timed back to back
(order alternating between rounds), 15 rounds of 8 calls each, in 5 separate sessions about an hour apart on
2026-12-01 (`results/ab_summary.json`). Each session's number is the median over its rounds of
$"time(quantized)" \/ "time(fp16)"$, so *below 1 means quantization is faster*. These are kernel-only
measurements at $L = 32768$, $B = 1$, with batched timing — not the same measurement as @tbl:q3-speed. On
Llama-3-8B the median of the 5 session medians is 0.802 for int8 g32 (sessions 0.767–0.810) and 0.805 for k8v4
(0.764–0.816): quantization was faster in every session, by about $1 \/ 0.80 approx 1.25$ times. On Qwen2.5-1.5B
it is 1.072 for int8 (1.051–1.086) and 1.129 for k8v4 (1.114–1.141): slower in every session. The signs of
@tbl:q3-speed hold. The size of the Llama-3-8B gain is a little smaller than the table's 1.30 (int8 g32) and 1.28
(k8v4) at $L = 32768$ and matches its 1.25 at 16384; the table's fp16 median at 32768 sits at 96% of the roof
with rounds from 1594.7 to 1701.5 µs, so we take about 1.25 as the better estimate.

*Third, the clue.* Look along a row instead of down a column. On Llama-3-8B at $L = 32768$, the five formats read
between 35.7 MB (`int4_g128`) and 75.5 MB (`int8_g32`) — a factor of 2.1 — yet their times lie between 1212.9 and
1303.9 µs, within 8% of each other. If bytes set the time, int4 would be about twice as fast as int8. It is 6%
faster (1212.9 against 1291.9 µs), and `k8v4`, which reads fewer bytes than int8 (58.7 MB), is the slowest of all.
At $L = 16384$ the five formats lie within 3% of each other (634.3–649.0 µs). *Halving the bytes barely changed
the time.* Whatever limits the quantized kernel, it is not memory bandwidth.

#key-idea[
  When a kernel's time does not change as you change the number of bytes it reads, the kernel is not limited by
  bandwidth — no matter what its roofline intensity says. Varying one input (here, the format) and watching
  whether the time follows is a cheap, decisive experiment.
]

== Diagnosis: fewer bytes help only above the work floor (bug \#21) <sec:q3-diagnosis>

*First hypothesis: too many load instructions.* An int8 lane at $D = 128$ needs $E = D \/ 32 = 4$ codes per row,
an int4 lane only 2 bytes. The first version of the kernel loaded them one byte at a time. Maybe the GPU's cost is
per load *instruction*, not per byte? Commit `8b8b894` replaced the byte loads by one vector load per lane
(`vec<uchar, E>` for int8, one `ushort` for four int4 codes; #_sec("Fusing dequantization")). The log records that
this had only a small effect, and @tbl:q3-speed was measured *after* that change. (The before-numbers were
overwritten when the benchmark was rerun, so we do not quote them.) Hypothesis 1 was not the main cause.

*A time model.* Think of the time of one decode step as limited by two things: moving the bytes, and doing the work
for every key. Write $n = H_"kv" L$ for the number of (key, KV head) pairs — rows — the step processes. Then
$
  t approx max(b / beta, n dot w),
$ <eq:q3-model>
where $b$ is the bytes read, $beta = 83.6$ GB/s the read roof, and $w$ the time per row that the *non-memory* work
needs when spread over the whole GPU. This is the roofline model of Chapter 0, with the compute roof replaced by
whatever per-row work the kernel actually does. Dividing by $n$ gives the time *per row*: for fp16 the memory part is
$4D \/ beta$ (keys plus values, 2 bytes each), i.e. $512 \/ 83.6 approx 6.12$ ns at $D = 128$ and $3.06$ ns at
$D = 64$.

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    table.header([Shape], [$D$], [GQA group], [$L$], [fp16 roof (ns)], [fp16 measured (ns)], [quantized (ns)]),
    [Llama-3.2-1B], [64], [4], [16384], [3.06], [3.61], [3.64–3.87],
    [], [], [], [32768], [3.06], [3.14], [3.42–3.58],
    [Qwen2.5-1.5B], [128], [6], [16384], [6.12], [8.58], [9.26–9.61],
    [], [], [], [32768], [6.12], [7.28], [7.94–8.53],
    [Llama-3-8B], [128], [4], [16384], [6.12], [6.16], [4.84–4.95],
    [], [], [], [32768], [6.12], [6.39], [4.63–4.97],
  ),
  caption: [Time per row ($t \/ (H_"kv" L)$) at the two longest lengths. "fp16 roof" is $4D \/ beta$: the time the
  fp16 bytes of one row need at 83.6 GB/s. "Measured" divides the median times of @tbl:q3-speed by the number of
  rows; "quantized" is the range over all quantized formats of that shape. Arithmetic on
  `results/decode_quant.json`.],
) <tbl:q3-per-row>

@tbl:q3-per-row puts the three shapes side by side.

- *Llama-3-8B.* The fp16 kernel runs *at* the roof: 6.16 and 6.39 ns per row against a roof of 6.12 (the "99%"
  and "96%" of @tbl:q3-speed). Its time is set by bytes. The quantized kernels need only 4.63–4.97 ns per row,
  *nearly independent of format* — that is $n w$, the work floor of @eq:q3-model. Because the floor lies below the
  fp16 time, compression helps, and by the ratio of the two: at $L = 16384$, where the fp16 kernel is closest to
  the roof, $6.16 \/ 4.95 approx 1.24$ to $6.16 \/ 4.84 approx 1.27$, which is the measured range. At $L = 4096$
  (not in the table) the fp16 kernel is *not* at the roof: 7.86 ns per row, the "78%" of @tbl:q3-speed. The
  quantized kernels take 6.95–7.10 ns there, more than at long $L$ (presumably the fixed per-call costs discussed
  below), but still less than fp16, and they are faster, 1.11–1.13×.
- *Llama-3.2-1B.* With $D = 64$, a row has *half* the bytes, so the fp16 roof is only 3.06 ns. But the per-row work
  does not halve: every row still needs a dot product, a `simd_sum`, an exponential and an accumulator update for
  each of the 4 query heads in the GQA group. At $L = 32768$ the fp16 kernel runs at 3.14 ns, 97% of the roof — at
  the roof, like Llama-3-8B. Yet dequantization adds a little work per row (@lst:q3-loop below), and the floor of
  the quantized kernel, 3.42–3.58 ns, lies *above* the fp16 time: the quantized kernel is slower. Together with Llama-3-8B at
  $L = 4096$, this shape shows that being at the roof is neither necessary nor sufficient: what decides is whether
  the quantized kernel's work floor lies below the fp16 time. Being at the roof only makes that likely. (At
  $L = 16384$, where fp16 is at 85% of the roof, 3.61 against 3.64–3.87 ns: again the floor lies above the fp16
  time.)
- *Qwen2.5-1.5B.* Here the GQA group has 6 query heads. Chapter 3 found a register-pressure cliff when one
  threadgroup serves too many query heads (Section 3.12.2, bug \#12: fast up to 5 heads, about 3× slower from 6),
  so the kernels cap a head chunk at 4 heads (`MAX_HEADS_PER_THREADGROUP`) and split the 6 heads into 2 chunks of 3, and each chunk's SIMD-groups load —
  and now dequantize — every row separately. Per row that is 6 head updates and 2 dequantizations, against 4 and 1
  for the Llama shapes. Even the fp16 kernel is not at the roof (8.58 ns at $L = 16384$, 71%; 7.28 ns at 32768,
  84%): the work already shows. Adding dequantization pushes it further up.

#block(breakable: false)[#code-listing("src/metal_attention/kernels/decode_quant.metal", lines: "104–117")[
#numbered(104)[#show raw.where(block: true): set text(size: 7pt)
```cpp
    float kk[E], vv[E];
    dequant_slice<KBITS, E>(kq, row * KROW_BYTES, d0, float(ks[row * NG + qgrp]), float(kz[row * NG + qgrp]), kk);
    dequant_slice<VBITS, E>(vq, row * VROW_BYTES, d0, float(vs[row * NG + qgrp]), float(vz[row * NG + qgrp]), vv);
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
```]] <lst:q3-loop>]

@lst:q3-loop is the body of the key loop: what every lane does for every row. Lines 105–106 are new
compared with version 6: per row, each lane loads its codes for K and V plus four 16-bit scale/zero values (`ks`,
`kz`, `vs`, `vz`), and performs $2E$ multiply-adds to decode. Lines 107–117 are unchanged from version 6: for each
of the `HPT` heads, a partial dot product of $E$ terms, a `simd_sum` across the 32 lanes, a running maximum, a
rescale factor (`rescale`, an exponential), a second exponential for the new weight, and $E$ accumulator
updates. That
per-head part is the *per-row work* of @eq:q3-model. Its cost does not depend on how the row was stored; together with
the small, format-dependent dequantization cost of lines 105–106, it explains why the quantized formats lie within
about 8% of each other once bytes stop mattering, with no consistent ordering by bytes.

*What is measured and what is inferred.* Measured: the times, the bytes, and therefore the per-row times of
@tbl:q3-per-row; the fact that int8 and int4 take nearly the same time; the fp16 kernels' distance from the roof.
Inferred: that the format-independent floor is the per-row work of @lst:q3-loop (the `simd_sum`,
exponentials and scalar arithmetic per head), and that the Qwen floor is higher because of its 6-head group. We did
not measure instruction counts or use GPU performance counters to confirm this; the inference rests on the time
model fitting all three shapes, and on the format-independence that a byte-limited kernel could not show. The timed quantized call also creates
two tiny arrays (`lengths` and a dummy block table, `ops/quant.py` lines 58–59) and its kernel reads `lengths[b]`
from memory, work the fp16 call does not do. We did not measure their cost; it is fixed per call, so it matters
most at short $L$.

*Relation to the roofline.* In roofline terms (Chapter 0), quantization *raises* the arithmetic intensity: fewer
bytes for the same FLOPs, plus a few FLOPs of decoding. It moves the kernel to the right on the roofline, out of the
bandwidth-limited region. Where does it land? Not under the GPU's peak compute roof: a rough FLOP count for
Llama-3-8B at $L = 32768$ — $2 dot 2D$ FLOPs per (query head, key), i.e.
$4 dot 32 dot 32768 dot 128 approx 5.4 times 10^8$ FLOPs in 1212.9 µs — gives about 0.44 TFLOP/s. The ceiling the
kernel hits is a much lower one, set by the *kind* of instructions it executes: cross-lane reductions,
exponentials and scalar multiply-adds, one row at a time, not the matrix hardware. A roofline is only useful with
the roof that applies to *your* instruction mix.

#key-idea[
  Compressing data speeds up a kernel only down to its next limit. Before compressing, find out what the
  fp16 time is made of and where the compressed kernel's work floor lies: if the floor lies below the fp16 time
  (Llama-3-8B from $L = 4096$, at 78–99% of the roof), fewer bytes buy time down to that floor — here about
  1.1–1.4×. If the work plus the decoding you add exceeds the fp16 time (Llama-3.2-1B, even at 97% of the roof;
  Qwen), compression makes the kernel *slower*. Being at the roof makes a gain likely; it does not guarantee one.
]

*What would make compression pay everywhere?* Lower the work floor. The per-row work is dominated by one
`simd_sum` and the softmax bookkeeping per head per row. A kernel that let each SIMD-group process several rows per
iteration, so that one reduction serves several keys, would amortize it. `PROGRESS.md` lists this as the next step;
it was not done for this chapter.

#pitfall[
  "It reads 3× fewer bytes, so it is 3× faster" assumes the kernel is bandwidth-bound *after* the change. Even a
  kernel that was bandwidth-bound before can stop being so once you remove most of its bytes. @eq:q3-model
  says the best you can hope for is the ratio of the old time to the new floor.
]

= Memory <sec:q3-memory>

Speed was a mixed result. Memory is not: the quantized cache is smaller, exactly as computed in
#_sec("Bit packing"), and on a machine with 8 GB of unified memory shared by the operating system, the model
weights and the cache, memory decides how long a context — or how many conversations — fit at all.

#figure(
  placement: auto,
  image("../../results/plots/m5_quant_memory.svg", width: 82%),
  caption: [Bytes per token per KV head (keys plus values, codes plus scales and zeros) for each format at
  $D = 128$, and the fraction of fp16. The `memory` rows of `results/decode_quant.json`, plotted by
  `bench/plot_m5.py`.],
) <fig:q3-memory>

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    table.header([$D$], [fp16], [int8 g32], [int8 g128], [int4 g32], [int4 g128], [k8v4 g32]),
    [64], [256], [144], [—], [80], [—], [112],
    [128], [512], [288], [264], [160], [136], [224],
    [bits / element], [16], [9], [8.25], [5], [4.25], [7 (avg.)],
  ),
  caption: [K + V bytes per token per KV head (`results/decode_quant.json`, `memory` rows). The last row is the
  effective storage per element including the two fp16 metadata values per group: $b + 32 \/ G$ bits for #box[$b$-bit]
  codes and group size $G$; for k8v4, the average of 9 (keys) and 5 (values).],
) <tbl:q3-memory>

@tbl:q3-memory shows what the scales and zeros cost: every group stores two fp16 numbers (4 bytes), which adds
$32 \/ G$ bits per element. With groups of 32 that is a full extra bit per element — int4 really costs 5 bits, not
4. Groups of 128 cut the overhead to a quarter of a bit, but we saw in @sec:q3-outliers that they hurt accuracy.

*What fits in a fixed budget.* Qwen2.5-1.5B has 28 layers, each with $H_"kv" = 2$ KV heads of $D = 128$. One token
therefore occupies $28 dot 2 dot 512 = 28672$ bytes of fp16 cache. Suppose we can spend 1 GiB ($2^(30)$ bytes) on the
cache:

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto),
    align: (left, right, right, right),
    table.header([Format], [bytes / token (28 layers)], [tokens in 1 GiB], [vs fp16]),
    [fp16], [28672], [37449], [1.00×],
    [int8 g32], [16128], [66576], [1.78×],
    [k8v4 g32], [12544], [85598], [2.29×],
    [int4 g32], [8960], [119837], [3.20×],
  ),
  caption: [Qwen2.5-1.5B: KV bytes per token over all 28 layers ($28 dot 2 dot$ the $D = 128$ row of
  @tbl:q3-memory) and how many tokens fit in a 1 GiB cache ($floor(2^(30) \/ "bytes")$). int4 is listed for
  completeness: @sec:q3-results showed it is unusable on this model.],
) <tbl:q3-budget>

With the format that keeps accuracy (k8v4), the same gigabyte holds 2.29 times as many tokens: one conversation
2.29 times as long, or 2.29 times as many conversations of the same length in a paged cache (Chapter 4), where
blocks of quantized codes are handed out exactly like blocks of fp16 numbers.

These formulas are not just theory. The end-to-end run of Chapter 7 (`results/e2e.json`) reports the cache sizes
mlx-lm actually allocated for Qwen at $L = 16384$: 477102080 bytes for fp16, 268369920 for int8 and 208732160 for
k8v4. Divide each by its bytes per token from @tbl:q3-budget and you get the same number, 16640 tokens, for all
three: $16384$ plus 64 decode steps, rounded up to a multiple of 256, because mlx-lm's `KVCache` (which our
fp16 cache subclasses) and our `MetalQuantKVCache` both grow in steps of 256 tokens. The bytes are where the formula says they are.

= Bugs and lessons <sec:q3-bugs>

Four bugs from `PROGRESS.md` belong to this milestone. Two were found only when the cache met a real model, which
is itself a lesson. (Bug \#20 was told in full in @sec:q3-real and \#21 in @sec:q3-diagnosis; here they are in the
book's standard form.)

#bug(
  [Bug \#19: duck typing cuts both ways],
  [Plugging our quantized cache into mlx-lm (the library that runs the model; Chapter 7) crashed during the
  prefill inside `quantized_matmul`, an mlx-lm routine our code never calls.],
  [mlx-lm supports quantized caches of its own. Its attention helper decides whether a cache is *its* quantized
  format by asking `hasattr(cache, "bits")` — *duck typing*: "if it has a `bits` attribute, it must be one of
  mine". Our cache class had an attribute called `bits`, so mlx-lm took its own quantized-attention path and fed our
  data to a routine expecting a different layout.],
  [Rename the attributes so they cannot collide. @lst:q3-bug19 shows the constructor of the integration
  class at commit `8b8b894`, with the comment that records why.],
  [In a duck-typed language your attribute names are part of someone else's API. A library that tests for an
  attribute's presence turns any object with that name into a member of its type. Prefix names that might mean
  something to a library you plug into, and when something crashes in code you never call, ask what made the
  library think the object was its own.],
)

#block(breakable: false)[#code-listing("src/metal_attention/integration/mlx_lm_patch.py", lines: "49–54")[
#numbered(49)[#show raw.where(block: true): set text(size: 7pt)
```python
    def __init__(self, bits: int = 8, group_size: int = 32, v_bits: int | None = None):
        # NOT named `bits` / `group_size`: mlx-lm decides a cache is ITS quantized
        # format with hasattr(cache, "bits") and would take its own code path
        # (bug #19 in PROGRESS.md).
        self.q_bits, self.q_group_size = bits, group_size
        self.q_v_bits = bits if v_bits is None else v_bits
```]] <lst:q3-bug19>]

#bug(
  [Bug \#20: an int4 cache destroyed the model],
  [On Qwen2.5-1.5B, an int8 cache raised perplexity by 0.55% (22.59 → 22.72), but an int4 cache raised it to 3280.48,
  with top-1 agreement 45 of 960 (@tbl:q3-quality).],
  [Fake quantization (@sec:q3-fake) reproduced the collapse with the stock attention (3305.47), clearing our kernel;
  quantizing only V gave 22.74, only K gave 3653.65. The per-channel statistics (@fig:q3-outliers) showed key
  outlier ratios up to 71.9 against at most 3.76 for values. With per-token groups along $D$, one outlier channel
  stretches the step of its whole group until every ordinary element rounds to the same code; and key errors are
  amplified by the softmax's exponential (@eq:q3-softmax-ratio) where value errors are averaged
  (@eq:q3-v-err).],
  [Separate widths for keys and values (`KBITS`, `VBITS` in the kernel; `v_bits` in the cache). 8-bit keys with
  4-bit values: perplexity 22.77 (+0.77%) at 44% of the fp16 bytes.],
  [Measure quantization on real activations, and isolate before you fix: one experiment that changes one tensor at
  a time is worth hours of reading kernel code. Keys and values have the same shape but are not the same kind of
  data.],
)

#bug(
  [Bug \#21: compression is not speed],
  [The quantized cache reads 1.8 to 3.8 times fewer bytes than fp16, but the kernel was *slower* (0.83–0.99×) on
  Llama-3.2-1B and Qwen2.5-1.5B at every length, and faster (1.11–1.38×) only on Llama-3-8B at $L >= 4096$
  (@tbl:q3-speed). Interleaved A/B sessions at $L = 32768$ confirm both signs in every session.],
  [Hypothesis 1, too many byte-sized load instructions, was tested by switching to one vector load per lane; the
  effect was small. The decisive observation was that int8 and int4 take the same time although int4 reads half
  as many bytes: the quantized kernel is not bandwidth-bound. Per row (@tbl:q3-per-row), it runs at a work floor
  set by the per-head `simd_sum`, exponentials and updates. Only on Llama-3-8B, from $L = 4096$, does that floor lie
  below the fp16 time (with the fp16 kernel at 78% of the roof at 4096 and 96–99% beyond). Llama-3.2-1B at
  $L = 32768$ is at the roof too, but with $D = 64$ its byte time is so short that the dequantizing kernel's floor
  lies above it; Qwen's fp16 kernel is not at the roof at all,
  its 6-head group already makes the work show, and dequantization adds to that work (@sec:q3-diagnosis).],
  [None in this milestone beyond the vector loads. The planned fix is to lower the per-row work — several rows per
  SIMD-group iteration, so that one reduction serves several keys — after which the byte savings could show.],
  [Compressing data speeds up only kernels that are bandwidth-bound, and only down to the next limit. Before
  compressing, check where the kernel sits relative to the roof, and after, check that the time follows the bytes
  (vary the bytes; see if the time moves).],
)

#bug(
  [Bug \#22: the end-to-end model got slower, not faster],
  [Running the whole Qwen2.5-1.5B model with a quantized cache produced fewer tokens per second than with fp16. In
  the run recorded in `results/e2e.json` (Chapter 7; AC re-run of 2026-12-01), at $L = 16384$: fp16 45.2
  tokens/s, int8 41.1, k8v4 39.8. (The first, battery-powered run gave 46.0, 41.0 and 40.1; over all 20 rows
  of that file, `bench/compare_battery.py` finds a median battery/AC speed ratio of 0.998, range 0.96–1.17, 90%
  within ±10%, and Chapter 7 tells that history. `PROGRESS.md` quotes slightly different numbers again; we quote
  the current file.)],
  [Two costs add up. The first is bug \#21: at this shape the attention kernel itself is slower with quantization.
  The second is *quantize-on-append*: every generated token's new keys and values must be quantized before they
  are stored, in every one of the 28 layers. Our `append` (@lst:q2-contig, lines 42–52) does this with ordinary MLX array
  operations — `quantize` (#_sec("The quantized cache")) is a chain of conversions, reductions, divisions, rounding
  and clipping — and each operation on such a tiny tensor (one token: $2 dot 128$ numbers per layer) costs far more
  in launch overhead than in arithmetic. Per token, the int8 step took $24.33 - 22.14 = 2.19$ ms longer than fp16
  (`median_step_s`). The kernel slowdown of @tbl:q3-speed at this shape, $303.6 - 281.0 approx 22.5$ µs per layer
  (from the unrounded medians), accounts for about $28 dot 22.5 approx 0.63$ ms of it if it carries over to the
  model. We did not time
  quantize-on-append separately, so attributing the rest to it is an inference, not a measurement.],
  [Not done in this milestone. A fused quantize-on-append kernel — one launch that reads the new token's K and V,
  computes each group's min and max, and writes codes, scales and zeros — would replace the chain of small operations
  (Exercise 12).],
  [Count the work around the kernel, not just the kernel. A step that is negligible per call can dominate when it
  runs 28 times per token in tiny pieces. A cheap optimization in a micro-benchmark becomes a slowdown when the
  surrounding glue is ignored.],
)


= Summary <sec:q3-summary>

- *Formats.* fp16 spends 16 bits per number. Group-wise asymmetric quantization stores each number as a #box[$b$-bit]
  code $c$ and each group of $G$ numbers as an fp16 scale $s$ and zero $z$, decoding $hat(x) = c s + z$ with error at
  most $s \/ 2$. Costs: $b + 32 \/ G$ bits per element. int4 codes pack two per byte, element $2i$ in the low
  nibble.
- *Kernel.* Dequantization is fused into version 6: each lane decodes its $E$ elements in registers; the decoded
  floats never touch memory. `KBITS` and `VBITS` let keys and values have different widths.
- *Accuracy on a real model* (Qwen2.5-1.5B, teacher-forced perplexity, 960 predictions): fp16 through our kernels
  22.60 vs 22.59 stock; int8 g32 +0.55%; int8 g128 +1.65%; int4 collapses (3280 for g32, 53641 for g128).
- *Isolation.* Fake quantization reproduced the collapse with stock attention (3305), and showed that int4 *keys*
  alone cause it (3654) while int4 values alone cost +0.65%.
- *Why.* Keys have outlier channels (max/median channel magnitude up to 71.9; values at most 3.76). One outlier
  stretches its group's step until the other elements all get the same code. And key errors are summed over a dot
  product and exponentiated by the softmax ($p'_ell \/ p_ell in [e^(-2 Delta), e^(2 Delta)]$), while value errors are
  averaged ($|o'_d - o_d| <= s_v \/ 2$).
- *The format to use:* 8-bit keys, 4-bit values, groups of 32 — perplexity +0.77% at 224 of 512 bytes (44%).
- *Speed* (AC, 5 interleaved rounds): the quantized kernel beats fp16 only on Llama-3-8B at $L >= 4096$
  (1.11–1.13× at 4K, 1.24–1.38× at 16K and 32K; about 1.25× in 5 interleaved A/B sessions at 32K, faster in every
  session), where the work floor lies below the fp16 time — whether the fp16 kernel is at the roof (96–99% at 16K
  and 32K) or not (78% at 4K). Elsewhere it is 1–17% slower (Qwen: slower in every
  A/B session). int8 and int4 take nearly the same time, so the quantized kernel is limited by per-row work, not
  bytes.
- *Memory:* the unconditional win. k8v4 fits 2.29 times as many tokens in the same budget; the e2e run's
  allocations match the formula exactly.
- *Method.* Measure on real data; isolate one variable at a time; know where your kernel sits on the roofline
  before you compress; count the glue around the kernel.

= Exercises <sec:q3-exercises>

Exercises marked *easy* check that you can apply a definition; *medium* ones need a short derivation, careful
reading of the code, or arithmetic on our measurements; *hard* ones ask you to design a mechanism or write code
against the repository. Do not run benchmarks while anything else uses the GPU. Full solutions are in Appendix A.

#exercise("easy")[
  *Quantize by hand.* Quantize the group $x = (0.9, -1.2, 0.3, 2.4, -0.5, 1.5, 0.0, -0.3)$ to int4 with the
  asymmetric scheme of `quant.py` (zero $=$ min, scale $=$ (max $-$ min)$\/15$). Treat the scale and zero as exact
  (ignore their fp16 rounding). (a) Give the scale and zero. (b) Give the eight codes. (c) Dequantize and give each
  element's error. (d) Check the largest error against the bound $s \/ 2$.
]

#exercise("easy")[
  *Packing.* (a) Pack the eight codes of Exercise 1 into four bytes with the repository's convention (element
  $2i$ in the low nibble, element $2i + 1$ in the high nibble); give each byte in hexadecimal. (b) Line 45 of
  `decode_quant.metal` loads the first *two* bytes as one 16-bit `ushort w`. Given that the GPU stores the byte
  at the lower address in the low 8 bits of `w` (the tests pass, so it does), what is `w` in hexadecimal, and what
  do lines 46–49 compute for `out[0]`…`out[3]`?
]

#exercise("easy")[
  *Bytes and budgets.* Using `bytes_per_token_per_head` (one of K or V: $D b \/ 8 + 4 D \/ G$ bytes; $2D$ for
  fp16): (a) verify the $D = 64$ row of @tbl:q3-memory, including k8v4 = 112. (b) Llama-3-8B has $H_"kv" = 8$ and
  $D = 128$ per layer. How many bytes does one token occupy *per layer* in fp16 and in k8v4? (c) What fraction of
  fp16 is int4 with groups of 64, and how many bits per element is that?
]

#exercise("easy")[
  *Perplexity by hand.* (a) A model gives the correct tokens probabilities 0.9, 0.9, 0.9 and 0.001 at four
  positions. Compute the mean NLL (in nats) and the perplexity, and compare with the perplexity you would get
  from the arithmetic-mean probability. (b) Our int4 g32 run has perplexity 3280.48 and the
  stock run 22.59. By what factor did the geometric-mean probability of the correct token change, and by how many
  nats did the mean NLL rise? (c) Why is a mean of NLLs (a sum of logs) a better summary than the mean of the
  probabilities themselves?
]

#exercise("medium")[
  *The error bound, with fp16 metadata.* `quantize` rounds the scale and zero to fp16 *before* computing the codes:
  it uses $tilde(s) = "fp16"(s)$ and $tilde(z) = "fp16"("lo")$, and $c = "clip"("round"((x - tilde(z)) \/ tilde(s)), 0, 2^b - 1)$.
  (a) Prove that if the clip does not change the code, $|x - (c tilde(s) + tilde(z))| <= tilde(s) \/ 2$. (b) Show
  that for $x in ["lo", "hi"]$ the error is in all cases at most
  $max(tilde(s) \/ 2, thick |"lo" - tilde(z)| + (2^b - 1) |s - tilde(s)|)$. (c) Construct a group for which the
  second term dominates. (Hint: fp16 has 11 significant bits; what is the gap between consecutive fp16 numbers
  near 1000?) Why is this unlikely for K and V activations?
]

#exercise("medium")[
  *Softmax sensitivity.* (a) Reproduce the proof of @eq:q3-softmax-ratio. (b) Three keys have scores
  $(1, 0, -1)$. Compute the weights. Then quantization error moves the scores to $(1, 0.5, -1)$; compute the new
  weights and check every ratio against $e^(2 Delta)$. (c) Instead, the values (scalars $v = (1, 2, 3)$) receive
  errors $(0.1, -0.1, 0.1)$ with the original scores. By how much does the output change, and how does that compare
  with the bound of @eq:q3-v-err? (d) With the $1 \/ sqrt(D)$ scale folded into $bold(q)$ (as in our
  kernels) and the components of $bold(q)$ standard-normal before scaling, how does the worst-case bound of
  @eq:q3-score-err grow with $D$ for the same per-element step? How does the typical (random-sign) score error
  grow? Compare with the $sigma_delta approx sigma_epsilon$ of @sec:q2-model.
]

#exercise("medium")[
  *Choosing a group size.* A key row has 8 elements, with an outlier in position 2:
  #math.equation(block: true, numbering: none, $x = (0.5, -0.3, 40, 0.2, -0.6, 0.1, 0.4, -0.2).$) Quantize it to int4 with groups of 8, 4 and 2. (a) For each group size, give the largest
  error among the seven *non-outlier* elements. (b) Give the storage per element in bits for each group size
  (codes plus two fp16 values per group). (c) Which group size would you choose, and what does the answer for
  $G = 2$ tell you about the trade-off?
]

#exercise("medium")[
  *Predict the speed-up from the roofline position.* Use @eq:q3-model with $beta = 83.6$ GB/s. (a) For Llama-3-8B
  at $L = 32768$, compute the time each quantized format would take if it were purely bandwidth-bound (bytes from
  @tbl:q3-speed's data: `int8_g32` 75497472 B, `int4_g128` 35651584 B, `k8v4_g32` 58720256 B), and the resulting
  speed-ups over the measured fp16 time, 1674.5 µs. Compare with the measured speed-ups. (b) From the measured
  `int4_g128` time, 1212.9 µs, estimate the per-row work floor $w$. (c) For Llama-3.2-1B at $L = 32768$, the fp16
  kernel takes 3.14 ns per row and the quantized ones 3.42–3.58. What does @eq:q3-model predict for the best
  achievable speed-up of *any* format on this shape with this kernel? (d) Suppose a new kernel halves the per-row
  work of every shape. Which shapes and lengths would you now expect to gain from compression, and by roughly how
  much at $L = 32768$?
]

#exercise("medium")[
  *Reading the fake-quantization experiment.* (a) Explain in your own words why `fake_kv_int4_g32` $approx$
  `ours_int4_g32` (3305 vs 3280) is evidence that our kernel is correct, and what you would conclude if fake had
  given 23 while ours gave 3280. (b) Why would the experiment be useless without teacher forcing? (c) Name two
  differences between the fake path and our kernel path that can make their perplexities differ slightly even when
  both are correct. (d) Design the next isolation experiment you would run if int8 values had *also* turned out to be
  harmful: what would you vary?
]

#exercise("hard")[
  *Design a symmetric int8 variant.* In *symmetric* quantization the zero point is 0: $hat(x) = c s$ with signed codes
  $c in {-127, dots, 127}$ and $s = max |x| \/ 127$. (a) How many bytes per token per KV head (K + V) at $D = 128$,
  $G = 32$, if only the scale is stored? (b) Compare the step with the asymmetric int8 step for a group whose values
  lie in $[-1, 1]$, and for one whose values lie in $[0, 2]$. When is symmetric worse, and by how much? (c) Write
  `quantize_sym(x, group_size)` and `dequantize_sym` in MLX in the style of `quant.py`, and a pytest that checks the
  error bound $s \/ 2$ on random data. (d) What would change in `dequant_slice`
  (@lst:q2-dequant-slice)? Write the int8 branch.
]

#exercise("hard")[
  *Per-channel key quantization.* Design a key cache in which each *channel* has its own scale and zero, computed
  over a group of $T$ consecutive tokens (values keep per-token groups). (a) Using the layer-0 numbers of
  @sec:q3-outliers, explain why the outlier channel no longer damages the others. (b) Quantize-on-append receives
  one token at a time, but a per-channel group needs $T$ tokens. Propose a scheme (hint: keep the most recent tokens
  in fp16) and give the storage per token per KV head for $D = 128$, $T = 32$, int4 keys, including the fp16
  residual. (c) What changes in the kernel's addressing of scales and zeros? Write the index expression for the
  scale of element $d$ of row $ell$. (d) Which part of the kernel's per-row work would this design make *more*
  expensive?
]

#exercise("hard")[
  *The cost of quantize-on-append (bug \#22).* (a) Count the MLX array operations that one call of
  `quantize(x, 8, 32)` issues (read `quant.py` lines 39–53 at commit `8b8b894`), and how many operations one
  `QuantKVCache.append` of one token issues in total (@lst:q2-contig, lines 42–52). Say how you count reshapes and
  `astype`. (b) Per generated token, Qwen2.5-1.5B calls `append` in each of its 28 layers. Using the e2e numbers
  of bug \#22 (int8 step 2.19 ms slower than fp16, of which about 0.63 ms may be attributed to the kernel), estimate
  the cost per append and per operation, and state what assumptions the estimate makes. (c) Sketch a Metal kernel
  that performs quantize-on-append for one token in one launch: grid, what each SIMD-group computes, and how it
  finds a group's min and max. How many bytes does it read and write per layer per token at int8, $D = 128$,
  $H_"kv" = 2$?
]

= Glossary <sec:q3-glossary>

#glossary(
  ([Asymmetric quantization], [Quantization with a zero point: $hat(x) = c s + z$, so the representable range
    $[z, z + (2^b - 1) s]$ need not be centred on 0. Ours uses $z = $ the group minimum.]),
  ([bf16], ["Brain float 16": 1 sign bit, 8 exponent bits, 7 fraction bits. The dynamic range of fp32 with fewer
    significant bits.]),
  ([Bit packing], [Storing several narrow codes in one byte or word; here two int4 codes per byte.]),
  ([Channel], [One coordinate $d$ of one KV head, followed across all tokens of the cache.]),
  ([Code], [The small integer stored for one element of a quantized tensor: unsigned in our asymmetric scheme,
    signed in symmetric schemes.]),
  ([Dequantization], [Turning codes back into real numbers, $hat(x) = c s + z$.]),
  ([Duck typing], [Deciding what an object is by which attributes or methods it has, not by its declared type.
    The cause of bug \#19.]),
  ([Dynamic range], [The span between the largest and the smallest representable magnitudes of a format; set
    by its exponent bits.]),
  ([Effective number of keys], [$N_"eff" = 1 \/ sum_ell p_ell^2$: the number of equally weighted keys that would
    average errors as well as the actual attention weights do.]),
  ([fp16], [IEEE 754 half precision: 1 sign, 5 exponent, 10 fraction bits.]),
  ([fp32], [IEEE 754 single precision: 1 sign, 8 exponent, 23 fraction bits.]),
  ([Fake quantization], [Quantizing and immediately dequantizing a tensor, then using the result in an
    unmodified computation, so as to measure the effect of the rounding alone.]),
  ([Fused dequantization], [Decoding codes inside the kernel that consumes them, in registers, so that decoded
    values never travel through memory.]),
  ([Group, group size], [A run of $G$ consecutive elements of one row that share one scale and one zero point.]),
  ([int4, int8], [Integer codes of 4 or 8 bits: $2^4 = 16$ or $2^8 = 256$ distinct levels.]),
  ([k8v4], [Our mixed format: 8-bit keys and 4-bit values, groups of 32.]),
  ([Little-endian], [Byte order in which the byte at the lower address holds the less significant bits of a
    multi-byte value.]),
  ([Logit], [The unnormalized score a model outputs for one vocabulary entry; the softmax of the logits gives the
    predicted probabilities.]),
  ([Mantissa, exponent, bias], [The fields of a floating-point number: the mantissa holds the fraction bits
    (the precision), the exponent field the power of two, stored as an unsigned integer offset by the bias.]),
  ([Negative log-likelihood (NLL)], [$-log p(y)$, the surprise of a model at the correct token $y$; averaged over
    positions it measures how well the model predicts a text.]),
  ([Nibble], [Half a byte, 4 bits.]),
  ([Noise floor], [The size of the differences between two correct implementations (here `ours_fp16` vs
    `stock`); differences of that size say nothing about the effect being measured.]),
  ([Outlier channel], [A channel whose values are consistently much larger in magnitude than most others'.]),
  ([Outlier ratio], [Our score for outlier channels: the largest per-channel maximum $|x|$ divided by the median
    over channels.]),
  ([Per-row work floor], [In @eq:q3-model, the time per (key, KV head) row that a kernel needs for its non-memory
    work; when it exceeds the byte time, reducing bytes no longer helps.]),
  ([Perplexity], [$exp$ of the mean NLL; the reciprocal of the geometric-mean probability of the correct tokens.
    Lower is better; 1 is perfect.]),
  ([Precision, unit roundoff], [How finely a format resolves numbers near a given magnitude; the unit roundoff
    $u = 2^(-(m + 1))$ bounds the relative rounding error of a format with $m$ mantissa bits.]),
  ([Quantization], [Representing real numbers by a small set of levels, here integer codes with a per-group scale
    and zero point.]),
  ([Quantization error], [$|x - hat(x)|$; at most half a step ($s \/ 2$) for an element inside its group's range.]),
  ([Quantize-on-append], [Quantizing each token's keys and values once, when they are added to the cache, rather
    than re-quantizing the cache later.]),
  ([Scale (step)], [The distance between consecutive representable levels of a group, $s$.]),
  ([Subnormal number], [A floating-point number below the smallest normal one, encoded with an all-zero
    exponent field and fewer significant bits.]),
  ([Symmetric quantization], [Quantization without a zero point: $hat(x) = c s$ with signed codes, a range centred on 0.]),
  ([Teacher forcing], [Feeding a model the true next token of a text at every step, regardless of its own
    prediction, so that different runs see identical inputs.]),
  ([Top-1 agreement], [The fraction of positions at which two runs give their highest logit to the same token.]),
  ([Two's complement], [The usual encoding of signed integers: the top bit of an $n$-bit integer has weight
    $-2^(n - 1)$.]),
  ([Zero point], [The offset $z$ of a group in asymmetric quantization; the value that code 0 represents.]),
)

= Further reading <sec:q3-further-reading>

- IEEE Computer Society. _IEEE Standard for Floating-Point Arithmetic_ (IEEE Std 754-2019). The definition of the
  binary16 (fp16) and binary32 formats, rounding, and special values used throughout this chapter.
- D. Goldberg. "What Every Computer Scientist Should Know About Floating-Point Arithmetic." _ACM Computing
  Surveys_ 23(1), 1991. Rounding error, relative error and why floating-point arithmetic is not associative,
  explained from first principles.
- R. E. Bryant and D. R. O'Hallaron. _Computer Systems: A Programmer's Perspective_, 3rd ed. Pearson, 2016.
  Chapter 2, "Representing and Manipulating Information": integer encodings, bit-level operations (the shifts and
  masks of bit packing) and IEEE floating point.
- T. Dettmers, M. Lewis, Y. Belkada, L. Zettlemoyer. "LLM.int8(): 8-bit Matrix Multiplication for Transformers at
  Scale." _NeurIPS_ 2022. arXiv:2208.07339. Describes outlier *features* — a few hidden dimensions with very large
  values — in large transformers and why they break naive 8-bit quantization. It concerns the inputs of matrix
  multiplications, not the KV cache, but it is the classic account of the phenomenon we met in the keys.
- S. Williams, A. Waterman, D. Patterson. "Roofline: An Insightful Visual Performance Model for Multicore
  Architectures." _Communications of the ACM_ 52(4), 2009. The model behind @eq:q3-model, including the idea of
  several ceilings below the peak.

#appendix[
= Solutions to exercises <sec:q3-solutions>

#solution[
  (a) min $= -1.2$, max $= 2.4$; zero $z = -1.2$, scale $s = 3.6 \/ 15 = 0.24$.

  (b) $c = "round"((x + 1.2) \/ 0.24)$: $0.9 -> 2.1 \/ 0.24 = 8.75 -> 9$; $-1.2 -> 0$; $0.3 -> 6.25 -> 6$;
  $2.4 -> 15$; $-0.5 -> 2.92 -> 3$; $1.5 -> 11.25 -> 11$; $0.0 -> 5$; $-0.3 -> 3.75 -> 4$. Codes
  $(9, 0, 6, 15, 3, 11, 5, 4)$.

  (c) $hat(x) = 0.24 c - 1.2$: $(0.96, -1.2, 0.24, 2.4, -0.48, 1.44, 0.0, -0.24)$. Errors
  $(0.06, 0, 0.06, 0, 0.02, 0.06, 0, 0.06)$.

  (d) Largest error 0.06 $<= s \/ 2 = 0.12$. The minimum and maximum are reproduced exactly (codes 0 and 15), as
  they always are in this scheme when the metadata is exact.
]

#solution[
  (a) Pairs (low, high): $(9, 0) -> "0x09"$; $(6, 15) -> "0xF6"$; $(3, 11) -> "0xB3"$; $(5, 4) -> "0x45"$. The
  high nibble is the *odd* element, so it is written first in hexadecimal.

  (b) The byte at the lower address (0x09) is the low byte, so `w` $= "0xF609"$. Then `w & 0xF` $= 9$,
  `(w >> 4) & 0xF` $= 0$, `(w >> 8) & 0xF` $= 6$, `w >> 12` $= 15$: elements 0, 1, 2, 3 in order, each then
  decoded as `float(code) * s + z`. The 16-bit load gives the same four codes as two byte loads would, with one
  instruction instead of two.
]

#solution[
  (a) $D = 64$: fp16 $2 dot 2 dot 64 = 256$. int8 g32: $64 + 4 dot 2 = 72$ per tensor, 144 for K + V. int4 g32:
  $32 + 8 = 40$, so 80. k8v4: $72 + 40 = 112$. All match.

  (b) Per layer, fp16: $8 dot 512 = 4096$ bytes per token; k8v4: $8 dot 224 = 1792$ bytes.

  (c) int4 g64 at $D = 128$: $64 + 4 dot 2 = 72$ per tensor, 144 for K + V; $144 \/ 512 = 28.1%$ of fp16;
  $4 + 32 \/ 64 = 4.5$ bits per element.
]

#solution[
  (a) NLLs: $-ln 0.9 approx 0.105$ three times and $-ln 0.001 approx 6.908$; mean
  $(3 dot 0.105 + 6.908) \/ 4 approx 1.806$ nats; perplexity $e^(1.806) approx 6.09$ (the geometric-mean
  probability is $approx 0.164$). The arithmetic-mean probability is $(2.7 + 0.001) \/ 4 approx 0.675$, which
  would suggest a "perplexity" of only $1 \/ 0.675 approx 1.48$: one near-impossible token dominates the
  geometric mean but barely moves the arithmetic one.

  (b) The geometric-mean probability is $1 \/ "PPL"$, so it fell by $3280.48 \/ 22.59 approx 145$. The mean NLL
  rose by $ln 145 approx 4.98$ nats (from $ln 22.59 approx 3.12$ to $ln 3280.48 approx 8.10$).

  (c) The probability of a whole text is the *product* of the per-token probabilities; its log is the sum of the
  log-probabilities, so the mean NLL is the per-token share of the log-probability of the text. A mean of
  probabilities would let a few confident hits hide many near-zero ones; with logs, one probability near 0 costs a
  large penalty, as it should for a model that called the actual text nearly impossible.
]

#solution[
  (a) Let $t = (x - tilde(z)) \/ tilde(s)$. If the clip does not act, $c = "round"(t)$ and $|t - c| <= 1 \/ 2$, so
  $|x - (c tilde(s) + tilde(z))| = tilde(s) |t - c| <= tilde(s) \/ 2$ (ignoring the fp32 rounding of the
  division, which is far smaller).

  (b) If the clip acts at the bottom, $"round"(t) < 0$, so $x < tilde(z)$ and $c = 0$: the error is
  $tilde(z) - x <= tilde(z) - "lo" <= |"lo" - tilde(z)|$. If it acts at the top, $c = 2^b - 1 =: m$ and $x > tilde(z) + m tilde(s)$:
  the error is $x - tilde(z) - m tilde(s) <= "hi" - tilde(z) - m tilde(s) = ("lo" - tilde(z)) + m (s - tilde(s))$
  using $"hi" = "lo" + m s$; this is at most $|"lo" - tilde(z)| + m |s - tilde(s)|$. Together with (a), the stated
  maximum bounds every case.

  (c) Between 512 and 1024, consecutive fp16 numbers are $2^9 dot 2^(-10) = 0.5$ apart. Take a group with values
  in $[1000.3, 1000.31]$: $"lo" = 1000.3$ rounds to $tilde(z) = 1000.5$, an error of 0.2, while $s = 0.01 \/ 15$.
  Every code is 0 (all $t < 0$), and every element decodes to 1000.5: error about 0.2, three hundred times the step.
  The term $|"lo" - tilde(z)|$ is at most half an fp16 gap at $|"lo"|$, i.e. about $|"lo"| dot 2^(-11)$; it dominates
  only when a group's range is tiny compared with its offset from zero. Keys and values have per-group ranges of the
  same order as their magnitudes (they straddle zero), so the relative fp16 error of the zero point is small
  compared with the step.
]

#solution[
  (a) As in @sec:q3-why: the factor $e^(Delta_ell)$ and the ratio of sums each lie in $[e^(-Delta), e^Delta]$.

  (b) Original: $e^1, e^0, e^(-1) = 2.718, 1, 0.368$, sum 4.086, weights $(0.665, 0.245, 0.090)$. New:
  $2.718, 1.649, 0.368$, sum 4.735, weights $(0.574, 0.348, 0.078)$. $Delta = 0.5$, $e^(2 Delta) = 2.718$. Ratios
  $0.574 \/ 0.665 = 0.86$, $0.348 \/ 0.245 = 1.42$, $0.078 \/ 0.090 = 0.86$; all lie in $[0.368, 2.718]$.

  (c) $Delta o = 0.665 dot 0.1 - 0.245 dot 0.1 + 0.090 dot 0.1 = 0.051$, below the bound 0.1 (the largest
  error), and smaller still because the errors partly cancel. Original output
  $0.665 + 0.490 + 0.270 = 1.425$; for comparison the key perturbation of (b) moves it to
  $0.574 + 0.696 + 0.234 = 1.504$, by 0.079 — larger, from a score shift of only 0.5.

  (d) After scaling, $norm(bold(q))_1 = sum_d |q_d| \/ sqrt(D) approx sqrt(2 \/ pi) dot sqrt(D)$, since
  $|q_d|$ averages $sqrt(2 \/ pi)$ for a standard-normal $q_d$; so the worst-case bound grows like $sqrt(D)$. The
  typical error, with independent random-sign element errors of variance $sigma_epsilon^2$, has variance
  $sigma_epsilon^2 sum_d q_d^2 \/ D approx sigma_epsilon^2$, independent of $D$. That is why attention divides
  by $sqrt(D)$: it keeps typical score errors, like the scores themselves, independent of the head dimension.
]

#solution[
  (a) $G = 8$: lo $-0.6$, hi 40, $s = 40.6 \/ 15 = 2.707$. Every non-outlier has $(x + 0.6) \/ s <= 1.1 \/ 2.707 = 0.41$,
  code 0, decoded $-0.6$; the worst is $0.5 -> -0.6$, error 1.1. $G = 4$: group $(0.5, -0.3, 40, 0.2)$ has lo
  $-0.3$, $s = 40.3 \/ 15 = 2.687$; 0.5 and 0.2 get code 0 and decode to $-0.3$, errors 0.8 and 0.5. Group
  $(-0.6, 0.1, 0.4, -0.2)$ has $s = 1.0 \/ 15 = 0.067$, errors at most 0.033. Worst: 0.8. $G = 2$: every group has
  two elements, which are its min and max, and both are reproduced exactly: error 0.

  (b) $4 + 32 \/ G$: 8 bits ($G = 8$), 12 bits ($G = 4$), 20 bits ($G = 2$) — more than fp16's 16.

  (c) With an outlier, smaller groups confine the damage to the outlier's own group ($G = 4$ saves the second
  half of the row). But $G = 2$ is "lossless" only because it stores more metadata than data: the limit of tiny
  groups is storing every number in fp16 (twice). In practice one picks the largest group whose accuracy is
  acceptable on real data (here 32 of 128), and handles outliers by a different layout (Exercise 11) or more bits
  (k8v4), not by shrinking groups.
]

#solution[
  (a) $b \/ beta$: `int8_g32` $75497472 \/ 83.6 "GB/s" approx 903$ µs, speed-up $1674.5 \/ 903 approx 1.85$;
  `int4_g128` $approx 426$ µs, $approx 3.93$; `k8v4_g32` $approx 702$ µs, $approx 2.38$. Measured: 1.30, 1.38, 1.28.
  The quantized kernels do not come close to their byte time.

  (b) $n = H_"kv" L = 8 dot 32768 = 262144$ rows; $w approx 1212.9 "µs" \/ 262144 approx 4.63$ ns per row
  (an upper bound on the floor, since the kernel is at it or above it).

  (c) Every quantized format's byte time on this shape ($80 \/ 83.6 approx 0.96$ to $144 \/ 83.6 approx 1.72$ ns
  per row) is far below its measured 3.42–3.58 ns, so the model says those times *are* the work floor:
  $w approx 3.42$ ns for the fastest format. The best speed-up this kernel can give is therefore about
  $3.14 \/ 3.42 approx 0.92$: *no* format can be faster than fp16 on this shape with this kernel, although the
  fp16 kernel is at the roof. Indeed the measured best is 0.92.

  (d) Per row, each format now takes about $max(b_"row" \/ beta, w \/ 2)$, where $b_"row"$ is its K + V bytes
  per row (@tbl:q3-memory), and the fp16 kernel takes at least its byte time $4D \/ beta$ (its own work floor
  halves too, so it reaches the roof everywhere). At $L = 32768$:
  - Llama-3-8B: halved floor $approx 2.3$–$2.5$ ns. int8 g32: bytes $288 \/ 83.6 approx 3.44$ ns dominate, speed-up
    $approx 6.12 \/ 3.44 approx 1.8$. int4: bytes 1.6–1.9 ns, floor dominates, speed-up $approx 6.12 \/ 2.4 approx 2.5$.
  - Qwen2.5-1.5B: halved floor $approx 4.0$–$4.3$ ns, above every format's byte time (at most 3.44 ns), so all
    formats gain about $6.12 \/ 4.1 approx 1.5$.
  - Llama-3.2-1B (floor 3.42–3.58 ns, halved to about 1.7–1.8 ns): int8 g32 bytes $144 \/ 83.6 approx 1.72$ ns,
    about equal to the floor, so the speed-up is about $3.06 \/ 1.75 approx 1.7$.
  So every shape would gain, the 128-dimensional ones most from int4. These are predictions of a two-term model,
  to be checked by measurement.
]

#solution[
  (a) The fake path uses the trusted stock attention and only changes the numbers in the cache. Since it reproduces
  the collapse, the numbers themselves — the quantization — cause it; our kernel merely computes attention on them
  correctly. Had fake given 23 while ours gave 3280, quantization would be harmless and the kernel's int4 path would
  be buggy (a nibble order or group index error): we would turn to the dequantized-reference tests of
  #_sec("Testing").

  (b) Without teacher forcing, each variant generates its own text; after the first disagreement the variants are
  predicting different texts and their perplexities and agreements are no longer comparable position by position.

  (c) The fake path rounds the dequantized values to the model's dtype before attention, and it uses MLX's attention
  implementation (different summation order, different precision of intermediate results) instead of our kernel,
  which decodes in fp32 registers. Also, the fake cache quantizes the prefill tokens before the prefill attention
  uses them, while our cache hands the prefill attention the unquantized tokens.

  (d) Vary one thing at a time while keeping the rest at the reference: quantize V only in some layers (which
  layers matter?), vary the group size for V only, and compute the per-channel statistics of V to look for outliers.
  If no layer stands out, compare int8 V under fake and real paths to rule out the kernel again.
]

#solution[
  (a) Codes $D = 128$ bytes per tensor plus one fp16 scale per group: $128 + 2 dot 4 = 136$; K + V 272 bytes (vs 288
  asymmetric).

  (b) Range $[-1, 1]$: symmetric $s = 1 \/ 127 approx 0.00787$; asymmetric $s = 2 \/ 255 approx 0.00784$ — equal to
  within 0.4%. Range $[0, 2]$: symmetric $s = 2 \/ 127 approx 0.0157$; asymmetric $2 \/ 255 approx 0.00784$ —
  symmetric is twice as coarse, because half of its codes (the negative ones) are never used. Symmetric is worse
  whenever a group's range is far from centred on 0; at worst by a factor of about 2.

  (c) One possible solution:
  #_solcode[```python
  def quantize_sym(x, group_size):
      *lead, D = x.shape
      g = x.astype(mx.float32).reshape(*lead, D // group_size, group_size)
      scale = (mx.abs(g).max(axis=-1, keepdims=True) / 127).astype(mx.float16)
      s32 = mx.where(scale == 0, 1.0, scale.astype(mx.float32))
      c = mx.clip(mx.round(g / s32), -127, 127).astype(mx.int8)
      return c.reshape(*lead, D), scale[..., 0]

  def dequantize_sym(c, scale, group_size):
      *lead, D = c.shape
      g = c.astype(mx.float32).reshape(*lead, D // group_size, group_size)
      return (g * scale.astype(mx.float32)[..., None]).reshape(*lead, D)

  def test_sym_error_bound():
      x = mx.random.normal((4, 8, 64, 128))
      c, s = quantize_sym(x, 32)
      err = mx.abs(dequantize_sym(c, s, 32) - x).reshape(4, 8, 64, 4, 32)
      half = s.astype(mx.float32)[..., None] / 2
      assert mx.all(err <= half * (1 + 1e-3) + 1e-6).item()
  ```]
  The small slack in the test covers the fp16 rounding of the scale (Exercise 5).

  (d) Load signed codes and drop the zero point:
  #_solcode[```cpp
  vec<char, E> c =
      *reinterpret_cast<const device vec<char, E>*>(data + row_bytes_off + d0);
  for (int e = 0; e < E; ++e) out[e] = float(c[e]) * s;
  ```]
  The kernel also stops loading `kz` and `vz`, saving two loads per row per lane.
]

#solution[
  (a) Each channel gets its own step, computed from that channel's values over $T$ tokens. The layer-0 outlier
  channel (up to 321) gets a large step; the ordinary channels (up to about 4.47) get steps of about
  $8.94 \/ 15 approx 0.6$ at int4 — the outlier no longer shares a group with them.

  (b) Keep a residual buffer of up to $T$ most recent tokens' keys in fp16; when it holds $T$ tokens, quantize them
  as one block of $T$ tokens × $D$ channels (one scale and zero per channel) and empty the buffer. The kernel reads
  the quantized blocks and the fp16 residual. Storage per token per KV head for keys: codes $128 \/ 2 = 64$ bytes;
  metadata $D dot 4 = 512$ bytes per block of 32 tokens, i.e. 16 bytes per token. That is 80 bytes, as for per-token
  int4 g32. The residual adds at most $T dot 2 D = 8192$ bytes per KV head per layer, independent of $L$.

  (c) Scales are indexed by (token block, channel) instead of (row, group):
  `ks[((row / T) * D) + d]` for a contiguous cache in which rows of one KV head are consecutive (with the
  token-block index computed per KV head). In a paged cache, $T$ should divide the block size so a scale block never
  spans two cache blocks.

  (d) Each lane now needs a *different* scale and zero for each of its $E$ elements (one per channel) instead of
  one per group: more metadata loads per row, which raises exactly the per-row work that bug \#21 showed is the
  limit. (These per-channel scales are, however, the same for all $T$ rows of a block and could be kept in
  registers while a lane walks through the block.)
]

#solution[
  (a) Counting each MLX call that creates an array (reshape and `astype` included), lines 39–53 of `quant.py` for
  `bits = 8`: `astype`, `reshape`, `min`, `max`, subtract, divide, `astype` (scale), `astype` (zero), compare,
  `astype`, `where`, `astype` (zero to fp32), subtract, divide, `round`, `clip`, `astype` (uint8), `reshape`, and
  the two slices `scale[..., 0]`, `zero[..., 0]` on line 53: about 20. `append` calls it twice and does 3 slice assignments
  per pool: about $2 dot (20 + 3) = 46$ operations per layer per token. (Counting only operations that launch GPU
  work, reshapes and views drop out and the number is smaller; the order of magnitude is "dozens".)

  (b) Remaining per-token excess $2.19 - 0.63 approx 1.6$ ms over 28 layers: $approx 56$ µs per append, or about
  1.2 µs per operation. Assumptions: the kernel slowdown measured in isolation (one layer, hot GPU, batched calls)
  carries over to the model; nothing else in the step changed; the fp16 and int8 e2e runs were measured under the
  same conditions (same file, AC power, quiet machine). The estimate is a plausibility check, not a measurement.

  (c) One SIMD-group per (KV head, tensor) row: 4 SIMD-groups for the K and V rows of Qwen's 2 KV heads, in one
  launch. The 32 lanes hold the row's 128 values, 4 per lane, so each group of 32 elements belongs to 8 consecutive
  lanes. Each lane takes the min and max of its 4 values; three butterfly shuffle steps among its 8 lanes (e.g.
  `simd_shuffle_xor` with offsets 1, 2, 4) give every lane its group's min and max. Each lane then computes the
  fp16 scale and zero (exactly as `quantize` does: round them to fp16 first), its 4 codes, and writes them; one lane
  per group writes the scale and zero. Bytes per layer per token (int8): read $2 dot 2 dot 128
  dot 2 = 1024$ bytes of fp16 K and V; write $2 dot 2 dot (128 + 4 dot 4) = 576$ bytes. A single launch moving
  about 1.6 KB replaces dozens of operations.
]
]
