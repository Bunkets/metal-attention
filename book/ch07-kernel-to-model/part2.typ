// part2.typ — Chapter 7, second part: integrating a custom op into mlx-lm (mlx_lm_patch.py walkthrough:
// the seam, the patched helper and its routing rule, MetalKVCache, MetalQuantKVCache, bug #19, idempotent and
// reversible patching), verifying correctness end to end (teacher forcing, logits, perplexity, top-1 agreement,
// tests/test_integration.py, what is NOT covered, quantized caches' quality recap from Ch. 5), and the
// examples/generate.py walkthrough.
// Listings: `git show 8b8b894:<path>`, verbatim, line ranges stated in each caption.
// Numbers: results/kv_quant_quality.json (quality) and results/e2e.json (only kv_cache_bytes, used to check the
// capacity arithmetic), or arithmetic on those and on the shapes in the code, shown in the text. No timing
// numbers appear in this part (speed is part 3).
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check
#import "@preview/cetz:0.4.2"

// One code size for every listing of this part.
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
  inset: (x: 5pt, y: 3.5pt),
  ..cells,
))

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

// Thin space for digit groups in numbers: 22 020 096.
#let thout = h(0.12em)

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

= Integrating a custom op <sec:k2-integrate>

We now have two things that work separately. On one side, mlx-lm, a library we did not write, runs
Qwen2.5-1.5B-Instruct-4bit and every other supported model end to end: tokenizer, weights, 28 transformer blocks,
the LM head, sampling. On the other side, our decode kernels from Chapters 3 and 5 compute one attention step given
a query and a KV cache, and their unit tests say they compute it correctly. This section joins the two. The goal is
precise: *every decode-step attention call of the model should run our kernel, every other call should run exactly
what it ran before, and we should not edit a single line of mlx-lm.*

There are three ways to change what a library does without owning it.

+ *Fork it.* Copy mlx-lm's source into our repository and edit `models/qwen2.py`. This is the most direct, and the
  worst to maintain: every mlx-lm release must be merged by hand, and our copy silently diverges.
+ *Rewrite the model.* Write our own `Qwen2Model` class that loads mlx-lm's weights and calls our kernel. This
  duplicates hundreds of lines of model code (embeddings, RoPE, the MLP, the norms) for the sake of one function call.
+ *Monkey-patch it.* At run time, after the library is imported, rebind the name of one of its functions to our own
  function — the technique #_sec("How mlx-lm runs attention") introduced as *monkey-patching*.

We take option 3, because the seam is small: #_sec("How mlx-lm runs attention") showed that every attention call of
the two model families we support goes through one helper function. All the code of this section
is in one file, `src/metal_attention/integration/mlx_lm_patch.py` (156 lines at commit `8b8b894`). We read it top to
bottom, except that we postpone the cache class `MetalQuantKVCache` until we have seen how the patched helper uses it.

== The seam: a name in a module's namespace <sec:k2-seam>

The module docstring (lines 3–8 of the file) records what we learned about mlx-lm 0.32.2: each model's `Attention`
module calls `scaled_dot_product_attention(queries, keys, values, cache=..., scale=..., mask=...)`, and that helper
is *imported from* `mlx_lm.models.base` *into* the model's module, e.g. `mlx_lm.models.qwen2`. The second half of
that sentence decides where we must patch, and it rests on how Python's names work.

A Python module is, at run time, an object with a dictionary of names, its *namespace*. A statement
`def f(): ...` in `base.py` creates a function object and binds the name `f` in `base`'s namespace to it. A statement
`from .base import f` in `qwen2.py` does *not* create a link from `qwen2` to `base`; it looks up `base.f` once, at
import time, and binds a *second, independent* name `f` in `qwen2`'s namespace to the same function object. From then
on the two names are like two variables that happen to hold the same reference. Finally, when a function defined in
`qwen2.py` (here `Attention.__call__`) uses the global name `f`, Python looks `f` up in `qwen2`'s namespace *at the
moment of the call*, every call.

These three facts have two consequences, drawn in @fig:k2-namespaces:

- Assigning `mlx_lm.models.base.scaled_dot_product_attention = ours` would change nothing that matters: `qwen2`'s
  own name still holds the old function object, and that is the name `Attention.__call__` looks up.
- Assigning `mlx_lm.models.qwen2.scaled_dot_product_attention = ours` takes effect at the *next* attention call,
  even for model objects created before the assignment, because the lookup happens per call.

So we patch *per model module*: once in `mlx_lm.models.qwen2`, once in `mlx_lm.models.llama` (the two families whose
modules we checked; extending the list to another family is an exercise in #_sec("Exercises")).

#figure(
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let t(s, body) = text(size: s, body)
    let arr = (mark: (end: ">", size: 0.14), stroke: 0.7pt + ink-2)
    let hot = (mark: (end: ">", size: 0.14), stroke: 1.1pt + accent)
    // (a) before
    content((0, 4.55), t(7.5pt)[*(a) after import, before patching*], anchor: "west")
    for (i, m) in ((0, "base"), (1, "qwen2"), (2, "llama")) {
      let y = 3.6 - i * 1.05
      rect((0, y - 0.38), (3.3, y + 0.38), fill: rgb("#f3f2ee"), stroke: 0.5pt + ink-2)
      content((0.12, y + 0.18), t(6.2pt, text(fill: ink-2)[module #raw("mlx_lm.models." + m)]), anchor: "west")
      content((0.12, y - 0.13), t(6.8pt)[`scaled_dot_product_attention`], anchor: "west")
      line((3.3, y - 0.13), (4.55, 2.55 + 0.0), ..arr)
    }
    rect((4.6, 2.2), (6.9, 2.9), fill: white, stroke: 0.6pt + ink-2)
    content((5.75, 2.68), t(6.5pt)[function object])
    content((5.75, 2.40), t(6.5pt)[mlx-lm's helper])
    // (b) after
    let ox = 8.2
    content((ox, 4.55), t(7.5pt)[*(b) after* `patch_mlx_lm()`], anchor: "west")
    for (i, m) in ((0, "base"), (1, "qwen2"), (2, "llama")) {
      let y = 3.6 - i * 1.05
      rect((ox, y - 0.38), (ox + 3.3, y + 0.38), fill: if i == 0 { rgb("#f3f2ee") } else { accent-soft },
        stroke: 0.5pt + if i == 0 { ink-2 } else { accent })
      content((ox + 0.12, y + 0.18), t(6.2pt, text(fill: ink-2)[module #raw("mlx_lm.models." + m)]), anchor: "west")
      content((ox + 0.12, y - 0.13), t(6.8pt)[`scaled_dot_product_attention`], anchor: "west")
    }
    // base -> original
    rect((ox + 4.4, 3.25), (ox + 6.9, 3.95), fill: white, stroke: 0.6pt + ink-2)
    content((ox + 5.65, 3.73), t(6.5pt)[mlx-lm's helper])
    content((ox + 5.65, 3.45), t(6.0pt, text(fill: ink-2)[(also kept in `_originals`)]))
    line((ox + 3.3, 3.47), (ox + 4.35, 3.6), ..arr)
    // qwen2, llama -> patched wrappers
    rect((ox + 4.4, 2.2), (ox + 6.9, 2.9), fill: accent-soft, stroke: 0.6pt + accent)
    content((ox + 5.65, 2.68), t(6.5pt)[patched wrapper])
    content((ox + 5.65, 2.40), t(6.0pt, text(fill: ink-2)[for qwen2]))
    rect((ox + 4.4, 1.15), (ox + 6.9, 1.85), fill: accent-soft, stroke: 0.6pt + accent)
    content((ox + 5.65, 1.63), t(6.5pt)[patched wrapper])
    content((ox + 5.65, 1.35), t(6.0pt, text(fill: ink-2)[for llama]))
    line((ox + 3.3, 2.42), (ox + 4.35, 2.5), ..hot)
    line((ox + 3.3, 1.37), (ox + 4.35, 1.45), ..hot)
    // wrappers -> original (fallback)
    line((ox + 6.9, 2.55), (ox + 7.35, 2.55), (ox + 7.35, 3.6), (ox + 6.95, 3.6), mark: (end: ">", size: 0.12),
      stroke: (paint: ink-2, thickness: 0.6pt, dash: "dashed"))
    line((ox + 6.9, 1.5), (ox + 7.35, 1.5), (ox + 7.35, 2.5), stroke: (paint: ink-2, thickness: 0.6pt, dash: "dashed"))
    content((ox + 7.45, 3.0), t(5.8pt, text(fill: ink-2)[fallback]), anchor: "west")
  }),
  caption: [Names and objects. (a) `from .base import scaled_dot_product_attention` gives each model module its
    own name for the same function object. (b) Patching rebinds the names in `qwen2` and `llama` only; each wrapper
    holds a reference to the original (dashed) and calls it for everything that is not a decode step on one of our
    caches. The name in `base` is untouched — and rebinding it would not have reached the models.],
) <fig:k2-namespaces>

#key-idea[
  To monkey-patch a function, rebind the name *the caller looks up*, in the namespace where the caller looks it up.
  `from m import f` copies a reference; patching `m.f` afterwards does not reach the copy.
]

== The module header and `MetalKVCache` <sec:k2-header>

#code-listing("src/metal_attention/integration/mlx_lm_patch.py", lines: "33–40")[
#numbered(33)[
```python
PATCHED_MODULES = ("mlx_lm.models.qwen2", "mlx_lm.models.llama")
_originals: dict[str, object] = {}


class MetalKVCache(KVCache):
    """mlx-lm's KVCache, tagged so the patched attention routes decode to our kernels."""

    metal_attention = True
```]] <lst:k2-header>

Line 33 lists the modules we patch, by their import names (strings, so that they can be imported on demand with
`importlib.import_module`). Line 34 is the patch's only state: a dictionary from module name to the function object
that name held before we patched it. It is what makes the patch reversible (@sec:k2-idempotent).

Lines 37–40 are the whole fp16 cache. `MetalKVCache` *is* mlx-lm's `KVCache` — it inherits every method — plus one
class attribute, `metal_attention = True`. That attribute is a *tag*: it changes no behaviour of the cache itself;
it exists only so the patched helper can ask "is this one of ours?" (line 102 below). Why not simply use mlx-lm's
`KVCache` and route every decode call to our kernel? Because then there would be no way to run the *stock* path in
the same process for comparison, and every benchmark and test of this chapter compares the two side by side. With the
tag, the choice of path is made per model run, by which cache objects we pass in.

Because `MetalKVCache` inherits `update_and_fetch`, its storage is exactly mlx-lm's (#_sec("How mlx-lm runs attention")): two arrays
`keys` and `values` of shape $(B, H_"kv", "cap", D)$, where the *capacity* `cap` grows by whole chunks of 256 slots
(it is a multiple of 256 in every run of this chapter, because prefill chunks are 2048 tokens and decode adds one
token at a time), and an integer `offset` that counts the valid tokens. Our kernels read the buffer directly and
are told the number of valid rows. @fig:k2m-capacity checked the growth rule against `kv_cache_bytes` at every
length of the benchmark: in every decode step, `offset` $<$ `cap`, so the buffer always has unused rows at the end,
and the attention must be told where the valid rows stop.

#check[
  A prompt of 300 tokens is prefilled into a fresh `MetalKVCache`, then 250 tokens are decoded. What is the final
  capacity, and how many bytes does the fp16 cache of the whole model occupy? _(Answer: the prefill allocates
  $ceil(300 \/ 256) dot 256 = 512$ rows; the cache must hold $300 + 250 = 550$ tokens, so it grows once, to 768 rows:
  $768 dot 28 thout 672 = 22 thout 020 thout 096$ bytes, 21 MiB — the same as the $L = 512$ run above.)_
]

== The patched helper: the routing rule <sec:k2-route>

Here is the function that every attention call of a patched model now goes through.

#code-listing("src/metal_attention/integration/mlx_lm_patch.py", lines: "100–111")[
#numbered(100)[
```python
def _make_patched(original):
    def scaled_dot_product_attention(queries, keys, values, cache, scale, mask, sinks=None):
        if queries.shape[2] == 1 and sinks is None and getattr(cache, "metal_attention", False):
            if isinstance(cache, MetalQuantKVCache):
                return quant_decode(cache.q, queries, scale=scale)
            return att.decode_attention(queries, cache.keys, cache.values, scale=scale, length=cache.offset)
        if sinks is None:
            return original(queries, keys, values, cache=cache, scale=scale, mask=mask)
        return original(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)

    scaled_dot_product_attention.__wrapped__ = original
    return scaled_dot_product_attention
```]] <lst:k2-patched>

*Line 101: same signature.* The wrapper accepts exactly the arguments mlx-lm's helper accepts, with the same names
and the same default for `sinks`, so the model code cannot tell the difference. When it is called, the model's
`Attention` module has already projected the input into queries, keys and values, applied RoPE, and called
`cache.update_and_fetch(keys, values)`, which wrote the new token's key and value into the cache and *advanced*
`cache.offset`. So inside the wrapper, `cache.offset` already counts the token being decoded. Hold on to that fact;
@sec:k2-why-e2e shows what an off-by-one here would do.

*Line 102: the routing rule.* Our kernel is used if and only if three conditions hold.

+ `queries.shape[2] == 1`: one query token. Queries arrive as $(B, H_q, n, D)$ — batch, query heads, tokens,
  head dimension — and $n = 1$ is the definition of a decode step. A prefill (all the prompt's tokens at once, #_sec("Anatomy"))
  has $n > 1$ and needs a causal mask over an $n times L$ score matrix; our decode kernels compute one query row per
  head and know nothing about masks. For a single query at the newest position the causal mask hides nothing — every
  earlier key is in the past — so ignoring `mask` at $n = 1$ loses nothing.
+ `sinks is None`: mlx-lm's helper accepts optional *attention sinks*, an extra per-head term some model families add
  to the softmax. Our kernels do not implement it, so any call that carries sinks goes to the original.
+ `getattr(cache, "metal_attention", False)`: the cache carries our tag. `getattr` with a default is deliberate:
  `cache` may be any of mlx-lm's cache classes, or `None` when a model runs without a cache, and
  `getattr(None, "metal_attention", False)` is simply `False`. An `isinstance` test would also work for our two
  classes, but the tag lets *any* class opt in by declaring the attribute — the same duck typing mlx-lm itself uses,
  as bug \#19 will show from the other side.

*Lines 103–105: which of our kernels.* For a quantized cache, `quant_decode` (Chapter 5) runs the fused-dequantization
kernel on the cache's internal `QuantKVCache` object `cache.q`. For `MetalKVCache`, `att.decode_attention` is called on
`cache.keys` and `cache.values` — the *whole* preallocated buffers of shape $(B, H_"kv", "cap", D)$ — with
`length=cache.offset`. Notice what is *not* used: the arguments `keys` and `values`, the slice
`keys[..., :offset, :]` that `update_and_fetch` returned — the view that would be copied on every step
(#_sec("How mlx-lm runs attention")). The kernel strides by `cap` rows between heads and stops at `length`.

Inside `decode_attention`, the "auto" variant then picks the kernel by length, exactly as in Chapter 3: version 1
(`online`, one kernel launch) when `length` $lt.eq 2048$, version 6 (`split_gqa_tg_vec`, split-K plus a merge
launch) above. Both accept a `length` smaller than the buffer.

*Lines 106–108: everything else goes to the original*, with the arguments it would have received without the patch.
The two branches differ only in whether `sinks` is passed on; when the model did not pass it, we do not either, so
the original sees the very same call as before.

*Line 110: `__wrapped__`.* Setting the attribute `__wrapped__` on a wrapper to the function it wraps is a standard
Python convention (`functools.wraps` does it, and `inspect.unwrap` follows it). We use it in a test to check that the
installed wrapper wraps the right function (@lst:k2-test-patch).

@fig:k2-route summarizes the decision; @tbl:k2-route traces it for the calls a short generation makes.

#figure(
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let t(s, body) = text(size: s, body)
    let arr = (mark: (end: ">", size: 0.13), stroke: 0.7pt + ink-2)
    let bx(x0, y0, x1, y1, body, f: white, s: ink-2) = {
      rect((x0, y0), (x1, y1), fill: f, stroke: 0.6pt + s, radius: 0.06)
      content(((x0 + x1) / 2, (y0 + y1) / 2), t(6.6pt, body))
    }
    bx(0, 5.2, 4.2, 5.9, [`Attention.__call__` (qwen2 / llama): \ project, RoPE, `cache.update_and_fetch`])
    line((2.1, 5.2), (2.1, 4.75), ..arr)
    bx(0, 4.05, 4.2, 4.75, [patched `scaled_dot_product_attention`], f: accent-soft, s: accent)
    line((2.1, 4.05), (2.1, 3.6), ..arr)
    bx(0, 2.6, 4.2, 3.6, [$n = 1$ #h(0.3em) and #h(0.3em) no sinks \ and `cache.metal_attention`?], f: rgb("#f3f2ee"))
    // no -> original
    line((0.6, 2.6), (0.6, 1.65), ..arr)
    content((0.7, 2.15), t(6pt, text(fill: ink-2)[no]), anchor: "west")
    bx(-0.6, 0.0, 2.3, 1.65, [original helper \ (mx.fast SDPA, or mlx-lm's \ quantized path if the \ cache has `.bits`)])
    // yes
    line((4.2, 3.1), (5.3, 3.1), ..arr)
    content((4.75, 3.28), t(6pt, text(fill: ink-2)[yes]))
    bx(5.3, 2.6, 8.4, 3.6, [`isinstance(cache,` \ `MetalQuantKVCache)`?], f: rgb("#f3f2ee"))
    line((8.4, 3.1), (9.3, 3.1), ..arr)
    content((8.85, 3.28), t(6pt, text(fill: ink-2)[yes]))
    bx(9.3, 2.6, 13.4, 3.6, [`quant_decode(cache.q, ...)` \ fused dequant + merge (Ch. 5)], f: accent-soft, s: accent)
    line((6.85, 2.6), (6.85, 1.65), ..arr)
    content((6.95, 2.15), t(6pt, text(fill: ink-2)[no]), anchor: "west")
    bx(4.4, 0.95, 9.3, 1.65, [`decode_attention(q, cache.keys, cache.values,` \ `length=cache.offset)` (full buffer)], f: accent-soft, s: accent)
    line((6.85, 0.95), (6.85, 0.55), ..arr)
    bx(4.4, -0.15, 9.3, 0.55, [auto: v1 if `length` $lt.eq 2048$, else v6 (Ch. 3)], f: accent-soft, s: accent)
  }),
  caption: [The routing rule of @lst:k2-patched. Blue boxes run our code; everything on the left-hand "no" branch
    is exactly what the unpatched model runs.],
) <fig:k2-route>

#figure(
  placement: auto,
  _tbl(
    (auto, auto, auto, auto, 1fr),
    align: (left, left, right, right, left),
    table.header([Call], [Cache], [$n$], [`offset`], [Route]),
    [prefill of a 40-token prompt], [`MetalKVCache`], [40], [40], [original → `mx.fast` SDPA, causal mask],
    [1st decode step], [`MetalKVCache`], [1], [41], [ours: v1, `length = 41`, `cap = 256`],
    [decode at 2049 tokens], [`MetalKVCache`], [1], [2049], [ours: v6 (`length` $> 2048$)],
    [any step], [`KVCache` (stock)], [1], [any], [original (no tag)],
    [any decode step], [`MetalQuantKVCache`], [1], [any], [ours: `quant_decode`],
    [prefill], [`MetalQuantKVCache`], [40], [40], [original → `mx.fast` SDPA on the fresh fp16 K, V],
    [any step, no cache], [`None`], [any], [—], [original (`getattr(None, ...)` is `False`)],
  ),
  caption: [Tracing the routing rule. The 40-token prompt is a made-up example, chosen so that everything fits in
    the first 256-row allocation. Each row is one attention call in one layer; a real step makes 28 of them, one per
    layer, all routed the same way.],
) <tbl:k2-route>

#pitfall[
  *Late binding in closures.* Why does `_make_patched` exist at all — why not define the wrapper directly inside the
  loop of `patch_mlx_lm`? Because a nested function refers to variables of the enclosing scope *by name*, and looks
  them up when it runs, not when it is defined. A wrapper defined in a loop that referred to `_originals[name]` would
  see whatever `name` holds when it is *called* — the last module in the loop — so the qwen2 wrapper could end up
  calling llama's original. Calling a factory function gives every wrapper its own scope in which `original` is fixed
  once. `bench/e2e.py` (@lst:k2-noattn) solves the same problem the other common way, with a default argument
  `_stock=stock`, which is evaluated once, at definition time.
]

#block(breakable: false)[#code-listing("bench/e2e.py", lines: "47–66")[
#numbered(47)[
```python
@contextlib.contextmanager
def attention_disabled_for_decode():
    """TIMING ONLY: decode attention returns zeros (prefill unchanged)."""
    saved = {}
    for name in patch_mod.PATCHED_MODULES:
        mod = importlib.import_module(name)
        saved[name] = mod.scaled_dot_product_attention
        stock = patch_mod._originals[name]

        def no_attention(q, k, v, cache, scale, mask, sinks=None, _stock=stock):
            if q.shape[2] == 1:
                return mx.zeros_like(q)
            return _stock(q, k, v, cache=cache, scale=scale, mask=mask)

        mod.scaled_dot_product_attention = no_attention
    try:
        yield
    finally:
        for name, fn in saved.items():
            importlib.import_module(name).scaled_dot_product_attention = fn
```]] <lst:k2-noattn>]

@lst:k2-noattn is a second, temporary monkey-patch, used only for timing: it makes every decode-step attention return
zeros, so the benchmark can measure the time of *everything except* attention (the measurement of $f$ in @sec:e2e3-f needs this;
the model's output is garbage while it is active). It is written as a *context manager* — a `with` block — so that
the `finally` clause restores the saved functions even if the timed code raises an exception. It also restores what
was there *before* it (the patched wrappers, saved on line 53), not mlx-lm's originals, so it composes with our patch.

== `MetalQuantKVCache`: a cache mlx-lm can drive <sec:k2-quant-cache>

`MetalKVCache` could inherit everything from mlx-lm. A quantized cache cannot: its storage is codes, scales and zero
points (Chapter 5), not fp16 rows. `MetalQuantKVCache` wraps Chapter 5's `QuantKVCache` — which has a fixed capacity —
in the interface mlx-lm expects of a cache: an `offset` (the model reads it to position the new tokens' RoPE before
calling `update_and_fetch`), `update_and_fetch`, `state`, and a few small queries.

#block(breakable: false)[#code-listing("src/metal_attention/integration/mlx_lm_patch.py", lines: "43–67")[
#numbered(43)[
```python
class MetalQuantKVCache:
    """Growable int8/int4 KV cache with mlx-lm's cache interface (offset, update_and_fetch, state)."""

    metal_attention = True
    step = 256

    def __init__(self, bits: int = 8, group_size: int = 32, v_bits: int | None = None):
        # NOT named `bits` / `group_size`: mlx-lm decides a cache is ITS quantized
        # format with hasattr(cache, "bits") and would take its own code path
        # (bug #19 in PROGRESS.md).
        self.q_bits, self.q_group_size = bits, group_size
        self.q_v_bits = bits if v_bits is None else v_bits
        self.q: QuantKVCache | None = None
        self.offset = 0

    def _grow(self, B: int, Hkv: int, D: int, need: int) -> None:
        cap = -(-need // self.step) * self.step
        new = QuantKVCache(B, Hkv, D, cap, self.q_bits, self.q_group_size, v_bits=self.q_v_bits)
        if self.q is not None and self.offset > 0:
            for src, dst in ((self.q.k, new.k), (self.q.v, new.v)):
                dst.data[:, :, : self.offset] = src.data[:, :, : self.offset]
                dst.scale[:, :, : self.offset] = src.scale[:, :, : self.offset]
                dst.zero[:, :, : self.offset] = src.zero[:, :, : self.offset]
            new.length = self.offset
        self.q = new
```]] <lst:k2-qcache-a>]

*Lines 46–47.* The same tag as `MetalKVCache`, and the same growth step of 256 tokens as mlx-lm's cache.

*Lines 49–56: the constructor allocates nothing.* The cache does not know the batch size, the number of KV heads or
the head dimension until the first `update_and_fetch` shows it a key tensor, so `self.q` starts as `None`. The bit
widths are stored under the names `q_bits`, `q_group_size` and `q_v_bits`. The comment on lines 50–52 explains why
they are not called `bits` and `group_size`, which would be the obvious names; that is bug \#19 (@sec:k2-bug19).

*Lines 58–67: growing.* Line 59 rounds `need` up to a multiple of `step`: `-(-need // step)` is the ceiling of
`need / step` in integer arithmetic (Python's `//` rounds toward $-infinity$, so negating twice rounds up). Line 60
builds a new, larger `QuantKVCache`; lines 61–66 copy the valid prefix — codes, scales and zero points of K and of V —
and set the new cache's length. The old arrays become garbage once `self.q` is rebound on line 67.

*Worked example: one growth, and what growth costs.* Prefilling 512 tokens into a fresh cache calls
`_grow(..., need = 512)`: capacity $ceil(512 \/ 256) dot 256 = 512$, nothing to copy. The first decode step needs 513
rows: capacity 768, and lines 61–65 copy 512 rows of each of the six arrays. With int8 codes and groups of 32 at
$D = 128$, one row of one KV head is $128$ code bytes $+ 4$ scales $times 2$ bytes $+ 4$ zeros $times 2$ bytes $= 144$
bytes (Chapter 5), so one token in all 28 layers ($H_"kv" = 2$, K and V) costs
$
  28 dot 2 dot 2 dot 144 = 16 thout 128 "bytes".
$
The $L = 512$ int8 run of the end-to-end benchmark ends at capacity 768 like the fp16 one, and indeed
`results/e2e.json` records $12 thout 386 thout 304 = 768 dot 16 thout 128$ bytes for it.

Growth copies the whole valid prefix, which sounds expensive. Amortized, it is not: at a context of $L$ tokens, a
growth reads $L$ rows and writes them into the new buffer, and it happens once every 256 decode steps, so it moves
$2 L \/ 256$ rows per step — while the attention kernel itself reads all $L$ rows *every* step. Growth adds about
$2 \/ 256 approx 0.8%$ to the cache traffic. (mlx-lm's own `KVCache` grows in the same steps and also copies on growth.)

#block(breakable: false)[#code-listing("src/metal_attention/integration/mlx_lm_patch.py", lines: "69–97")[
#numbered(69)[
```python
    def update_and_fetch(self, keys: mx.array, values: mx.array):
        B, Hkv, n, D = keys.shape
        prev = self.offset
        if self.q is None or prev + n > self.q.cap:
            self._grow(B, Hkv, D, prev + n)
        self.q.append(keys, values)
        self.offset += n
        if n > 1 and prev > 0:
            # A prefill chunk after earlier tokens needs ALL keys for the SDPA
            # fallback: dequantize them (rare in our use: one prefill per prompt).
            k, v = self.q.dequantized()
            return k.astype(keys.dtype), v.astype(values.dtype)
        return keys, values  # decode never reads these; first prefill uses them directly

    def size(self) -> int:
        return self.offset

    def is_trimmable(self) -> bool:
        return False

    @property
    def state(self):
        if self.q is None:
            return []
        return [a for p in (self.q.k, self.q.v) for a in (p.data, p.scale, p.zero)]

    @property
    def nbytes(self) -> int:
        return 0 if self.q is None else self.q.nbytes()
```]] <lst:k2-qcache-b>]

*Lines 70–75: append.* Grow if needed, quantize the $n$ new tokens into the cache (`QuantKVCache.append` is Chapter
5's quantize-on-append), and advance `offset`. Like mlx-lm's cache, this happens *before* the attention helper runs, so
the patched helper sees the new token already in the cache.

*Lines 76–81: what to return.* mlx-lm's `Attention` module passes whatever `update_and_fetch` returns to the attention
helper as `keys` and `values`. Our patched helper ignores them for decode steps, but the *original* helper — which
handles every prefill — uses them, so they must be correct for that case. There are three cases.

#figure(
  _tbl(
    (auto, auto, 1fr),
    align: (left, left, left),
    table.header([Case], [Returned], [Why that is right]),
    [first prefill ($n > 1$, `prev` $= 0$)], [the new fp16 `keys`, `values`],
      [all keys of the sequence *are* the new ones; SDPA needs nothing else],
    [decode ($n = 1$)], [the new fp16 `keys`, `values`], [never read: the patched helper reads `cache.q`],
    [later prefill chunk ($n > 1$, `prev` $> 0$)], [all `offset` tokens, dequantized],
      [the chunk's queries must attend to the earlier tokens too, and those exist only as codes],
  ),
  caption: [The three cases of `MetalQuantKVCache.update_and_fetch` (@lst:k2-qcache-b, lines 76–81).],
) <tbl:k2-qcache-cases>

The comment on line 78 says the third case is "rare in our use". It is worth checking that claim against the code
that uses the cache. `examples/generate.py` prefills the whole prompt in one call, so it never takes the third branch.
But `bench/e2e.py` uses prefill chunking (#_sec("How mlx-lm runs attention")): it feeds a long prompt to the model in
pieces of at most 2048 tokens (`PREFILL_CHUNK`), as mlx-lm's own generation code does. For $L = 16 thout 384$ that is 8 chunks, and chunks 2 to 8 each dequantize the whole cache so far. The
benchmark only times the decode steps, so this cost is not in its numbers; but a user with long prompts would pay it.

There is also a subtle consequence of the first case: the prompt's *own* attention, during the first prefill, uses
the unquantized fp16 keys and values. Only attention computed *after* the prefill — every decode step, and later
prefill chunks — sees the quantized cache. That is the natural design (quantization error enters when the cache is
read back), but it means a quantized cache affects a long prompt less than a model that quantized everything would.

*Lines 83–97: the rest of the interface.* `size` reports the token count. `is_trimmable` returns `False`: mlx-lm can
*trim* a cache (drop its last few tokens, used for example when a reused prompt cache is longer than the new
prompt's common prefix), but only if the cache says it supports it, and ours does not implement trimming. `state`
returns the six arrays that hold the cache's contents; code that needs to *evaluate* a cache — remember that MLX is
lazy, and an assignment into an array only records work to be done — asks for `state`, as `bench/e2e.py` does after
each prefill chunk with `mx.eval([c.state for c in cache])`. `nbytes` reports the memory of the codes, scales and
zeros, at full capacity.

== Bug \#19: an attribute name is an API <sec:k2-bug19>

Chapter 5 (Section 5.14) told bug \#19: our first `MetalQuantKVCache` stored its widths as `bits` and `group_size`,
and mlx-lm's helper, which tests `hasattr(cache, "bits")` to recognize *its own* quantized caches, took its own
quantized path with our arrays and crashed in `quantized_matmul`. The routing rule explains a detail that puzzled
us at the time: only *prefill* crashed, because decode calls on our caches never reach the original helper
(@fig:k2-route). The general advice is worth repeating: before handing your object to someone else's code, search
that code for `hasattr` and `getattr` on the parameter you are filling. @sec:e2e3-bugs-lessons lists the entry with
the other bug of this milestone.

== Making the patch safe: idempotence and reversibility <sec:k2-idempotent>

#code-listing("src/metal_attention/integration/mlx_lm_patch.py", lines: "114–126")[
#numbered(114)[
```python
def patch_mlx_lm() -> None:
    """Route decode attention of supported mlx-lm models through our kernels (idempotent)."""
    for name in PATCHED_MODULES:
        mod = importlib.import_module(name)
        if name not in _originals:
            _originals[name] = mod.scaled_dot_product_attention
            mod.scaled_dot_product_attention = _make_patched(_originals[name])


def unpatch_mlx_lm() -> None:
    for name, fn in _originals.items():
        importlib.import_module(name).scaled_dot_product_attention = fn
    _originals.clear()
```]] <lst:k2-patch>

`patch_mlx_lm` imports each module (importing an already-imported module just returns it), remembers the function its
name currently holds, and installs a wrapper around it. An operation is *idempotent* if doing it twice has the same
effect as doing it once. Line 118 makes `patch_mlx_lm` idempotent: a module already in `_originals` is skipped.

Why does that matter? Patching is the kind of call that ends up in several places — a test fixture, a benchmark's
`main`, a user's script that imports a helper that also patches. Trace what would happen *without* line 118 if
`patch_mlx_lm()` ran twice, writing $f_0$ for mlx-lm's helper:

#figure(
  _tbl(
    (auto, 1fr, 1fr),
    align: (left, left, left),
    table.header([After …], [`qwen2.scaled_dot_product_attention`], [`_originals["…qwen2"]`]),
    [import], [$f_0$], [—],
    [1st patch], [$w_1 = $ wrapper of $f_0$], [$f_0$],
    [2nd patch (no guard)], [$w_2 = $ wrapper of $w_1$], [$w_1$ (overwritten!)],
    [unpatch], [$w_1$ — still patched], [— (cleared)],
  ),
  caption: [Double patching without the guard on line 118. The call path becomes $w_2 -> w_1 -> f_0$, which still
    computes the right thing (an outer wrapper that falls back calls an inner one that may route), but
    `unpatch_mlx_lm` can no longer restore $f_0$: the reference to it was overwritten.],
) <tbl:k2-double-patch>

With the guard, the second call finds the module in `_originals` and does nothing, and `unpatch_mlx_lm` restores
exactly $f_0$ and clears the dictionary, so a later `patch_mlx_lm` starts from scratch. Calling `unpatch_mlx_lm`
when nothing is patched is also harmless: the loop has nothing to iterate over. Both properties are tested:

#code-listing("tests/test_integration.py", lines: "76–86")[
#numbered(76)[
```python
def test_patch_is_reversible():
    import mlx_lm.models.qwen2 as qwen2
    from metal_attention.integration import patch_mlx_lm, unpatch_mlx_lm
    unpatch_mlx_lm()                       # start from the stock state (a fixture may have patched)
    before = qwen2.scaled_dot_product_attention
    patch_mlx_lm()
    patch_mlx_lm()                         # idempotent
    assert qwen2.scaled_dot_product_attention is not before
    assert qwen2.scaled_dot_product_attention.__wrapped__ is before
    unpatch_mlx_lm()
    assert qwen2.scaled_dot_product_attention is before
```]] <lst:k2-test-patch>

The test compares function objects with `is` (identity), not `==`: we want to know that the name holds *the same
object* as before, not an equal-looking one. Line 84 is where `__wrapped__` pays off: after two patch calls, the
installed wrapper must wrap the original *directly* — a wrapper of a wrapper would fail it.

The last two functions of the file are conveniences. `make_cache(model, kind)` (lines 129–141) returns one cache per
layer — `len(model.layers)`, 28 for our model — of the requested kind: `"stock"` (mlx-lm's `KVCache`, the
reference), `"fp16"` (`MetalKVCache`), `"int8"`, `"int4"` or `"k8v4"` (`MetalQuantKVCache` with 8-bit keys and 4-bit
values, the format Chapter 5 recommended). `cache_nbytes` (lines 144–151) adds up the cache memory of a model, at
full capacity: for the fp16 kinds the `keys` and `values` buffers, for the quantized kind its `nbytes`.

#check[
  (a) A colleague adds `patch_mlx_lm()` at the top of a module that your script imports, and your script calls
  `patch_mlx_lm()` too. Is the model's behaviour affected? (b) Would patching `mlx_lm.models.base` instead have been
  enough for Qwen? _(Answers: (a) no — the second call is a no-op (line 118). (b) No — `qwen2` holds its own reference
  to the helper, bound at import time, and `Attention.__call__` looks up `qwen2`'s name (@fig:k2-namespaces).)_
]

= Verifying correctness end to end <sec:k2-verify>

Our decode kernels were tested in Chapters 3 and 5 against a float64 reference on random inputs, to tolerances of a
few units in the last place of fp16. Why test again? Because those tests check the kernel *given correct inputs*.
Integration bugs live in the inputs.

== What kernel tests cannot catch <sec:k2-why-e2e>

Here are mistakes that the patch of the previous section could have contained, every one of which passes every kernel
unit test:

- *Off by one in `length`.* Suppose the wrapper passed `length=cache.offset - 1` — say, because its author believed
  the helper runs *before* `update_and_fetch`. Each decode step would then attend to every token *except the one
  being decoded*. The kernel would compute that wrong attention perfectly. And the model might well still produce fluent,
  plausible text: the newest token's own key and value are one entry among hundreds in the softmax, so the damage
  could show up only as a quiet loss of quality.
- *The wrong scale.* mlx-lm passes the attention scale explicitly ($1 \/ sqrt(D)$ for these models); a wrapper that
  forgot to forward `scale` would get the kernel's default, also $1 \/ sqrt(D)$ — the same value here, so the bug
  would surface only on a model with a different scale.
- *A stale cache.* If the buffer our kernel read were not the one `update_and_fetch` had just written (after a
  growth, `cache.keys` is a new array), we would read old data.
- *Shapes.* Queries arrive as $(B, H_q, 1, D)$ but our kernels think in $(B, H_q, D)$; a reshape that silently
  transposed heads and batch would be invisible at batch size 1.

The lesson of the first item is unpleasant but important: *a plausible output is not evidence of a correct
one.* A language model degrades gracefully, which makes it a poor detector of its own bugs. We need a test that
compares numbers, position by position, against a trusted reference: mlx-lm's own path.

== Teacher forcing, logits and perplexity: a recap <sec:k2-tf>

Chapter 5 (the section "Accuracy on a real model") built the measuring instrument we need; we recall it briefly.
*Teacher forcing* runs the model over a fixed text, feeding at every position the token that is *in the text*, not
the one the model would have chosen. Every variant of the model then sees identical inputs at every position, so
their outputs can be compared position by position; without it, one early disagreement would send two runs down
different texts. At each position the model outputs a *logit* per vocabulary entry. We compare two runs by:

- the *maximum and mean absolute logit difference*, over all positions and vocabulary entries;
- *top-1 agreement*: the fraction of positions where both runs put the highest logit on the same token;
- *perplexity*: $"PPL" = exp(1/N sum_t -log p_t (y_t))$, the exponential of the mean negative log-likelihood of the
  correct next token $y_t$; it is the reciprocal of the geometric-mean probability the model gives the right answer.

The measurement is `bench/kv_quant_quality.py` (Chapter 5 walks through its loop): the first 1024 tokens
of `PROJECT_SPEC.md`, a prefill of 64 tokens, then $1023 - 64 = 959$ single-token steps, for $1 + 959 = 960$ scored
predictions. Each variant gets a fresh cache from `make_cache` or its constructors; the patch is installed once, so
the *stock* variant runs through the wrapper's fallback and the *ours* variants through our kernels — in the same
process, on the same model object. The run measures accuracy only, so the power state of the machine does not affect
any number in it. (Its metadata records the working tree as `1808ef2-dirty`; Chapter 5 explains why the kernel
arithmetic it measured is the same as at `8b8b894`.)

== Result: the fp16 path is faithful <sec:k2-fp16-result>

#figure(
  _tbl(
    (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    table.header([Variant], [Perplexity], [Top-1 agree], [max $|Delta "logit"|$], [mean $|Delta "logit"|$]),
    [`stock` (mlx-lm cache + `mx.fast` SDPA)], [22.5934], [960/960], [0], [0],
    [`ours_fp16` (`MetalKVCache` + our kernels)], [22.5964], [956/960], [0.0664], [0.0047],
  ),
  caption: [Teacher-forced comparison on Qwen2.5-1.5B-Instruct-4bit, 960 scored positions, from
    `results/kv_quant_quality.json` (perplexities 22.59342… and 22.59639…, top-1 agreement 0.99583…, logit
    differences 0.06640625 and 0.004741…). Top-1 agreement is stored as a fraction; times 960 it is 956.0.],
) <tbl:k2-fp16>

Three readings of @tbl:k2-fp16, from coarse to fine.

*Perplexity.* The mean negative log-likelihood is the logarithm of the perplexity, so the two runs differ in mean NLL
by
$
  ln 22.5964 - ln 22.5934 approx 1.31 times 10^(-4) "nats per token",
$
which over 960 positions adds up to $960 dot 1.31 times 10^(-4) approx 0.126$ nats in total. Relative to stock,
perplexity changed by $0.003 \/ 22.59 approx 0.013%$.

*Logits.* No logit of any position moved by more than 0.0664. What does that mean for probabilities? The softmax
probability ratio of two tokens $a$ and $b$ is $e^(ell_a - ell_b)$. If each logit moves by at most $delta$, the
difference $ell_a - ell_b$ moves by at most $2 delta$, so every probability *ratio* changes by a factor of at most
$e^(2 delta) = e^(0.133) approx 1.14$ — and on average far less, since the *mean* difference is 0.0047, fourteen times
smaller than the maximum.

*Top-1.* The same bound tells us where the 4 disagreements can be: the top choice can only flip at a position where
the two best candidates' logits were within $2 delta approx 0.133$ of each other in the stock run — near-ties. Away
from near-ties, a shift of at most 0.066 per logit cannot change the argmax.

Why do the runs differ at all? Both compute the same mathematical function in fp16 storage with fp32 accumulation, but
in different orders: at these lengths "auto" runs our version 1 kernel, which splits the keys across the SIMD-groups
of a threadgroup and then merges their partial results (Chapter 3); `mx.fast` SDPA has its own order. Floating-point addition is not associative, so two
correct implementations agree to rounding, not to the last bit. Those rounding differences in the attention output
are then carried through the rest of the layer and the 27 layers above it. A difference of this size is the *noise
floor* of the comparison: the smallest change we can attribute to anything.

#key-idea[
  End-to-end verification compares *numbers* against a trusted path, position by position, on identical inputs
  (teacher forcing). "The text looks fine" is not a test: language models degrade gracefully and hide their bugs. The
  fp16 run sets the noise floor — 0.013% perplexity, 956/960 top-1 — against which every other variant is judged.
]

== The integration tests <sec:k2-tests>

The benchmark above is a measurement, run by hand. `tests/test_integration.py` turns its claims into automatic checks
that run with the rest of the test suite. The three tests that need the model are skipped (lines 10–15, via the
fixture) if it is not in the local Hugging Face cache, so the suite still passes on a machine without the 4-bit
model; `test_patch_is_reversible` (@lst:k2-test-patch) needs no model and always runs.

#block(breakable: false)[#code-listing("tests/test_integration.py", lines: "20–46")[
#numbered(20)[
```python
@pytest.fixture(scope="module")
def model_tok():
    from metal_attention.integration import patch_mlx_lm, unpatch_mlx_lm
    m, t = _model()
    patch_mlx_lm()
    yield m, t
    unpatch_mlx_lm()


def _teacher_forced_logits(model, ids, cache, prefill=16):
    x = mx.array(ids)[None]
    out = [model(x[:, :prefill], cache=cache)[:, -1, :]]
    for t in range(prefill, len(ids) - 1):
        out.append(model(x[:, t:t + 1], cache=cache)[:, -1, :])
    return mx.concatenate(out).astype(mx.float32)


def test_fp16_logits_match_stock(model_tok):
    from metal_attention.integration import make_cache
    model, tok = model_tok
    ids = tok.encode("Paged attention stores the key-value cache in fixed-size blocks, much like an "
                     "operating system stores a process's memory in pages. " * 3)
    ref = _teacher_forced_logits(model, ids, make_cache(model, "stock"))
    ours = _teacher_forced_logits(model, ids, make_cache(model, "fp16"))
    assert mx.abs(ours - ref).max().item() < 0.25            # fp16 rounding of attention outputs
    agree = (mx.argmax(ours, -1) == mx.argmax(ref, -1)).astype(mx.float32).mean().item()
    assert agree >= 0.98
```]] <lst:k2-test-fp16>]

*Lines 20–26: a module-scoped fixture.* Loading the model is slow and costs the memory of its weights, so it is loaded
once for all tests of the module (`scope="module"`), patched, handed to each test, and unpatched after the last one (the code after
`yield` is the fixture's teardown).

*Lines 29–34* are the teacher-forcing loop of `bench/kv_quant_quality.py` in miniature: a 16-token prefill, then one
token at a time, collecting the last position's logits.

*Lines 37–46: the fp16 test.* Both runs share the model and the patch, and differ only in the cache list — exactly the
property the tag was designed for (@sec:k2-header). The thresholds are deliberately looser than what the benchmark
measured: maximum logit difference below 0.25 (the benchmark saw 0.066) and top-1 agreement at least 98% (the
benchmark saw 99.6%). A test threshold set to the measured value would fail on the next harmless change of
summation order; one set several times above it still catches every bug of the previous section that matters. Note,
though, that the test's text is not the benchmark's, so the benchmark's numbers are a guide to the margin, not a
measurement of it.

#block(breakable: false)[#code-listing("tests/test_integration.py", lines: "49–73")[
#numbered(49)[
```python
def test_greedy_generation_identical_fp16(model_tok):
    from metal_attention.integration import make_cache
    model, tok = model_tok
    x = mx.array(tok.encode("The capital of France is"))[None]
    outs = []
    for kind in ("stock", "fp16"):
        cache = make_cache(model, kind)
        y = mx.argmax(model(x, cache=cache)[:, -1, :], -1)
        ids = []
        for _ in range(12):
            ids.append(y.item())
            y = mx.argmax(model(y[:, None], cache=cache)[:, -1, :], -1)
        outs.append(ids)
    assert outs[0] == outs[1]


@pytest.mark.parametrize("kind", ["int8", "k8v4"])
def test_quantized_cache_close_to_stock(model_tok, kind):
    from metal_attention.integration import make_cache
    model, tok = model_tok
    ids = tok.encode("Quantizing the KV cache trades a little accuracy for a lot of memory. " * 4)
    ref = _teacher_forced_logits(model, ids, make_cache(model, "stock"))
    ours = _teacher_forced_logits(model, ids, make_cache(model, kind))
    agree = (mx.argmax(ours, -1) == mx.argmax(ref, -1)).astype(mx.float32).mean().item()
    assert agree >= 0.9
```]] <lst:k2-test-greedy>]

*Lines 49–62: free-running generation.* This test does the opposite of teacher forcing: it feeds back the model's own
*greedy* choice (the argmax) for 12 tokens, and requires the two token sequences to be identical. It is a stricter
test in one way — a single flipped argmax anywhere fails it, and every later token is then compared on different
inputs — and a weaker one in another, since it looks only at argmaxes, not at logits. It passes when no step of the
12 hits a near-tie in the sense of @sec:k2-fp16-result. (The project log records that a longer free-running
comparison was also identical.) It is a good *smoke test*: it reads like the way the model is actually used.

*Lines 65–73: the quantized caches* get a looser bar, top-1 agreement $gt.eq 90%$, because quantization is *supposed*
to change the logits; the test guards against collapse (the int4 cache took agreement to 45/960 in Chapter 5), not against
the half-percent perplexity cost that Chapter 5 measured and accepted.

== What these checks do not cover <sec:k2-gaps>

A test suite is only as good as the inputs it exercises, so it is worth asking which code paths the checks of this
section actually ran.

*Version 6 is never exercised inside the model.* The "auto" dispatch uses version 1 whenever `length` $lt.eq 2048$.
The benchmark of @tbl:k2-fp16 never exceeds 1023 tokens. The test texts are short: the fp16 test's string is 393
characters of ASCII text and the quantized test's 280, and each token of the tokenizer covers at least one byte of
text, so neither has more than a few hundred tokens — far below 2048. So every end-to-end correctness check above ran the
*version 1* kernel. Version 6 — with the `cap` stride of #_sec("How mlx-lm runs attention") — was checked against the reference in Chapter 3's
unit tests on buffers whose capacity *equals* the length; at commit `8b8b894` no test calls `decode_attention` with a
`length` smaller than the buffer (a search of `tests/` for `length=` finds none). Its use with `length` $<$ `cap`
inside the model rests on the end-to-end benchmark (#_sec("Results")) running without error at $L$ up to 16 384 — which checks
that it runs, not what it computes. A test that compares `decode_attention(q, k_buf, v_buf, length=ell)` with
`decode_attention(q, k_buf[:, :, :ell], v_buf[:, :, :ell])` for $ell$ above 2048 would close the gap cheaply.

*Batch size 1 only.* Every check uses a single sequence ($B = 1$); a mistake that mixed up batch entries would be
invisible.

*Two model families.* Only Qwen2 is run. The Llama module is patched by the same code, but no test loads a Llama
model.

#pitfall[
  A passing end-to-end test tells you that the paths it *exercised* are right. Dispatch logic ("v1 below 2048, v6
  above") silently decides which paths those are. When a test passes, ask which branch of every dispatch it took.
]

== The quantized caches, end to end <sec:k2-quant-quality>

The quantized caches use the same integration — the same wrapper, the same teacher-forcing benchmark — so Chapter 5's
quality results *are* end-to-end results of this chapter's code path. We recall the rows that matter for the caches
`make_cache` offers.

#figure(
  _tbl(
    (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    table.header([Variant], [Perplexity], [vs stock], [Top-1 agree], [max $|Delta "logit"|$]),
    [`stock`], [22.59], [—], [960/960], [0],
    [`ours_fp16`], [22.60], [+0.01%], [956/960], [0.066],
    [`ours_int8_g32` (`"int8"`)], [22.72], [+0.55%], [932/960], [5.12],
    [`ours_k8v4_g32` (`"k8v4"`)], [22.77], [+0.77%], [905/960], [4.75],
    [`ours_int4_g32` (`"int4"`)], [3280.48], [×145], [45/960], [25.74],
  ),
  caption: [The caches `make_cache` can build, teacher-forced on the same 960 positions; from
    `results/kv_quant_quality.json` (Chapter 5 shows every variant). "vs stock" is the relative change of perplexity,
    or a factor for the collapsed int4 cache.],
) <tbl:k2-quant>

int8 costs about half a percent of perplexity and k8v4 under one percent — 40 to 60 times the fp16 noise floor of
0.013%, but small; both pass the test's 90% agreement bar with room to spare on this text ($932 \/ 960 approx 97.1%$
and $905 \/ 960 approx 94.3%$). int4 destroys the model, and Chapter 5 traced the damage to outlier channels in
the *keys* (bug \#20); `make_cache` still offers it, and `examples/generate.py` lists it with a warning,
so that the effect can be seen first-hand. Whether the quantized caches are also *faster* end to end is a separate
question, and #_sec("Results") answers it (they are not, at commit `8b8b894`; bug \#22).

#check[
  In @tbl:k2-fp16 the maximum logit difference is 0.066. Could the stock and fp16 runs disagree on the top-1 token at a
  position where stock's best token led the runner-up by 0.2? _(Answer: no. The gap between two logits can change by
  at most $2 times 0.066 = 0.133 < 0.2$, so the leader stays ahead.)_
]

= `examples/generate.py` walkthrough <sec:k2-generate>

Everything so far was test and benchmark code. `examples/generate.py` (67 lines) is the program a user runs: it loads
a model, patches it, and generates text with our kernels, printing tokens as they are produced and a one-line report
at the end. It is also the smallest complete example of the autoregressive decode loop (#_sec("Anatomy")) written against
mlx-lm's model interface, with nothing hidden in a library call.

#block(breakable: false)[#code-listing("examples/generate.py", lines: "1–10")[
#numbered(1)[
```python
"""Generate text with an mlx-lm model whose decode attention runs on metal-attention kernels.

Examples:
  uv run python examples/generate.py --prompt "Explain the roofline model in two sentences."
  uv run python examples/generate.py --cache k8v4 --max-tokens 200
  uv run python examples/generate.py --cache stock      # mlx-lm's own path, for comparison

--cache: stock (mlx-lm KVCache + mx.fast SDPA), fp16 (our kernels, same cache format),
         int8, k8v4 (8-bit keys / 4-bit values), int4 (see Chapter 5: int4 keys hurt quality).
"""
```]] <lst:k2-gen-doc>]

The docstring is the user manual: three example invocations and the meaning of each `--cache` choice. It doubles as
the `--help` text (line 27 passes `__doc__` to `argparse`, with a formatter that keeps its line breaks).

== Setup: load, patch, build the prompt and the cache

#block(breakable: false)[#code-listing("examples/generate.py", lines: "23–40")[
#numbered(23)[
```python
DEFAULT_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default="Explain, in a short paragraph, why decoding with a large language "
                                        "model is limited by memory bandwidth.")
    ap.add_argument("--cache", default="fp16", choices=["stock", "fp16", "int8", "k8v4", "int4"])
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()

    model, tok = load(args.model)
    patch_mlx_lm()
    messages = [{"role": "user", "content": args.prompt}]
    prompt = tok.apply_chat_template(messages, add_generation_prompt=True) if tok.chat_template else tok.encode(args.prompt)
    x = mx.array(prompt)[None]
    cache = make_cache(model, args.cache)
```]] <lst:k2-gen-setup>]

*Lines 27–33: arguments.* The default model is the one this chapter measured; the default cache is ours, fp16.
`choices` on line 31 makes `argparse` reject an unknown cache kind with a usage message, before any model is loaded.

*Line 35: `load`.* mlx-lm's `load` returns the model (an MLX module with its 4-bit weights) and a tokenizer wrapper.
It downloads the model from Hugging Face if it is not cached locally.

*Line 36: patch.* The order — load, then patch — does not matter, by @sec:k2-seam: the wrapper is looked up at every
call, so patching affects model objects that already exist. Note that the program patches even for `--cache stock`;
that is harmless, because a stock `KVCache` carries no tag and every call falls through to the original (@tbl:k2-route).
It is also what makes the comparison fair: both paths pay for the same wrapper.

*Lines 37–38: the prompt.* An *instruct* model like this one was trained on conversations laid out in a particular
format, with markers for who is speaking. `apply_chat_template` lays the user's message out in that format; with
`add_generation_prompt=True` it also appends the marker that says "the assistant speaks next", so the model's first
generated token begins the answer. If the tokenizer has no chat template (a base model), the raw prompt is encoded
instead. Either way `prompt` is a Python list of token ids.

*Line 39* turns it into an MLX array and adds a leading batch axis with `[None]`: shape $(1, P)$ for a prompt of $P$
tokens. *Line 40* builds the 28 per-layer caches of the requested kind.

== Prefill

#code-listing("examples/generate.py", lines: "42–47")[
#numbered(42)[
```python
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    logits = model(x, cache=cache)[:, -1, :]
    y = mx.argmax(logits, axis=-1)
    mx.eval(y)
    t_prefill = time.perf_counter() - t0
```]] <lst:k2-gen-prefill>

*Line 44 is the prefill:* the whole prompt in one model call. Every layer's attention receives $n = P > 1$ queries,
so the wrapper routes it to the original helper, while `update_and_fetch` fills our cache. The model returns logits of
shape $(1, P, V)$ for a vocabulary of $V$ entries; `[:, -1, :]` keeps the last position's, the prediction of the first
new token. Unlike `bench/e2e.py`, this program does not chunk the prefill, which is fine for the short prompts it is
meant for; a very long prompt would make the prefill's temporary attention scores large.

*Line 45: greedy decoding.* The next token is the argmax of the logits — the single most likely token. There is no
sampling (no temperature, no top-$k$), so a run is deterministic up to the floating-point differences of
@sec:k2-fp16-result, which is what makes `--cache stock` and `--cache fp16` directly comparable.

*Line 46: force the work.* MLX is *lazy*: lines 44–45 only recorded a computation graph. `mx.eval(y)` runs it, so that
`t_prefill` (line 47) measures the prefill rather than the time to build a graph. Line 42 resets MLX's peak-memory
counter first, so the peak reported at the end covers the prefill *and* the decode.

== The decode loop and the report

#code-listing("examples/generate.py", lines: "49–63")[
#numbered(49)[
```python
    out = []
    t1 = time.perf_counter()
    for _ in range(args.max_tokens):
        tid = y.item()
        if tid in tok.eos_token_ids:
            break
        out.append(tid)
        print(tok.decode([tid]), end="", flush=True)
        y = mx.argmax(model(y[:, None], cache=cache)[:, -1, :], axis=-1)
    mx.eval(y)
    t_decode = time.perf_counter() - t1
    print()
    print(f"\n[cache={args.cache}] prompt {len(prompt)} tok in {t_prefill:.2f} s | "
          f"generated {len(out)} tok at {len(out) / t_decode:.1f} tok/s | "
          f"KV cache {cache_nbytes(cache) / 2**20:.1f} MiB | peak memory {mx.get_peak_memory() / 2**30:.2f} GiB")
```]] <lst:k2-gen-loop>

This is the autoregressive decode loop of #_sec("Anatomy"), in nine lines.

*Line 52: `y.item()`* converts the one-element array `y` to a Python integer. To do that MLX must *finish* computing
`y`, so this line is where the CPU waits for the GPU: each iteration's model call (line 57) is evaluated at the start
of the next iteration. This synchronization per token is not an inefficiency of the example: the next token cannot be
fed to the model before it is known, and printing it requires it on the CPU. `bench/e2e.py` synchronizes each timed
step the same way, for the same reason.

*Lines 53–54: stop at end of sequence.* `tok.eos_token_ids` is the set of token ids that mean "end of answer" for this
model; when the model produces one, generation stops and that token is not printed.

*Line 56* prints the token as soon as it is known, without a newline, and flushes so that it appears immediately —
the familiar "typing" effect. Decoding one token at a time is a simplification: a character that the tokenizer splits
across two tokens (some non-ASCII characters are) can print as a placeholder.

*Line 57: one decode step.* `y` has shape $(1,)$; `y[:, None]` makes it $(1, 1)$, a batch of one sequence of one
token. In the model, every layer's attention now sees $n = 1$ and one of our tagged caches, so — by @fig:k2-route — all
28 attention calls of this step run our kernel. The rest of the step (the 4-bit weight matmuls, the norms, the MLP,
the LM head; #_sec("Anatomy")) is mlx-lm's.

*Counting forward passes.* With `--max-tokens 3` and no EOS, trace the loop: the prefill produced token $t_1$.
Iteration 1 prints $t_1$ and computes $t_2$; iteration 2 prints $t_2$ and computes $t_3$; iteration 3 prints $t_3$ and
computes $t_4$, which is never printed. That is 3 tokens in `out` and 3 decode forward passes inside the timed region
(line 58 makes sure the last one has finished before line 59 stops the clock). The token count and the pass count
agree, so the tokens/s on line 62 is the number of decode passes per second. If the loop ends at an EOS instead, the
EOS token was computed by the last pass and not counted, and the counts again agree.

*What the timing includes.* `t_decode` covers everything in the loop: the GPU work, the CPU-side graph building, the
tokenizer's `decode`, and printing to the terminal. It is therefore a slightly pessimistic, *user-visible* tokens/s,
not a measurement of the model alone; `bench/e2e.py`, whose numbers #_sec("Results") reports, times only the model step and the
synchronization. For the same reason, do not compare the peak memory this program prints with the benchmark's: here
the counter was reset *before* the prefill (line 42), there *after* it.

*Lines 61–63: the report.* Prompt length and prefill time; generated tokens and tokens/s; the KV cache size from
`cache_nbytes` in MiB ($2^20$ bytes); MLX's peak memory in GiB ($2^30$ bytes). We do not reproduce a sample output
here — this chapter quotes only numbers stored in `results/` — but the KV figure can be predicted by hand.

*Worked example: predicting the KV-cache figure.* Suppose the templated prompt has $P = 40$ tokens (a made-up value;
the real count depends on the chat template) and generation runs the full 128 steps. The cache then holds
$40 + 128 = 168$ tokens: 40 from the prefill and one per decode pass. That fits in the first allocation of 256 rows,
so:

#figure(
  _tbl(
    (auto, auto, auto, auto),
    align: (left, right, right, right),
    table.header([`--cache`], [bytes per token (28 layers)], [$times 256$ rows], [printed]),
    [`stock`, `fp16`], [$28 dot 2 dot 2 dot 128 dot 2 = 28 thout 672$], [$7 thout 340 thout 032$], [7.0 MiB],
    [`int8`], [$28 dot 2 dot 2 dot 144 = 16 thout 128$], [$4 thout 128 thout 768$], [3.9 MiB],
    [`k8v4`], [$28 dot 2 dot (144 + 80) = 12 thout 544$], [$3 thout 211 thout 264$], [3.1 MiB],
  ),
  caption: [Predicted `KV cache` figure for 168 tokens (capacity 256). A 4-bit value row costs $64 + 8 + 8 = 80$
    bytes (Chapter 5). `cache_nbytes` counts the full capacity, not the valid tokens. The per-token byte counts match
    `results/e2e.json` (e.g. $9 thout 633 thout 792 \/ 768 = 12 thout 544$ for k8v4 at $L = 512$).],
) <tbl:k2-gen-kv>

Two lessons hide in @tbl:k2-gen-kv. First, the reported size moves in steps: any generation from 1 to 256 total tokens
prints the same 7.0 MiB for fp16. Second, at this length the KV cache is tiny next to the model's 4-bit weights (#_sec("Anatomy")
estimated their size): a chat-sized generation is dominated by weight traffic, exactly as that section predicted. The cache only matters — for memory and for time — at long contexts, which is where the measurements of #_sec("Results")
go.

#check[
  You run `generate.py --cache fp16 --max-tokens 128` and the model emits EOS after 90 tokens. The prompt had 200
  tokens. What KV-cache size is printed? _(Answer: the cache holds $200 + 90 = 290$ tokens — the prefill's 200 plus
  one per decode pass; the pass that produced the EOS appended the last real token, not the EOS — so the capacity is
  $ceil(290 \/ 256) dot 256 = 512$ rows and the report prints $512 dot 28 thout 672 \/ 2^20 = 14.0$ MiB.)_
]
