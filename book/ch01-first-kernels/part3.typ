// part3.typ — Chapter 1, third part: softmax (math + two kernels), results, bugs & lessons, summary,
// exercises, glossary, further reading, appendix with solutions.
// Every number below comes from results/vector_add.json, results/reduction.json, results/softmax.json
// (measured from the tree that became commit 9cea1a5), or results/bandwidth.json summary.peak_read_gbps
// (83.6 GB/s), or is arithmetic on those numbers shown in the text. Listings: `git show 9cea1a5:<path>`.
// Exception, added later: "How repeatable are these numbers?" (sec:ch1-rerun), its Summary bullet, glossary entry
// and the last exercise/solution use results/rerun-2026-11-27-ac/*.json (incl. comparison.json from
// bench/compare_rerun.py), which postdate 9cea1a5.
#import "../template.typ": *
#import "../template.typ": key-idea as _key-idea, pitfall as _pitfall, check as _check

// Keep short callouts on one page (a callout split after its title reads badly).
#let key-idea(body) = block(breakable: false, width: 100%, _key-idea(body))
#let pitfall(body) = block(breakable: false, width: 100%, _pitfall(body))
#let check(body) = block(breakable: false, width: 100%, _check(body))

// A compact "bug report" block: symptom -> diagnosis -> fix -> lesson (same layout as Chapter 0).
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
  inset: (x: 6pt, y: 4pt),
  ..cells,
)

= Softmax <sec:ch1-softmax>

We now have the two building blocks of this chapter: an *elementwise* kernel (vector add, one independent
output per thread) and a *reduction* (many inputs folded into one value, cooperatively). Softmax is the first
kernel in this book that needs both at once, and it is the one attention cannot live without: in Chapter 2 we
will see that attention computes a row of dot products, turns that row into weights with a softmax, and takes
a weighted average. If the softmax is slow, or numerically wrong, so is attention.

== Definition

Given a vector $bold(x) = (x_1, dots, x_n)$ of real numbers, the *softmax* of $bold(x)$ is the vector
whose $j$-th entry is

$ "softmax"(bold(x))_j = e^(x_j) / (sum_(k=1)^n e^(x_k)), quad j = 1, dots, n. $ <eq:softmax>

Three properties follow directly from the formula, and each one matters later.

- *Every output is positive*, because $e^t > 0$ for every real $t$.
- *The outputs sum to one*: $sum_j e^(x_j) \/ sum_k e^(x_k) = 1$. So softmax turns an arbitrary list of
  scores into a probability distribution, which is exactly what "weights for a weighted average" need.
- *It preserves order and exaggerates gaps.* If $x_i > x_j$ then $e^(x_i) > e^(x_j)$, so the larger input
  gets the larger weight; and because $e^t$ grows so fast, a score just a few units ahead of the others takes
  almost all of the weight. That is why the function is called a *soft* max: as the gaps grow, the output
  approaches a vector with a single 1 at the position of the maximum.

In practice we apply softmax to every *row* of a matrix with `rows` rows and `cols` columns, independently:
the rows are the "batch", and the sum in @eq:softmax runs over the `cols` entries of one row. Our kernels take
a row-major matrix: element $(r, j)$ lives at index $r dot "cols" + j$.

== Overflow and underflow

The formula is fine on paper; on a computer it breaks for perfectly ordinary inputs. A floating-point format
can represent only finitely large numbers. The largest finite *float32* (fp32) value is about
$3.4 times 10^38$; the largest finite *float16* (fp16, also called "half") value is $65504$. A result that is
larger than the largest finite value *overflows*: IEEE 754 arithmetic replaces it by $+infinity$ (written
`inf`). Since $e^t$ is increasing, it overflows exactly when $t$ exceeds the natural logarithm of the largest
finite value:

$ ln(3.4028 times 10^38) approx 88.72 quad "(fp32)", quad quad ln(65504) approx 11.09 quad "(fp16)". $ <eq:overflow>

So in fp32, $e^(88.7)$ is still finite and $e^(89)$ is not; in fp16, $e^(11)$ is finite and $e^(12)
approx 162755$ is not. These thresholds are not exotic: the scores that attention feeds into softmax are dot
products of vectors with hundreds of entries, and values in the tens are common.

Once one term is `inf`, the denominator of @eq:softmax is `inf` too, and the division produces garbage:
$infinity \/ infinity$ is *NaN* ("not a number", the IEEE result of an undefined operation), and
$"finite" \/ infinity = 0$. NaN is contagious: any arithmetic involving a NaN produces NaN, so one overflowing
score can silently poison everything downstream.

The opposite failure is *underflow*: a result too close to zero to represent. In fp32, $e^t$ falls below the
smallest *normal* number (about $1.18 times 10^(-38)$) once $t < ln(1.18 times 10^(-38)) approx -87.3$, loses
precision from there on, and finally rounds to exactly $0$ a little below $t = -103$. A single underflowing term
is harmless in softmax: a weight of $10^(-40)$ and a weight of $0$ are the same thing for every practical purpose.
But if *every* term underflows, the denominator is $0$ and the result is $0 \/ 0 = "NaN"$.

== Shift invariance and the max-subtraction trick

Both failures disappear with one observation. For any constant $c$,

$ e^(x_j - c) / (sum_k e^(x_k - c)) = (e^(-c) e^(x_j)) / (e^(-c) sum_k e^(x_k)) = e^(x_j) / (sum_k e^(x_k)). $ <eq:shift>

The first step uses $e^(a - b) = e^a e^(-b)$; the second pulls the common factor $e^(-c)$ out of the sum and
cancels it. This property is called *shift invariance*: adding the same constant to every input does not
change the softmax. We are therefore free to choose $c$, and the right choice is the row maximum
$m = max_k x_k$:

$ "softmax"(bold(x))_j = e^(x_j - m) / (sum_(k=1)^n e^(x_k - m)), quad m = max_k x_k. $ <eq:stable-softmax>

Now every exponent $x_k - m$ is $<= 0$, so every term $e^(x_k - m)$ lies in $(0, 1]$: *nothing can overflow*.
And the term with $x_k = m$ is exactly $e^0 = 1$, so the denominator lies in $[1, n]$: *it can never be zero*,
however small the other terms become. The price is one extra pass over the row to find $m$ — a reduction with the
operator `max`, which we already know how to write.

A closely related quantity appears in many papers, so it is worth naming. The *log-sum-exp* of a vector is
$"LSE"(bold(x)) = ln sum_k e^(x_k)$, and by the same factoring,

$ "LSE"(bold(x)) = m + ln sum_k e^(x_k - m), quad quad "softmax"(bold(x))_j = e^(x_j - "LSE"(bold(x))). $ <eq:lse>

The right-hand form of LSE is how it is computed safely; it is the same max-subtraction idea.

#key-idea[
  Softmax is shift-invariant (@eq:shift). Subtracting the row maximum before exponentiating makes every
  exponent $<= 0$ (no overflow) and puts a $1$ in the denominator (no $0\/0$), without changing the answer.
  It costs one extra `max`-reduction per row.
]

== A worked example by hand

Take one row $bold(x) = (100, 99, 98)$.

*Naively*, in fp32: $e^100 approx 2.69 times 10^43$, which is larger than $3.4 times 10^38$, so it overflows to
`inf`. So do $e^99$ and $e^98$ (both exceed $e^(88.72)$). The denominator is $infinity + infinity + infinity =
infinity$, and every output is $infinity \/ infinity = "NaN"$.

*Stably*: $m = 100$, so the shifted row is $(0, -1, -2)$. Then

$ e^0 = 1, quad e^(-1) approx 0.36788, quad e^(-2) approx 0.13534, quad
  "sum" approx 1.50321, $

and dividing each term by the sum,

$ "softmax"(bold(x)) approx (1 / 1.50321, thin 0.36788 / 1.50321, thin 0.13534 / 1.50321)
  approx (0.665, thin 0.245, thin 0.090). $

Check: $0.665 + 0.245 + 0.090 = 1.000$. Notice also that by shift invariance this is the softmax of $(2, 1, 0)$,
of $(0, -1, -2)$, and of $(1000, 999, 998)$: only the *differences* between entries matter. The log-sum-exp of
this row is $100 + ln 1.50321 approx 100.408$, slightly more than the maximum, as it must be.

This exact row is in the test suite: `test_softmax_large_logits_stable_vs_naive` in `tests/test_basics.py`
feeds the row $(100, 99, 98, -5)$ to both the stable kernel and a deliberately naive one
(`softmax_naive.metal`, kept for teaching), and asserts that the stable output matches a float64 reference while
the naive output contains NaN. (For the fourth entry, $e^(-5)$ is finite, so the naive kernel produces
$"finite" \/ infinity = 0$ there, not NaN — which is why the test asserts "some NaN", not "all NaN".)

#check[
  What does a softmax return for a row whose entries are all equal, say $(7, 7, 7, 7)$? Use shift invariance
  with $c = 7$ to answer without computing a single exponential. (Answer: every entry becomes
  $e^0 \/ (4 e^0) = 1\/4$.)
]

== Where the precision lives: float32 inside, `T` outside

Our kernels are templated on the element type `T` (float32, float16 or bfloat16), but they never compute the
exponential in `T`. Every load is converted with `float(x[...])`, all arithmetic happens in fp32, and only the
final store converts back with `static_cast<T>(...)`. This is the same rule as in our reductions
(`reduce_common.metal`: "all accumulation happens in float32"), and it has a pleasant consequence: for fp16
inputs, the overflow threshold that matters is fp32's $88.72$, not fp16's $11.09$. The repository's
`test_softmax_half_overflow_threshold` checks that the stable kernel returns $1\/64$ for fp16 rows of 64 copies of
$12.0$ (and $e^12 > 65504$), but because of the max subtraction that test never exponentiates anything but $0$.
The naive kernel, which computes $e^12$ directly, also returns $1\/64$ for this input because its exponential is
computed in fp32, but no test in the repository checks that. The outputs of a softmax are in $(0, 1]$, so storing them in fp16
is always safe.

#pitfall[
  The fp16 threshold of @eq:overflow is real the moment an exponential is computed *in* half precision — for
  example, in code that does all its math in the storage type to save registers. $e^12$ is already `inf` in
  fp16. Whenever you see `half` arithmetic near an `exp`, look for the max subtraction.
]

== Cost: two reductions and a map

@eq:stable-softmax says exactly what a kernel must do for each row:

+ *Reduce* the row with `max` to get $m$.
+ *Reduce* the row with `+`, summing $e^(x_k - m)$, to get the denominator $s$.
+ *Map* every element to $e^(x_j - m) \/ s$ and write it out.

Steps 2 and 3 both need the result of the step before, for the *whole row*. That dependency is the crux of
every softmax kernel: the row must be visited (at least) three times, and the threads cooperating on a row must
agree on $m$ and $s$ before moving on.

The *compulsory traffic* (Section 0.7) is one read and one write of every element: $2 dot "rows" dot "cols"
dot s$ bytes for an element size of $s$ bytes. The arithmetic per element is a handful of operations (a
comparison, a subtraction, an exponential, an addition, a multiplication) — the exponential costs more than one
FLOP, but it is still a constant per element. So softmax has an arithmetic intensity of order one FLOP per byte,
far left of the ridge point of Section 0.7: *it should be bandwidth-bound*, and we will judge both of our kernels
in GB/s of compulsory traffic. (Whether it actually *is* bandwidth-bound will turn out to be the most interesting
result of this chapter.)

= `softmax.metal`: one threadgroup per row, three passes <sec:ch1-softmax-tg>

Our first kernel maps the three steps onto hardware in the most direct way: give *each row its own
threadgroup*, let the threads of that threadgroup share the row, and use the `threadgroup_reduce` helper from the
Version 3 reduction for both reductions.

== The launch

@lst:sm-launch-tg is the Python side. A row of `cols` elements gets a threadgroup of
`softmax_threadgroup_size(cols)` threads: enough to give every element its own thread, rounded up to a whole
number of SIMD-groups, and capped at 1024 (the largest threadgroup our kernels use; see the comment in
`reduce_serial.metal`). The grid is `rows * tg` threads, i.e. exactly `rows` threadgroups.

#code-listing("src/metal_attention/ops/basics.py", lines: "86–96, 127–136")[
#numbered(86)[
```python
_softmax = {"stable": _kernel("softmax", ["x", "cols"]), "naive": _kernel("softmax_naive", ["x", "cols"])}
_softmax_simd = _kernel("softmax_simd", ["x", "rows", "cols"])

# Rows up to 32 lanes * 32 registers = 1024 elements use the SIMD-group kernel.
SIMD_MAX_PER_LANE = 32
SIMD_ROWS_PER_THREADGROUP = 8


def softmax_threadgroup_size(cols: int) -> int:
    """Enough threads to cover the row (rounded to whole SIMD-groups), at most 1024."""
    return min(1024, _ceil_to(max(cols, 1), 32))
```]
#v(-2pt)
#text(size: 7pt, fill: ink-2)[#h(2.5em)⋯ lines 97–126 omitted (the `softmax` signature, `cols`/`rows`, and the SIMD-group variant, @lst:sm-launch-simd) ⋯]
#v(-2pt)
#numbered(127)[
```python
    tg = threadgroup or softmax_threadgroup_size(cols)
    (out,) = _softmax["stable" if stable else "naive"](
        inputs=[x, cols],
        template=[("T", x.dtype)],
        grid=(rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return out
```]
] <lst:sm-launch-tg>

A few examples make the sizing concrete. For `cols` $= 32$, $"tg" = 32$: one SIMD-group per row. For
`cols` $= 100$, $"tg" = 128$ (four SIMD-groups; threads 100–127 will find no element). For `cols` $= 1000$,
$"tg" = 1024$. For `cols` $= 4096$, the cap applies and $"tg" = 1024$, so each thread will handle four elements
of the row. Note also that `cols` is passed as a kernel *input* (an `int`), not as a template parameter, so one
compiled kernel serves every row length.

== Setup

@lst:sm-tg-1 shows the first half of the kernel: the setup and pass 1.

#code-listing("src/metal_attention/kernels/softmax.metal", lines: "16–32")[
#numbered(16)[
```cpp
// @@header
// @@include reduce_common

// @@body
uint row = threadgroup_position_in_grid.x;
uint lid = thread_position_in_threadgroup.x;
uint T_ = threads_per_threadgroup.x;
uint base = row * uint(cols);
threadgroup float buf[32];

// Pass 1: row maximum.
float m = -INFINITY;
for (uint j = lid; j < uint(cols); j += T_) {
    m = metal::max(m, float(x[base + j]));
}
m = threadgroup_reduce<OP_MAX>(m, buf, lid, thread_index_in_simdgroup,
                               simdgroup_index_in_threadgroup, simdgroups_per_threadgroup);
```]
] <lst:sm-tg-1>

*Lines 16–17.* The header pulls in `reduce_common.metal` through the `// @@include` mechanism, so the kernel
gets `OP_SUM`, `OP_MAX` and `threadgroup_reduce` without copying them.

*Lines 20–23.* Because there is one threadgroup per row, the threadgroup's position in the grid *is* the row
number. `lid` is the thread's index inside its threadgroup, and `T_` the number of threads in the threadgroup.
(The trailing underscore is not decoration: `T` is already taken by the template parameter that names the
element type.) `base` is the index of the row's first element in the row-major matrix.

*Line 24.* Thirty-two floats of threadgroup memory, the scratchpad `threadgroup_reduce` needs: one slot per
SIMD-group, and a threadgroup of at most 1024 threads has at most $1024 \/ 32 = 32$ SIMD-groups.

== Pass 1: the row maximum

*Line 27* initializes each thread's running maximum to the *identity element* of `max`, $-infinity$: the value
that leaves any other value unchanged ($max(-infinity, a) = a$). A thread that finds no element in the loop —
thread 110 when `cols` $= 100$, say — keeps $-infinity$ and therefore cannot disturb the result.

*Lines 28–30* are a strided loop over the row: thread `lid` visits columns `lid`, `lid + T_`, `lid + 2*T_`, ….
With `cols` $= 4096$ and `T_` $= 1024$, thread 5 visits columns 5, 1029, 2053 and 3077. The stride is chosen
for *coalescing* (Section 0.6.4): in each iteration, the 32 lanes of a SIMD-group read 32 *consecutive*
elements, which the memory system can serve as a few wide transactions. (The alternative — thread `lid` taking a
contiguous chunk of four columns — would make neighbouring lanes read addresses 16 bytes apart in fp32, and
coalescing would suffer.)

*Lines 31–32* combine the per-thread maxima across the threadgroup. Recall the helper from Version 3 (@lst:tg-reduce,
@fig:simd-reduce): each SIMD-group reduces its 32 values in registers with `simd_max`, lane 0 of each
SIMD-group parks the result in `buf`, a barrier makes those stores visible, and then every SIMD-group reads all
the parked values and reduces them again. The result is returned in *every* thread — which is exactly what pass
2 needs, because every thread must subtract the same $m$.


== Passes 2 and 3: sum and normalize

#code-listing("src/metal_attention/kernels/softmax.metal", lines: "34–46")[
#numbered(34)[
```cpp
// Pass 2: sum of shifted exponentials.
float s = 0.0f;
for (uint j = lid; j < uint(cols); j += T_) {
    s += metal::exp(float(x[base + j]) - m);
}
s = threadgroup_reduce<OP_SUM>(s, buf, lid, thread_index_in_simdgroup,
                               simdgroup_index_in_threadgroup, simdgroups_per_threadgroup);

// Pass 3: normalize and write.
float inv = 1.0f / s;
for (uint j = lid; j < uint(cols); j += T_) {
    out[base + j] = static_cast<T>(metal::exp(float(x[base + j]) - m) * inv);
}
```]
] <lst:sm-tg-2>

*Lines 35–40* are pass 2: the same strided loop, now accumulating $e^(x_j - m)$ starting from the identity
of `+`, which is $0$. Then a second `threadgroup_reduce`, with `OP_SUM`, gives every thread the denominator $s$.
This second call reuses the same `buf`, and this is where the *leading* barrier of `threadgroup_reduce` (line 43
of @lst:tg-reduce) earns its keep; Exercise 6 asks you to find out why.

*Lines 43–46* are pass 3. Dividing by $s$ once (line 43) and multiplying in the loop is cheaper than a division
per element. Note that pass 3 recomputes $e^(x_j - m)$ instead of remembering it from pass 2: a thread may own
many elements (up to 64 for a row of 65,536 columns with 1024 threads), and this kernel keeps nothing per
element. That choice is what forces the kernel to *read the row three times* — once per pass. The last line
converts the fp32 result to the output type `T`.

== Tally

Per row, this kernel performs two threadgroup reductions with two barriers each — *four barriers* — plus three
passes over the row. Its compulsory traffic is one read and one write per element, but the code *issues* three
reads and one write per element. Whether the second and third reads come from DRAM or from a cache depends on
the row length and on the M2's caches, which we have not characterized; `bench/softmax.py` therefore records
`actual_bytes_upper_bound` = $4 dot "rows" dot "cols" dot s$ (three reads plus one write, ignoring caches) next
to the compulsory $2 dot "rows" dot "cols" dot s$. This is a straightforward, correct kernel. In the results
section we will find out that for short rows it is also a *slow* one — and that the reason is not bytes.

= `softmax_simd.metal`: one SIMD-group per row, row in registers <sec:ch1-softmax-simd>

The threadgroup-per-row kernel spends a lot of coordination on very little data when rows are short. A row of
128 fp16 values is 256 bytes; to process it, four SIMD-groups cross four barriers and run two two-level
reductions. The second kernel removes all of that coordination by giving each row to a *single SIMD-group* of
32 lanes. Within a SIMD-group, the hardware functions `simd_max` and `simd_sum` combine values across lanes
directly from registers (recall the Version 3 reduction): no threadgroup memory, no barriers.

There is a second change. A SIMD-group has only 32 lanes, so for a row of up to 1024 elements each lane must own
up to 32 of them. Rather than reading the row three times, each lane *keeps its elements in a private array* and
reuses them across the three steps. The row is read from memory exactly once.

== The launch

#code-listing("src/metal_attention/ops/basics.py", lines: "108–126")[
#numbered(108)[
```python
    cols = x.shape[-1]
    rows = x.size // cols
    if variant == "auto":
        variant = "simd" if stable and cols <= 32 * SIMD_MAX_PER_LANE else "threadgroup"
    if variant == "simd":
        assert stable and cols <= 32 * SIMD_MAX_PER_LANE
        n = 1
        while 32 * n < cols:
            n *= 2
        r = SIMD_ROWS_PER_THREADGROUP
        (out,) = _softmax_simd(
            inputs=[x, rows, cols],
            template=[("T", x.dtype), ("N", n)],
            grid=(-(-rows // r) * 32 * r, 1, 1),
            threadgroup=(32 * r, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )
        return out
```]
] <lst:sm-launch-simd>

*Lines 110–111.* The default `variant="auto"` picks this kernel whenever the row fits:
$"cols" <= 32 dot "SIMD_MAX_PER_LANE" = 32 dot 32 = 1024$.

*Lines 114–116* compute `N`, the number of elements each lane holds: the smallest power of two with
$32 N >= "cols"$. For `cols` $= 100$: $32 dot 1 < 100$, $32 dot 2 < 100$, $32 dot 4 = 128 >= 100$, so $N = 4$.
For `cols` $= 1000$, $N = 32$. `N` is passed as a *template parameter* (line 120), not as an input. That is
essential: the array `vals[N]` in the kernel needs a size known at compile time, so that the compiler can unroll
the loops over it and keep every entry in its own register. Each distinct `N` compiles a separate kernel (the
template value is baked into the kernel name, as explained earlier in this chapter); restricting `N` to powers of
two means at most six variants ($N = 1, 2, 4, 8, 16, 32$) instead of one per row length. The price is padding:
with `cols` $= 1000$, each row has $1024 - 1000 = 24$ empty slots.

*Lines 117–122.* A threadgroup of $32 dot 8 = 256$ threads holds eight SIMD-groups, i.e. eight independent rows.
The grid has $ceil("rows" \/ 8)$ threadgroups. When `rows` is not a multiple of 8 the last threadgroup has
SIMD-groups with no row; for example, 13 rows give 2 threadgroups and 16 SIMD-groups, 3 of them idle. (The test
`test_softmax_simd_rows_not_multiple_of_rows_per_threadgroup` checks exactly this case.)

== Which row am I?

#code-listing("src/metal_attention/kernels/softmax_simd.metal", lines: "19–34")[
#numbered(19)[
```cpp
// @@body
uint lane = thread_index_in_simdgroup;
uint row = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
if (row >= uint(rows)) {
    return;  // whole SIMD-group exits together: no divergence inside simd_* calls
}
uint base = row * uint(cols);

float vals[N];
float m = -INFINITY;
for (int i = 0; i < N; ++i) {
    uint j = lane + 32 * i;
    vals[i] = j < uint(cols) ? float(x[base + j]) : -INFINITY;
    m = metal::max(m, vals[i]);
}
m = simd_max(m);
```]
] <lst:sm-simd-1>

*Line 21* numbers the SIMD-groups of the whole grid consecutively: threadgroup $g$ owns rows $8g, dots, 8g+7$,
and its SIMD-group number $k$ (0 to 7) takes row $8g + k$.

*Lines 22–24* let SIMD-groups with no row leave. Two facts make this early `return` safe. First, `row` depends
only on the threadgroup and SIMD-group indices, never on the lane, so either all 32 lanes of a SIMD-group return
or none do; the `simd_max`/`simd_sum` calls below therefore always run with the full SIMD-group. Second, this
kernel contains *no* `threadgroup_barrier`. A barrier must be reached by every thread of the threadgroup
(@sec:barriers). Kernels with
barriers must not return early — they must instead keep the idle threads alive and let them contribute identity
elements, as `softmax.metal` does.

== Loading the row into registers

*Line 27* declares the *register array* `vals`: `N` floats private to each lane. *Lines 29–33* fill it. In
iteration $i$, lane $ell$ loads column $j = ell + 32 i$. So in each iteration the 32 lanes read 32 consecutive
elements — coalesced, just like the strided loop of `softmax.metal`. Columns past the end of the row are filled
with $-infinity$, the identity of `max`, so that they cannot affect $m$. @fig:simd-layout shows the layout for a
row of 100 columns.

#let _lanes = (0, 1, 2, 3, 4, none, 30, 31)
#figure(
  kind: image,
  {
    set text(size: 8pt)
    table(
      columns: (auto,) + (1fr,) * _lanes.len(),
      align: center + horizon,
      stroke: 0.4pt + rule-c,
      inset: (x: 3pt, y: 5pt),
      table.header([], .._lanes.map(l => if l == none [⋯] else [*lane #l*])),
      ..for i in range(4) {
        (raw("vals[" + str(i) + "]"),)
        _lanes.map(l => if l == none {
          table.cell[⋯]
        } else {
          let j = l + 32 * i
          if j < 100 { table.cell[#j] } else { table.cell(fill: rgb("#e6e5e0"))[$-infinity$] }
        })
      },
    )
  },
  caption: [Register layout of `softmax_simd.metal` for one row of `cols` $= 100$ (so $N = 4$). Each cell shows
    the column a lane holds in each slot of its `vals` array: $j = "lane" + 32 i$. Shaded cells are padding (column
    $>= 100$), initialized to $-infinity$. Lane 3 holds the last real column, 99; lanes 4–31 each hold one padding
    slot, $128 - 100 = 28$ in all. Reading the table across a row ("slot $i$") gives 32 consecutive columns: one
    coalesced load per slot.],
) <fig:simd-layout>

*Line 34.* At this point each lane has the maximum of *its* $N$ elements. `simd_max` combines the 32 lane values
inside the SIMD-group and returns the row maximum to every lane — the same job `threadgroup_reduce` did in the
first kernel, but in one hardware operation with no memory and no barrier.

== Sum, normalize, write

#code-listing("src/metal_attention/kernels/softmax_simd.metal", lines: "36–49")[
#numbered(36)[
```cpp
float s = 0.0f;
for (int i = 0; i < N; ++i) {
    vals[i] = metal::exp(vals[i] - m);  // exp(-inf) = 0 for padding lanes
    s += vals[i];
}
s = simd_sum(s);

float inv = 1.0f / s;
for (int i = 0; i < N; ++i) {
    uint j = lane + 32 * i;
    if (j < uint(cols)) {
        out[base + j] = static_cast<T>(vals[i] * inv);
    }
}
```]
] <lst:sm-simd-2>

*Lines 37–40* overwrite each register with $e^("vals"[i] - m)$ and accumulate the lane's partial sum. Padding
slots hold $-infinity$, and $e^(-infinity - m) = e^(-infinity) = 0$ for any finite $m$, so padding adds nothing
to the sum: the $-infinity$ we chose as the identity of `max` turns into the identity of `+` after the
exponential. *Line 41* sums across the SIMD-group. *Lines 43–49* scale the stored exponentials by $1\/s$ and
write only real columns. The exponential is computed once per element (the threadgroup kernel computes it twice,
in passes 2 and 3), and `x` is read once.

@tab:softmax-kernels sets the two kernels side by side.

#figure(
  _tbl(
    (auto, 1fr, 1fr),
    align: (left, left, left),
    table.header([], [*`softmax.metal`*], [*`softmax_simd.metal`*]),
    [Rows per threadgroup], [1], [8 (one per SIMD-group)],
    [Threads per row], [`cols` rounded up to 32, at most 1024], [32],
    [Elements per thread], [$ceil("cols" \/ "tg")$], [$N$ (power of two, $32 N >= "cols"$)],
    [Row lengths], [any], [$<= 1024$],
    [Reads of `x` issued per element], [3 (one per pass)], [1],
    [`exp` evaluations per element], [2], [1],
    [Threadgroup memory], [32 floats], [none],
    [Barriers per row], [4], [0],
    [Cross-thread reductions], [`threadgroup_reduce` (SIMD + `buf` + SIMD)], [`simd_max`, `simd_sum`],
  ),
  caption: [The two stable softmax kernels of commit `9cea1a5`.],
) <tab:softmax-kernels>

#pitfall[
  Registers are not free. Each lane of `softmax_simd.metal` holds up to 32 floats in `vals`, and the more
  registers a thread needs, the fewer threads a GPU core can keep resident to hide memory latency (Section
  0.6). If the compiler runs out of registers, it *spills* values to memory, and the single-read advantage
  evaporates. We stop at 1024 columns ($N = 32$) and have not measured where the trade-off turns; Exercise 11
  asks you to.
]

= Results <sec:ch1-results>

All measurements in this section were taken by `bench/vector_add.py`, `bench/reduction.py` and
`bench/softmax.py` and are stored in `results/vector_add.json`, `results/reduction.json` and
`results/softmax.json`. Each file records its conditions: Apple M2 (`applegpu_g14g`), 8 GB, MacBook Air
`Mac14,15`, macOS 15.6, MLX 0.32.4, on AC power at 80% battery with Low Power Mode off. (Their metadata names
the source tree as `afaefb9-dirty`: the Chapter 0 commit plus the uncommitted Milestone 1 work that was then
committed, with the JSON files, as `9cea1a5`.) The figures were drawn from those files by `bench/plot_m1.py`.

As in Chapter 0, every benchmark is run in two modes (Section 0.8): *single* (one call per `mx.eval`, so the
fixed round-trip cost of an evaluation is included) and *batched* (16 independent calls per evaluation, fewer for
the largest vector adds because of the memory cap, time divided by the number of calls). The figures show
batched numbers. Bandwidth is always *compulsory* bytes divided by time: $n dot s$ for a reduction (the input
read once), $3 n s$ for vector add (two inputs read, one output written), and $2 dot "rows" dot "cols" dot s$ for
softmax. The horizontal dotted line in every figure is our measured read bandwidth from Chapter 0,
$beta = 83.6$ GB/s (`results/bandwidth.json`, `summary.peak_read_gbps`).

== Reductions: from 7.2 to 87.2 GB/s

@fig:res-red-prog is the headline of this chapter: the same sum of $2^24$ fp32 values (64 MiB), computed by the
four versions of our reduction and by `mx.sum`.

#figure(
  placement: auto,
  image("../../results/plots/m1_reduction_progression.svg", width: 92%),
  caption: [Sum of $2^24$ fp32 values, batched (16 calls per evaluation). Bar labels give the effective bandwidth
    and the speedup over version 1. Data: `results/reduction.json`, `summary`.],
) <fig:res-red-prog>

Read it from left to right.

- *v1 serial, 7.2 GB/s* (9311.3 µs per call): flat at 8.6% of the roof, limited by its chain of dependent
  additions (@sec:reduce-v1).
- *v2 tree, 47.5 GB/s* (6.6×): also flat at large sizes (44.0, 47.5, 48.7 GB/s at $2^22$, $2^24$, $2^26$),
  a ceiling set by barriers and idle threads, not by DRAM (@sec:reduce-v2).
- *v3 SIMD-group, 87.2 GB/s* (12.1×): at the roof (104.2% in the JSON, within the roof's own variation;
  `mx.sum` lands at 86.9 GB/s), @sec:reduce-v3.
- *v4 SIMD + float4, 82.5 GB/s* ($11.4 times$), 5% *below* version 3 at this size (@sec:reduce-v4, and below).

The arithmetic is identical in all four versions — one addition per element. The 12.1× between v1 and v3
is entirely the difference between a kernel that waits on itself and one that keeps the memory system busy.

== Reductions across input sizes

@fig:res-red-n sweeps the input size from $2^14$ (64 KiB) to $2^26$ (256 MiB) elements.

#figure(
  placement: auto,
  image("../../results/plots/m1_reduction_vs_n.svg", width: 92%),
  caption: [Sum reduction bandwidth against input size, batched. The dotted line is the measured read roof
    (83.6 GB/s). Data: `results/reduction.json`, rows with `op` = `sum`, `mode` = `batched`.],
) <fig:res-red-n>

*Small inputs are overhead-bound.* At $2^14$ elements every implementation, `mx.sum` included, reaches only
1.0–3.3 GB/s. Apply a simple *fixed-cost test*: if a kernel is bandwidth-bound,
its per-call time grows in proportion to $n$. For version 3, going from $2^14$ to $2^16$ elements (4× the data)
moves the per-call time only from 28.6 µs to 30.4 µs. Those microseconds are the fixed cost of launching and retiring a pass (version 3 runs two passes at these sizes),
not of reading data.

*Version 4 wins in the middle.* At $2^18$ elements, version 4 reaches 35.8 GB/s against version 3's 25.2; at
$2^20$, 64.6 against 53.0. Here each thread of version 4 folds many float4 loads into a register before the
threadgroup reduction, so a pass needs far fewer threads and, with `MAX_GROUPS` = 256, the first pass already
leaves at most 256 partials (two passes in all, versus three for version 3 at $2^20$). When fixed costs dominate,
fewer and leaner passes win.

*Version 4 does not win at large sizes* (82.5 against 87.2 GB/s at $2^24$, 87.3 against 89.0 at $2^26$), the
unexplained negative result of @sec:reduce-v4: more work per thread helped exactly where the kernel was
overhead-bound and did nothing once it was bandwidth-bound.

*`mx.sum` is the one to beat at mid sizes.* At $2^20$ elements it reaches 79.4 GB/s, against our best 64.6. We
have not studied MLX's implementation, so we will not guess how. At $2^24$ and above, our version 3 matches it.
The `max` reductions (not plotted) behave the same way; for example, at $2^24$ elements batched, version 3
reaches 85.6 GB/s for `max`.

== Vector add

Vector add was analysed in @sec:vadd: overhead-bound below $2^18$, cache-inflated at mid sizes in batched mode,
and at the roof from $2^22$ (@tab:vadd, @fig:vector-add).

== Softmax <sec:ch1-res-softmax>

#figure(
  placement: auto,
  image("../../results/plots/m1_softmax.svg", width: 100%),
  caption: [Row softmax, batched, for a fixed total of $2^22$ elements (`rows` $times$ `cols` $= 4"M"$; 16 MiB
    in fp32, 8 MiB in fp16) and row lengths from 32 to 65,536. Bandwidth counts compulsory bytes,
    $2 dot "rows" dot "cols" dot s$. The SIMD-group kernel handles rows of up to 1024. Data:
    `results/softmax.json`.],
) <fig:res-softmax>

Every point in @fig:res-softmax moves the same compulsory bytes; only the shape changes. Three things stand out.

+ *The threadgroup kernel in fp16, short rows: a flat line at about 36–37 GB/s* (36.2 to 37.1 for `cols` from 32
  to 1024), well under half the roof, while `mx.softmax` reaches 88.5–95.2 GB/s for `cols` from 128 to 1024.
+ *The SIMD-group kernel* is faster than the threadgroup kernel at every row length it handles: in batched mode,
  by $1.24$–$1.40 times$ in fp32 and $1.96$–$2.72 times$ in fp16 (the largest gain at `cols` $= 128$ fp16:
  101.1 against 37.1 GB/s).
+ *Several points lie above the roof*, up to 101.1 GB/s. We discuss these separately below.

== The latency-bound diagnosis <sec:ch1-latency>

Why is the fp16 threadgroup line so flat, and so low? The time-per-item test answers it. Halving the element size
from 4 bytes (fp32) to 2 bytes (fp16) halves the bytes. *If* a kernel is bandwidth-bound, halving the bytes
should halve the time. @tab:latency compares the per-call times (batched medians) for the same shapes.

#figure(
  _tbl(
    (auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    table.header([`cols`], [*tg fp32*], [*tg fp16*], [*ratio*], [*simd fp32*], [*simd fp16*], [*ratio*]),
    [32], [496.2], [458.5], [1.08], [370.5], [234.2], [1.58],
    [128], [451.5], [451.7], [1.00], [348.8], [165.9], [2.10],
    [512], [458.7], [454.7], [1.01], [370.2], [230.1], [1.61],
    [1024], [470.4], [464.1], [1.01], [336.7], [217.3], [1.55],
    [4096], [353.8], [212.3], [1.67], [—], [—], [],
    [16384], [424.7], [172.3], [2.47], [—], [—], [],
    [65536], [620.0], [249.8], [2.48], [—], [—], [],
  ),
  caption: [Per-call time (µs, batched median) of the threadgroup-per-row ("tg") and SIMD-group-per-row
    ("simd") kernels, fp32 versus fp16, for the same shape. "ratio" is fp32 time ÷ fp16 time: about 2 for a
    bandwidth-bound kernel, about 1 for a kernel whose time does not depend on bytes. From
    `results/softmax.json` (`median_s`).],
) <tab:latency>

For the threadgroup kernel and rows of up to 1024 elements, the ratio is 1.00–1.08: *halving the bytes did not
change the time at all*. At `cols` $= 128$, both dtypes take 451.5–451.7 µs per call for 32,768 rows, or
$451.5 "µs" \/ 32768 approx 13.8$ ns of throughput per row, whether the row is 512 bytes or 256 bytes. A kernel
whose time does not respond to bytes is not limited by bytes. It is *latency-bound*: limited by the chain of
dependent steps each row must go through (load, reduce across SIMD-groups through `buf`, barrier, reduce again,
barrier, and the same once more for the sum), with too little independent work in flight to hide those
latencies. The fp32 version suffers from exactly the same limit — it merely *looks* better in GB/s (67.6–74.3)
because it carries twice the bytes through the same amount of time.

This is the content of bug \#8 in `PROGRESS.md` (@sec:ch1-bugs), and the SIMD-group kernel is its fix. Its
ratios are 1.55–2.10: much closer to the factor of 2 of a bandwidth-bound kernel, though not exactly there. For
the threadgroup kernel with long rows (4096 and more), the ratio rises to 1.67–2.48: with four or more elements
per thread per pass and far fewer rows, the per-row coordination is amortized over more bytes, and the kernel
behaves much more like a bandwidth-bound one.

#key-idea[
  *The time-per-item test.* To tell whether a kernel is bandwidth-bound, change the bytes per item (here,
  fp32 → fp16) and watch the time. If the time halves with the bytes, you are bandwidth-bound and should move fewer
  bytes. If the time stays the same, you are latency- or overhead-bound, and moving fewer bytes will not help;
  remove dependent steps and synchronization instead, or give the GPU more independent work.
]

*Where we beat `mx.softmax`, and where we lose.* In fp32, the SIMD-group kernel beats `mx.softmax` at every row
length it handles (90.6 vs 48.4 GB/s at `cols` $= 32$; 99.7 vs 81.8 at 1024). In fp16 it wins clearly at 32
columns (71.6 vs 25.3) and narrowly at 128 (101.1 vs 95.2), but *loses* at 512 and 1024 columns (72.9 vs 88.5 and
77.2 vs 93.2). For long rows, `mx.softmax` is ahead at 65,536 columns in both dtypes (67.7 vs 54.1 fp32, 86.6 vs
67.2 fp16); our threadgroup kernel, with only 64 rows and hence only 64 threadgroups there, drops noticeably, and
we have not diagnosed that drop. Interestingly, `mx.softmax` itself shows the latency-bound signature at
`cols` $= 32$: 693.1 µs in fp32 and 663.3 µs in fp16, a ratio of 1.04. Very short rows are hard for everyone.

*Single dispatch.* Without batching, our two kernels take 399–1022 µs per call, and the bandwidths are
correspondingly lower (23.1–53.6 GB/s for our two kernels). For a 16 MiB problem, the fixed cost of one
`mx.eval` round trip (Section 0.10) is a large fraction of the total, which is why we compare kernels batched.

== Numbers above the roof <sec:ch1-above-roof>

Several batched points exceed the 83.6 GB/s read roof by more than the run-to-run variation we have seen for
large arrays: the SIMD-group softmax at 99.7 GB/s (fp32, 1024 columns) and 101.1 GB/s (fp16, 128 columns), the
threadgroup softmax at 97.4 GB/s (fp16, 16,384 columns), and in vector add, `mx.add` at 105.7 GB/s and ours at
96.7 GB/s (fp16, $n = 2^20$), and `mx.add` at 98.6 GB/s (fp32, $n = 2^18$). The largest is
$105.7 \/ 83.6 approx 1.26$ times the roof. All of them are *small* problems — a softmax input is 16 MiB (fp32) or
8 MiB (fp16), a $2^20$-element fp16 vector is 2 MiB — and in batched mode *the same input* is read by all 16 calls
of a batch. The most plausible explanation is that part of those reads is served by on-chip caches rather than by
DRAM, so the "compulsory bytes ÷ time" formula credits the kernel with DRAM traffic that never happened. We have
not measured the M2's cache sizes, so we cannot confirm this; we report the numbers as measured and mark them as
*cache-inflated*. Large problems show at most a few percent above the roof (for instance 89.0 GB/s for the version-3 sum of
$2^26$ fp32 values, a 256 MiB input), which is within the variation of the roof itself.
That variation is larger than the roof's five rounds suggest: a second session, two days later, measured the
roof itself at 90.4 GB/s, outside the original rounds' 82.6–87.6 (@sec:ch1-rerun). The numbers above are those
of the original run and stay as they are; an excess over the roof should be read as evidence only when it is
well beyond about 10%.

#pitfall[
  A bandwidth above the measured roof is not a triumph; it is a sign that your byte count is wrong for that
  measurement — here, because a cache served bytes that the formula assumed came from DRAM. Before quoting a
  batched number for a small input, ask whether the batch re-reads the same data.
]

== How close to the hardware limit?

@tab:m1-headline collects representative headline numbers for each kernel family, as a percentage of
$beta = 83.6$ GB/s.

#figure(
  _tbl(
    (1fr, auto, auto, auto),
    align: (left, right, right, right),
    table.header([*Kernel (batched)*], [*Size*], [*GB/s*], [*% of 83.6*]),
    [Vector add (ours), fp32], [$2^26$ elements], [88.7], [106%],
    [Vector add (`mx.add`), fp32], [$2^26$ elements], [89.7], [107%],
    [Sum, v1 serial], [$2^24$ elements], [7.2], [8.6%],
    [Sum, v2 tree], [$2^24$ elements], [47.5], [56.9%],
    [Sum, v3 SIMD-group], [$2^24$ elements], [87.2], [104.2%],
    [Sum, v4 SIMD + float4], [$2^24$ elements], [82.5], [98.6%],
    [Sum, `mx.sum`], [$2^24$ elements], [86.9], [103.9%],
    [Softmax, threadgroup, fp16 (latency-bound example)], [$32768 times 128$], [37.1], [44.4%],
  ),
  caption: [Headline results of Chapter 1. All percentages are from the `pct_of_peak_read` fields of the JSON
    files.],
) <tab:m1-headline>

The large reductions and vector adds sit at the roof: there is nothing left to gain by changing the kernels, only
by moving fewer bytes. The softmax numbers resist a clean percentage. The fp16 threadgroup kernel's 44.4% is a
fair, *non*-inflated number (its time does not depend on bytes at all, so a cache cannot be helping it much), and
it is the clearest example in this chapter of a kernel far below the roof for a reason that is not memory. The
SIMD-group kernel's numbers (71.6–101.1 GB/s in fp16) come from a 8 MiB problem that the batch re-reads, so some
of them are cache-inflated, and we do not quote a single percentage for it. A cleaner measurement would use an
input much larger than any plausible cache; that is part of Exercise 9.

== How repeatable are these numbers? <sec:ch1-rerun>

Everything above was measured in one session, on 25 November 2026. To see how much of it a second session
reproduces, the Milestone 0 and 1 benchmarks were run again on 27 November 2026. *These files were added after
commit `9cea1a5`*, which pins the rest of this chapter: the re-run results are in `results/rerun-2026-11-27-ac/`
(`vector_add.json`, `reduction.json` and `softmax.json` for this chapter, `bandwidth.json` and `compute.json` for
Chapter 0), and `bench/compare_rerun.py` matched every row of the original files with the same row of the re-run
and wrote `results/rerun-2026-11-27-ac/comparison.json`. Same machine, macOS 15.6, MLX 0.32.4, AC power, Low Power
Mode off; two things differed. The battery was charging (42–48% during the run, against a steady 80%), and the
harness used the *hot-GPU protocol* that `bench/harness.py` gained after this chapter's runs: about one second of
GPU work before the warm-up, and a short re-warm (0.01 s) before every timed sample. Chapter 0, Section 0.10.9 ("A second run, two days later"),
describes the protocol and what it did to the numbers of that chapter. The cited numbers of this
chapter remain those of the original run, so that every chapter of the book uses one roof, 83.6 GB/s; the re-run
is a reproducibility check published alongside. (The `pct_of_peak_read` fields in the re-run files are relative to
the re-run's own roof, 90.4 GB/s; below we compare GB/s and times directly.)

For every matched row, `comparison.json` records a *speed ratio*: original median time ÷ re-run median time, so
a ratio above 1 means the re-run was faster. @tab:rerun-groups summarizes them for this chapter's three files and
for two size classes. The classes are those of `bench/compare_rerun.py`: "within ±10%" means
$0.90 <= "ratio" <= 1.10$; ">10% slower" means a ratio below $1 \/ 1.1 approx 0.909$ (the re-run took more than
1.1 times as long); ">10% faster" means a ratio above 1.10. The < 1 MiB class also includes the seven
dispatch-overhead rows of Chapter~0, and the ≥ 64 MiB class also includes Chapter~0's bandwidth-sweep and
thread-sweep rows; no softmax row falls in either class.

#figure(
  placement: auto,
  _tbl(
    (1fr, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.header([*Rows*], [*n*], [*Median ratio*], [*Within ±10%*], [*>10% slower*], [*>10% faster*]),
    [`vector_add.json`, all rows], [64], [0.95], [53.1%], [40.6%], [14.1%],
    [`reduction.json`, all rows], [140], [0.96], [64.3%], [30.0%], [7.1%],
    [`softmax.json`, all rows], [72], [0.98], [76.4%], [13.9%], [12.5%],
    [All memory rows, input < 1 MiB], [71], [0.90], [33.8%], [54.9%], [16.9%],
    [All memory rows, input ≥ 64 MiB], [103], [1.02], [79.6%], [4.9%], [15.5%],
  ),
  caption: [Original versus re-run, row by row, single and batched modes together. Ratios of 0.900–0.909 count
    as both "within" and "slower", so a row can sum to more than 100%. Data: `comparison.json`, `groups`.],
) <tab:rerun-groups>

*Large inputs repeat; small ones do not.* For inputs of 64 MiB and more, four rows in five land within ±10% of
the original, with a median ratio of 1.02. Below 1 MiB, only a third do, and more than half ran over 10% slower
in the re-run, hot-GPU protocol and all; the 10th and 90th
percentiles of the ratio are 0.78 and 1.32. The extremes in this chapter's files are small or mid-sized and mostly
`max` reductions at $n = 2^18$ (a 1 MiB input): version 3 in single mode went from 213.0 µs to 747.1 µs (ratio
0.29), and in batched mode version 4 went from 29.3 to 90.9 µs and version 2 from 52.9 to 143.5 µs; `mx.add` in
fp32 at $n = 2^16$, single, went from 170.0 to 357.5 µs. In the other direction, version 1 `max` at $2^14$,
batched, went from 99.7 to 38.7 µs (ratio 2.58). The worst rows were noisy *within* the re-run as well: for the
first of them, the re-run's own p10–p90 range is 408.2–2617.4 µs. The sum reductions at $n = 2^18$ moved much
less (version 4 batched: 29.3 → 31.6 µs).

@tab:rerun-headline puts the chapter's headline values side by side. Its values come from
`results/{reduction,vector_add,softmax}.json` and the files of the same names in `results/rerun-2026-11-27-ac/`
(`summary` for the $2^24$ sums, `rows` otherwise).

#figure(
  _tbl(
    (1fr, auto, auto),
    align: (left, right, right),
    table.header([*Quantity (batched)*], [*Original*], [*Re-run*]),
    [Sum $2^24$: v1 serial, GB/s], [7.2], [7.2],
    [Sum $2^24$: v2 tree, GB/s], [47.5], [43.9],
    [Sum $2^24$: v3 SIMD-group, GB/s], [87.2], [89.2],
    [Sum $2^24$: v4 SIMD + float4, GB/s], [82.5], [88.6],
    [Sum $2^24$: `mx.sum`, GB/s], [86.9], [85.9],
    [Sum $2^18$: v4 / v3, GB/s], [35.8 / 25.2], [33.2 / 23.5],
    [Sum $2^20$: v4 / v3, GB/s], [64.6 / 53.0], [63.6 / 50.7],
    [Sum $2^26$: v4 / v3, GB/s], [87.3 / 89.0], [89.3 / 93.2],
    [Max $2^24$: v3, GB/s], [85.6], [69.2],
    [Vector add fp32 $2^26$: ours / `mx.add`, GB/s], [88.7 / 89.7], [88.2 / 85.5],
    [Vector add fp32 $2^24$: ours / `mx.add`, GB/s], [82.1 / 88.5], [86.9 / 87.0],
    [Softmax tg fp16, `cols` 32–1024, GB/s], [36.2–37.1], [35.5–36.9],
    [Softmax tg, fp32 ÷ fp16 time, `cols` 32–1024], [1.00–1.08], [1.00–1.09],
    [Softmax simd, fp32 ÷ fp16 time, `cols` 32–1024], [1.55–2.10], [1.88–2.22],
    [Softmax simd over tg, fp32 / fp16], [1.24–1.40× / 1.96–2.72×], [1.03–1.36× / 1.95–2.64×],
    [Softmax tg $64 times 65536$, fp32 / fp16, GB/s], [54.1 / 67.2], [49.1 / 64.4],
  ),
  caption: [Headline values of this chapter in the original run and in the re-run. GB/s are compulsory bytes ÷
    batched median time; ratios are of batched median times. Sources as given in the text.],
) <tab:rerun-headline>

What survives, and what does not:

- *The reduction progression survives.* Serial 7.2 → tree 43.9 → SIMD-group 89.2 GB/s at $2^24$, 6.1× and
  12.4× over version 1 (originally 6.6× and 12.1×). From $2^18$ up, version 1, limited by
  its own dependency chain, repeats to the digit (5.7, 6.8, 7.1, 7.2, 7.2 GB/s in both runs).
- *The "version 4 trails version 3" result is weaker than it looked.* At $2^24$ the gap shrank from 5% to under
  1% (88.6 against 89.2 GB/s), well inside the between-session variation of @tab:rerun-groups. For the `sum`, version 4
  was below version 3 at $2^24$ and $2^26$ in both runs, so what the data support is that version 4 did not beat
  version 3 at large sizes; the size of the gap is not established. For `max` at $2^24$ the re-run reversed the
  order (version 4 86.3 against version 3 69.2 GB/s; originally 79.9 against 85.6). The mid-size win of version 4
  ($2^18$, $2^20$) survives.
- *The `max` figure quoted after @fig:res-red-n did not repeat:* version 3 `max` at $2^24$, a 64 MiB
  input, fell from 85.6 to 69.2 GB/s (and `mx.max` from 82.4 to 66.5), while the `sum` beside it rose. Even a
  large input can move by about 20% between sessions.
- *The latency-bound softmax diagnosis survives intact.* The fp16 threadgroup kernel again sits at 35.5–36.9 GB/s
  for rows of up to 1024, and its fp32/fp16 time ratio is again 1.00–1.09: halving the bytes still does not
  change the time. The SIMD-group kernel's ratio is 1.88–2.22, if anything closer to the bandwidth-bound factor
  of 2 than before, and it is faster than the threadgroup kernel at every row length in both runs. The smallest
  margin, 1.03× in fp32 at 32 columns, comes from the SIMD-group kernel slowing from 370.5 to 465.0 µs
  there.
- *Our fp16 SIMD-group softmax against `mx.softmax` did not repeat at long rows.* It lost at 512 and 1024
  columns originally (72.9 against 88.5 and 77.2 against 93.2 GB/s) and won at both in the re-run (92.8 against
  88.5 and 93.6 against 86.0).
- *The other open questions of the Summary.* Besides the version 4 gap above, the dip of our vector add at exactly $2^24$
  fp32 did not reproduce (86.9 GB/s, against 87.0 for `mx.add`), and a new dip appeared at $2^22$ fp32 (86.8 → 64.3
  GB/s). We cannot tell either dip apart from between-session variation, so neither should be read as a property
  of the kernel. The threadgroup softmax's drop at 65,536 columns did reproduce.
- *Points above the roof.* Against the re-run's own roof of 90.4 GB/s, the small, re-read inputs of
  @sec:ch1-above-roof are still above it in several cases (`mx.add` 102.7 and ours 95.1 GB/s in fp16 at
  $n = 2^20$; the SIMD-group softmax 94.1 GB/s in fp16 at 128 columns; and, not in the list of
  @sec:ch1-above-roof, ours at 105.1 GB/s in fp16 at $n = 2^22$, 92.5 originally), consistent with the
  cache-inflation reading. But in the re-run, 256 MiB inputs also exceeded the roof: at $2^26$, `mx.sum` reached
  97.2 GB/s, 7.5% above the re-run roof and above its highest round (92.6 GB/s), `mx.max` 97.4 and the version 3
  `sum` 93.2 GB/s. A 256 MiB input is far larger than the caches we would expect, though we have not measured
  them; we have no explanation, and take it as one more sign that a single-session roof is uncertain by several percent.

*What the data support.* The roof itself moved by 8% (83.6 → 90.4 GB/s), its new median lying outside the
original five rounds; and for large inputs, 80% of rows reproduced within ±10%. The percent-of-roof figures of
@tab:m1-headline should therefore be read as uncertain by roughly ±10% for large inputs, with individual rows
(such as the `max` above) off by more. For inputs of about 1 MiB and below, the middle 80% of the rows of the < 1 MiB class
moved by factors of 0.78–1.32, and individual rows by much more: up to 3.5 times slower (ratio 0.29, at exactly
1 MiB, just outside that class) and 2.6 times faster (ratio 2.58, at 64 KiB). Only the qualitative statements — overhead-bound, latency-bound, which kernel
is faster, where the margin is large — should be carried forward. The two runs also differ in battery state (charging at 42–48% versus a
steady 80%), in the thermal history of a fanless machine, in whatever the operating system was doing in the
background, and in the timing protocol. We did not test any of these separately, so the re-run cannot say which
of them, if any, caused the differences.

#key-idea[
  *One session is one sample.* The spread of rounds within a session underestimates the spread between sessions.
  Before a number carries a conclusion, ask whether a second session would reproduce it: here, the large
  orderings (serial < tree < SIMD-group) and the latency-bound diagnosis did, while gaps of a few percent, and some
  orderings between close competitors, did not; nor did two thirds of the times for inputs below 1 MiB, to within
  10%.
]

= Bugs and lessons <sec:ch1-bugs>

The bug numbers below are those of the bug log in `PROGRESS.md`. Two of them (\#5 and \#6) were found in
Milestone 0 and are recalled because they shaped the code of this chapter; \#8 is the Milestone 1 bug behind
the second softmax kernel.

#bug(
  [Bug 5 (recalled): pointers carry an address space],
  [A Metal compile error, `reinterpret_cast` from `const constant float *` to `const device float4 *`, appeared
    only for 4-element inputs.],
  [MLX 0.32.4 binds inputs with fewer than 8 elements as `const constant T*` and larger ones as
    `const device T*` (seen in the generated signatures with `verbose=True`). Casting between address spaces is
    illegal.],
  [In Chapter 1, the vector loads of reduction version 4 go through `load4`, overloaded for both address spaces
    (lines 53–62 of `reduce_common.metal`, @lst:load4). The softmax kernels need no overload: they only index
    `x[base + j]`, which works for both. The tests include tiny shapes (e.g. a $1 times 1$ and a $1 times 5$
    softmax) that exercise the `constant` path, while `test_softmax_large_logits_stable_vs_naive` uses 8 rows of 4
    so that its input is in `device` memory.],
  [Test tiny shapes; they take different code paths. Code that only indexes is portable across address spaces;
    code that reinterprets pointers is not.],
)


#bug(
  [Bug 6 (recalled): size the grid to the work],
  [In Milestone 0, our read kernel lost to `mx.sum` on a small input.],
  [Its grid was a fixed size; on small inputs most of the launched threads had nothing to do, yet each had to be
    launched and retired.],
  [In Chapter 1 every launch computes its grid from the data: reduction versions 1–3 launch
    $ceil(n \/ "tg")$ threadgroups, version 4 launches `max(1, min(MAX_GROUPS, ceil((n // 4) / tg)))` (line 56 of
    `ops/basics.py`, so a small input does not get 256 mostly idle threadgroups), and the SIMD-group softmax
    launches $ceil("rows"\/8)$ threadgroups.],
  [Idle threads are not free. The small-size results of @fig:res-red-n show how large fixed costs are even when
    the grid is right.],
)

#bug(
  [Bug 8: short-row fp16 softmax stuck at about 36 GB/s],
  [The threadgroup-per-row softmax ran at 36.2–37.1 GB/s in fp16 for rows of 32–1024 elements (batched), while
    `mx.softmax` reached 88.5–95.2 GB/s for rows of 128–1024.],
  [fp16 halved the bytes per row but not the time per row (@tab:latency: ratio 1.00–1.08). For a row of
    128 elements, one threadgroup spends its time on four barriers and dependent two-level reductions; the
    kernel is latency-bound, not bandwidth-bound.],
  [A second kernel, `softmax_simd.metal`: one SIMD-group per row, the row held in registers, `simd_max` and
    `simd_sum`, zero barriers, a single read. fp16 short rows now run at 71.6–101.1 GB/s (the upper end
    cache-inflated), and `variant="auto"` selects this kernel for rows of up to 1024 elements.],
  [Halve the bytes per item and watch the time. If the time halves (GB/s stays put), you are bandwidth-bound and
    should move fewer bytes; if the time stays the same (GB/s halves), you are latency- or overhead-bound, and the
    fix is less coordination, not fewer bytes.],
)

#aside("The pattern behind these bugs")[
  None of them crashed at runtime except bug 5, and that one only for tiny inputs. Bug 6 and bug 8 produced
  plausible-looking numbers that were merely *low*. As in Chapter 0, the defence is to predict before you
  measure: from the bytes and the roof, an fp16 softmax over $2^22$ elements (8 MiB in, 8 MiB out) "should" take about
  $2 dot 2^22 dot 2 "B" \/ 83.6 "GB/s" approx 200$ µs in fp16; a measured 450 µs is a discrepancy to explain, not
  a fact to report.
]

= Summary <sec:ch1-summary>

- *`mx.fast.metal_kernel`* turns a Metal function body into a kernel: MLX generates the signature from the input
  and output names, template arguments (`Dtype`, `int`, `bool`) become C++ template parameters baked into the
  kernel's name, and the grid counts *threads*. Our loader adds `// @@include` to share helpers between kernels.
- *Vector add* is the elementwise template: one thread per element, a bounds check for the rounded-up grid,
  coalesced accesses. At large sizes it runs at the memory system's limit (88.7 GB/s fp32 at $2^26$ elements,
  batched) — the same as `mx.add`.
- *Reductions* need associativity and an identity element; floating-point addition is only approximately
  associative, so a parallel sum may differ from a sequential one in the last bits. We reduce in *passes*, each
  turning $n$ values into one partial per threadgroup.
- *Barriers* order threads within a threadgroup; reading threadgroup memory that another thread writes without a
  barrier in between is a *data race*. A barrier must be reached by every thread of the threadgroup.
- *Four reductions, same arithmetic, 12× apart:* serial 7.2 → tree 47.5 → SIMD-group 87.2 GB/s for $2^24$ fp32
  values, batched. `simd_sum`/`simd_max` combine 32 lanes in registers with no memory and no barrier; with them,
  our sum matches `mx.sum` at large sizes. More work per thread (version 4) helps where the kernel is
  overhead-bound (35.8 vs 25.2 GB/s at $2^18$) and not where it is already at the roof.
- *Softmax* must subtract the row maximum: in fp32, $e^t$ overflows for $t > 88.72$ (fp16: $11.09$). Shift
  invariance makes this free in exactness, and the max term makes the denominator at least 1. Example:
  $(100, 99, 98) -> (0.665, 0.245, 0.090)$, where the naive formula gives NaN.
- *Two softmax kernels.* One threadgroup per row with three passes is simple but, for short rows,
  *latency-bound*: in fp16 it sits at 36–37 GB/s whatever the row length up to 1024, because its time does not
  depend on bytes. One SIMD-group per row, with the row in registers, no barriers and a single read, is
  1.24–1.40× faster in fp32 and 1.96–2.72× in fp16.
- *Diagnose before optimizing.* The time-per-item test separates bandwidth-bound from latency/overhead-bound.
  Batched numbers on small, re-read inputs can be cache-inflated (we saw up to 105.7 GB/s against a roof of
  83.6); report them as such.
- Open questions we leave honestly open: why version 4 trails version 3 slightly at large sizes, why our vector
  add trailed `mx.add` at exactly $2^24$ fp32, and why our threadgroup softmax drops at 65,536 columns.
- *One session is one sample.* A second session (@sec:ch1-rerun, files added after `9cea1a5`) reproduced the
  reduction ordering and the latency-bound softmax diagnosis, and 80% of large-input rows within ±10%; but only a
  third of the rows below 1 MiB, and the roof itself came out at 90.4 GB/s. The version 4 gap at $2^24$ shrank to
  under 1%, and the vector add dip at $2^24$ did not reproduce while a new one appeared at $2^22$, so neither dip should be
  read as a property of the kernel; two of the open questions above may not be real effects. Read this chapter's
  percent-of-roof figures for large inputs as uncertain by roughly ±10%; for small inputs, keep only the
  qualitative conclusions.

= Exercises <sec:ch1-exercises>

Exercises marked *easy* check that you can apply a definition; *medium* ones need a short derivation or a careful
reading of the code; *hard* ones ask you to design or measure something. Full solutions are in Appendix A.

#exercise("easy")[
  *Softmax by hand.* (a) Compute $"softmax"(3, 1, 1, 0)$ to three decimal places. (b) Without further
  computation, give $"softmax"(1003, 1001, 1001, 1000)$, and say which property you used. (c) Compute
  $"softmax"(0, ln 3)$ exactly. (d) Compute the log-sum-exp of $(ln 2, ln 3, ln 5)$ exactly.
]

#exercise("easy")[
  *Overflow thresholds.* Our naive kernel (`softmax_naive.metal`) computes $e^(x_j) \/ sum_k e^(x_k)$ in fp32.
  (a) What does it output for the row $(90, 0)$, entry by entry? (b) What does it output for the row
  $(88.5, 88.5)$, even though $e^(88.5)$ is finite? (c) What does the stable kernel output for the row of (b),
  and why can no row make the stable kernel's exponentials overflow?
]

#exercise("easy")[
  *Floating-point associativity.* In fp16, the spacing between adjacent representable numbers is 2 from 2048
  to 4096 and 4 from 4096 to 8192; assume round-to-nearest-even. (a) Compute $(2048 + 1) + 1$ and
  $2048 + (1 + 1)$. (b) Compute $(((4096 + 1) + 1) + 1) + 1$ and $4096 + (((1 + 1) + 1) + 1)$. (c) What do (a) and (b) imply for a test that compares our parallel sum with a
  sequential Python sum?
]

#exercise("easy")[
  *Mean.* Write a Python function `mean(x)` on top of `basics.reduce` that returns the mean of all elements of
  `x` as an fp32 scalar. Which identity element does the underlying reduction use, and why is it important
  that `reduce` accumulates in fp32 when `x` is fp16?
]

#exercise("medium")[
  *A tree by hand.* `reduce_tree.metal` runs a threadgroup of 8 threads on the values $(3, 1, 4, 1, 5, 9, 2, 6)$:
  in each round, for `stride` = 4, 2, 1, every thread with `lid < stride` sets
  `buf[lid] = buf[lid] + buf[lid + stride]`. (a) Write the contents of `buf[0..3]` after each round. (b) How many
  barriers does the threadgroup execute in total, counting the one after the initial load? (c) For a threadgroup
  of 256, compare the number of combine operations (*work*) and the length of the longest chain of dependent
  combines (*span*) for the serial version and the tree. (d) Write the sum computed by the tree in (a) as a fully
  parenthesized expression. Is it the same association as a left-to-right loop?
]

#exercise("medium")[
  *Spot the race.* (a) Suppose the leading `threadgroup_barrier` (line 43 of @lst:tg-reduce) were deleted. In
  `softmax.metal`, `threadgroup_reduce` is called twice with the same `buf` (lines 31 and 39). Describe a
  concrete interleaving of two SIMD-groups, A and B, that produces a wrong result, and say what goes wrong in the
  output. (b) A colleague adds `threadgroup_barrier(mem_flags::mem_threadgroup);` after line 34 of
  `softmax_simd.metal` "for safety". Explain why this can break the kernel for `rows` $= 13$.
]

#exercise("medium")[
  *Counting passes.* `basics.reduce` launches passes until one value is left (see the Python driver section). For
  $n = 1000000$, how many passes, and how many partials after each, does `variant="simd"` need with a threadgroup
  of 256? Of 1024? And `variant="simd_vec"` with 256 and with 1024 (`MAX_GROUPS` = 256)? In the last case, which
  threads handle the tail in the second pass?
]

#exercise("medium")[
  *Diagnose from data.* From `results/softmax.json` (batched): the threadgroup kernel takes 424.7 µs (fp32) and
  172.3 µs (fp16) for $256 times 16384$; the SIMD-group kernel takes 348.8 µs (fp32) and 165.9 µs (fp16) for
  $32768 times 128$; the threadgroup kernel takes 451.5 µs and 451.7 µs for $32768 times 128$. (a) Compute the
  fp32/fp16 time ratio and the time per row for each pair. (b) Classify each kernel–shape pair as
  bandwidth-bound or latency-bound, and justify. (c) The first pair has a ratio *above* 2. What could cause
  that?
]

#exercise("medium")[
  *Cache inflation.* For vector add with fp16 and $n = 2^20$, batched, `mx.add` took 59.5 µs per call.
  (a) How many bytes does the bandwidth formula count per call, and what bandwidth does that give? (b) How many
  bytes of *input* does a batch of 16 calls read if every read goes to DRAM, and how many distinct input bytes are
  there? (c) Propose two changes to the benchmark that would remove the inflation, and say what each costs.
]

#exercise("hard")[
  *Fully masked rows.* In attention (Chapter 2 onward), some scores are set to $-infinity$ to forbid a position.
  (a) What do `softmax.metal` and `softmax_simd.metal` output for a row in which *every* entry is $-infinity$?
  Trace the values of $m$, the shifted exponent, $s$ and `inv`. (b) Modify `softmax_simd.metal` (two small changes) so
  that such a row produces all zeros, while every other row is unchanged. (c) Why does the row
  $(-10^30, 10^30, 0)$, which `test_softmax_extreme_values` checks, *not* hit this problem?
]

#exercise("hard")[
  *Rows up to 2048.* (a) What is the smallest change to the repository that makes `softmax(x)` use the
  SIMD-group kernel for rows of up to 2048 elements? Does the Metal code need to change? (b) How many floats does
  each lane then hold in `vals`, and what could go wrong? (c) Write down a *prediction* for the fp16 batched
  bandwidth at `cols` $= 2048$ for both kernels before you measure, with your reasoning, then design the
  measurement (which script, which shapes, which comparison). Finally run it and compare.
]

#exercise("hard")[
  *Argmax.* Design a GPU `argmax(x)` that returns the *smallest* index $i$ with $x_i = max_k x_k$, reusing as
  much of the existing reduction machinery as you can. Write the Metal body of the key kernel, the identity
  element of the operation you reduce with, and the Python driver. Explain why storing indices in a `float` would
  be a bug for large arrays, and say what your function does if `x` contains a NaN.
]

#exercise("hard")[
  *Is a 5% gap real?* From @tab:rerun-headline and the batched rows of `results/reduction.json` and
  `results/rerun-2026-11-27-ac/reduction.json`: for the sum of $2^24$ fp32 values, version 3 took 770.0 µs and
  version 4 813.9 µs per call in the original run, and 752.3 µs and 757.7 µs in the re-run. (a) Compute the time of version
  4 relative to that of version 3 in each run. (b) Using @tab:rerun-groups, can you conclude from the original run
  alone that version 4 is slower than version 3 at this size? (c) Design a measurement that would settle the
  question, and say why it is less sensitive to drifting conditions than timing each kernel in its own block of
  samples, one after the other, as `bench/reduction.py` does.
]

= Glossary <sec:ch1-glossary>

#glossary(
  ([Associativity], [Property of an operator $plus.o$ that $(a plus.o b) plus.o c =
    a plus.o (b plus.o c)$. Lets a reduction combine elements in any grouping, e.g. as a tree. Holds for
    `max`; holds only approximately for floating-point `+`.]),
  ([Barrier], [`threadgroup_barrier(mem_flags::mem_threadgroup)`: every thread of the threadgroup waits until
    all have arrived, and threadgroup-memory writes made before it are visible to reads after it. Must be reached
    by every thread of the threadgroup.]),
  ([Bandwidth-bound], [Limited by the rate at which bytes move between DRAM and the cores; time scales with bytes
    moved.]),
  ([Between-session variation], [How much a measurement changes when the same benchmark is run again in another
    session. On this machine it exceeded the spread of the rounds within one session (@sec:ch1-rerun).]),
  ([Cache-inflated], [A bandwidth figure higher than DRAM can deliver because some "compulsory" bytes were
    actually served by a cache, typically when a batch re-reads a small input.]),
  ([Compulsory bytes], [The minimum traffic of a kernel: each input read once, each output written once.]),
  ([Data race], [Two threads access the same memory location without ordering, at least one of them writing; the
    result depends on timing.]),
  ([Grid-stride loop], [A loop in which thread `gid` handles elements `gid`, `gid + n_threads`, …, so a fixed
    grid can cover any input size.]),
  ([Identity element], [A value $e$ with $e plus.o a = a$ for all $a$: $0$ for `+`, $-infinity$ for
    `max`. Used to fill threads or slots that have no data.]),
  ([Latency-bound], [Limited by chains of dependent steps (and synchronization) rather than by bytes or
    arithmetic; time per item stays constant when the bytes per item change.]),
  ([Log-sum-exp (LSE)], [$ln sum_k e^(x_k)$, computed safely as $m + ln sum_k e^(x_k - m)$ with $m = max_k
    x_k$.]),
  ([Multi-pass reduction], [A reduction launched repeatedly, each pass turning $n$ values into one *partial* per
    threadgroup, until one value remains.]),
  ([NaN], ["Not a number": the IEEE floating-point result of an undefined operation such as
    $infinity \/ infinity$ or $0 \/ 0$; any arithmetic with a NaN yields NaN.]),
  ([Overflow / underflow], [A result too large (becomes $plus.minus infinity$) or too close to zero (loses
    precision, then becomes $0$) for the floating-point format. fp32 max $approx 3.4 times 10^38$; fp16 max
    $65504$.]),
  ([Overhead-bound], [Limited by fixed per-call costs (launching and retiring passes, the round trip of an
    evaluation) rather than by bytes; the per-call time barely grows with the input size.]),
  ([Reduction], [Folding a collection into one value with an associative operator, e.g. sum or max.]),
  ([Register array], [A small fixed-size array private to a thread (`float vals[N]`), with a compile-time size
    so the compiler can keep it in registers.]),
  ([Shift invariance], [$"softmax"(bold(x) + c) = "softmax"(bold(x))$ for any constant $c$; justifies
    subtracting the row maximum.]),
  ([SIMD-group function], [A hardware operation across the 32 lanes of a SIMD-group, e.g. `simd_sum`,
    `simd_max`; lanes exchange register values directly, without memory or barriers.]),
  ([Softmax], [$"softmax"(bold(x))_j = e^(x_j) \/ sum_k e^(x_k)$: turns a vector of scores into positive weights
    summing to one.]),
  ([Spill], [When a thread needs more registers than are available, the compiler moves values to memory,
    adding memory traffic.]),
  ([Template parameter], [A compile-time constant or type given to a kernel, e.g. `("N", 4)` in MLX's
    `template=` list; each distinct value compiles a separate kernel.]),
  ([Threadgroup memory], [Fast on-chip memory shared by the threads of one threadgroup; a scratchpad for
    cooperation, e.g. `threadgroup float buf[32]`.]),
  ([Time-per-item test], [Change the bytes per item and watch the time: proportional means bandwidth-bound,
    constant means latency- or overhead-bound.]),
  ([Tree reduction], [Combining values pairwise in rounds, halving the number of active values each round:
    $log_2 n$ rounds for $n$ values.]),
  ([Work / span], [Work: total number of operations. Span: length of the longest chain of operations that must
    happen one after another. Serial sum of $n$: work $n - 1$, span $n - 1$; tree: work $n - 1$, span
    $log_2 n$.]),
)

= Further reading <sec:ch1-further-reading>

- M. Harris. "Optimizing Parallel Reduction in CUDA." NVIDIA presentation, 2007. The classic step-by-step
  optimization of a GPU sum, from a naive tree to fully unrolled multi-element-per-thread versions. It targets
  CUDA on 2007 hardware, so its exact numbers do not transfer, but the progression (avoid idle threads, cut
  synchronization, do more work per thread) is the one this chapter followed.
- D. Goldberg. "What Every Computer Scientist Should Know About Floating-Point Arithmetic." _ACM Computing
  Surveys_ 23(1), 1991. Rounding, overflow, special values such as infinity and NaN, and why floating-point
  addition is not associative.
- N. J. Higham. _Accuracy and Stability of Numerical Algorithms_, 2nd ed. SIAM, 2002. The chapter on summation
  analyzes how the order of a floating-point sum (sequential, pairwise/tree, compensated) affects its error.
- T. H. Cormen, C. E. Leiserson, R. L. Rivest, C. Stein. _Introduction to Algorithms_, 3rd ed. MIT Press, 2009.
  The chapter on multithreaded algorithms defines work and span precisely.
- Apple. _Metal Shading Language Specification_. The reference for `threadgroup_barrier` and `mem_flags`, the
  SIMD-group functions (`simd_sum`, `simd_max`, …), address spaces, and the kernel attributes used here.
- MLX documentation, "Custom Metal Kernels". How `mx.fast.metal_kernel` generates signatures, handles template
  arguments, grids and threadgroups.
- M. Milakov, N. Gimelshein. "Online normalizer calculation for softmax." arXiv:1805.02867, 2018. Shows how to
  compute the max and the sum of a softmax in a *single* pass, by rescaling the running sum whenever the running
  maximum changes — the idea behind the attention kernels of later chapters.

#appendix[
= Solutions to exercises <sec:ch1-solutions>

#solution[
  (a) Shift by the maximum 3: $(0, -2, -2, -3)$, exponentials $(1, 0.13534, 0.13534, 0.04979)$, sum $1.32046$,
  so $"softmax"(3, 1, 1, 0) approx (0.757, 0.102, 0.102, 0.038)$. (The rounded entries sum to 0.999; the
  exact ones sum to 1.)

  (b) The same, $(0.757, 0.102, 0.102, 0.038)$, by shift invariance (@eq:shift) with $c = 1000$. (Computed
  naively in fp32 it would be NaN: $e^1003$ overflows.)

  (c) $e^0 = 1$ and $e^(ln 3) = 3$, sum $4$: $"softmax"(0, ln 3) = (1\/4, 3\/4)$ exactly.

  (d) $e^(ln 2) + e^(ln 3) + e^(ln 5) = 2 + 3 + 5 = 10$, so $"LSE" = ln 10$ exactly ($approx 2.303$), with no
  max subtraction needed. As always, it lies above the maximum $ln 5 approx 1.609$.
]

#solution[
  (a) $90 > 88.72$, so $e^90$ overflows to $infinity$ (@eq:overflow), while $e^0 = 1$. The sum is $infinity$.
  Entry 1 is $infinity \/ infinity = "NaN"$; entry 2 is $1 \/ infinity = 0$. Output: (NaN, 0). The correct
  answer is $(1\/(1 + e^(-90)), e^(-90)\/(1 + e^(-90)))$, which is 1 in the first entry to every digit fp32 keeps.

  (b) Each $e^(88.5) approx 2.72 times 10^38$ is finite, but their sum, $5.45 times 10^38$, exceeds the fp32
  maximum and overflows. Both entries become $"finite" \/ infinity = 0$. The output is $(0, 0)$ instead of
  $(0.5, 0.5)$ — no NaN, just silently wrong. Overflow can happen in the *sum* even when every term is finite.

  (c) $m = 88.5$, the shifted row is $(0, 0)$, the exponentials are $(1, 1)$ and the output is $(0.5, 0.5)$,
  exactly. After the max subtraction every exponent is $<= 0$, so every exponential lies in $(0, 1]$, and the
  sum of `cols` such terms is at most `cols`: nothing can overflow.
]

#solution[
  (a) $2048 + 1 = 2049$ lies exactly halfway between the neighbours 2048 and 2050; round-to-even picks 2048
  (even significand). Adding 1 again gives 2048 once more. So $(2048 + 1) + 1 = 2048$, while
  $2048 + (1 + 1) = 2050$, which is representable. This is the fp32 example of @sec:float-assoc, $2^13$ times
  smaller.

  (b) Near 4096 the neighbours are 4096 and 4100, so $4096 + 1 = 4097$ rounds to the nearer one, 4096 (no tie this
  time). Every further $+ 1$ does the same: the left-to-right sum is stuck at 4096. In the other order
  $1 + 1 + 1 + 1 = 4$ exactly, and $4096 + 4 = 4100$ is representable. A running sum that is large compared with
  each addend can lose *all* of them, whichever way ties are broken.

  (c) A parallel reduction adds in a different order from a sequential loop (here: per-thread, then
  per-SIMD-group, then across SIMD-groups, then across passes), so the last bits can differ. Tests must compare
  with a tolerance — and preferably against a more accurate reference (the repository's references in
  `reference.py` compute in float64). For `max` the order does not matter, and the repository tests `max` for
  exact equality (`test_reduce_max_f32_exact`).
]

#solution[
  A sketch (not part of the repository):

  ```python
  def mean(x: mx.array) -> mx.array:
      return basics.reduce(x, "sum") / x.size
  ```

  `reduce` with `"sum"` uses the identity $0$ (`reduce_identity<OP_SUM>` returns `0.0f`): threads past the end of
  the input contribute $0$, which leaves the sum unchanged. Accumulating in fp32 matters because fp16 has an
  11-bit significand and a maximum of 65504: a sum of a million fp16 values of size about 1 would exceed 65504
  (overflow to `inf`), and long before that, adding a small value to a large running sum would lose most of its
  bits (as in Exercise 3). `reduce` loads every element as `float` and writes fp32
  partials, so only the input is fp16. The mean of an empty array is undefined; `mean` divides by zero there, so
  a careful version should reject `x.size == 0`.
]

#solution[
  (a) Start: `buf` $= (3, 1, 4, 1, 5, 9, 2, 6)$.
  After `stride` = 4 (threads 0–3): `buf[0..3]` $= (3+5, 1+9, 4+2, 1+6) = (8, 10, 6, 7)$.
  After `stride` = 2 (threads 0–1): `buf[0..1]` $= (8+6, 10+7) = (14, 17)$.
  After `stride` = 1 (thread 0): `buf[0]` $= 14 + 17 = 31$. Check: $3+1+4+1+5+9+2+6 = 31$.

  (b) One barrier after the load plus one per round: $1 + 3 = 4$.

  (c) Serial (version 1): thread 0 performs 256 combines (starting from the identity), in a single dependent
  chain: work 256, span 256 (255 if one starts from the first element instead of the identity). Tree: $128 + 64 + dots + 1 = 255$ combines, but the longest dependent chain is one
  combine per round, $log_2 256 = 8$ rounds: work 255, span 8. Same work, 32× shorter span — and 9 barriers.

  (d) $((3 + 5) + (4 + 2)) + ((1 + 9) + (1 + 6))$. A left-to-right loop computes
  $((((((3 + 1) + 4) + 1) + 5) + 9) + 2) + 6$. Different association; for integers the same result, for floats
  possibly not (Exercise 3).
]

#solution[
  (a) Consider two SIMD-groups A and B in the same threadgroup. In the first call (`OP_MAX`), both write their
  partial maxima to `buf[A]` and `buf[B]`, and both pass the (remaining) middle barrier. Now A is fast: it reads
  `buf[0..n_simd-1]`, gets the row maximum, runs the whole pass-2 loop, enters the second call and — with no
  leading barrier — immediately executes `simd_sum` and lane 0 writes its partial *sum* into `buf[A]`. B is slow:
  only now does it execute line 49 of `reduce_common.metal` in the *first* call, reading `buf[A]`, which no longer holds A's maximum but
  A's partial sum. B's threads compute a wrong $m$ (the maximum of maxima and a sum). Then B's threads compute
  $e^(x_j - m)$ with the wrong $m$, while A's threads use the right one; the threadgroup sums mix the two, and
  the output row neither equals the softmax nor, in general, sums to 1. The bug would be intermittent, since it
  depends on timing. The leading barrier forbids any thread from writing `buf` in call 2 until every thread has
  finished reading it in call 1.

  (b) With 13 rows and 8 rows per threadgroup, the second threadgroup has SIMD-groups for rows 8–15, and those for
  rows 13, 14, 15 return at line 23. A `threadgroup_barrier` requires *every* thread of the threadgroup to arrive;
  the returned SIMD-groups never will. The Metal Shading Language does not define what happens then; in practice
  this can hang the GPU or silently misbehave. The kernel needs no barrier (it uses no threadgroup memory), so the
  "safety" barrier is pure risk.
]

#solution[
  `variant="simd"` (one element per thread):
  - tg 256: pass 1: $ceil(1000000 \/ 256) = 3907$ partials (since $256 dot 3906 = 999936 < 1000000$);
    pass 2: $ceil(3907 \/ 256) = 16$; pass 3: $1$. *Three passes.*
  - tg 1024: pass 1: $ceil(1000000 \/ 1024) = 977$; pass 2: $1$. *Two passes.*

  `variant="simd_vec"`: the number of groups is $max(1, min(256, ceil(floor(n\/4) \/ "tg"))) $.
  - tg 256: pass 1: $floor(n\/4) = 250000$, $ceil(250000 \/ 256) = 977$, capped at 256 partials; pass 2:
    $floor(256\/4) = 64$, $ceil(64\/256) = 1$ group: $1$ value. *Two passes.*
  - tg 1024: pass 1: $ceil(250000 \/ 1024) = 245$ (below the cap) partials; pass 2: $n = 245$,
    $floor(245\/4) = 61$ vectors, 1 group: *two passes*. In the second pass, $4 dot 61 = 244$ elements are covered by
    vectors, and the tail is the single element with index 244: `tail = 4 * n_vec + gid` is $< 245$ only for
    `gid` = 0, so thread 0 takes it.
]

#solution[
  (a) and (b):
  - Threadgroup kernel, $256 times 16384$: ratio $424.7 \/ 172.3 approx 2.465$ (2.47 in @tab:latency, which uses the unrounded medians); per row $424.7 "µs" \/ 256 approx
    1.66$ µs (fp32) and $172.3 \/ 256 approx 0.67$ µs (fp16). Time falls at least in proportion to bytes:
    *bandwidth-bound*.
  - SIMD-group kernel, $32768 times 128$: ratio $348.8 \/ 165.9 approx 2.10$; per row $approx 10.6$ ns and
    $approx 5.1$ ns. *Bandwidth-bound* (time halves with bytes). Its ratio, like the first pair's, is slightly above
    2 and its fp16 bandwidth (101.1 GB/s) is above the roof, so part of it is cache-inflated; see (c).
  - Threadgroup kernel, $32768 times 128$: ratio $451.5 \/ 451.7 approx 1.00$; per row $approx 13.8$ ns in both
    dtypes. Time is independent of bytes: *latency-bound*.

  (c) A purely bandwidth-bound kernel would show a ratio of 2. A ratio above 2 means the fp16 run moved its bytes
  at a *higher* effective rate than the fp32 run: indeed 97.4 GB/s versus 79.0. The likely cause is caching: the
  fp16 input is 8 MiB rather than 16 MiB, and a smaller input re-read by every call of a batch is more likely to
  be partly served from a cache. (The threadgroup kernel also re-reads each row in passes 2 and 3; a 32 KiB fp16
  row is more likely than a 64 KiB fp32 row to still be cached between passes.) We have not measured the caches,
  so this remains a hypothesis.
]

#solution[
  (a) $3 n s = 3 dot 2^20 dot 2 = 6291456$ bytes. Bandwidth $6291456 \/ (59.5 times 10^(-6)) approx 105.7$ GB/s
  — 26% above the 83.6 GB/s roof.

  (b) Each call reads $2 dot 2^20 dot 2 = 4$ MiB of input, so a batch of 16 issues $64$ MiB of input reads, but
  there are only 4 MiB of distinct input bytes. If a cache holds part of those 4 MiB between calls, those reads
  never reach DRAM.

  (c) Two options. *Use a large input*, so that the data cannot stay cached between calls (for instance the
  $2^26$-element points, which show no inflation). Cost: memory — every batched call also allocates its output,
  and the batch must be capped to fit the working-set budget (`batch_size` in `bench/harness.py`). *Give each call
  of a batch its own inputs* (16 different pairs of arrays), so that no call re-reads another's data. Cost: 16
  times the input memory, and the size at which inputs start fitting in a cache becomes part of what you are
  measuring. Either way, report single-dispatch numbers alongside, since they cannot benefit from cross-call reuse.
]

#solution[
  (a) For a row of all $-infinity$: pass 1 gives $m = -infinity$. In pass 2, $x_j - m = -infinity - (-infinity) =
  "NaN"$, and $e^"NaN" = "NaN"$, so $s = "NaN"$ and $"inv" = "NaN"$: every output is NaN, in both kernels. (In
  `softmax_simd.metal` the padding slots also become NaN, but they are never written.) The float64 reference in
  `reference.py` behaves the same way, since it also computes $x - m$.

  (b) A sketch (not in the repository): after line 34 (`m = simd_max(m);`) add

  ```cpp
  if (m == -INFINITY) { m = 0.0f; }          // fully masked row: avoid -inf - -inf
  ```

  so that every term becomes $e^(-infinity - 0) = 0$ and $s = 0$; and replace line 43 with

  ```cpp
  float inv = s > 0.0f ? 1.0f / s : 0.0f;    // 0 * 0 = 0 instead of 0 * inf = NaN
  ```

  Both changes are needed: with only the first, $1\/s = infinity$ and $0 dot infinity = "NaN"$. For every row with at
  least one finite entry, $m$ is finite and $s >= 1$, so neither line changes anything. (Whether a fully masked
  row *should* give zeros is a convention, not mathematics: softmax of such a row is $0\/0$. Zeros are the common
  choice because the attention output then becomes a weighted sum with zero weights.)

  (c) $-10^30$ is finite: $m = 10^30$, the shifted entries are $(-2 times 10^30, 0, -10^30)$, the exponentials
  $(0, 1, 0)$, so the output is $(0, 1, 0)$ with no NaN. Only *every* entry being $-infinity$ makes $m$ itself
  $-infinity$.
]

#solution[
  (a) Change `SIMD_MAX_PER_LANE = 32` to `64` in `ops/basics.py` (line 90). The Metal code does not need to
  change: `N` is a template parameter, and the wrapper's loop (lines 114–116) will pick $N = 64$ for rows of
  1025–2048 elements; the `assert` and the `auto` rule use the same constant.

  (b) Each lane holds 64 floats in `vals` — 256 bytes of registers per lane, twice the current maximum. Two things
  can go wrong. The compiler may not be able to keep all of them in registers and *spill* some to memory, adding
  traffic and latency. Even without spilling, more registers per thread means fewer threads resident per GPU core
  (lower occupancy), so less latency can be hidden. We have not measured either effect.

  (c) A reasonable prediction, from the data in this chapter: the threadgroup kernel's time per call for short
  fp16 rows was about 450–465 µs up to 1024 columns and fell to 212.3 µs at 4096 columns; at 2048 columns (two
  elements per thread per pass), something in between, say 250–450 µs, i.e. 37–67 GB/s. The SIMD-group kernel at
  1024 columns took 217.3 µs; if registers do not spill, 2048 columns should cost about the same per element, so
  about 220 µs (≈ 76 GB/s); if they spill, it could fall below the threadgroup kernel. Write your own numbers down
  *before* measuring. The measurement: add 2048 to `COLS` in `bench/softmax.py` (and run with the change from (a)),
  which records both kernels and `mx.softmax` at the same total size, in both single and batched modes; run the
  tests in `tests/test_basics.py` first, with a shape such as $(3, 2000)$ added to the softmax parameter list, to
  make sure the result is correct. Compare the fp32/fp16 time ratio as well as the GB/s, to see which regime each
  kernel is in. (We have not run this experiment; that is the point of the exercise.)
]

#solution[
  One clean design uses two reductions, each of a kind we already have.

  + $m = $ `basics.reduce(x, "max")` (exact: `max` is associative even in floating point).
  + A *min-reduction over indices*: element $i$ contributes $i$ if $x_i = m$ and otherwise the identity of `min`
    over indices, the largest `uint` (`0xFFFFFFFF`). The minimum of these is the smallest index attaining the
    maximum.

  A sketch of the first pass of step 2 (not in the repository; `m` is passed as a one-element fp32 input):

  ```cpp
  // @@body
  uint gid = thread_position_in_grid.x;
  uint lane = thread_index_in_simdgroup;
  uint sid = simdgroup_index_in_threadgroup;
  threadgroup uint buf[32];

  uint v = (gid < uint(n) && float(inp[gid]) == m[0]) ? gid : 0xFFFFFFFFu;
  v = simd_min(v);
  if (lane == 0) { buf[sid] = v; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  v = (lane < simdgroups_per_threadgroup) ? buf[lane] : 0xFFFFFFFFu;
  v = simd_min(v);
  if (thread_position_in_threadgroup.x == 0) { out[threadgroup_position_in_grid.x] = v; }
  ```

  This is `threadgroup_reduce` with `uint` values and `simd_min` (a single call, so the leading barrier is not
  needed). The output has one `uint32` per threadgroup; later passes are a plain `min`-reduction of those
  partials (the same body without the comparison with `m`), launched in a loop until one value is left, exactly as
  `basics.reduce` does. The Python driver mirrors `reduce`: compute `m`, run the first pass with
  `output_dtypes=[mx.uint32]`, then loop.

  *Why not `float` indices?* fp32 represents every integer exactly only up to $2^24 = 16777216$ (@sec:float-assoc); above
  that, index $16777217$ would round to $16777216$, and the function could return an index whose element is not the
  maximum. *NaN:* how `metal::max` treats a NaN operand is something to look up in the Metal Shading Language
  specification rather than assume; what is certain is that `x_i == m` is false whenever either side is NaN. So if
  $m$ comes out NaN, *no* element matches and the result is `0xFFFFFFFF`; and if $m$ is not NaN, NaN elements are
  simply skipped. A robust version should check for `0xFFFFFFFF` and report "no valid maximum", or treat NaN
  explicitly — NumPy's `argmax`, for comparison, returns the index of the first NaN.
]

#solution[
  (a) Original: $813.9 \/ 770.0 approx 1.057$, so version 4 took 5.7% longer than version 3. Re-run:
  $757.7 \/ 752.3 approx 1.007$, 0.7% longer. Both runs agree on the sign, not on the size.

  (b) No. The two runs agree that version 4 was the slower of the two, but the gap went from 5.7% to 0.7%, and
  @tab:rerun-groups shows that one large-input row in five moves by more than 10% between sessions, with the
  `max` of version 3 at the same size moving by about 20%. A gap of a few percent, measured in one session, is
  smaller than the variation we can expect from the next session. What the data support is only that version 4
  did not beat version 3 at $2^24$ in either run.

  (c) Measure the two kernels *interleaved* rather than one after the other: in each round, time version 3 and
  version 4 back to back on the same input (alternating which goes first), and record the per-round ratio of their
  times. Conditions that drift during a session (temperature, background activity) then affect both kernels of a
  round almost equally and largely cancel in the ratio. Repeat in several sessions, on different days and battery
  states, and report the distribution of the per-session median ratio. Version 4 is slower at $2^24$ only if that
  distribution stays above 1 across sessions. (We have not run this; `bench/reduction.py` times each
  implementation in its own block of samples, one after another.)
]
]
