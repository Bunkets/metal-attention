// part2.typ — Chapter 1, reductions: the problem, versions 1–4, and the Python driver.
// Sections: Reductions; Version 1: serial; Version 2: tree in threadgroup memory; Version 3: SIMD-group
// intrinsics; Version 4: more work per thread; The Python driver.
// Every listing is verbatim from commit 9cea1a5. Every measured number comes from results/reduction.json
// (batched mode, sum, fp32 input) or results/bandwidth.json (summary.peak_read_gbps = 83.6 GB/s), or is
// arithmetic on those numbers shown in the text.
#import "../template.typ": *
#import "@preview/cetz:0.4.2"

= Reductions <sec:reductions>

Vector add is the easiest kind of GPU program: output element $i$ depends only on input element $i$, so every
thread can work without ever hearing from another. Many computations are not like that. The sum of an array,
its largest element, the length of a vector, the mean of a column: each of these turns *many* inputs into *one*
output. Attention needs exactly this. To turn a row of scores into probabilities, softmax (later in this chapter)
needs the row's *maximum* and the *sum* of its exponentials, and both are computed this way.
This section and the five after it build such a computation four times, each version faster than the last, and
explain precisely why.

== The problem

#block(breakable: false)[A *reduction* combines $n$ values $x_0, x_1, dots, x_(n-1)$ into a single value with a binary operator
$⊕$:

$ "reduce"(x_0, dots, x_(n-1)) = x_0 ⊕ x_1 ⊕ dots.c ⊕ x_(n-1). $ <eq:reduce>]

For a sum, $⊕$ is $+$; for a maximum, $a ⊕ b = max(a, b)$. In Python you would write the
obvious loop:

```python
acc = identity            # 0 for a sum, -inf for a max
for x in xs:
    acc = combine(acc, x)
```

This loop is a single *chain of dependent operations*: step $k$ cannot start until step $k-1$ has produced
`acc`. Chapter 0 (Section 0.4) called this "Job B", the kind of work a GPU is *worst* at: a thousand idle
cores cannot shorten a chain in which each link waits for the previous one. To use a GPU we must break the
chain, and that means evaluating @eq:reduce in a *different order* than left to right. When is that allowed?

== Associativity: the license to reorder

An operator is *associative* if $(a ⊕ b) ⊕ c = a ⊕ (b ⊕ c)$ for all
$a, b, c$: where you put the parentheses does not matter. It is *commutative* if
$a ⊕ b = b ⊕ a$: the order of the operands does not matter. For real numbers, $+$ and
$max$ are both. Associativity lets us regroup a sum of eight numbers from a chain into a tree:

$ & ((((((x_0 + x_1) + x_2) + x_3) + x_4) + x_5) + x_6) + x_7 \
  & quad = ((x_0 + x_1) + (x_2 + x_3)) + ((x_4 + x_5) + (x_6 + x_7)). $ <eq:regroup>

Both sides perform 7 additions. On the left, all 7 are dependent: the chain has *length* 7. On the right, the
four innermost additions are independent of each other and can run at the same time on four threads; then two
more run together; then the last one. The longest chain is only $3 = log_2 8$ additions. In general, a chain
over $n$ values has $n - 1$ dependent steps, while a balanced tree has only $ceil(log_2 n)$ levels. For
$n = 256$ that is 255 steps versus 8.

Our kernels will in fact pair $x_i$ with $x_(i+s)$ for some stride $s$ (not with its neighbour $x_(i+1)$),
which also *permutes* the operands. That is why we need commutativity as well. Both properties hold for $+$
and $max$ on real numbers; the next subsection shows that floating-point $+$ only *almost* has them.

== The identity element

An *identity element* $e$ for $⊕$ is a value that changes nothing: $e ⊕ x = x$ for all $x$.
For $+$ it is $0$; for $max$ it is $-infinity$, because $max(-infinity, x) = x$ for every $x$. A reduction
kernel needs the identity in two places:

+ *As the starting value* of every accumulator, so that an accumulator that has seen no data yet holds "the
  reduction of nothing".
+ *As padding.* Our Python wrappers round the grid up to a whole number of threadgroups (@sec:vadd, the $n = 1000$
  example), so some
  threads have no input element. Each such thread contributes $e$, which leaves the result unchanged. Padding
  with the identity lets every thread run the same code with no special cases.

The kernels get both the identity and the operator from a shared helper file:

#block(breakable: false)[#code-listing("src/metal_attention/kernels/reduce_common.metal", lines: "11–23")[
#numbered(11)[
````cpp
// @@header
constant constexpr int OP_SUM = 0;
constant constexpr int OP_MAX = 1;

template <int OP>
inline float reduce_identity() {
    return OP == OP_SUM ? 0.0f : -INFINITY;
}

template <int OP>
inline float reduce_combine(float a, float b) {
    return OP == OP_SUM ? a + b : metal::max(a, b);
}
````
]
] <lst:reduce-ops>]

`OP` is a template parameter (@sec:from-python): a compile-time integer, so the compiler drops the untaken
branch of `OP == OP_SUM ? ... : ...` and one source file yields two kernels, a sum and a max, with no run-time
test. `-INFINITY` is Metal's name for $-infinity$.

#pitfall[
  Using $0$ as the "identity" of $max$ is a classic bug. It gives the right answer as long as some input is
  positive, so casual tests pass, but for an all-negative array it returns $0$, a value that is not even in the
  array. The repository's test `test_reduce_max_f32_exact` subtracts 100 from normally distributed data for
  exactly this reason: every element is negative, so a $0$ identity would be caught.
]

Every reduction kernel starts with `// @@include reduce_common`, which the loader expands (@lst:loader), so the
helpers exist once for all four kernels and for softmax.

== Floating-point addition is not associative <sec:float-assoc>

Here is the catch. Computers do not add real numbers; they add *floating-point* numbers, which keep only a
fixed number of significant digits and *round* every result to fit. Rounding breaks associativity.

*A toy format by hand.* Imagine decimal numbers with three significant digits, where every result is rounded
to the nearest representable value. Add $a = 1.00$, $b = 0.004$, $c = 0.004$ in two orders:

- $(a + b) + c$: first $1.00 + 0.004 = 1.004$, which rounds to $1.00$. Then $1.00 + 0.004$ rounds to $1.00$
  again. *Result: 1.00.*
- $a + (b + c)$: first $0.004 + 0.004 = 0.008$, exact. Then $1.00 + 0.008 = 1.008$, which rounds to $1.01$.
  *Result: 1.01.*

The same three numbers, two different sums. The small values were each too small to move the big one on
their own, but together they were not.

*The same thing in fp32.* A 32-bit float (fp32) has a 24-bit significand: it represents every integer exactly
up to $2^24 = #[16,777,216]$, but above that only the *even* integers. Take $a = 2^24$, $b = 1$, $c = 1$:

- $(a + b) + c$: the exact value $2^24 + 1 = #[16,777,217]$ is not representable; it lies exactly halfway
  between $2^24$ and $2^24 + 2$, and IEEE 754 rounding breaks ties toward the value with an even significand,
  which is $2^24$. Adding the second $1$ happens the same way. *Result: #[16,777,216].*
- $a + (b + c)$: $1 + 1 = 2$, then $2^24 + 2 = #[16,777,218]$, which *is* representable. *Result:
  #[16,777,218].*

In half precision (fp16, an 11-bit significand) the same wall arrives much sooner: integers are exact only up to
$2^11 = 2048$, so $2048 + 1$ rounds back to $2048$. A serial fp16 loop that adds ones would get stuck at
2048 forever. This is why every kernel in this chapter *accumulates in fp32* even when its input is fp16 or
bfloat16, as the comment at the top of `reduce_common.metal` says, and why the partial results are always
written as fp32. (*bfloat16*, "brain float", is a 16-bit format that keeps fp32's 8 exponent bits, and so its
range, but only an 8-bit significand. Our kernels accept it because MLX supports it, but no benchmark in this
chapter uses it.)

Three consequences follow for our code.

+ *Different versions give slightly different sums.* The serial kernel, the tree kernel and the SIMD-group
  kernel add the same numbers in different orders, so their fp32 sums can differ in the last bits. None of them
  is "the" right answer. Our tests therefore compare each sum against a float64 reference with a tolerance that
  grows with $n$ (`tests/test_basics.py`).
+ *Max is exact.* $max$ never rounds: its result is always one of its inputs. So it *is* associative and
  commutative on floats (leaving NaN and the sign of zero aside), every version must return bit-for-bit the same maximum, and the
  test for it uses `==`.
+ *Tree order usually helps.* In a long chain, each new element is added to an ever larger running sum, so
  small elements lose more and more of their digits, as $b$ and $c$ did above. In a tree, numbers of similar size
  are added first. A standard result of numerical analysis is that the worst-case rounding error of a tree-shaped
  sum grows with the tree's *depth*, $log_2 n$, rather than with $n$.

#key-idea[
  Parallelizing a reduction means *changing the order of operations*, which is legal because $+$ and $max$ are
  associative and commutative. For $max$ the reordered result is identical. For floating-point $+$ it is
  different, though usually no less accurate. Accumulate in fp32 and test sums with a tolerance, not with `==`.
]

== One threadgroup cannot see another: partial results

Section 0.5 established that threads can cooperate (share threadgroup memory, wait at barriers) only *within*
a threadgroup. Threadgroups of the same dispatch may run in any order, on any core, and cannot wait for each
other. So no single kernel launch of the kind we write here can combine the whole array. Instead, every version
in this chapter has the same outer structure:

+ Each threadgroup reduces its own slice of the input to a single number, a *partial result* (or just
  *partial*), and writes it to `out[threadgroup_position_in_grid.x]`.
+ The output, an array with one partial per threadgroup, is much shorter than the input. Python launches the
  same kernel again on the partials, and again, until a single value remains.

Each launch is one *pass*. With 256 threads per threadgroup and one element per thread, a pass shrinks the
array 256-fold, so even 16 million elements need only three passes (we count them exactly in
@sec:reduce-driver). The four versions differ only in *how a threadgroup reduces its slice*, and that turns out
to make a twelve-fold difference.

(Other designs exist, for example combining the partials with atomic memory operations inside a single launch;
we do not use them in this book.)

= Version 1: serial <sec:reduce-v1>

The first version is deliberately naive: every thread of a threadgroup loads one element, and then a *single*
thread adds them all up.

#code-listing("src/metal_attention/kernels/reduce_serial.metal", lines: "12–31")[
#numbered(12)[
````cpp
// @@header
// @@include reduce_common

// @@body
uint gid = thread_position_in_grid.x;
uint lid = thread_position_in_threadgroup.x;
uint tg_size = threads_per_threadgroup.x;
threadgroup float buf[1024];  // max threadgroup size on Apple GPUs

buf[lid] = gid < uint(n) ? float(inp[gid]) : reduce_identity<OP>();
// Wait until every thread's store is visible to thread 0.
threadgroup_barrier(mem_flags::mem_threadgroup);

if (lid == 0) {
    float acc = reduce_identity<OP>();
    for (uint i = 0; i < tg_size; ++i) {
        acc = reduce_combine<OP>(acc, buf[i]);
    }
    out[threadgroup_position_in_grid.x] = acc;
}
````
]
] <lst:reduce-serial>

*Lines 16–18* read three position variables (Section 0.5): the thread's global index `gid`, its index `lid`
within the threadgroup, and the threadgroup size (256 in all our benchmarks).

*Line 19* declares an array in *threadgroup memory*. The `threadgroup` qualifier means that there is one copy of
`buf` per threadgroup, stored in the on-chip scratchpad of the core running it, shared by all of the
threadgroup's threads and discarded when the threadgroup finishes. Think of it as a small whiteboard in a
meeting room: everyone in the room can read and write it, nobody outside the room can see it, and it is wiped
when the meeting ends. The array has room for 1,024 floats (4 KiB), the largest threadgroup the wrapper
allows; with 256 threads only `buf[0]` to `buf[255]` are used. Metal does not initialize threadgroup memory:
until a thread stores into `buf[i]`, its contents are unspecified.

*Line 21* is the load. Thread `lid` copies its element into `buf[lid]`, converting it to `float` (the input
type `T` may be `half`). A thread past the end of the input (`gid >= n`) stores the identity instead, exactly
the padding rule from @sec:reductions.

*Line 23* is a *barrier*, explained next.

*Lines 25–31*: thread 0 alone walks the 256 values in order, combining them into `acc`, and writes the
threadgroup's partial. The other 255 threads have nothing more to do.

== Barriers <sec:barriers>

A *barrier* is a point in a kernel that no thread of a threadgroup may pass until *every* thread of that
threadgroup has reached it. Metal's barrier for this purpose is `threadgroup_barrier(flags)`, and it does two
jobs:

+ *Execution synchronization.* Threads that arrive early wait. When the last thread arrives, all continue.
+ *Memory ordering.* The `flags` argument says which memory the barrier also orders.
  `mem_flags::mem_threadgroup` guarantees that every write to threadgroup memory made *before* the barrier, by
  any thread of the threadgroup, is visible to every thread of the threadgroup *after* it. (There is also
  `mem_flags::mem_device` for device memory; our reductions communicate only through threadgroup memory, so
  they need only `mem_threadgroup`.)

At line 23 this is exactly the guarantee thread 0 needs: when it starts the loop, all 256 stores of line 21
have happened and are visible to it.

The barrier carries one rule that is easy to break: *every* thread of the threadgroup must execute the same
barrier. The Metal Shading Language specification makes a barrier inside a branch that only some threads take
(say, inside `if (lid == 0)`) undefined behaviour: the kernel may hang, or appear to work and silently
compute garbage. In @lst:reduce-serial the barrier is at the top level of the body, so every thread reaches it.

== What goes wrong without it: a data race

Delete line 23 and the kernel is still valid Metal, it compiles, and it may even pass a test or two. But it is
wrong. Thread 0 is lane 0 of SIMD-group 0; thread 200 is lane 8 of SIMD-group 6 ($floor(200\/32) = 6$,
$200 - 192 = 8$). The two SIMD-groups are scheduled independently: nothing says that SIMD-group 6 executes its
store to `buf[200]` before SIMD-group 0 reaches iteration 200 of its loop. If it has not, thread 0 reads
whatever happened to be in `buf[200]`, perhaps a value left behind by an earlier threadgroup on the same core,
and the partial is wrong.

This is a *data race*: two threads access the same memory location, at least one of the accesses is a write,
and nothing in the program fixes which happens first. The outcome then depends on timing, which changes from
run to run, with the input size, and with whatever else the GPU is doing.

#pitfall[
  Races are dangerous precisely because they often *seem* to work. If SIMD-group 6 usually finishes its
  load before SIMD-group 0 gets far into a 256-iteration loop, the race goes unnoticed for thousands of runs and
  then strikes under a different load. Do not reason "it passed the tests, so the barrier is unnecessary".
  Reason the other way round: for every value one thread reads from threadgroup memory, ask which thread wrote
  it and what orders that write before the read. If the answer is "nothing", you need a barrier.
]

== Cost: work, span, and one busy thread

Two numbers describe the cost of a parallel computation independently of any machine.

- The *work* $W$ is the total number of operations, counted as if one processor did them all.
- The *span* $S$ is the length of the longest chain of operations each of which depends on the previous one.
  No amount of parallel hardware can finish faster than the span.

With $P$ processors, the time is at least $max(W\/P, S)$: you cannot beat the work spread perfectly over all
processors, and you cannot beat the longest chain. (We use these terms informally; they are the standard
vocabulary for parallel algorithms.)

Per threadgroup, version 1 does 256 combines (`acc` starts at the identity, then absorbs 256 values; the
first one, identity $⊕ x_0$, is trivial, so effectively $W = n - 1 = 255$) and every one of them depends on the one before: $S = 256$ as well. The work is not parallel at all. Worse,
while thread 0 loops, the other 31 lanes of its SIMD-group are switched off (this is divergence, Section 0.5)
and the other seven SIMD-groups of the threadgroup are finished and idle.

*Measured.* Summing $n = 2^24$ fp32 values (64 MiB) takes a median of 9.31 ms per call (batched mode,
`results/reduction.json`), an effective bandwidth of

$ (2^24 times 4 "bytes") / (9.31 times 10^(-3) "s") approx 7.2 "GB/s", $

only 8.6% of the 83.6 GB/s read bandwidth we measured in Chapter 0. Two observations show that the limit is
not memory. First, the rate is flat: 7.11 GB/s at $n = 2^22$, 7.21 GB/s at $2^24$, and 7.23 GB/s at $2^26$, a
constant cost of about $9.31 "ms" \/ 2^24 approx 0.55$ ns per element across the whole GPU. A memory-bound
kernel would also be flat, but at the roof (83.6 GB/s); flat at 8.6% of it means some other per-element cost
sets the pace. Second, version 3 below reads exactly the same bytes twelve times faster, so the bytes cannot be
what limits version 1.

#block(breakable: false)[#check[
  With a threadgroup of 1,024 threads, how many dependent combine steps does thread 0 of version 1 perform, and
  how many threads of the threadgroup are idle while it does? _Answer:_ 1,024 steps (the loop runs `tg_size`
  times); 1,023 threads, including the other 31 lanes of thread 0's own SIMD-group.
]]

= Version 2: tree in threadgroup memory <sec:reduce-v2>

Version 2 keeps the load and the first barrier of version 1, and replaces the serial loop by the tree of
@eq:regroup: in every round, half of the still-active threads each combine two values, so the number of
values halves each round.

#code-listing("src/metal_attention/kernels/reduce_tree.metal", lines: "14–31")[
#numbered(14)[
````cpp
// @@body
uint gid = thread_position_in_grid.x;
uint lid = thread_position_in_threadgroup.x;
uint tg_size = threads_per_threadgroup.x;
threadgroup float buf[1024];

buf[lid] = gid < uint(n) ? float(inp[gid]) : reduce_identity<OP>();
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint stride = tg_size / 2; stride > 0; stride /= 2) {
    if (lid < stride) {
        buf[lid] = reduce_combine<OP>(buf[lid], buf[lid + stride]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (lid == 0) {
    out[threadgroup_position_in_grid.x] = buf[0];
}
````
]
] <lst:reduce-tree>

*Lines 15–21* are identical to version 1. *Lines 23–28* are the tree. The loop variable `stride` starts at half
the threadgroup size and halves every round. In a round with stride $s$, each thread with `lid` $< s$ combines
`buf[lid]` with `buf[lid + s]` and stores the result back into `buf[lid]`. The upper half of the active region,
`buf[s]` to `buf[2s - 1]`, has now been folded into the lower half and is never read again. After the round
with $s = 1$, `buf[0]` holds the combination of all values, and *lines 29–31* write it out.

@fig:tree traces all the rounds by hand for a threadgroup of 16 threads (the real kernel has 256 threads and
therefore 8 rounds, but the pattern is identical). Check the arithmetic yourself: the 16 inputs sum to 80, and
after every round the blue cells still sum to 80.

#figure(
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let hl = rgb("#2a78d6")
    let hl-soft = rgb("#e8f1fb")
    let grey = rgb("#f3f2ee")
    let ink = rgb("#52514e")
    let faint = rgb("#a9a8a3")
    let warnc = rgb("#c4561f")

    let v = (3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3)
    let rows = (v,)
    let strides = (8, 4, 2, 1)
    for s in strides {
      let prev = rows.last()
      rows.push(prev.enumerate().map(((i, x)) => if i < s { x + prev.at(i + s) } else { x }))
    }
    let w = 0.74
    let h = 0.5
    let x0 = 2.0
    let dy = 1.55
    let cx(i) = x0 + i * w + w / 2
    let ytop(r) = -r * dy

    for i in range(16) {
      content((cx(i), 0.28), text(size: 6pt, fill: ink)[#i])
    }
    content((x0 - 0.15, 0.28), anchor: "east", text(size: 6pt, fill: ink)[`lid`])

    for (r, row) in rows.enumerate() {
      // how many cells of this row are "live" (hold values still to be combined)
      let live = if r == 0 { 16 } else { strides.at(r - 1) }
      let written = r > 0
      for i in range(16) {
        let is-live = i < live
        rect((x0 + i * w, ytop(r)), (x0 + (i + 1) * w, ytop(r) - h),
          fill: if is-live { if written { hl-soft } else { white } } else { grey },
          stroke: if is-live { 0.6pt + hl } else { 0.4pt + faint })
        content((cx(i), ytop(r) - h / 2),
          text(size: 7pt, fill: if is-live { black } else { faint })[#row.at(i)])
      }
      let lab = if r == 0 { [load] } else { [$s = #strides.at(r - 1)$] }
      content((x0 - 0.15, ytop(r) - h / 2), anchor: "east", text(size: 7.5pt)[#lab])
      // barrier after every row
      let yb = ytop(r) - h - 0.18
      line((x0, yb), (x0 + 16 * w, yb), stroke: (paint: warnc, thickness: 0.6pt, dash: "dashed"))
      content((x0 + 16 * w + 0.1, yb), anchor: "west", text(size: 6.5pt, fill: warnc)[barrier])
      // arrows into the next row
      if r < strides.len() {
        let s = strides.at(r)
        for i in range(s) {
          line((cx(i + s), ytop(r) - h), (cx(i) + 0.24, ytop(r + 1) + 0.02),
            stroke: 0.45pt + hl, mark: (end: ">", size: 0.12))
          line((cx(i), yb - 0.05), (cx(i), ytop(r + 1) + 0.02),
            stroke: 0.45pt + ink, mark: (end: ">", size: 0.12))
        }
        content((x0 + 16 * w + 0.1, ytop(r + 1) - h / 2), anchor: "west",
          text(size: 6.5pt, fill: ink)[#if s == 1 [thread 0 works] else [threads 0–#(s - 1) work]])
      }
    }
    content((x0 - 0.15, ytop(4) - h - 0.65), anchor: "west",
      text(size: 7pt, fill: ink)[`buf[0]` = 80 = sum of all 16 inputs; grey cells hold stale values that are never read again])
  }),
  caption: [Version 2 on a threadgroup of 16 threads (stride 8, 4, 2, 1). Each row is the contents of `buf`
  after one round; blue cells were just written, grey cells are stale. In the round with stride $s$, thread $i < s$
  adds `buf[i + s]` (blue arrow) to `buf[i]` (black arrow). A barrier (dashed) separates every round from the
  next, because each round reads what the previous one wrote. The real kernel runs the same pattern on 256
  values in $log_2 256 = 8$ rounds.],
) <fig:tree>

== One barrier per round

*Line 27* puts a barrier at the end of every round, and @fig:tree shows why: the round with stride 4 reads
`buf[4]` to `buf[7]`, which the round with stride 8 has just written, possibly from other SIMD-groups. Without
the barrier, the reads of round $r + 1$ would race with the writes of round $r$.

Notice *where* the barrier is: after the `if`, so that all 256 threads execute it in every round, including the
threads with nothing to do. Every thread runs the loop the same number of times, because `stride` depends only
on `tg_size`, which is the same for all of them. A version with the barrier moved inside the `if` would look
more economical and would break the rule of the previous section.

== Why the size must be a power of two

The halving loop assumes the active region always has an even length. Try a threadgroup of 6 threads holding
$a_0, dots, a_5$. The stride starts at $6\/2 = 3$: threads 0–2 compute $b_0 = a_0 + a_3$, $b_1 = a_1 + a_4$,
$b_2 = a_2 + a_5$. Next, the stride is $floor(3\/2) = 1$: thread 0 computes $b_0 + b_1$. Then the stride is
$0$ and the loop ends. The value $b_2 = a_2 + a_5$ was never added: the result silently misses two of the six
elements. With a power of two the region length goes $2^k, 2^(k-1), dots, 1$ and nothing is ever left over.
That is why the Python wrapper asserts that the threadgroup size is a power of two (and a test checks that the
assertion fires for 96 threads).

== Work and span

Count the combines: $128 + 64 + 32 + 16 + 8 + 4 + 2 + 1 = 255$ for 256 values, the same $n - 1$ as any
reduction must do. So version 2 has the *same work* as version 1, up to that one trivial combine. But its span is 8 rounds instead of 256 steps:
in general, work $O(n)$ and span $O(log n)$. That is the whole point of the tree.

The tree is not free, though. It costs 9 barriers per threadgroup (one after the load, one per round), and in
the later rounds very few threads work. For strides of 32 and above, the active threads `lid < stride` form whole
SIMD-groups, so no SIMD-group is split by the `if`. But the last five rounds (strides 16, 8, 4, 2, 1) together
use only part of SIMD-group 0, while all 256 threads still have to meet at a barrier after each of them, and
every round goes through threadgroup memory: 255 combines, each with two reads and one write.

*Measured.* For $n = 2^24$, version 2 takes 1.41 ms per call, or 47.5 GB/s: 6.6 times faster than version 1,
but still only 57% of the 83.6 GB/s read bandwidth.

#block(breakable: false)[#check[
  For a threadgroup of 1,024 threads, how many rounds does the tree loop run, how many barriers does a
  threadgroup execute in total, and how many combines happen? _Answer:_ $log_2 1024 = 10$ rounds; $1 + 10 = 11$
  barriers; $512 + 256 + dots.c + 1 = 1023$ combines.
]]

= Version 3: SIMD-group intrinsics <sec:reduce-v3>

Version 2 ends in a poor state: most rounds involve a handful of threads, yet each costs a threadgroup-wide
barrier and a round trip through threadgroup memory. Section 0.5 pointed at the fix. The 32 lanes of a
SIMD-group execute in lockstep, and the hardware lets them exchange register values directly. Metal exposes
this through *SIMD-group functions*. The two we need are:

- `simd_sum(v)`: every lane passes in its own `v`; every lane gets back the sum of the 32 values.
- `simd_max(v)`: the same with $max$.

No threadgroup memory and no barrier are involved: the lanes of one SIMD-group cannot get out of step with each
other, and the values move from register to register. (How the hardware implements this internally is not
something we have measured, and we will not need to know.) In all the reduction kernels, all 32 lanes are
active when these functions are called, so every lane contributes a value.

With these, a 256-thread threadgroup reduces in two levels: each of its 8 SIMD-groups reduces its 32 values
with one call, and then only *eight* numbers need to cross between SIMD-groups through threadgroup memory. The
helper doing this is shared with the softmax kernels later in the chapter:

#code-listing("src/metal_attention/kernels/reduce_common.metal", lines: "25–51")[
#numbered(25)[
````cpp
// Reduce across the 32 lanes of a SIMD-group in hardware (no memory traffic):
// every lane receives the result.
template <int OP>
inline float simd_reduce(float v) {
    return OP == OP_SUM ? simd_sum(v) : simd_max(v);
}

// Reduce one value per thread across a whole threadgroup; returns the result
// in EVERY thread. `buf` must hold >= 32 floats of threadgroup memory.
//   Step 1: each SIMD-group reduces its 32 values with simd_reduce.
//   Step 2: lane 0 of each SIMD-group parks its result in buf[simd_id].
//   Step 3: every SIMD-group reads the (<= 32) parked values and reduces
//           them again, so all threads end up with the same answer.
// The leading barrier makes it safe to call twice in a row with the same
// buffer (the second call must not overwrite values the first is reading).
template <int OP>
inline float threadgroup_reduce(float v, threadgroup float* buf,
                                uint lid, uint lane, uint simd_id, uint n_simd) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = simd_reduce<OP>(v);
    if (lane == 0) {
        buf[simd_id] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = (lane < n_simd) ? buf[lane] : reduce_identity<OP>();
    return simd_reduce<OP>(v);
}
````
]
] <lst:tg-reduce>

`simd_reduce<OP>` (lines 27–30) simply picks `simd_sum` or `simd_max` at compile time. `threadgroup_reduce`
(lines 40–51) takes one value per thread and the thread's coordinates: `lid` (index in the threadgroup),
`lane` (index in its SIMD-group, 0–31), `simd_id` (which SIMD-group, 0–7 for 256 threads) and `n_simd` (how
many SIMD-groups the threadgroup has). Follow it with @fig:simd-reduce.

- *Line 44, step 1.* Every SIMD-group reduces its own 32 values; afterwards every lane of SIMD-group $k$ holds
  that SIMD-group's partial $s_k$.
- *Lines 45–47, step 2.* Lane 0 of each SIMD-group parks $s_k$ in `buf[k]`. *Line 48* is the barrier that makes
  these 8 writes visible to everyone.
- *Lines 49–50, step 3.* Every SIMD-group now does the same thing: lane $j < 8$ reads `buf[j]` = $s_j$, the
  other 24 lanes take the identity, and one more `simd_reduce` combines them. Every thread of the threadgroup
  ends up holding the full result $S = s_0 ⊕ dots.c ⊕ s_7$.

Step 3 is done redundantly by all eight SIMD-groups rather than by SIMD-group 0 alone. That costs nothing extra
in time (the SIMD-groups run in parallel), avoids a branch and a third barrier, and means every thread has
the result. Softmax will need exactly that, since every thread must divide its own elements by the row's sum.

#figure(
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let hl = rgb("#2a78d6")
    let hl-soft = rgb("#e8f1fb")
    let grey = rgb("#f3f2ee")
    let ink = rgb("#52514e")
    let okc = rgb("#1a7f55")
    let ok-soft = rgb("#e7f5ee")
    let warnc = rgb("#c4561f")
    let W = 13.6
    let barrier(y, lab) = {
      line((0.2, y), (0.2 + W, y), stroke: (paint: warnc, thickness: 0.6pt, dash: "dashed"))
      content((0.2 + W, y + 0.17), anchor: "east", text(size: 6.5pt, fill: warnc)[#lab])
    }

    barrier(8.5, [barrier (line 43): earlier users of `buf` are done])

    // eight SIMD-groups of 32 lanes
    for k in range(8) {
      let x = 0.2 + k * 1.7
      rect((x, 7.2), (x + 1.55, 8.1), fill: grey, stroke: 0.5pt + ink)
      content((x + 0.775, 7.85), text(size: 7pt, weight: "bold")[SG #k])
      content((x + 0.775, 7.45), text(size: 6.5pt, fill: ink)[32 values])
      line((x + 0.775, 7.2), (x + 0.775, 6.55), stroke: 0.6pt + hl, mark: (end: ">", size: 0.13))
      rect((x + 0.3, 6.05), (x + 1.25, 6.55), fill: hl-soft, stroke: 0.6pt + hl)
      content((x + 0.775, 6.3), text(size: 7pt)[$s_#k$])
    }
    content((-0.1, 6.3), anchor: "east", align(right, text(size: 6.5pt, fill: hl)[*step 1*\ `simd_reduce`\ (registers)]))

    // buf in threadgroup memory
    let bx = 3.2
    let bw = 0.85
    for k in range(8) {
      let x = 0.2 + k * 1.7
      line((x + 0.775, 6.05), (bx + k * bw + bw / 2, 4.65), stroke: 0.5pt + okc, mark: (end: ">", size: 0.12))
      rect((bx + k * bw, 4.15), (bx + (k + 1) * bw, 4.65), fill: ok-soft, stroke: 0.6pt + okc)
      content((bx + k * bw + bw / 2, 4.4), text(size: 6.5pt)[$s_#k$])
    }
    rect((bx + 8 * bw, 4.15), (bx + 8 * bw + 2.4, 4.65), fill: white, stroke: 0.4pt + rgb("#a9a8a3"))
    content((bx + 8 * bw + 1.2, 4.4), text(size: 6pt, fill: ink)[`buf[8..31]` unused])
    content((bx - 0.15, 4.4), anchor: "east", text(size: 6.5pt, fill: okc)[`buf`:])
    content((-0.1, 4.4), anchor: "east", align(right, text(size: 6.5pt, fill: okc)[*step 2*\ lane 0 of SG $k$\ writes `buf[k]`]))

    barrier(3.8, [barrier (line 48): all 8 writes visible])

    // one SIMD-group's 32 lanes in step 3
    let lw = W / 32
    for l in range(32) {
      let x = 0.2 + l * lw
      let real = l < 8
      rect((x, 2.5), (x + lw, 3.0), fill: if real { ok-soft } else { grey }, stroke: 0.35pt + ink)
      content((x + lw / 2, 2.75), text(size: 6.2pt, fill: if real { black } else { ink })[#if real [$s_#l$] else [$e$]])
      // Only the outermost arrows (s_0 and s_7); the six between follow the same pattern.
      if l == 0 or l == 7 {
        line((bx + l * bw + bw / 2, 4.15), (x + lw / 2, 3.0), stroke: 0.5pt + okc, mark: (end: ">", size: 0.12))
      }
    }
    content((0.2 + W, 2.25), anchor: "north-east", text(size: 6.2pt, fill: ink)[lanes 0–7 read `buf[lane]`; lanes 8–31 use the identity $e$])
    line((7.0, 1.95), (7.0, 1.35), stroke: 0.6pt + hl, mark: (end: ">", size: 0.13))
    content((7.2, 1.65), anchor: "west", text(size: 6.5pt, fill: hl)[`simd_reduce` again])
    content((-0.1, 2.0), anchor: "east", align(right, text(size: 6.5pt, fill: hl)[*step 3*\ (in every\ SIMD-group)]))
    rect((0.2, 0.75), (0.2 + W, 1.3), fill: hl-soft, stroke: 0.6pt + hl)
    content((7.0, 1.03), text(size: 7pt)[every lane: $S = s_0 ⊕ s_1 ⊕ dots.c ⊕ s_7$])
    content((7.0, 0.4), text(size: 6.5pt, fill: ink)[step 3 runs in all 8 SIMD-groups at once, so all 256 threads get $S$])
  }),
  caption: [Version 3's two-level reduction (`threadgroup_reduce`, @lst:tg-reduce) for a 256-thread
  threadgroup. Only eight values travel through threadgroup memory, and there are two barriers in all
  (dashed). Everything else happens in registers through `simd_reduce`.],
) <fig:simd-reduce>

== Why the leading barrier?

Line 43 puts a barrier *before* anything else. In version 3, which calls `threadgroup_reduce` once, it is not
needed (nothing has used `buf` yet) and costs one barrier. Its purpose is reuse. The softmax kernel of this
chapter calls `threadgroup_reduce` twice in a row with the same `buf`: first to get the row maximum, then to get
a sum. Exercise 6 asks you to work out what goes wrong without it.

`buf` has 32 entries because a threadgroup has at most $1024 \/ 32 = 32$ SIMD-groups (the wrapper allows up to
1,024 threads), so step 2 never writes past the end and step 3 can give each of the 32 lanes at most one
parked value.

== The kernel

With the helper in place, version 3 itself is short:

#block(breakable: false)[#code-listing("src/metal_attention/kernels/reduce_simd.metal", lines: "14–24")[
#numbered(14)[
````cpp
// @@body
uint gid = thread_position_in_grid.x;
threadgroup float buf[32];

float v = gid < uint(n) ? float(inp[gid]) : reduce_identity<OP>();
v = threadgroup_reduce<OP>(v, buf, thread_position_in_threadgroup.x,
                           thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
                           simdgroups_per_threadgroup);
if (thread_position_in_threadgroup.x == 0) {
    out[threadgroup_position_in_grid.x] = v;
}
````
]
] <lst:reduce-simd>]

Each thread loads its element straight into a register `v` (line 18: no `buf[lid]` store this time, and the
identity for out-of-range threads as before), calls the helper with the SIMD-group position variables
`thread_index_in_simdgroup`, `simdgroup_index_in_threadgroup` and `simdgroups_per_threadgroup` (Section 0.5),
and thread 0 writes the partial.

Compare the traffic through threadgroup memory per 256-thread threadgroup. Version 2: 256 stores for the load,
then 255 combines of two reads and one write each, with 9 barriers. Version 3: 8 stores and 64 loads (lanes 0–7
of each of the 8 SIMD-groups), with 2 barriers.

*Measured.* For $n = 2^24$: 0.770 ms per call, 87.2 GB/s, which is 12.1 times faster than version 1 and level
with `mx.sum` (86.9 GB/s in the same run). It even edges past our 83.6 GB/s reference read bandwidth (104%).
That reference is a median over runs of our own read kernel, not a hard physical limit, so a point a few percent
above it means "at the bandwidth limit, within measurement variation". The Results section returns to this.

#key-idea[
  Use the cheapest level of the hierarchy that can do the job. Within a SIMD-group, cooperate through
  registers (`simd_sum`, `simd_max`): no memory, no barrier. Only *between* SIMD-groups go through threadgroup
  memory, with one barrier. Only *between* threadgroups go through device memory, with a new pass.
]

= Version 4: more work per thread <sec:reduce-v4>

Versions 1–3 give every thread exactly one element. For $2^24$ elements that means $2^24$ threads, $65,536$
threadgroups in the first pass, and a complete threadgroup reduction (load, barriers, `simd_reduce` twice, a
store) for every 256 elements, that is, for every 1 KiB of fp32 input. Version 4 changes the ratio: each thread
first folds *many* elements into a private register, cheaply and with no cooperation at all, and only then
joins the two-level reduction of version 3.

#code-listing("src/metal_attention/kernels/reduce_simd_vec.metal", lines: "16–39")[
#numbered(16)[
````cpp
// @@body
uint gid = thread_position_in_grid.x;
uint n_threads = threads_per_grid.x;
uint n_vec = uint(n) / 4;
threadgroup float buf[32];

float acc = reduce_identity<OP>();
for (uint i = gid; i < n_vec; i += n_threads) {
    float4 x = load4(inp, i);
    acc = reduce_combine<OP>(acc, reduce_combine<OP>(reduce_combine<OP>(x.x, x.y),
                                                     reduce_combine<OP>(x.z, x.w)));
}
// The last n % 4 elements (if any) don't fill a vector: threads 0..2 take one each.
uint tail = 4 * n_vec + gid;
if (tail < uint(n)) {
    acc = reduce_combine<OP>(acc, float(inp[tail]));
}

acc = threadgroup_reduce<OP>(acc, buf, thread_position_in_threadgroup.x,
                             thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
                             simdgroups_per_threadgroup);
if (thread_position_in_threadgroup.x == 0) {
    out[threadgroup_position_in_grid.x] = acc;
}
````
]
] <lst:reduce-simd-vec>

*Lines 17–20.* `n_threads` is the total number of threads in the grid, and `n_vec = n / 4` the number of
*complete* groups of four elements.

*Lines 22–27* are a *grid-stride loop* (Section 0.9): thread $g$ handles groups $g, g + N_t, g + 2N_t, dots$
where $N_t$ is `n_threads`. Neighbouring threads read neighbouring groups, so each SIMD-group's loads stay
coalesced. `load4(inp, i)` reads elements $4i$ to $4i + 3$ as one `float4`; for fp32 input that is one 16-byte
vector load (for fp16, an 8-byte one). The four values are first combined pairwise, $(x ⊕ y)
⊕ (z ⊕ w)$, and the result is folded into the accumulator `acc`, which lives in a register
for the whole loop.

*Lines 28–32* handle the *tail*: if $n$ is not a multiple of 4, the last $n mod 4 <= 3$ elements do not fill a
vector. Element $4 dot "n_vec" + g$ goes to thread $g$, so threads 0, 1 and 2 pick up one element each when
needed.

*Lines 34–39* are version 3: the two-level reduction and one write per threadgroup.

*A worked example.* Take $n = 11$ with one threadgroup of 256 threads (this is the grid the driver launches
for such a small input, @sec:reduce-driver). Then `n_vec` $= floor(11\/4) = 2$:

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, left, left, left),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
    inset: (x: 6pt, y: 4pt),
    table.header([*Thread $g$*], [*Grid-stride loop*], [*Tail (index $8 + g$)*], [*`acc` before the reduction*]),
    [0], [group 0: $x_0..x_3$], [$x_8$], [$x_0 ⊕ dots.c ⊕ x_3 ⊕ x_8$],
    [1], [group 1: $x_4..x_7$], [$x_9$], [$x_4 ⊕ dots.c ⊕ x_7 ⊕ x_9$],
    [2], [none ($2 >= 2$)], [$x_10$], [$x_10$],
    [3–255], [none], [none ($>= 11$)], [identity $e$],
  ),
  caption: [Version 4 with $n = 11$ and a single 256-thread threadgroup. Every element is taken exactly once;
  `threadgroup_reduce` then combines the 256 accumulators.],
) <tab:v4-toy>

In the real first pass for $n = 2^24$ the driver caps the grid at 256 threadgroups of 256 threads, $N_t =
#[65,536]$, so each thread runs $2^22 \/ 2^16 = 64$ loop iterations, i.e. folds 256 elements in its register
before any cooperation starts.

== Two address spaces, two loaders

`load4` is overloaded once per address space:

#block(breakable: false)[#code-listing("src/metal_attention/kernels/reduce_common.metal", lines: "53–62")[
#numbered(53)[
````cpp
// Load 4 consecutive elements of type T as a float4, from either address
// space (MLX binds inputs with < 8 elements as `constant`, see Ch. 0).
template <typename T>
inline float4 load4(const device T* p, uint i) {
    return float4(reinterpret_cast<const device vec<T, 4>*>(p)[i]);
}
template <typename T>
inline float4 load4(const constant T* p, uint i) {
    return float4(float(p[4 * i]), float(p[4 * i + 1]), float(p[4 * i + 2]), float(p[4 * i + 3]));
}
````
]
] <lst:load4>]

The `device` version reinterprets the pointer as a pointer to `vec<T, 4>` (four `T`s in a row) and converts the
vector to `float4`. The `constant` version exists because MLX 0.32.4 binds inputs with fewer than 8 elements in
the `constant` address space, and a `constant` pointer cannot be cast to a `device` one (bug #5, Section 0.11).
It assembles the `float4` from four scalar loads. Without it, version 4 would fail to compile for every input of 1 to 7
elements: the call `load4(inp, i)` is resolved when the kernel is compiled, even when `n_vec` $= 0$ means it
never runs. The repository's tests include sizes 1, 3, 4 and 7 for exactly this path.

== The honest result

@tab:v4-result compares versions 3 and 4 over the full range of sizes we measured.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (right, right, right, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
    inset: (x: 7pt, y: 3.5pt),
    table.header([*$n$*], [*v3 `simd`*], [*v4 `simd_vec`*], [*v4 / v3*], [*`mx.sum`*]),
    [$2^14$], [2.30], [2.48], [1.08], [3.32],
    [$2^16$], [8.63], [9.63], [1.12], [12.95],
    [$2^18$], [25.19], [35.77], [1.42], [36.34],
    [$2^20$], [53.05], [64.60], [1.22], [79.44],
    [$2^22$], [75.95], [76.53], [1.01], [80.91],
    [$2^24$], [87.15], [82.46], [0.95], [86.92],
    [$2^26$], [88.99], [87.26], [0.98], [84.61],
  ),
  caption: [Sum of $n$ fp32 values, effective bandwidth in GB/s ($4n$ bytes divided by the median time per
  call, batched mode), from `results/reduction.json`. The ratio column is computed from the table.],
) <tab:v4-result>

Version 4 wins clearly at mid sizes: 1.42 times faster at $n = 2^18$ (29.3 µs versus 41.6 µs per call) and 1.22
times at $2^20$, where it gets close to `mx.sum`. From $2^22$ on it does *not* win: at $2^24$ it is about 5%
slower and at $2^26$ about 2% slower. That is the honest result, and it makes sense. At large $n$, version 3 is
already at the bandwidth limit: its time is the time to read the bytes, and making the arithmetic around the
reads cheaper cannot reduce that. A difference of a few percent at these sizes is of the order of the run-to-run
variation documented in Chapter 0, and we did not investigate it further.

Why the win at mid sizes? A plausible explanation, consistent with the measurements but not isolated by any
experiment of ours, is fixed overhead: at $n = 2^18$ version 3 launches 1,024 threadgroups in its first pass and
needs three passes in total, while version 4 launches 256 threadgroups and needs two (the next section counts
passes). At small sizes every launch and every threadgroup is a fixed cost that the few bytes cannot amortize;
this is the same lesson as Chapter 0's bug #6, "size the grid to the work". Version 4 is the driver's default.

= The Python driver <sec:reduce-driver>

All four kernels are launched by the same Python code in `ops/basics.py`:

#code-listing("src/metal_attention/ops/basics.py", lines: "43–82")[
#numbered(43)[
````python
# ----------------------------------------------------------------- reductions
REDUCE_VARIANTS = ("serial", "tree", "simd", "simd_vec")
_reduce = {v: _kernel(f"reduce_{v}", ["inp", "n"]) for v in REDUCE_VARIANTS}
_OPS = {"sum": 0, "max": 1}

# simd_vec: cap the grid so each thread loops over many elements, and the
# first pass leaves at most MAX_GROUPS partials for a second pass to finish.
MAX_GROUPS = 256


def _reduce_pass(x: mx.array, op: int, variant: str, threadgroup: int) -> mx.array:
    n = x.size
    if variant == "simd_vec":
        groups = max(1, min(MAX_GROUPS, -(-(n // 4) // threadgroup)))
    else:
        groups = -(-n // threadgroup)  # one element per thread
    (out,) = _reduce[variant](
        inputs=[x, n],
        template=[("T", x.dtype), ("OP", op)],
        grid=(groups * threadgroup, 1, 1),
        threadgroup=(threadgroup, 1, 1),
        output_shapes=[(groups,)],
        output_dtypes=[mx.float32],
    )
    return out


def reduce(x: mx.array, op: str = "sum", variant: str = "simd_vec", threadgroup: int = 256) -> mx.array:
    """Reduce all elements of ``x`` to a float32 scalar with ``op`` in {"sum", "max"}.

    Launches the chosen kernel repeatedly; each pass turns n values into one
    partial per threadgroup, until one value is left.
    """
    assert variant in REDUCE_VARIANTS and op in _OPS
    assert threadgroup & (threadgroup - 1) == 0 and 32 <= threadgroup <= 1024
    y = x.reshape(-1)
    while True:
        y = _reduce_pass(y, _OPS[op], variant, threadgroup)
        if y.size == 1:
            return y.reshape(())
````
]
] <lst:reduce-driver>

*Lines 44–46* build the four kernel objects once, when the module is imported (`_kernel`, from the vector-add
section, wraps `mx.fast.metal_kernel` around the loader's header and body), and map the operator names to
the `OP` template values of @lst:reduce-ops.

*Lines 53–67, one pass.* `-(-a // b)` is a Python idiom for $ceil(a\/b)$: floor division of a negated number
rounds toward $-infinity$, so negating twice rounds up. For versions 1–3 the number of threadgroups is
$ceil(n \/ "tg")$, one element per thread. For version 4 it is $ceil(floor(n\/4) \/ "tg")$, one group of four
per thread, but clamped to between 1 and `MAX_GROUPS` $= 256$. The grid is given in *threads*, 
`groups * threadgroup`. The output has one fp32 value per threadgroup. Note the template on line 61: `T` is the dtype of
*this pass's* input. In the first pass of an fp16 reduction that is `float16`; in every later pass it is
`float32`, because the partials are always fp32. The two passes therefore use two different compiled
specializations of the same kernel.

*Lines 70–82, the loop.* `reduce` checks that the threadgroup size is a power of two between 32 and 1,024 (the
tree needs the power of two; `buf[32]` needs at most 32 SIMD-groups), flattens the input, and runs passes until
one value is left. The loop always runs at least once, so even a 1-element input goes through a kernel and comes
back as fp32. The condition `y.size == 1` uses only the *shape* of `y`, which MLX knows without running anything.
Because MLX is lazy (Section 0.8), the loop merely records a few kernel launches (two to four for the sizes we benchmark); nothing runs on the
GPU until the caller evaluates the result, and there is no CPU–GPU round trip between passes.

== Counting passes: $n = 2^24$ by hand

With threadgroups of 256, here is what each version launches for our headline size, $n = 2^24 =
#[16,777,216]$.

*Versions 1, 2 and 3.* Each pass divides the length by 256 $= 2^8$, rounding up:

- Pass 1: $2^24$ values, $ceil(2^24 \/ 2^8) = 2^16 = #[65,536]$ threadgroups, $2^24$ threads, 65,536 partials.
- Pass 2: $2^16$ values, $2^8 = 256$ threadgroups, 256 partials.
- Pass 3: 256 values, 1 threadgroup, 1 value. Done: *three passes*.

In general a version that reduces by a factor $B$ per pass needs $max(1, ceil(log_B n))$ passes; here
$ceil(log_256 2^24) = ceil(24\/8) = 3$.

*Version 4.*

- Pass 1: $floor(2^24 \/ 4) = 2^22$ groups of four; $ceil(2^22 \/ 256) = #[16,384]$ threadgroups, clamped to
  `MAX_GROUPS` $= 256$. Grid: $256 times 256 = #[65,536]$ threads, 64 loop iterations each, 256 partials.
- Pass 2: 256 values, $floor(256\/4) = 64$ groups, $ceil(64\/256) = 1$ threadgroup; threads 0–63 each load one
  `float4`, the other 192 contribute the identity. One value: *two passes*.

The extra passes are cheap in bytes. Pass 1 reads $2^24 times 4 = 64$ MiB; pass 2 of versions 1–3 reads
$2^16 times 4 = 256$ KiB, about 0.4% of that, and pass 3 only 1 KiB. This is why the benchmark counts only
the input, $4n$ bytes, when it converts time to GB/s, while the times themselves include all passes. Where
extra passes *do* matter is the fixed cost per launch and per threadgroup, which, as @tab:v4-result showed, is
visible at mid sizes.

#block(breakable: false)[#check[
  How many passes do versions 3 and 4 need for $n = 2^18$ with 256-thread threadgroups? And for version 4 with
  $n = 2^24$ but 32-thread threadgroups? _Answer:_ Version 3: $2^18 -> 2^10 -> 4 -> 1$, three passes. Version
  4: $ceil(2^16 \/ 256) = 256$ threadgroups, then 1: two passes. With 32 threads: pass 1 is clamped to 256
  threadgroups (256 partials); pass 2 has $ceil(64\/32) = 2$ threadgroups; pass 3 has $n = 2$, so
  $floor(2\/4) = 0$ groups and $max(1, 0) = 1$ threadgroup, in which the tail code alone (threads 0 and 1) does
  the work. Three passes.
]]

@tab:reduce-summary collects the four versions side by side.

#figure(
  table(
    columns: (auto, 1fr, auto, auto, auto, auto),
    align: (left, left, center, center, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
    inset: (x: 5pt, y: 4pt),
    table.header([*Version*], [*How a threadgroup combines*], [*Barriers*], [*Passes*], [*ms / call*], [*GB/s*]),
    [1 `serial`], [thread 0 loops over 256 values], [1], [3], [9.31], [7.2],
    [2 `tree`], [8 halving rounds in threadgroup memory], [9], [3], [1.41], [47.5],
    [3 `simd`], [`simd_reduce`, 8 values via `buf`, `simd_reduce`], [2], [3], [0.770], [87.2],
    [4 `simd_vec`], [256 elements per thread in a register, then as v3], [2], [2], [0.814], [82.5],
  ),
  caption: [The four reduction versions for a 256-thread threadgroup, summing $n = 2^24$ fp32 values
  (64 MiB). Barriers are per threadgroup per pass; times are medians per call in batched mode from
  `results/reduction.json`; GB/s is $4n$ bytes over that time. The 83.6 GB/s read bandwidth of Chapter 0 is the
  reference ceiling.],
) <tab:reduce-summary>
