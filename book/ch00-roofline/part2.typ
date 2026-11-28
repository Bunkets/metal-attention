// part2.typ — Chapter 0, second half of the concepts, the math, and the code walkthrough.
// Sections: Arithmetic intensity and the roofline model; Measuring a GPU correctly; Code walkthrough.
// Every number below comes from results/bandwidth.json or results/compute.json (commit c8df901),
// or is arithmetic on those numbers that is shown in the text.
#import "../template.typ": *
#import "@preview/cetz:0.4.2"

#let _lg(v) = calc.log(v, base: 10)

= Arithmetic intensity and the roofline model <sec:roofline>

The previous sections gave us two kinds of speed. The GPU can move bytes between DRAM and its cores at
some *bandwidth* $beta$ (bytes per second), and it can do arithmetic at some rate $pi$ (floating-point
operations per second, FLOP/s). Every kernel needs both: it reads its inputs, computes, and writes its
outputs. Which of the two limits actually binds? The answer depends on a single property of the kernel,
and the whole of this book leans on it.

== Arithmetic intensity

Let a kernel perform $W$ floating-point operations (its *work*) and move $Q$ bytes between device memory
and the GPU cores (its *traffic*). Its *arithmetic intensity* is the ratio

$ I = W / Q quad ["FLOP/byte"]. $ <eq:intensity>

Intensity is a property of the *algorithm plus its data layout*, not of the machine: it tells you how
much arithmetic you get to do for every byte you pay to fetch. A few conventions make it precise.

- A *FLOP* is one floating-point addition or multiplication on one number. A
  fused multiply-add (FMA), $a dot b + c$ computed in one instruction, counts as *two* FLOPs. This is the
  convention in `results/compute.json` ("FMA counts as 2 FLOPs") and in most published peak numbers.
- $Q$ counts bytes that cross the DRAM boundary: reads *and* writes. A byte read twice from DRAM counts
  twice; a byte reused from a register or on-chip memory counts once.
- When we cannot know the exact traffic (because caches may or may not catch reuse), we use the
  *minimum* (or *compulsory*) traffic: every input read once, every output written once. Since that underestimates $Q$, it
  *overestimates* $I$. Keep that in mind: a computed intensity is a best case.

== Deriving the roofline

Suppose a kernel's $W$ FLOPs and $Q$ bytes must both be processed, the arithmetic units can sustain at
most $pi$ FLOP/s, and the memory system can sustain at most $beta$ bytes/s. Then the running time $T$
cannot be shorter than either of the two times needed to push the work through each resource alone:

$ T >= W / pi quad "and" quad T >= Q / beta
  quad ==> quad T >= max(W / pi, Q / beta). $ <eq:tmin>

If the hardware overlaps memory transfers with arithmetic perfectly (while one SIMD-group waits for
data, another computes), the bound is achievable and $T approx max(W\/pi, Q\/beta)$. Now convert time into
*attainable performance* $P = W \/ T$, the FLOP rate the kernel achieves:

$ P = W / T <= W / max(W\/pi, thin Q\/beta) = min(pi, thin W beta \/ Q) = min(pi, thin beta dot I). $ <eq:roofline>

The middle step uses $1\/max(a, b) = min(1\/a, 1\/b)$ for positive $a, b$, and the last step substitutes
$I = W\/Q$. @eq:roofline is the *roofline model* (Williams, Waterman, and Patterson, 2009). On
a plot of $P$ against $I$ with *both axes logarithmic*, the term $beta dot I$ is a straight line of slope 1
(because $log P = log beta + log I$), and the term $pi$ is a horizontal line. Their minimum looks like
the roof of a house: a slanted part on the left, a flat part on the right.

The two parts meet where $beta dot I = pi$, at the *ridge point*

$ I^* = pi / beta. $ <eq:ridge>

A kernel with $I < I^*$ sits under the slanted roof: it is *memory-bound*, and making its arithmetic faster
would not help at all; only moving fewer bytes (or moving them faster) does. A kernel with $I > I^*$
sits under the flat roof: it is *compute-bound*, and the bytes are effectively free.

#key-idea[
  The roofline turns two hardware numbers, $beta$ and $pi$, into a ceiling for *any* kernel:
  $P <= min(pi, beta dot I)$. To know which ceiling applies to your kernel, compute its arithmetic
  intensity $I$ and compare it to the ridge point $I^* = pi \/ beta$.
]

== Our machine's roof

We plug in the numbers this chapter measured. For $beta$ we use the headline read bandwidth, the median
of five rounds of our read kernel over 256 MiB: $beta = 83.6$ GB/s (`results/bandwidth.json`,
`summary.peak_read_gbps`). For $pi$ we use the fastest median matrix multiply we measured
(`results/compute.json`, `summary.matmul_best_tflops_*`): $pi = 2.80$ TFLOP/s in fp32 (32-bit floats,
reached at $n = 2048$) and $pi = 3.16$ TFLOP/s in fp16 (16-bit floats, reached at $n = 1024$). Why a matrix
multiply and not our own FMA probe? Our FMA probe reaches only 1.46 TFLOP/s in fp32, *below* what `mx.matmul`
achieves on the same GPU, and we have not explained the gap (it is recorded as an open problem and
discussed in the Results section). A roof must be something real code can reach, so we take the best real
code we have.

The ridge points follow from @eq:ridge. Note the units: TFLOP/s divided by GB/s gives
$10^12 \/ 10^9 = 1000$ FLOP/byte per unit, so

$ I^*_"fp32" = (2.80 times 10^12) / (83.6 times 10^9) approx 33.5 "FLOP/byte", quad
  I^*_"fp16" = (3.16 times 10^12) / (83.6 times 10^9) approx 37.8 "FLOP/byte". $

In words: on this M2, a kernel must do about 34 floating-point operations for every byte it fetches from
DRAM before arithmetic, rather than memory, becomes the bottleneck. That is a lot of arithmetic per byte.
Most simple kernels come nowhere near it, as the examples show.

#pitfall[
  Mixing units is the most common roofline mistake. Bandwidth here is in GB/s with
  $1 "GB" = 10^9$ bytes (not $2^30$), compute in TFLOP/s with $1 "TFLOP" = 10^12$ FLOPs. Sizes such as
  "256 MiB" use powers of two ($1 "MiB" = 2^20$ bytes). Convert everything to bytes and FLOPs before
  dividing.
]

== Worked examples by hand

All four examples below follow the same recipe: count $W$, count the minimum $Q$, divide, compare with the
ridge point, and read off the ceiling.

*Example 1: copy.* `out[i] = inp[i]` for $N$ fp32 elements. Every element is read once (4 bytes) and
written once (4 bytes), and no arithmetic happens: $W = 0$, $Q = 8N$, so $I = 0$. The roofline says
$P = 0$ FLOP/s, which is true and useless. For a kernel with no arithmetic the meaningful measure is
time, and @eq:tmin gives $T >= Q\/beta$. For a 256 MiB copy, $Q = 2 times #[268,435,456] = #[536,870,912]$
bytes; at our measured copy bandwidth of 84.9 GB/s this takes $#[536,870,912]\/ (84.9 times 10^9) approx
6.32$ ms. This is exactly why copy is our *bandwidth probe*: with $I = 0$, its speed is pure memory speed.

*Example 2: vector add.* `c[i] = a[i] + b[i]` for $N$ fp32 elements. Work: one add per element, $W = N$.
Traffic: read $a[i]$ and $b[i]$ (8 bytes), write $c[i]$ (4 bytes), so $Q = 12N$. Hence

$ I = N / (12 N) = 1/12 approx 0.083 "FLOP/byte". $

This is far left of the ridge ($0.083 << 33.5$), so the kernel is memory-bound, with ceiling
$P <= beta dot I = 83.6 times 10^9 \/ 12 approx 6.97 times 10^9$ FLOP/s $= 6.97$ GFLOP/s. Compared with
$pi = 2800$ GFLOP/s, that is $6.97 \/ 2800 approx 0.25%$ of the arithmetic peak. A vector add leaves
99.75% of the GPU's arithmetic idle *no matter how well it is written*. (In fp16 each element is 2 bytes,
$Q = 6N$, $I = 1\/6$: halving the bytes doubles the ceiling. Remember this; it is the whole idea behind the
quantized KV cache of a later milestone.)

*Example 3: matrix multiply.* $C = A B$ with $A, B, C$ all $n times n$. Each of the $n^2$ entries of $C$
is a dot product of length $n$: $n$ multiplies and $n$ adds (or $n$ FMAs), so $W = 2n^3$. The minimum
traffic reads $A$ and $B$ once and writes $C$ once: $3n^2$ elements of $s$ bytes each, $Q = 3n^2 s$. So

$ I = (2 n^3) / (3 n^2 s) = (2 n) / (3 s). $ <eq:matmul-intensity>

Unlike the first two examples, intensity *grows with the problem size*, because each element of $A$ is used
$n$ times. For fp32 ($s = 4$), $I = n\/6$. Setting $n\/6 = 33.5$ gives $n approx 201$: in principle, fp32
matrices larger than about $200 times 200$ are compute-bound on our machine. For $n = 1024$,
$I = 1024\/6 approx 171$ FLOP/byte, well right of the ridge, so the ceiling is $pi$ itself and the minimum
time is $W\/pi = 2 times 1024^3 \/ (2.80 times 10^12) approx 0.77$ ms. We measured a median of 0.837 ms
(2.56 TFLOP/s): about 92% of the roof. (That is not an independent test, since $pi$ is itself the best
matmul we measured, at $n = 2048$; but it shows how close a well-tuned kernel stays to the roof across sizes.)

Now try $n = 256$: $I = 256\/6 approx 42.7$, just right of the ridge, so the roofline predicts at least
$2 times 256^3 \/ (2.80 times 10^12) approx 12$ µs. We measured a median of 97.9 µs per call, which is
0.343 TFLOP/s, only 12% of the roof. The roofline is a *ceiling*, not a prediction. It ignores every fixed
cost (launching a kernel, synchronizing threadgroups, a grid too small to occupy every core) and those
fixed costs dominate small problems. We have not measured which of them is responsible at $n = 256$; the
lesson is only that the roofline can be far above reality when a kernel is small.

*Example 4 (preview): decode attention.* When a language model generates text, it produces one token at a
time. For each new token, every attention head compares one *query* vector $q$ (length $d$) against the
stored *key* vectors $k_1, dots, k_L$ of all $L$ previous tokens, turns the $L$ scores into weights, and
returns the weighted sum of the stored *value* vectors $v_1, dots, v_L$. The keys and values live in device
memory (the *KV cache*). Chapter 2 does this properly; here we only count. Per head:

- Scores $q dot k_j$ for $j = 1..L$: $L$ dot products of length $d$, so $2 L d$ FLOPs.
- Weighted sum $sum_j w_j v_j$: $L d$ multiply-adds, another $2 L d$ FLOPs.
- The softmax that turns scores into weights costs a few FLOPs per score, $O(L)$, which is small next to
  $L d$ once $d$ is in the hundreds. We drop it.

So $W approx 4 L d$. The traffic is dominated by reading $K$ and $V$: $2 L d$ numbers of 2 bytes each in fp16,
so $Q approx 4 L d$ bytes (the query and the output are only $d$ numbers each). Therefore

$ I_"decode" approx (4 L d) / (4 L d) = 1 "FLOP/byte". $

That is 38 times below the fp16 ridge of 37.8. Decode attention is *deeply* memory-bound: its ceiling is
$beta dot 1 approx 83.6$ GFLOP/s, about 2.6% of the fp16 peak of 3.16 TFLOP/s. For concrete numbers
take $L = 4096$ tokens and $d = 128$. Then $Q = 4 times 4096 times 128 = #[2,097,152]$ bytes (2 MiB) per head,
and the fastest possible time is $#[2,097,152]\/ (83.6 times 10^9) approx 25$ µs, while the arithmetic alone
would take only $#[2,097,152]\/ (3.16 times 10^12) approx 0.66$ µs. Decode-attention kernels in this book will
therefore be graded first in *GB/s against $beta$*, not in FLOP/s against $pi$.

#figure(
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let sx = 2.25
    let sy = 1.2
    let X(i) = (_lg(i) + 2) * sx
    let Y(p) = _lg(p) * sy
    let bw = 83.6
    let pi32 = 2800.0
    let ridge = pi32 / bw
    let grey = rgb("#d4d3ce")
    // light grid
    for e in (-2, -1, 0, 1, 2, 3) {
      line((X(calc.pow(10.0, e)), 0), (X(calc.pow(10.0, e)), Y(10000)), stroke: 0.3pt + grey)
    }
    for e in (0, 1, 2, 3, 4) {
      line((0, Y(calc.pow(10.0, e))), (X(1000), Y(calc.pow(10.0, e))), stroke: 0.3pt + grey)
    }
    // axes
    line((0, 0), (X(1000), 0), stroke: 0.7pt)
    line((0, 0), (0, Y(10000)), stroke: 0.7pt)
    for (v, lab) in ((0.01, "0.01"), (0.1, "0.1"), (1, "1"), (10, "10"), (100, "100"), (1000, "1000")) {
      content((X(v), -0.3), text(size: 7.5pt, lab))
    }
    for (v, lab) in ((1, "1"), (10, "10"), (100, "100"), (1000, "1000"), (10000, "10000")) {
      content((-0.15, Y(v)), anchor: "east", text(size: 7.5pt, lab))
    }
    content((X(1) + 1.1, -0.8), text(size: 8pt)[arithmetic intensity $I$ (FLOP/byte, log scale)])
    content((-1.25, Y(100)), angle: 90deg, text(size: 8pt)[attainable $P$ (GFLOP/s, log)])
    // roof
    let accent = rgb("#2a78d6")
    line((X(1 / bw), 0), (X(ridge), Y(pi32)), stroke: 1.4pt + accent)
    line((X(ridge), Y(pi32)), (X(1000), Y(pi32)), stroke: 1.4pt + accent)
    line((X(ridge), 0), (X(ridge), Y(pi32)), stroke: (paint: accent, thickness: 0.6pt, dash: "dashed"))
    content((X(ridge) + 0.1, 0.25), anchor: "west", text(size: 7.5pt, fill: accent)[$I^* approx 33.5$])
    content((X(0.2), Y(0.2 * bw) + 0.42), angle: calc.atan(sy / sx),
      text(size: 7.5pt, fill: accent)[$P = beta I$, $beta = 83.6$ GB/s])
    content((X(250), Y(pi32) + 0.25), text(size: 7.5pt, fill: accent)[$pi = 2.80$ TFLOP/s (fp32)])
    // bounds (hollow) and measurements (filled)
    let warn = rgb("#c4561f")
    let hollow(i, p, lab, side) = {
      circle((X(i), Y(p)), radius: 0.09, fill: white, stroke: 0.9pt + warn)
      content((X(i) + side * 0.2, Y(p) - 0.05), anchor: if side > 0 { "west" } else { "east" },
        text(size: 7.5pt, lab))
    }
    let filled(i, p, lab, side, dy: -0.05) = {
      circle((X(i), Y(p)), radius: 0.09, fill: warn, stroke: none)
      content((X(i) + side * 0.2, Y(p) + dy), anchor: if side > 0 { "west" } else { "east" },
        text(size: 7.5pt, lab))
    }
    hollow(1 / 12, bw / 12, [vector add, fp32 (bound)], 1)
    hollow(1, bw, [decode attention (bound)], 1)
    filled(256 / 6, 343, [matmul $n = 256$ (measured)], 1)
    filled(1024 / 6, 2565, [], 1)
    content((X(1024 / 6) + 0.4, Y(2565) - 0.2), anchor: "north", text(size: 7.5pt)[matmul $n = 1024$ (measured)])
  }),
  caption: [The roofline of our M2 from @eq:roofline, drawn on log–log axes with $beta = 83.6$ GB/s
    (measured read bandwidth) and $pi = 2.80$ TFLOP/s (best measured fp32 matmul). Hollow points are the
    *ceilings* of the worked examples; filled points are measured fp32 matmuls placed at their minimum-traffic
    intensity $n\/6$. Copy ($I = 0$) cannot appear on a log axis. The full plot with all measurements is in
    the Results section.],
) <fig:roofline-sketch>

#check[
  (a) A kernel computes `y[i] = a * x[i] + y[i]` (one FMA) on fp32 arrays, reading `x` and `y` and writing
  `y`. What is $I$, and what is its ceiling on our M2? (b) For which $n$ does an fp16 matmul cross the fp16
  ridge?
  #text(size: 9pt, fill: ink-2)[
    _Answers._ (a) $W = 2N$, $Q = 12N$, $I = 1\/6$; $P <= 83.6\/6 approx 13.9$ GFLOP/s, memory-bound.
    (b) With $s = 2$, @eq:matmul-intensity gives $I = n\/3$; $n\/3 = 37.8$ at $n approx 113$.
  ]
]

= Measuring a GPU correctly <sec:measuring>

The roofline needs two measured numbers, and the rest of the book measures kernels against them. A wrong
measurement poisons everything downstream, and GPUs are unusually easy to measure wrongly. This section
explains the traps we hit or guarded against, and how `bench/harness.py` deals with each.

== The GPU runs asynchronously

When Python code "runs a kernel", the CPU does not execute it. The CPU *encodes* a description of the work
(which kernel, which buffers, how big a grid) into a *command buffer*, hands the command buffer to a queue,
and moves on. The GPU picks up the command buffer later and executes it while the CPU does something
else. This is *asynchronous execution*: issuing work and finishing work are separate events, possibly
far apart in time. It is a good design (the CPU can prepare the next piece of work while the GPU is busy),
but it means that a CPU-side stopwatch around "the call" may stop long before the GPU is done.

To time GPU work from the CPU, the clock must stop only after the CPU has waited for the GPU to finish.
That wait is called *synchronization*. In MLX, `mx.synchronize()` blocks until all work queued on the
(default) stream has completed.

== MLX is lazy

MLX adds a second, independent layer of deferral. In MLX an operation like `y = probes.copy(x)` does not
even submit work: it records a node in a computation graph that says "`y` is the copy of `x`" and returns
immediately. Nothing is computed until a result is actually needed: by `mx.eval(y)`, by converting to a
Python number with `.item()`, by printing, and so on. This is *lazy evaluation*, the same idea as a lazy
value in OCaml (`lazy e`, forced by `Lazy.force`) or a Python generator that does nothing until iterated.
It lets MLX see and optimize larger pieces of a computation before running them.

The trap is easy to fall into. The following snippet (illustrative, *not* from the repository) looks like
it times a copy:

```python
t0 = time.perf_counter()
y = probes.copy(x)            # only builds a graph node
t1 = time.perf_counter()      # t1 - t0 = microseconds of Python bookkeeping
```

It times graph construction. The copy has not happened, and it will happen later, at whatever line first
needs `y`, where it will silently inflate the time of something else. The correct sample therefore has
three parts: force evaluation, wait for the GPU, then stop the clock:

```python
t0 = time.perf_counter(); mx.eval(fn()); mx.synchronize(); t1 = time.perf_counter()
```

This is the recipe written at the top of `bench/harness.py` (lines 12–13), which we will
read line by line in the code walkthrough.

#pitfall[
  If a GPU benchmark looks impossibly fast, first suspect that nothing ran. Check that the result was
  forced (`mx.eval`) and that the clock stopped after `mx.synchronize()`. A cheap sanity test: the
  implied bandwidth must not exceed the hardware's. Apple's published figure for the M2 is 100 GB/s.
]

== Warmup: the first call is different

The first time a custom kernel is called, MLX compiles its Metal source to GPU code: the kernel is
*just-in-time (JIT) compiled*. More precisely, MLX compiles one version per combination of input types,
template arguments and address spaces (a 4-element input, which MLX places in `constant` memory, gets a
different version from an 8-element one), so warm up with the same shapes and dtypes you will time. First calls
may also allocate buffers that later calls reuse. Neither cost
recurs, so including the first call would measure a one-time startup rather than steady-state speed. The
harness therefore runs a few *warmup* iterations (`warmup=5` by default) whose times are thrown away. We did
not record how long the first call takes, so this chapter gives no number for it.

== Many samples, robust statistics

Even after warmup, repeated samples differ: the operating system interrupts, clocks ramp up and down,
another app touches memory. So we take many samples and summarize them. The summary we use is the
*median* (the middle sample after sorting), together with the *p10* and *p90* percentiles (10% of samples
are at or below p10, 90% at or below p90), rather than the mean. The reason is robustness. Consider five
hypothetical samples, in microseconds: 210, 205, 950, 200, 215. One sample was hit by an interrupt. The mean is $(210 + 205 + 950 + 200 + 215)\/5 = 356$ µs, a value that
describes *none* of the runs. The median of the sorted list $200, 205, 210, 215, 950$ is 210 µs, which
describes four of them well. Our harness computes percentiles by linear interpolation: for $m$ sorted
samples, percentile $q$ sits at position $p = (m - 1) q \/ 100$, between indices $floor(p)$ and
$floor(p) + 1$. Here $m = 5$:

- p10: $p = 4 times 0.1 = 0.4$, so $0.6 times 200 + 0.4 times 205 = 202$ µs.
- p90: $p = 4 times 0.9 = 3.6$, so $0.4 times 215 + 0.6 times 950 = 656$ µs.

With only five samples p90 is still dragged by the outlier, which is why real runs take tens to hundreds of
samples (`n_samples` is recorded with every result). The p10–p90 band then shows the spread honestly:
for example, a single dispatch of a near-empty kernel in `results/bandwidth.json` has median 253.7 µs,
p10 233.6 µs, and p90 285.5 µs over 200 samples.

== Single dispatch versus batched: what are you measuring?

In the final data, a single-dispatch 1 MiB copy runs at 10.1 GB/s, about an eighth of the 84.9 GB/s copy
headline. (When we first saw this, in an earlier run, it was about 9 GB/s; it is Bug 2 in @sec:bugs.) Nothing
was wrong with the kernel. Each timed sample pays a fixed cost
for the round trip Python $->$ MLX $->$ Metal command buffer $->$ GPU $->$ completion back to the CPU,
whatever the kernel does. We call it *dispatch overhead*. To measure it, `bench/bandwidth.py` times a copy
of a tiny 4 KiB array, so the GPU work is nearly zero, and then puts $k$ independent calls into one
`mx.eval` and divides the time by $k$. @tab:overhead shows the result.

#figure(
  table(
    columns: 4,
    align: (center, right, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
    table.header([calls per eval $k$], [median per call (µs)], [p10 (µs)], [p90 (µs)]),
    [1], [253.7], [233.6], [285.5],
    [2], [127.6], [118.4], [135.2],
    [4], [50.5], [47.3], [65.3],
    [8], [27.0], [25.4], [28.7],
    [16], [15.4], [14.5], [16.4],
    [32], [10.5], [10.0], [11.0],
    [64], [8.0], [7.5], [8.8],
  ),
  caption: [Time per call of a 4 KiB copy (8 KiB of traffic) when $k$ calls share one `mx.eval`
    (`results/bandwidth.json`, `dispatch_overhead`, 200 samples each). One call per eval costs about
    0.25 ms; batching spreads that cost over $k$ calls.],
) <tab:overhead>

The per-call time roughly halves each time $k$ doubles, then flattens near 8 µs: the round-trip cost is
paid once per eval and shared, while some per-kernel cost remains. This gives two different, equally
legitimate numbers for any kernel:

- *Single dispatch* (`inner=1`): the time to run one kernel by itself, including the round trip. This is
  the *latency* a caller sees if it waits for one result.
- *Batched* (`inner=k`): the time per kernel when the GPU queue is kept full. This is *throughput*, the
  relevant number inside a real model, where hundreds of kernels are queued back to back.

Now redo the 1 MiB copy by hand. It moves $2 times #[1,048,576] = #[2,097,152]$ bytes; at the headline copy
bandwidth of 84.9 GB/s that should take $#[2,097,152]\/ (84.9 times 10^9) approx 25$ µs. The measured single
dispatch median is 207.7 µs (10.1 GB/s): more than 85% of the sample is not data movement, and its size is
in the same range as the 254 µs overhead of @tab:overhead. Batched with $k = 16$, the median is 34.9 µs per
call (60.1 GB/s). For a large input the overhead hardly matters: for a 512 MiB copy, 0.25 ms is about 2%
of the 12.4 ms the copy takes.

Notice something odd: the whole 1 MiB copy (207.7 µs) took *less* time than the near-empty kernel of
@tab:overhead (253.7 µs). The two were measured in different experiments, at different moments, and the fixed
cost itself varies by tens of microseconds from one experiment to the next (single-dispatch reads of 1 to
64 MiB, for instance, leave between 170 and 250 µs unexplained by data movement; Exercise 8). So treat the fixed
cost as a range, roughly 0.2–0.25 ms, not as a constant. We use 0.2 ms when fitting the size sweep (Exercise 5)
and quote 253.7 µs only for the dedicated experiment of @tab:overhead.

Recall the decode-attention estimate from the roofline section: about 25 µs per head for a 4096-token
cache. A single dispatch of anything costs about ten times that. Small kernels are latency-bound, and a
benchmark must always say which of the two numbers it reports.

#pitfall[
  *Batched numbers on small inputs can be too good.* When the same small kernel runs $k$ times on the same
  input, later runs may find the data still in on-chip caches instead of DRAM. In our sweep the batched
  copy of 4 MiB reaches 92.6 GB/s with our kernel and 95.4 GB/s with MLX's, above the 84.9 GB/s copy
  headline on 256 MiB and above all five headline copy rounds (at most 87.8 GB/s). Cache reuse is our
  *hypothesis* for this, not a measurement: we did not measure the cache, and the excess (about 5% over the
  best round) is not much larger than the spread between rounds. This is why every headline number in this chapter uses 256 MiB, far larger
  than any on-chip cache we would expect a laptop GPU to have, so that every byte really comes from DRAM.
]

== Batching multiplies memory

Batching has a cost we learned the hard way (Bug 3 in @sec:bugs). MLX keeps every output of a batch
alive until the eval finishes, so $k$ calls of a copy that writes $B$ bytes need $k B$ bytes of output
memory at once. Our first sweep ran 16 copies of a 512 MiB array: $16 times 512 "MiB" = 8 "GiB"$ of outputs,
the entire memory of this 8 GB machine, which drove it into swap. The fix in `bench/bandwidth.py` is a cap,
`MAX_LIVE_OUT = 512 * MiB`, and the batch size $k = max(1, min(16, floor(512 "MiB"\/ B)))$. For a
256 MiB copy this gives $k = 2$, and for 512 MiB, $k = 1$; you can see both values in the
`calls_per_eval` field of the sweep results. Read kernels write almost nothing, so they keep $k = 16$.

== Power, heat, and noise

A benchmark measures the machine *in its current state*. Our M2 is a fanless MacBook Air (Mac14,15). Its
first benchmark runs were taken on battery at 9% charge, gave 85 GB/s one run and 42 GB/s the next, and
one run was interrupted by system sleep (Bug 4 in @sec:bugs). Those numbers were thrown away. Since then the
harness refuses to start on battery or in Low Power Mode (`require_ac_power`), records the power state in every
results file (`"power_source": "AC"` in both JSON files), idles between experiments so the chip can shed heat
(`cool_down`), and reports a headline that is the *median over five interleaved rounds*. Even so, the five
rounds spread from 82.6 to 87.6 GB/s for reads and from 78.3 to 87.8 GB/s for copies, i.e. up to about 8%
below the median, and a 60-second sustained read dipped as low as 57.5 GB/s before recovering. This
round-to-round spread is the yardstick for "noise" in the rest of the chapter: treat differences of a few
percent between two runs as noise, not as findings. It is a yardstick for runs *within one session*. Between
sessions the variation is larger: a re-run of the same benchmarks two days later put the read headline at
90.4 GB/s, outside the 82.6–87.6 GB/s spread of the original rounds (@sec:rerun).

#key-idea[
  A trustworthy GPU timing (1) forces evaluation and synchronizes before stopping the clock, (2) discards
  warmup calls, (3) reports median and p10/p90 of many samples, (4) says whether it is single-dispatch
  latency or batched throughput, (5) uses inputs large enough to defeat caches when it claims DRAM
  bandwidth, and (6) records the machine's power state.
]

= Code walkthrough <sec:walkthrough>

We now read the code that produced every number above, as it exists at commit `c8df901`. All listings are
verbatim; captions give the file and line range. There are three layers: Metal kernels (`.metal` files)
that run on the GPU; thin Python wrappers (`ops/probes.py`) that launch them through MLX; and the timing
harness (`bench/harness.py`).

== Loading a kernel: the header/body split

MLX's function `mx.fast.metal_kernel` builds a custom GPU kernel from two strings. The `source` string is
only the *body* of the kernel function: the statements each thread executes. MLX *generates the function
signature* (the `[[kernel]] void name(...)` line with all its parameters) itself, from the input and
output names we give it. The optional `header` string is pasted before that function and holds helper
functions. We want real `.metal` files we can read in an editor, so each file contains two marker comments,
`// @@header` and `// @@body`, and a small loader cuts the file at them.

#code-listing("src/metal_attention/ops/_loader.py", lines: "22–36")[#numbered(22)[
````python
KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels"

_HEADER = "// @@header"
_BODY = "// @@body"


@lru_cache(maxsize=None)
def load_kernel_source(name: str) -> tuple[str, str]:
    """Return ``(header, body)`` for ``kernels/<name>.metal``."""
    text = (KERNEL_DIR / f"{name}.metal").read_text()
    if _BODY not in text:
        return "", text
    pre, body = text.split(_BODY, 1)
    header = pre.split(_HEADER, 1)[1] if _HEADER in pre else ""
    return header.strip("\n") + "\n", body.strip("\n") + "\n"
````
]] <lst:loader>

`text.split(_BODY, 1)` splits at the *first* `// @@body` marker only (the `1` limits the number of
splits), giving everything before it (`pre`) and the body. If `pre` contains a header marker, the header is
whatever follows it; the comment lines at the top of the file, before the header marker, are dropped. Both
pieces are stripped of leading and trailing blank lines and given one final newline. A file without
markers is all body. `@lru_cache` memoizes the function, so each file is read from disk at most once per
process.

== `copy.metal`: one float4 per thread

#block(breakable: false)[#code-listing("src/metal_attention/kernels/copy.metal", lines: "13–32")[#numbered(13)[
````cpp
// @@header
// MLX passes very small inputs (fewer than 8 elements in MLX 0.32.4) in the
// `constant` address space instead of `device`. Metal forbids casting a pointer
// between address spaces, so we load float4s through an overloaded helper that
// works for both.
inline float4 load_float4(const device float* p, uint i) {
    return reinterpret_cast<const device float4*>(p)[i];  // one 16-byte load
}
inline float4 load_float4(const constant float* p, uint i) {
    return float4(p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]);
}

// @@body
uint i = thread_position_in_grid.x;
if (i < uint(n_vec)) {
    // Treat the float buffers as float4 buffers so each load/store is one
    // 16-byte transaction instead of four 4-byte ones.
    device float4* dst = reinterpret_cast<device float4*>(out);
    dst[i] = load_float4(inp, i);
}
````
]] <lst:copy>]

*The body (lines 26–32).* The body names `inp`, `out`, and `n_vec` without declaring them: they are
parameters of the signature MLX generates. It also uses `thread_position_in_grid`, this thread's
coordinates in the grid; MLX adds that built-in to the signature because the body mentions it. Because
the grid is one-dimensional, `.x` is the thread's global index $i$.

Line 27 is a *bounds check*. The Python wrapper rounds the grid up to a multiple of the threadgroup size
(256), so there can be up to 255 threads with no element to copy. For example, with `n_vec = 1000` the grid
has 1024 threads and threads 1000 to 1023 must do nothing. Without the check they would write past the end
of `out`.

Lines 30–31 do the copy. MLX gives the kernel `float` pointers, one 4-byte number per element. The kernel
reinterprets them as pointers to `float4`, Metal's vector of four floats, so that thread $i$ moves floats
$4i$ to $4i + 3$ in one 16-byte load and one 16-byte store. Consecutive threads touch consecutive 16-byte
chunks, so the 32 threads of a SIMD-group cover one contiguous $32 times 16 = 512$-byte span: a perfectly
coalesced access. (The `float4` reinterpretation assumes that each array starts on a 16-byte boundary.
That is an assumption of the kernel, not something it checks; `tests/test_probes.py` compares the copy
with its input exactly for several sizes.)

*The header (lines 18–23)* exists because of a bug (Bug 5 in @sec:bugs). In MLX 0.32.4, an input with fewer than 8
elements is passed in Metal's `constant` address space instead of `device`. A Metal pointer type includes
its address space, and a `const constant float*` cannot be cast to a `const device float4*`, so the kernel
failed to compile, but only for tiny inputs. The fix is two overloads of `load_float4`, one per address
space; the compiler picks the right one from the pointer type. The `constant` version builds the `float4`
from four scalar loads, which is fine for an array that small. The tests in `tests/test_probes.py` include
a 4-element copy precisely to exercise this path.

== `read_sum.metal`: a grid-stride loop and `simd_sum`

Copy moves 2 bytes of traffic per byte of data. Decode attention mostly *reads*, so we also want a probe
that reads its whole input and writes almost nothing. The obvious "one thread per float4" layout would need one
output per thread. Instead, a fixed number $N_t$ of threads walk the array. (The code calls this thread count
`T`; in the text we write $N_t$, as in Section 0.5, to avoid a clash with the running time $T$ of @eq:tmin.)

#block(breakable: false)[#code-listing("src/metal_attention/kernels/read_sum.metal", lines: "31–41")[#numbered(31)[
````cpp
// @@body
uint g = thread_position_in_grid.x;
uint T = threads_per_grid.x;
float4 acc = float4(0.0f);
for (uint i = g; i < uint(n_vec); i += T) {
    acc += load_float4(inp, i);
}
float s = simd_sum(acc.x + acc.y + acc.z + acc.w);
if (thread_index_in_simdgroup == 0) {
    out[g / 32] = s;
}
````
]] <lst:readsum>]

(The header, lines 19–29, is identical to the one in @lst:copy.) `threads_per_grid.x` is the total number
of threads $N_t$, another built-in that MLX supplies when the body uses it. The loop on lines 35–37 is a
*grid-stride loop*: thread $g$ handles float4 indices $g, g + N_t, g + 2N_t, dots$ while they are below
`n_vec`. @fig:gridstride traces a toy case.

#figure(
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let cols = (rgb("#2a78d6"), rgb("#1a7f55"), rgb("#c4561f"), rgb("#8a5cc2"))
    let w = 1.05
    for i in range(12) {
      let g = calc.rem(i, 4)
      let x = i * w
      if i < 10 {
        rect((x, 0), (x + 0.95, 0.8), fill: cols.at(g).lighten(70%), stroke: 0.8pt + cols.at(g))
        content((x + 0.475, 0.4), text(size: 8.5pt)[#i])
        content((x + 0.475, -0.3), text(size: 7.5pt, fill: cols.at(g))[$g = #g$])
      } else {
        rect((x, 0), (x + 0.95, 0.8), stroke: (paint: gray, thickness: 0.6pt, dash: "dashed"))
        content((x + 0.475, 0.4), text(size: 8pt, fill: gray)[#i])
      }
    }
    for s in range(3) {
      let x0 = s * 4 * w
      let x1 = x0 + 4 * w - 0.1
      line((x0, 1.0), (x0, 1.15), (x1, 1.15), (x1, 1.0), stroke: 0.6pt)
      let lab = if s == 0 { [step 0: $i = g$] } else if s == 1 { [step 1: $i = g + N_t$] } else { [step 2: $i = g + 2N_t$] }
      content(((x0 + x1) / 2, 1.45), text(size: 8pt, lab))
    }
    content((11 * w, -0.75), text(size: 7.5pt, fill: gray)[past `n_vec`: loop exits])
  }),
  caption: [The grid-stride loop of @lst:readsum with a toy grid of $N_t = 4$ threads and `n_vec` $= 10$
    float4s. Thread $g$ reads indices $g, g+4, g+8$ while they are below 10, so threads 0 and 1 do three
    loads and threads 2 and 3 do two. At every step the threads read *consecutive* float4s, which is what
    keeps the access coalesced. In the real kernel $N_t$ is up to $2^20$ and a SIMD-group of 32 threads reads a
    contiguous 512-byte span at every step.],
) <fig:gridstride>

Each thread adds its float4s into a private accumulator `acc`, held in registers. The sum matters only as
a guard: if the loaded values were never used, the compiler would be entitled to delete the loads, and
we would be timing an empty loop. Line 38 first adds the four components of `acc`, then calls `simd_sum`, which
adds that value across all 32 threads of the SIMD-group and gives every thread the total. It is one of
Metal's *SIMD-group functions*, which exchange values among the threads of a SIMD-group directly,
without going through memory. Finally only lane 0 (`thread_index_in_simdgroup == 0`) writes, to `out[g / 32]`:
one float per SIMD-group. Since threadgroups hold 256 threads (a multiple of 32) and the grid is 1-D,
threads $32m$ to $32m + 31$ form one SIMD-group, so $g\/32$ (integer division) is a unique slot for each
one. Threads with no work skip the loop but still reach `simd_sum`, contributing `acc` $= 0$, so every lane
of the SIMD-group supplies a well-defined value to the reduction.

How negligible are the writes? Take the 256 MiB headline: `n_vec` $= 2^28 \/ 16 = #[16,777,216]$ float4s
and $N_t = 2^20$ threads, so each thread does 16 loads. A SIMD-group reads $32 times 16 times 16 = 8192$
bytes and writes 4: a write-to-read ratio of 1 to 2048. So we count read traffic only: $Q$ is the size of the
input in bytes.

== `fma_peak.metal`: almost pure arithmetic

#block(breakable: false)[#code-listing("src/metal_attention/kernels/fma_peak.metal", lines: "17–35")[#numbered(17)[
````cpp
// @@body
// T is a template parameter (float or half); vec<T, 4> is Metal's generic
// 4-wide vector, i.e. float4 or half4.
using T4 = vec<T, 4>;
uint g = thread_position_in_grid.x;
T x = seed[g];
// Multiplier slightly below 1 and a small addend keep values bounded (no inf).
T4 b = T4(T(0.999));
T4 c = T4(T(0.001));
T4 a0 = T4(x), a1 = a0 + T(1), a2 = a0 + T(2), a3 = a0 + T(3);
T4 a4 = a0 + T(4), a5 = a0 + T(5), a6 = a0 + T(6), a7 = a0 + T(7);
for (int k = 0; k < iters; ++k) {
    a0 = fma(a0, b, c); a1 = fma(a1, b, c);
    a2 = fma(a2, b, c); a3 = fma(a3, b, c);
    a4 = fma(a4, b, c); a5 = fma(a5, b, c);
    a6 = fma(a6, b, c); a7 = fma(a7, b, c);
}
T4 s = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
out[g] = s.x + s.y + s.z + s.w;
````
]] <lst:fma>]

This file has a `// @@body` marker but no header marker, so the loader returns a header that is just a
newline (effectively empty) and drops the comments above the body marker. `T` is a *template parameter*: the Python wrapper tells MLX to substitute `float` or `half`, so one
source file yields an fp32 and an fp16 kernel. Line 20 derives the vector type `T4` inside Metal, because
MLX 0.32.4 accepts only dtypes, integers, and booleans as template arguments (Bug 1 in @sec:bugs). Each thread loads one
seed value (so the compiler cannot precompute the answer), then runs 8 independent chains $a_j <- a_j b + c$.
The chains are independent so that the GPU never has to wait for the result of one FMA before starting the
next. Finally the 32 accumulator components (8 chains $times$ 4 vector components) are added and one value
is written, which keeps all the work *live*:
the compiler cannot remove computation whose result is stored.

Count the work for the largest configuration, $2^20$ threads and 1024 iterations: each iteration is
8 chains $times$ 4 components $times$ 2 FLOPs $= 64$ FLOPs per thread, so

$ W = 2^20 times 1024 times 64 = #[68,719,476,736] "FLOPs", $

exactly the `flops` field in `results/compute.json`. The measured median is 46.99 ms, so
$P = 68.72 times 10^9 \/ 0.04699 approx 1.46 times 10^12$ FLOP/s. The traffic is one 4-byte seed read and one
4-byte result written per thread, $Q = 2^20 times 8 = #[8,388,608]$ bytes, so $I = W\/Q = 8192$ FLOP/byte: more
than 200 times the ridge point. Memory cannot be the limit here. That the probe still reaches only about half
of the fp32 matmul rate is the open problem mentioned earlier.

== `probes.py`: launching kernels from Python

#code-listing("src/metal_attention/ops/probes.py", lines: "16–45")[#numbered(16)[
````python
def _kernel(name: str, inputs: list[str], outputs: list[str]):
    header, body = load_kernel_source(name)
    return mx.fast.metal_kernel(
        name=name, input_names=inputs, output_names=outputs, source=body, header=header
    )


_copy = _kernel("copy", ["inp", "n_vec"], ["out"])
_read_sum = _kernel("read_sum", ["inp", "n_vec"], ["out"])
_fma = _kernel("fma_peak", ["seed", "iters"], ["out"])

THREADGROUP = 256


def _ceil_to(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def copy(x: mx.array) -> mx.array:
    """Copy a float32 array whose size is a multiple of 4, 16 bytes per thread."""
    assert x.dtype == mx.float32 and x.size % 4 == 0
    n_vec = x.size // 4
    (out,) = _copy(
        inputs=[x, n_vec],
        grid=(_ceil_to(n_vec, THREADGROUP), 1, 1),
        threadgroup=(THREADGROUP, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return out
````
]] <lst:probes-copy>

`_kernel` (lines 16–20) loads a `.metal` file and builds an MLX kernel object. The names in `input_names`
and `output_names` become the parameter names in the generated signature, which is why the Metal body can
refer to `inp`, `n_vec`, and `out`. The kernels are built once, at import time (lines 23–25); MLX compiles
each one when it is first called (once per combination of input types, template arguments and address spaces,
as described under warmup).

Calling the kernel object (lines 38–44) takes:

- `inputs`: arrays and scalars, in the order of `input_names`. The Python integer `n_vec` becomes a scalar
  argument to the kernel.
- `grid`: the *total number of threads* in each dimension, *not* the number of threadgroups. (This is a
  frequent source of confusion, because other GPU APIs count the grid in blocks.) Here it is `n_vec`
  rounded up to a multiple of 256 by `_ceil_to`, whose arithmetic is the classic
  $ceil(x\/m) dot m = floor((x + m - 1)\/m) dot m$. For a 1 MiB input, `n_vec` $= 2^20 \/ 16 = #[65,536]$, already a
  multiple of 256, so the grid is 65,536 threads in $#[65,536]\/ 256 = 256$ threadgroups.
- `threadgroup`: threads per threadgroup, here 256 (8 SIMD-groups).
- `output_shapes` and `output_dtypes`: MLX allocates the outputs itself; the kernel only fills them.

The call returns a list of outputs, which line 38 unpacks into its single element.

#code-listing("src/metal_attention/ops/probes.py", lines: "48–89")[#numbered(48)[
````python
def read_sum(x: mx.array, n_threads: int = 1024 * 1024) -> mx.array:
    """Return one partial sum per SIMD-group; ``read_sum(x).sum() == x.sum()``.

    ``n_threads`` fixes the grid size; each thread loops over
    ``ceil(n_vec / n_threads)`` float4s. 1M threads keeps every GPU core busy
    (results/bandwidth.json thread_sweep: bandwidth saturates around 16K-1M).
    """
    assert x.dtype == mx.float32 and x.size % 4 == 0
    assert n_threads % THREADGROUP == 0
    n_vec = x.size // 4
    # Never launch more threads than there are float4s: for a 1 MiB input a
    # fixed 1M-thread grid leaves ~94% of threads idle, and launching them
    # costs time (bug #6 in PROGRESS.md).
    n_threads = min(n_threads, _ceil_to(n_vec, THREADGROUP))
    (out,) = _read_sum(
        inputs=[x, n_vec],
        grid=(n_threads, 1, 1),
        threadgroup=(THREADGROUP, 1, 1),
        output_shapes=[(n_threads // 32,)],
        output_dtypes=[mx.float32],
    )
    return out


def fma_peak(seed: mx.array, iters: int) -> mx.array:
    """Run 8 independent FMA chains of 4-wide vectors per thread (one thread per seed)."""
    assert seed.size % THREADGROUP == 0
    assert seed.dtype in (mx.float32, mx.float16)
    (out,) = _fma(
        inputs=[seed, iters],
        template=[("T", seed.dtype)],
        grid=(seed.size, 1, 1),
        threadgroup=(THREADGROUP, 1, 1),
        output_shapes=[seed.shape],
        output_dtypes=[seed.dtype],
    )
    return out


def fma_flops(n_threads: int, iters: int) -> int:
    """FLOPs executed by :func:`fma_peak` (an FMA counts as 2)."""
    return n_threads * iters * 8 * 4 * 2
````
]] <lst:probes-rest>

`read_sum` chooses the grid differently: a fixed thread count `n_threads` (default $2^20$), clamped on line
61 so that we never launch more threads than there are float4s. Before that clamp, a 1 MiB input was read
by $2^20$ threads of which only 65,536 had work: $1 - #[65,536]\/#[1,048,576] approx 94%$ of threads idle (Bug 6 in
@sec:bugs; the comment on line 60 uses the same number). The output has one float per SIMD-group, hence
`(n_threads // 32,)` on line 66, and summing it (with MLX's `.sum()`, then `.item()`) gives the sum of the
array; the tests compare that against a float64 NumPy sum.

`fma_peak` passes `template=[("T", seed.dtype)]` (line 78): this is how `T` in @lst:fma is bound to
`float` or `half`. `fma_flops` encodes the FLOP count we derived above; for one thread and one iteration
it returns $8 times 4 times 2 = 64$, and a unit test pins that value.

== `harness.py`: the timing function

#code-listing("bench/harness.py", lines: "59–117")[#numbered(59)[
````python
def percentile(sorted_xs: list[float], q: float) -> float:
    """Linear-interpolated percentile of an already-sorted list, q in [0, 100]."""
    if not sorted_xs:
        raise ValueError("percentile of empty list")
    if len(sorted_xs) == 1:
        return sorted_xs[0]
    pos = (len(sorted_xs) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(sorted_xs) - 1)
    frac = pos - lo
    return sorted_xs[lo] * (1 - frac) + sorted_xs[hi] * frac


def summarize(samples: list[float]) -> Timing:
    xs = sorted(samples)
    return Timing(
        median_s=statistics.median(xs),
        p10_s=percentile(xs, 10),
        p90_s=percentile(xs, 90),
        min_s=xs[0],
        n_samples=len(xs),
    )


def time_fn(
    fn: Callable[[], object],
    *,
    warmup: int = 5,
    iters: int = 50,
    min_time_s: float = 0.0,
    inner: int = 1,
) -> Timing:
    """Time ``fn`` on the GPU. ``fn`` must return an mx.array (or a tree of them).

    Returned times are *per call of fn*: each sample evaluates ``inner``
    independent calls in a single ``mx.eval`` and divides by ``inner``.

    If ``min_time_s`` > 0, keep sampling past ``iters`` until that much total
    time has elapsed (useful for very short kernels to get stable stats).
    """
    def run() -> None:
        if inner == 1:
            mx.eval(fn())
        else:
            mx.eval([fn() for _ in range(inner)])
        mx.synchronize()

    for _ in range(warmup):
        run()

    samples: list[float] = []
    start = time.perf_counter()
    while len(samples) < iters or (time.perf_counter() - start) < min_time_s:
        t0 = time.perf_counter()
        run()
        samples.append((time.perf_counter() - t0) / inner)
        if len(samples) >= 10 * max(iters, 1):  # hard stop
            break
    return summarize(samples)
````
]] <lst:harness>

`percentile` (lines 59–69) is the linear interpolation we did by hand earlier: `pos` is the fractional
position, `lo` and `hi` the neighboring indices, `frac` the weight. `summarize` (lines 72–80) sorts once
and fills the `Timing` record with median, p10, p90, minimum, and sample count.

`time_fn` (lines 83–117) puts the rules of the previous section into code:

- `run` (lines 99–104) is one sample: build the work by calling `fn` (lazy), force it with `mx.eval`, wait
  with `mx.synchronize`. With `inner = k > 1`, it builds $k$ *independent* calls and evaluates them in a
  single `mx.eval`, which is the batched mode of @tab:overhead. Note that all $k$ outputs exist at once:
  that list is where the memory blow-up of Bug 3 came from.
- Lines 106–107 are the warmup calls, whose times are discarded.
- Lines 110–116 collect samples. Each sample is divided by `inner`, so every returned time is *per call
  of `fn`*, whichever mode was used. The loop runs at least `iters` times, continues until `min_time_s`
  seconds have passed if that is set, and stops hard at ten times `iters`.
- Line 117 returns robust statistics, never a mean.

One subtlety. The harness's docstring says that "even `mx.eval` submits work to a command queue", which
suggests `mx.eval` might return before the GPU is done. That is imprecise. MLX documents `mx.eval` as
evaluating its arguments and provides a separate function, `mx.async_eval`, for asynchronous evaluation:
`mx.eval` waits until its outputs have been computed. The harness also calls `mx.synchronize()` as a guard; it
costs little and also covers work queued on the stream that is not among the evaluated outputs.

#check[
  A colleague times `probes.read_sum(x)` on a 64 MiB array with `time_fn(..., inner=1)` and reports the
  bandwidth as `64 * 2**20 / t.median_s / 1e9`. List two ways this number can mislead, and how you would
  fix each. #text(size: 9pt, fill: ink-2)[_Answer:_ (1) `inner=1` includes the 0.2–0.25 ms fixed cost of
  each `mx.eval`, while 64 MiB at 83.6 GB/s takes only about 0.8 ms, so the number understates the bandwidth by
  roughly a fifth. Our sweep shows exactly this: 63.8 GB/s single-dispatch versus 86.3 GB/s batched at 64 MiB.
  Use `inner=16`. (2) One run can land in a dip (the sustained test dipped to 57.5 GB/s); report the median of
  several rounds, separated by cool-downs. (The traffic formula is right for `read_sum`, which only reads; a
  copy would need $2 times 64$ MiB.)]
]
