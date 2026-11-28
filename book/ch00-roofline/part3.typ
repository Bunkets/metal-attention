// Chapter 0, part 3: Results, Bugs and lessons, Summary, Exercises, Glossary,
// Further reading, Appendix (solutions).
// Every number below comes from results/bandwidth.json or results/compute.json
// (as committed in c8df901) or is arithmetic shown in the text. Exception: the subsection
// "A second run, two days later" (sec:rerun), Bug 24 and Exercise 11 also use the later re-run files
// results/rerun-2026-11-27-ac/*.json (comparison.json written by bench/compare_rerun.py), and the
// hot/cold 4 KiB copy figure from results/gpu_clock.json.
#import "../template.typ": *

// A compact "bug report" block: symptom -> diagnosis -> fix -> lesson.
#let bug(title, symptom, diagnosis, fix, lesson) = block(
  width: 100%,
  breakable: true,
  above: 1.1em,
  below: 0.9em,
  [
    #set par(justify: false)
    #block(sticky: true, below: 1.05em, text(font: sans-font, weight: "bold", size: 9.5pt)[#title])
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

= Results <sec:results>

Everything we have built so far exists to produce two files, `results/bandwidth.json` and
`results/compute.json`, written by `bench/bandwidth.py` and `bench/compute.py`. This section reads them.
Every number quoted here is copied from those files or computed from them in front of you, and every figure was
drawn from them by `bench/plot_roofline.py`. The exception is the last subsection, @sec:rerun, which compares
these files with a re-run added later (`results/rerun-2026-11-27-ac/`, plotted by `bench/compare_rerun.py`). Both files record the conditions they were measured under: Apple M2
(GPU family string `applegpu_g14g`), 8 GB of memory, MacBook Air `Mac14,15`, macOS 15.6, MLX 0.32.4, on *AC power*
at 80% battery with Low Power Mode off. (Their metadata names the source tree as `0f98a7b-dirty`, the parent
commit plus the uncommitted changes that were then committed, with the JSON itself, as `c8df901`.)

@tab:headline collects the numbers that later chapters will lean on. Read it once now; we will
explain each line in the subsections that follow.

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, right, left),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
    inset: (x: 6pt, y: 4pt),
    table.header([*Quantity*], [*Value*], [*How it was measured*]),
    [Read bandwidth $beta$ (our `read_sum`)], [83.6 GB/s], [median of 5 rounds; range 82.6–87.6],
    [Copy bandwidth (our `copy`)], [84.9 GB/s], [median of 5 rounds; range 78.3–87.8],
    [Read bandwidth, `mx.sum`], [87.4 GB/s], [median of 5 rounds; range 84.7–89.1],
    [Apple's published bandwidth], [100 GB/s], [spec sheet, *not* measured],
    [Fixed cost of one `mx.eval`], [254 µs], [tiny kernel, 1 call per eval; p10–p90 234–285 µs],
    [Lowest sample in 60 s of sustained reads], [57.5 GB/s], [379 samples; median 83.6 GB/s],
    [`mx.matmul` best, fp32], [2.80 TFLOP/s], [$n = 2048$],
    [`mx.matmul` best, fp16], [3.16 TFLOP/s], [$n = 1024$],
    [`mx.matmul` best, bf16], [2.72 TFLOP/s], [$n = 2048$],
    [FMA probe, fp32 / fp16], [1.46 / 2.71 TFLOP/s], [our `fma_peak`, 1M threads, 1024 iterations],
  ),
  caption: [The headline measurements of Chapter 0. Bandwidth headlines are the median over 5 interleaved
    rounds (with a cool-down between rounds) of each round's batched median, on a 256 MiB array.],
) <tab:headline>

== Reading a bandwidth number

A bandwidth number is always *bytes moved divided by time*. The benchmark knows how many bytes a kernel must
move, and the harness measures a median time per call. Two conventions matter:

- *Copy counts twice.* A copy of $N$ bytes reads $N$ bytes and writes $N$ bytes, so the benchmark charges it
  $2N$ bytes of traffic. A read (`read_sum`) is charged $N$; its writes (one float per SIMD-group) are
  negligible.
- *Sizes are binary, bandwidths are decimal.* Array sizes are given in MiB ($2^20$ bytes) because that is how
  memory is allocated; bandwidths are in GB/s with $1 "GB" = 10^9$ bytes, the usual convention for bandwidth
figures. One
  256 MiB array is $256 times 2^20 = #[268,435,456]$ bytes, i.e. $0.268$ GB.

*Worked example.* In the headline, reading a 256 MiB array ran at 83.6 GB/s. The time per read is therefore
$ t = (#[268,435,456] "B") / (83.6 times 10^9 "B/s") approx 3.21 "ms". $
Running the same arithmetic backwards is how you predict the *best possible* time of any memory-bound kernel:
count its bytes, divide by $beta$. We will do exactly this for attention kernels in later chapters.

== Bandwidth versus data size

@fig:bandwidth_vs_size is the most information-dense plot in the chapter. Each panel sweeps the array size from
1 MiB up to 1 GiB (read) or 512 MiB (copy), for our Metal kernel (blue) and MLX's built-in equivalent (orange:
`mx.sum` for read, `x * 1.0` for copy), in two timing modes: *single dispatch* (dashed: one kernel per `mx.eval`,
so every sample pays the full fixed cost) and *batched* (solid: 16 independent calls per `mx.eval`, fewer for
large copies, and the time divided by the number of calls).

#figure(
  image("../../results/plots/bandwidth_vs_size.svg", width: 100%),
  caption: [Effective bandwidth versus data size for reads (left) and copies (right). Dashed: single dispatch
    (includes the fixed cost of an `mx.eval`). Solid: batched throughput. Dotted: Apple's 100 GB/s spec.],
) <fig:bandwidth_vs_size>

Three things stand out.

*1. Single dispatch is crippled at small sizes.* The dashed curves start at 5.1 GB/s (read, 1 MiB) and 10.1 GB/s
(copy, 1 MiB) and need hundreds of MiB to approach the batched curves. The reason is the fixed cost we will
meet in @fig:dispatch_overhead. A simple model captures it: if each call costs a fixed $t_0$ plus the time
to move $B$ bytes at the true bandwidth $beta$, then
$ t_"single"(B) approx t_0 + B / beta, quad quad "efficiency" = (B \/ beta) / (t_0 + B \/ beta). $ <eq:single-model>
Section 0.8 checked this on the 1 MiB copy (about 25 µs of data movement in a 207.7 µs sample) and concluded
that $t_0$ is a range, roughly 0.2–0.25 ms; for the sweep we use $t_0 approx 0.2$ ms (Exercises 5 and 8).

*2. Batched mode reaches the plateau early — sometimes suspiciously early.* With the fixed cost amortized, every
batched measurement from 4 MiB upward lies between 70 and 96 GB/s. But look at the 4 MiB copy: 92.6 GB/s for our kernel
and 95.4 GB/s for MLX's, *higher* than any large-size measurement and within a few percent of the spec. Batched
mode runs the same kernel on the same small input 16 times in a row, so later repetitions may find some of their
data in on-chip caches instead of DRAM. That is a hypothesis, not a measurement, and the excess is only about 5%
above the best headline copy round (87.8 GB/s), not far beyond the round-to-round spread. It is still the reason
the headline is measured at 256 MiB, which we expect no cache on the chip to hold: small-size batched numbers are
at best an *optimistic* bound, not a DRAM measurement.

The 1 MiB batched read shows the opposite effect. It reached only 42.5 GB/s. Convert to time: $2^20 \/ 42.5
times 10^9 approx 24.7$ µs per call. The 2 MiB batched read took 25.6 µs per call — almost the same time for
twice the data. At 1 MiB we are not measuring bandwidth; we are hitting a per-call floor of roughly 25 µs, and
only from 2 MiB upward does data movement take longer than the floor.

*3. At large sizes the curves come together, but noise takes over.* A 512 MiB read takes about 6.4 ms, so a
0.2 ms fixed cost should cost a single dispatch only about 3%; yet the measured single and batched reads differ
by more (75.1 versus 84.1 GB/s). At 512 MiB the copy rows are no help here: the memory cap of Bug 3 forces
$k = 1$, so *both* copy rows are single dispatches, and their difference (86.3 versus 87.8 GB/s) is a direct
measure of within-session noise. Our kernels and MLX's built-ins land within that noise of each other. Two more
details keep us honest: the copy curves zig-zag (75.5 GB/s at 8 MiB, 89.7 at 16 MiB, 76.8 at 32 MiB), a swing
comparable to the spread of the five headline copy rounds (78.3 to 87.8 GB/s), so we do not read it as a real
effect of size; and `mx.sum` beat our `read_sum` in the headline (87.4 versus 83.6 GB/s, about 4.5% faster). So our read kernel is a good but not perfect probe, and the "true" achievable read
bandwidth is at least 87.4 GB/s. We keep 83.6 GB/s as $beta$ because it is the kernel whose code we can show;
the difference is within the spread of @tab:headline.

#key-idea[
  A bandwidth or FLOP/s number is meaningless without its *timing mode*. "Single dispatch" answers "how long does
  one isolated call take, including the fixed cost?" "Batched" answers "how fast does the kernel run when the GPU
  queue is kept full?" Both are legitimate; mixing them up produces errors of nearly 10× (5.1 versus 42.5 GB/s,
  a factor of 8.3, for the same 1 MiB read).
]

== Dispatch overhead

@fig:dispatch_overhead plots the dispatch-overhead experiment whose numbers appeared in @tab:overhead; here
we interpret it. The kernel is our `copy` on a 4 KiB array — 8 KiB of traffic,
which at 83.6 GB/s would take $8192 \/ (83.6 times 10^9) approx 0.1$ µs. Anything we measure is overhead.

#figure(
  image("../../results/plots/dispatch_overhead.svg", width: 72%),
  caption: [Time per call of a tiny (4 KiB) copy kernel, as a function of how many independent calls are
    placed in one `mx.eval`. Both axes are logarithmic.],
) <fig:dispatch_overhead>

The single-call median of @tab:overhead, 253.7 µs, is the price of a full round trip: Python asks MLX to
evaluate, MLX encodes a Metal command buffer, the GPU runs it, and the CPU waits until the GPU reports
completion. With $k$ calls per eval the round trip is shared, and the per-call time falls roughly as $1\/k$ up
to $k = 16$ (at $k = 4$ and $k = 8$ even somewhat faster than $1\/k$, which a simple fixed-plus-per-call model
cannot explain), then flattens at about 8 µs. Batching 64 calls made each call $253.7 \/ 7.97 approx 32$ times
cheaper, but not 64 times: each call still carries a few microseconds of its own cost that no amount of
batching removes (Exercise 4 fits both parts).

Why should an attention programmer care? Because a decoding step in a language model is a long sequence of small
kernels. If each were launched in its own round trip, a 0.25 ms tax per kernel would swamp the work. In a
real model, MLX evaluates a whole graph of operations in one `mx.eval`, so many kernels share one round trip;
that is the regime batched mode imitates.

#pitfall[
  Never time a small kernel with one call per `mx.eval` and report it as bandwidth. A 1 MiB copy timed that way
  "runs" at 10.1 GB/s — an eighth of the true figure — and the number describes the round trip, not the memory
  system.
]

== Parallelism: how many threads does it take?

Little's law (@eq:little) says that to keep DRAM busy you need many bytes in flight, hence many threads.
@fig:thread_sweep plots the experiment first met in Section 0.6. `read_sum` on a 256 MiB array is run with
grids of $N_t = 256$ to 1,048,576 threads; each thread walks the array with a grid-stride loop, so the total work
is identical and only the parallelism changes. The threadgroup size is always 256, so the grid holds
$N_t \/ 256$ threadgroups.

#figure(
  image("../../results/plots/thread_sweep.svg", width: 72%),
  caption: [Read bandwidth on a 256 MiB array versus the number of threads in the grid (batched mode).],
) <fig:thread_sweep>

#figure(
  table(
    columns: 3,
    align: (right, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
    inset: (x: 8pt, y: 3pt),
    table.header([*Threads*], [*Threadgroups*], [*GB/s*]),
    [256], [1], [14.4],
    [1,024], [4], [31.8],
    [4,096], [16], [45.2],
    [16,384], [64], [87.3],
    [65,536], [256], [82.3],
    [262,144], [1,024], [84.0],
    [1,048,576], [4,096], [87.7],
  ),
  caption: [The data behind @fig:thread_sweep.],
) <tab:thread-sweep>

With 256 threads — a single threadgroup, and all threads of a threadgroup run on the same GPU core — the read
crawls at 14.4 GB/s, one sixth of the plateau. Bandwidth climbs with the thread count and saturates somewhere
between 4,096 and 16,384 threads; from 16,384 on, all four measurements lie between 82.3 and 87.7 GB/s, a spread
about as large as that of the five headline read rounds (82.6 to 87.6 GB/s). A memory-bound kernel on this GPU therefore needs *at least* on the order of ten thousand threads
in flight; the grid of 1M threads that `read_sum` uses by default is comfortably past the knee.

Can Little's law turn the low end of this curve into a memory latency? Exercise 7 shows why not. The honest
conclusion is the qualitative one — bandwidth needs parallelism, and here it needs about $10^4$ threads — not a
latency figure; we have not measured DRAM latency in this chapter.

== Sustained load on a fanless laptop

Our machine is a fanless MacBook Air: it has no fan, so under long heavy load it can only shed heat passively,
and a chip that gets too hot slows itself down (*thermal throttling*). If that happened during our benchmarks,
every number above would depend on how long the machine had been running. @fig:sustained_read checks: the
benchmark read the 256 MiB array back to back for 60 seconds, logging one bandwidth sample (the median of 3
batched evaluations of 16 reads each) roughly every 0.16 s — 379 samples in all.

#figure(
  image("../../results/plots/sustained_read.svg", width: 72%),
  caption: [Read bandwidth over 60 s of continuous 256 MiB reads.],
) <fig:sustained_read>

The median sample is 83.6 GB/s — identical to the headline — and the extremes are 57.5 and 90.0 GB/s. The dips
are short: 41 of 379 samples (11%) fall below 75 GB/s, and each dip recovers within a few seconds. Crucially
there is *no downward trend*. Splitting the run into 10-second windows, the window medians are 85.9, 82.9, 81.4,
82.0, 82.3 and 86.6 GB/s: the last window is as fast as the first. Within a minute, at this memory-bound load,
read bandwidth showed no thermal decline. A compute-bound load could behave differently (a GPU running below its
compute roof can lose clock speed without losing bandwidth); we did not test one for this long. (We do not know what causes the dips; other processes on the laptop are a plausible suspect, but we
have not tested that, so we do not claim it.)

The lesson for measurement is direct. A single sample can land in a dip, and a dip can cost a third of the
bandwidth. That is why the headline is a median over five rounds separated by cool-downs, and why every row in
the JSON carries p10 and p90 next to the median.

== Compute throughput: matmul and the FMA probe

Memory is half of the roofline; arithmetic is the other half. @fig:matmul_throughput shows MLX's matrix
multiply, `mx.matmul`, on square $n times n$ matrices, which performs $2n^3$ floating-point operations
($n^3$ multiply–adds), in three precisions. Besides fp32 and fp16 there is *bfloat16* (bf16), another 16-bit
format: it keeps fp32's 8 exponent bits but has only 7 mantissa bits (fp16 has 5 and 10), so it has fp32's
range with less precision. Machine-learning frameworks use it widely.

#figure(
  image("../../results/plots/matmul_throughput.svg", width: 72%),
  caption: [`mx.matmul` throughput for $n times n$ by $n times n$ products in three precisions.],
) <fig:matmul_throughput>

#figure(
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
    inset: (x: 7pt, y: 3pt),
    table.header([*dtype*], [$n = 256$], [$512$], [$1024$], [$2048$], [$4096$]),
    [float32], [0.34], [1.42], [2.56], [*2.80*], [2.49],
    [float16], [0.35], [1.24], [*3.16*], [3.05], [3.16],
    [bfloat16], [0.34], [1.33], [2.65], [*2.72*], [2.69],
  ),
  caption: [`mx.matmul` throughput in TFLOP/s (median). Bold: the best value per precision, used as the
    compute roof.],
) <tab:matmul>

Throughput rises steeply with $n$ and plateaus from $n = 1024$ on. The plateau is our compute roof $pi$:
2.80 TFLOP/s in fp32 and 3.16 TFLOP/s in fp16, a ratio of $3.16 \/ 2.80 approx 1.13$. (fp32 dips to 2.49 TFLOP/s
at $n = 4096$. We measured the matmul sweep only once, not in repeated rounds, so we cannot tell whether that dip
is repeatable; we did not investigate it.)

The small sizes are instructive. At $n = 256$ in fp32, Section 0.7 found 0.34 TFLOP/s, 12% of the roof, even
though the roofline model says this matmul *should* be compute-bound. Why is it so slow? Because the roofline is an *upper bound* built from only two
limits, DRAM bandwidth and peak arithmetic. It ignores fixed per-call costs (even batched, a tiny kernel pays
around 10–15 µs per call in @fig:dispatch_overhead), and it assumes the work is big enough to keep every core
busy. A small matmul violates both assumptions. Being below the roof never contradicts the model; it tells you
that some limit the model leaves out is binding.

*The FMA probe and an open question.* Our own compute probe, `fma_peak`, runs eight independent chains of
4-wide fused multiply–adds per thread and touches almost no memory. It reached 2.71 TFLOP/s in fp16 (86% of the
fp16 matmul) but only *1.46 TFLOP/s in fp32* — about half of what `mx.matmul` achieves in fp32 on the same
machine. Running longer does not help: 64, 256 and 1024 iterations gave 1.34, 1.45 and 1.46 TFLOP/s, so the gap
is not launch overhead. While developing the probe we also tried and rejected, one at a time, scalar instead
of vector types, between 2 and 32 independent chains, `fast` instead of `safe` math mode, `fma()` versus
`a * b + c`, and threadgroup sizes from 32 to 1024 (`PROGRESS.md`, open problems); none moved the fp32 number.
We do not know why. Rather than guess, we record it as an open problem and use the *matmul* as the compute roof.
That choice is conservative in the right direction: a measured throughput is a lower bound on what the hardware
can do, and the faster of two honest measurements is the tighter one.

#block(breakable: false)[#check[
  How many FLOPs does the shortest fp16 run of the FMA probe ($2^20$ threads, 64 iterations) perform, and what
  TFLOP/s does its median of 1.717 ms imply? How does that compare with the 1024-iteration run?
  _Answer:_ $2^20 times 64 times 8 "chains" times 4 "components" times 2 = 2^32 approx 4.29 times 10^9$ FLOPs
  (the `flops` field in `compute.json`), so $4.29 times 10^9 \/ (1.717 times 10^(-3)) approx 2.50$ TFLOP/s,
  about 8% below the 2.71 TFLOP/s of the 1024-iteration run: a 1.7 ms kernel still feels its fixed costs.
]]

== The measured roofline

We can now draw the picture this chapter has been building toward. @fig:roofline plots attainable performance
$P(I) = min(pi, beta I)$ for $beta = 83.6$ GB/s and three compute roofs.

#figure(
  image("../../results/plots/roofline.svg", width: 88%),
  caption: [The measured roofline of our M2. Memory roof: 83.6 GB/s. Compute roofs: best `mx.matmul` (solid)
    and the fp32 FMA probe (dashed). Markers: measured `mx.matmul` runs, placed at their compulsory
    arithmetic intensity. The plot's labels round to whole numbers (84 GB/s; ridges 33, 38 and 17 FLOP/B); the
    text gives one decimal.],
) <fig:roofline>

Section 0.7 computed the matmul ridge points, $I^*_"fp32" approx 33.5$ and $I^*_"fp16" approx 37.8$ FLOP/B.
The dashed FMA-probe roof has its own, lower ridge:
$ I^*_"FMA" = (1462 "GFLOP/s") / (83.6 "GB/s") approx 17.5 "FLOP/B". $

The matmul markers sit at their *compulsory* intensity: they must at least read $A$ and $B$ and write $C$, i.e.
$3n^2$ elements of $s$ bytes each, so $I = 2n^3 \/ (3 n^2 s) = 2n \/ (3s)$, which is $n \/ 6$ for fp32
($s = 4$) and $n \/ 3$ for fp16 ($s = 2$). Take fp32 at $n = 1024$: $I = 1024 \/ 6 approx 171$ FLOP/B, far right
of the ridge. The roof there is $min(2.80, 0.0836 times 171) = min(2.80, 14.3) = 2.80$ TFLOP/s, and the
measured 2.56 TFLOP/s is 92% of it. Large matmuls are compute-bound, as every matmul marker sits right of the
ridge confirms.

Now the reason we built all this. Earlier in this chapter we estimated that decode attention in fp16 has an arithmetic intensity of
roughly 1 FLOP/byte. At $I = 1$ the roofline allows $min(3164, 83.6 times 1) = 83.6$ GFLOP/s, about 2.6% of the
fp16 compute roof. No cleverness in the arithmetic can change that: decode attention sits deep on the sloped
part of the roof, and its speed is set by how close it gets to 83.6 GB/s. *That* is why later chapters will grade
every attention kernel in GB/s against $beta$, not in TFLOP/s.

#key-idea[
  Find your kernel's arithmetic intensity first. Left of the ridge (here, below about 34 FLOP/B), count bytes and
  compare to 83.6 GB/s; right of it, count FLOPs and compare to 2.80 (fp32) or 3.16 (fp16) TFLOP/s. Measuring the
  wrong resource is the most common way to optimize the wrong thing.
]

== How close to the hardware limit?

Apple publishes 100 GB/s of unified-memory bandwidth for the M2. We did not measure that number; it is a spec,
and we treat it as a ceiling no program is promised. Against it:
$ 83.6 / 100 = 83.6% "(our read)", quad 84.9 / 100 = 84.9% "(our copy)", quad 87.4 / 100 = 87.4% "(MLX's sum)". $
We do not know how much of the remaining 13–16% is reachable by any program on this machine, and we will not
pretend to. What we do know is that 83.6 GB/s is reproducible *within a session*: five rounds spread only from
82.6 to 87.6 GB/s, and a minute of continuous load had the same median. Between sessions it is less so: a re-run
of the same benchmarks two days later measured 90.4 GB/s, outside that spread (@sec:rerun). We keep 83.6 GB/s as
the reference all the same, so that every chapter of the book divides by the same number. From now on, "100% of
achievable bandwidth" in this book means 83.6 GB/s, and a later kernel that reaches, say, 75 GB/s will be
reported as $75 \/ 83.6 approx 90%$ of it — a figure to read as uncertain by roughly ±10%, for the reasons
@sec:rerun gives.

== A second run, two days later <sec:rerun>

Everything above comes from the original run of 25 November 2026, the files pinned at commit `c8df901`. This
subsection is different: its data were added *after* the chapter was written. On 27 November we re-ran the
Milestone 0 and 1 benchmarks (`bench.bandwidth` and `bench.compute` from this chapter, `bench.vector_add`,
`bench.reduction` and `bench.softmax` from Chapter 1) with the same kernels on the same machine. The new files
are in `results/rerun-2026-11-27-ac/`; the script `bench/compare_rerun.py` matches every row of the old files
with the same row of the new ones and writes `results/rerun-2026-11-27-ac/comparison.json` and @fig:rerun. The
original files remain the cited results everywhere else in the book.

Two things differed between the runs, and it matters that there are two. First, the *timing protocol*: since
commit `7abc061` (Milestone 2), `time_fn` keeps the GPU busy for 1 s before the warmup and for 10 ms before every
sample, the "hot-GPU" protocol that Chapter 2 introduces because a short kernel on a recently idle GPU can run
much slower. The original run had no heat-up. Second, the *power state*: both runs were on AC power, but in the
re-run the battery was charging (42–48%), while the original files record 80%.

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, right, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
    inset: (x: 6pt, y: 4pt),
    table.header([*Quantity*], [*Original (25 Nov)*], [*Re-run (27 Nov)*], [*Speed ratio*]),
    [Read bandwidth $beta$ (`read_sum`), GB/s], [83.6 (82.6–87.6)], [90.4 (83.4–92.6)], [1.081],
    [Copy bandwidth (`copy`), GB/s], [84.9 (78.3–87.8)], [90.3 (72.9–99.2)], [1.063],
    [Read bandwidth, `mx.sum`, GB/s], [87.4 (84.7–89.1)], [90.4 (85.9–94.2)], [1.035],
    [Fixed cost of one `mx.eval` ($k = 1$), µs], [253.7 (233.6–285.5)], [238.8 (194.0–874.4)], [1.062],
    [Lowest sample of 60 s sustained reads, GB/s], [57.5], [55.3], [0.962],
    [`mx.matmul` best, fp32, TFLOP/s], [2.80 ($n = 2048$)], [2.97 ($n = 2048$)], [1.060],
    [`mx.matmul` best, fp16, TFLOP/s], [3.16 ($n = 1024$)], [3.35 ($n = 2048$)], [1.058],
    [FMA probe, fp32 / fp16, TFLOP/s], [1.46 / 2.71], [1.48 / 2.76], [1.011 / 1.017],
  ),
  caption: [The headline quantities of @tab:headline, original run versus re-run. Parentheses: the range of
    the five headline rounds (bandwidths) or the p10–p90 band of 200 samples (fixed cost). Speed ratio: how
    many times faster the re-run was (above 1: re-run faster; for the fixed cost, original time ÷ re-run
    time). The two sustained minima are not directly comparable: the re-run's 60 s loop took 50 samples, each
    preceded by the 1 s heat-up, versus 379 originally. Source: `results/rerun-2026-11-27-ac/comparison.json` and the re-run `bandwidth.json` and
    `compute.json`.],
) <tab:rerun>

*The roof moved further than the rounds said it could.* The re-run read headline, 90.4 GB/s, is 8.1% above the
original and lies outside the original five-round range of 82.6–87.6 GB/s. The re-run's own rounds
(83.4–92.6) overlap the old ones, so neither run is "wrong"; but two medians of five rounds, taken two days apart,
disagree by more than any reader of @tab:headline would have guessed from its ranges. Copy and `mx.sum` rose too
(6.3% and 3.5%), and so did both compute roofs (about 6%). Even a *ratio* of two kernels measured in the same
session moved: `mx.sum` was 4.5% faster than our `read_sum` originally, and the two tie at 90.4 GB/s in the
re-run.

#figure(
  image("../../results/plots/m01_rerun_variation.svg", width: 100%),
  caption: [Every matched row of the bandwidth sweep and of the three Chapter 1 benchmarks, as a speed ratio
    (original median time ÷ re-run median time; above 1: the re-run was faster) against the bytes the call
    touches. Circles: single dispatch; triangles: batched. Shaded band: ±10%. Drawn by
    `bench/compare_rerun.py` from `results/rerun-2026-11-27-ac/comparison.json`.],
) <fig:rerun>

*Large transfers repeat; small ones do not.* @fig:rerun plots the rows of the bandwidth sweep and of the
Chapter 1 benchmarks; @tab:rerun-groups summarizes, by size, all 374 matched memory rows (those 360 plus the seven
dispatch-overhead rows and the seven thread-count-sweep rows). Rows that touch 64 MiB or more agree well: median ratio 1.02, and
80% of them within ±10%. Rows below 1 MiB do not: their median ratio is 0.90 (the re-run was slower), only 34%
are within ±10%, and 55% were more than 10% slower. The extremes sit at small sizes as well. The slowest row is a
single-dispatch `max` reduction of $n = #[262,144]$ floats (exactly 1 MiB) with the `metal_simd` kernel: 213 µs
originally, 747 µs in the re-run, a ratio of 0.29. The fastest is a batched serial `max` over $n = #[16,384]$
floats, ratio 2.58. Small numbers are latency-bound (most of a small single-dispatch sample is fixed cost,
@fig:dispatch_overhead), and in this comparison the latency-bound numbers are the ones that moved most.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
    inset: (x: 5pt, y: 4pt),
    table.header([*Rows*], [*n*], [*median*], [*p10–p90*], [*within ±10%*], [*> 10% slower*],
      [*> 10% faster*]),
    [all memory rows], [374], [0.98], [0.81–1.12], [63%], [29%], [11%],
    [below 1 MiB], [71], [0.90], [0.78–1.32], [34%], [55%], [17%],
    [64 MiB and above], [103], [1.02], [0.94–1.12], [80%], [5%], [16%],
  ),
  caption: [Speed ratios (original ÷ re-run time) of the matched memory rows, grouped by bytes touched per
    call. "Slower" and "faster" describe the re-run. Within ±10%: speed ratio 0.90–1.10; > 10% slower: re-run
    time more than 1.1× the original (ratio below 0.909); > 10% faster: ratio above 1.10. The first two overlap
    slightly (ratios 0.900–0.909), so a row's three entries can add to more than 100%. Source: the `groups` field
    of `comparison.json`.],
) <tab:rerun-groups>

*The hot-GPU protocol barely changed the fixed cost.* We expected it to. In Chapter 2's hot/cold test
(`results/gpu_clock.json`), a single-dispatch 4 KiB copy took 303.5 µs on a cold GPU and 209.8 µs on a hot one,
so we suspected the original 253.7 µs of this chapter was partly a cold-GPU number and that the re-run would
come out near the hot figure. It did not: the $k = 1$ median fell only to 238.8 µs, its p90 rose from 285.5 to
874.4 µs, and the batched per-call times got *slower* — speed ratios between 0.79 and 0.88 for $k = 4$ to 64
(for example 50.5 → 57.4 µs at $k = 4$ and 8.0 → 9.5 µs at $k = 64$). Across the sub-MiB rows, as we saw, the
re-run was mostly slower (median speed ratio 0.90), not faster. On this evidence, a warm GPU did not make small sizes faster in this session.

Two smaller observations from the compute file. The small matmuls ran much faster in the re-run ($n = 256$:
0.34 → 0.54 TFLOP/s in fp32, 0.35 → 0.77 in fp16), another latency-bound case moving by a large factor. And
the fp32 dip at $n = 4096$ of @tab:matmul, which we could not call repeatable, appeared again (2.49 TFLOP/s originally,
2.32 in the re-run); two runs are still few.

*What we did not test.* Because the two runs differ in protocol *and* in session, the data cannot say which
difference caused which change. Candidates we can name but did not test: the hot-GPU protocol itself; the
battery charging (42–48%) rather than holding at 80%; the thermal state of a fanless chassis at the start of
each run; and background activity of the operating system. Separating them would take repeated runs that vary
one condition at a time. We have not done that, so we do not choose among them.

*What the book does with this.* We keep the original files as the cited results and 83.6 GB/s as $beta$, in
this chapter and in every later one, so that all percent-of-roof figures in the book are divided by the same
number and remain comparable with each other. The re-run is published beside them as a reproducibility check,
not as a replacement. What the data support is this: a large (64 MiB and above), memory-bound measurement
repeated in another session fell within ±10% of its first value in 80% of cases (p10–p90 of the ratio:
0.94–1.12), and the roof itself moved by 8.1%. So read a figure such as "90% of the roof" as "roughly 80–100%",
not as a three-digit fact, and do not treat a few percent between kernels measured on different days as a
finding. A figure above 100% is possible: the re-run roof is $90.4 \/ 83.6 approx 108%$ of the reference. For
numbers below 1 MiB, or anything dominated by fixed cost, the uncertainty is larger still (p10–p90 of
0.78–1.32 between sessions), and two such numbers should only be compared when they were measured in the same
session. Exercise 11 works
through a bound.

#block(breakable: false)[
#key-idea[
  The spread *within* one session can underestimate the spread *between* sessions: here a second session's
  median fell outside the first session's rounds.
  Before you quote a hardware limit to three digits, measure it again on another day; and report where the
  number came from, so a reader can tell which session's roof a percentage is divided by.
]
]

= Bugs and lessons <sec:bugs>

Benchmarks fail quietly: a broken one still prints a number. Here are the seven most instructive problems we hit
while building Milestone 0, taken from the bug log in `PROGRESS.md` and numbered as they are there (the
comment on line 60 of `probes.py` in @lst:probes-rest cites "bug \#6" by the same number). An eighth, Bug 24,
came later, when we re-ran the benchmarks after the chapter was written (@sec:rerun). Each follows the same arc —
symptom, diagnosis, fix, lesson — because that arc *is* the debugging method.

#bug(
  [Bug 1: an invalid template argument],
  [`ValueError: Invalid template argument` when passing `("T4", "half4")` to an MLX `metal_kernel`.],
  [In the installed MLX 0.32.4, template arguments must be a `Dtype`, an `int` or a `bool` (checked against the
    `__call__` signature) — not a string naming a Metal type.],
  [Pass only `("T", dtype)` and derive the vector type inside the kernel: `using T4 = vec<T, 4>;`
    (line 20 of `fma_peak.metal`).],
  [Check the API of the version you have installed, not the one you remember. Derive types inside Metal rather
    than passing type names as strings.],
)

#bug(
  [Bug 2: the "slow small copy"],
  [A 1 MiB copy reported about a tenth of the bandwidth of a large copy (about 9 GB/s in the run that exposed
    it; in the final data, 10.1 GB/s at 1 MiB versus 86.3 GB/s at 512 MiB, single dispatch).],
  [Timing a kernel that touches only 4 KiB gave about the same time per sample as the 1 MiB copy, regardless of
    size. The sample was dominated by the fixed round trip of `mx.eval` plus `mx.synchronize()`, not by data
    movement.],
  [Added the `inner=k` argument to `time_fn`: $k$ independent calls per evaluation, time divided by $k$. This is
    the batched mode of @fig:bandwidth_vs_size and the experiment of @fig:dispatch_overhead.],
  [Small kernels are latency-bound. Always state whether a number is single-dispatch or batched — and remember
    that batched numbers on small inputs can be inflated by caches.],
)

#bug(
  [Bug 3: the benchmark that sent the laptop into swap],
  [Running the bandwidth sweep made the 8 GB machine swap heavily and crawl.],
  [In batched mode MLX keeps all $k$ outputs alive until the evaluation finishes. Sixteen copies of a 512 MiB
    array produce $16 times 512 "MiB" = 8 "GiB"$ of outputs — the entire memory of the machine.],
  [Cap the number of calls so that the live outputs fit a budget (@lst:max-live).],
  [Batching for throughput multiplies the working set. Budget memory *before* running, especially on an 8 GB
    machine where the GPU and CPU share the same pool.],
)

#code-listing("bench/bandwidth.py", lines: "43–47, 83–85")[
#numbered(43)[
```python
# Batched mode keeps every output of the batch alive until the eval finishes,
# so cap the live outputs: k * output_bytes <= MAX_LIVE_OUT (spec: working set
# <= ~1.5 GB). A 512 MiB copy therefore runs with k = 1. (We learned this the
# hard way: 16 x 512 MiB copies = 8 GiB of outputs sent the M2 into swap.)
MAX_LIVE_OUT = 512 * MiB
```]
#v(-2pt)
#text(size: 7pt, fill: ink-2)[#h(2.5em)⋯ lines 48–82 omitted ⋯]
#v(-2pt)
#numbered(83)[
```python
        nbytes = (2 if kind == "copy" else 1) * mib * MiB
        out_bytes = mib * MiB if kind == "copy" else 0
        k = BATCH if out_bytes == 0 else max(1, min(BATCH, MAX_LIVE_OUT // out_bytes))
```]
] <lst:max-live>

#bug(
  [Bug 4: the same benchmark, half the speed],
  [Identical runs disagreed by roughly a factor of two in bandwidth, and a large matmul slowed down sharply late
    in a run.],
  [The machine is a fanless MacBook Air, and it was running on a nearly empty battery. The system power log
    (`pmset -g log`) showed it had even entered sleep during a run.],
  [`require_ac_power()` refuses to start a benchmark on battery or in Low Power Mode; every results file records
    the power source, battery level and Low Power Mode; experiments are separated by cool-downs. The final runs
    were taken on AC power.],
  [A laptop's benchmark numbers are only as good as its power and cooling. Record the conditions with the data,
    and treat a run you cannot reproduce as invalid, not as "noise".],
)

#bug(
  [Bug 5: a compile error only for tiny inputs],
  [The Metal compiler rejected a `reinterpret_cast` from `const constant float *` to `const device float4 *` —
    but only when a test passed a 4-element array.],
  [Printing the generated kernel signatures (`verbose=True`) showed that MLX 0.32.4 binds inputs with fewer than
    8 elements as `const constant T*` and larger ones as `const device T*`. In Metal a pointer's address space is
    part of its type, and casting between address spaces is forbidden.],
  [An overloaded helper `load_float4` with one version per address space (lines 18–23 of `copy.metal`,
    @lst:copy).],
  [Pointers carry an address space. Test tiny shapes: they take different code paths.],
)

#bug(
  [Bug 6: our read kernel lost to `mx.sum` on small inputs],
  [At 1 MiB (batched), `read_sum` was slower than MLX's `mx.sum`.],
  [The grid was fixed at $2^20$ threads. A 1 MiB array holds only $2^20 \/ 16 = #[65,536]$ float4s, so
    $1 - #[65,536]\/#[1,048,576] = 15\/16 approx 94%$ of the threads had no work — yet each still had to be
    launched and retired.],
  [Clamp the thread count to the amount of work: `n_threads = min(n_threads, _ceil_to(n_vec, THREADGROUP))`
    (lines 58–61 of `ops/probes.py`).],
  [Size the grid to the work. Idle threads are not free.],
)

#bug(
  [Bug 7 (a rejected hypothesis): "the slow fp32 FMA probe is caused by safe math"],
  [The fp32 FMA probe sat at 1.46 TFLOP/s, half of fp32 matmul.],
  [Hypothesis: `math_mode="safe"` prevents fast instructions. Test: rerun with `fast`. Result: the same number.],
  [None — the hypothesis was wrong. The gap remains an open problem (see the compute results above).],
  [Test the cheapest hypothesis first, *write down that it failed*, and move on. A recorded negative result
    saves the next person (often you) from repeating it.],
)

#bug(
  [Bug 24 (a hypothesis the re-run did not support): "the small-size numbers were slow because the GPU was cold"],
  [Re-running the Milestone 0/1 benchmarks two days later moved the read headline from 83.6 to 90.4 GB/s,
    outside the original five-round range of 82.6–87.6 GB/s; most rows below 1 MiB came out *slower*.],
  [Hypothesis: the original run had no GPU heat-up, so its small, latency-bound numbers (the fixed cost of
    253.7 µs above all) were partly measured on a cold GPU, and the hot-GPU protocol of Chapter 2 should make
    them faster. Test: re-run with that protocol and compare row by row (`bench/compare_rerun.py`). Result: the
    $k = 1$ fixed cost moved only to 238.8 µs, batched per-call costs got slower (speed ratios 0.79–0.88 for
    $k >= 4$), and sub-MiB rows had a median speed ratio of 0.90. Rows of 64 MiB and more agreed (median 1.02).
    The other differences between the runs — battery charging (42–48%) instead of 80%, thermal state,
    background activity — were not tested, and they changed together with the protocol; so the hypothesis is
    not supported by this re-run, but it is not refuted either (an untested confound could have hidden a
    benefit).],
  [No code change. The original files stay the cited results; the re-run is published beside them in
    `results/rerun-2026-11-27-ac/`, and @sec:rerun explains how to read percent-of-roof figures (±10% or so for
    large transfers, worse for small ones).],
  [The spread within one session underestimates the spread between sessions. Repeat a headline on another day
    before quoting it to three digits, and change one condition at a time if you want to know *why* a number
    moved.],
)

#aside("The pattern behind them")[
  Four of the first seven bugs (2, 4, 6 and 7) produced a *plausible-looking number* rather than a crash. The defence
  is the same each time: predict what the number should be from first principles (bytes ÷ bandwidth, FLOPs ÷
  peak), and treat any disagreement larger than the noise as a bug until explained. Bug 24 adds a caveat to
  "the noise": it must be measured across sessions, not only across the rounds of one run.
]

= Summary <sec:summary>

- A GPU is a throughput machine: thousands of simple threads, grouped into SIMD-groups of 32 and threadgroups,
  hide memory latency by keeping many requests in flight. On our M2, a memory-bound kernel needed roughly
  $10^4$ threads before bandwidth saturated (14.4 GB/s with 256 threads, 87.3 GB/s with 16,384).
- *Measured ceilings of this machine:* read bandwidth $beta = 83.6$ GB/s (copy 84.9, `mx.sum` 87.4), which is
  84–87% of Apple's published 100 GB/s; compute $pi = 2.80$ TFLOP/s fp32 and 3.16 TFLOP/s fp16 from `mx.matmul`.
- The *roofline* $P = min(pi, beta I)$ turns these into one picture. Its ridge point is $I^* approx 33.5$
  FLOP/B in fp32: kernels with lower arithmetic intensity are memory-bound and should be judged in GB/s.
- Decode attention ($I approx 1$ FLOP/B in fp16) is deep in memory-bound territory: at most about 84 GFLOP/s,
  about 2.6% of the fp16 roof. Its speed will be set by how close it gets to 83.6 GB/s.
- *Measuring correctly is half the work.* MLX is lazy (nothing runs until `mx.eval`), the GPU is asynchronous
  (`mx.synchronize()`), the first call compiles (warm up), and samples are noisy (report the median and
  p10/p90, over several rounds).
- One `mx.eval` round trip costs about 0.2–0.25 ms (253.7 µs median in the dedicated experiment). Batching
  64 calls cuts the per-call cost to 8.0 µs. Always say whether a number is single-dispatch or batched; small batched numbers can be cache-inflated.
- On this fanless laptop, 60 s of continuous (memory-bound) reads showed short dips (down to 57.5 GB/s) but no
  thermal decline in bandwidth; the median matched the headline.
- Open problem: our FMA probe reaches only 1.46 TFLOP/s in fp32 against matmul's 2.80. We do not know why, so we
  use the matmul as the compute roof and say so.
- The bug log teaches the method: predict, measure, compare, and treat an unexplained gap as a bug. Record power
  state and memory budget with every run.
- *Between sessions, numbers move more than within one.* A re-run two days later (@sec:rerun) measured the read
  roof at 90.4 GB/s, outside the original rounds' 82.6–87.6 GB/s. Transfers of 64 MiB and more agreed (median
  speed ratio 1.02, 80% within ±10%); rows below 1 MiB did not (median 0.90, only 34% within ±10%), and the
  hot-GPU protocol did not bring the fixed cost near the hot figure. The book keeps 83.6 GB/s as $beta$ throughout; read its
  percent-of-roof figures as uncertain by roughly ±10%.

= Exercises <sec:exercises>

Unless stated otherwise, use $beta = 83.6$ GB/s, copy bandwidth 84.9 GB/s, $pi_"fp32" = 2.80$ TFLOP/s and
$pi_"fp16" = 3.16$ TFLOP/s. Numbered solutions are in Appendix A.

#exercise("easy")[
  *Placing kernels on the roofline.* (a) An fp16 SAXPY, $y <- a x + y$, does one FMA per element, reads `x`
  and `y` and writes `y`. Compute its arithmetic intensity, the performance the roofline allows, and the fraction
  of $pi_"fp16"$ that is. (b) Is an fp16
  matmul with $n = 128$ memory- or compute-bound according to the roofline (use compulsory traffic)? (c) A kernel
  has $I = 20$ FLOP/B. Classify it under the fp32 matmul roof and under the fp32 FMA-probe roof (1.46 TFLOP/s).
  What does the disagreement teach you?
]

#exercise("easy")[
  *From bandwidth to time.* (a) A decoding step must read 1 GiB of cached data. What is the shortest time it can
  take at $beta$? At Apple's 100 GB/s? (b) Predict the batched time to copy a 128 MiB array and compare with the
  measured batched sweep value of 3221.3 µs.
]

#exercise("easy")[
  *Binary versus decimal.* Someone measures the time to read a 1 GiB array and divides $2^30$ bytes by the time,
  but then reports the result as if $1 "GB" = 2^30$ bytes. By what percentage do they *under*-report the
  bandwidth in decimal GB/s? Why does the book insist on stating both conventions?
]

#exercise("medium")[
  *Modelling dispatch overhead.* Model the per-call time in @fig:dispatch_overhead as $t(k) = c + F \/ k$, where
  $F$ is the fixed cost of one evaluation and $c$ a per-call cost. (a) Fit $F$ and $c$ from $k = 1$ (253.7 µs)
  and $k = 2$ (127.6 µs), then predict $k = 64$ and compare to 7.97 µs. (b) Fit again from $k = 32$ (10.47 µs)
  and $k = 64$ (7.97 µs) and predict $k = 1$. (c) What do the two fits together tell you?
]

#exercise("medium")[
  *When does single dispatch stop hurting?* Using @eq:single-model with $t_0 = 0.2$ ms, find the data size (in MiB)
  at which a single-dispatch read reaches 50% and 90% of $beta$. Compare with the measured single-dispatch reads:
  37.9 GB/s at 16 MiB, 67.3 GB/s at 128 MiB, 80.7 GB/s at 256 MiB.
]

#exercise("medium")[
  *Same kernel, different number.* In the size sweep, the batched 256 MiB read measured 75.7 GB/s, while the
  headline — the same kernel, the same size, the same timing mode — is 83.6 GB/s. In the same sweep the
  *single-dispatch* 256 MiB read was faster (80.7 GB/s) than the batched one. (a) Does either observation
  contradict the rest of the chapter? Use the data of the sustained-load test. (b) Which of the two 256 MiB read
  numbers would you quote as $beta$, and why does the headline procedure (median of five rounds with cool-downs)
  exist at all?
]

#exercise("medium")[
  *Little's law and the thread sweep.* (a) Assuming each thread has exactly one 16-byte load in flight, compute
  the implied memory latency from the 256-, 1,024- and 4,096-thread points of @tab:thread-sweep. (b) Explain why
  the three answers cannot all be "the DRAM latency", and name two ways the assumption could fail. (c) Suggest a
  kernel that would measure latency directly.
]

#exercise("medium")[
  *Coding: find the fixed cost in the data.* Write a short Python script (no GPU needed) that loads
  `results/bandwidth.json` and, for every `metal_*` row of `sweep`, prints the measured median time, the ideal
  time `bytes_moved / β` (use 83.6 GB/s for reads, 84.9 GB/s for copies) and their difference. Is the difference
  roughly constant for single-dispatch rows? For batched rows? Where does the pattern break down, and why?
]

#exercise("hard")[
  *Below the roof.* (a) An fp32 matmul with $n = 512$ measured 1.42 TFLOP/s (median 188.7 µs). Compute its
  compulsory arithmetic intensity, the roofline's prediction, the time the roofline predicts, and the fraction
  of the roof it reached. List the
  assumptions of the roofline model that this small matmul violates, using measurements from this chapter where
  you can. (b) Propose two experiments that could narrow down the fp32 FMA-probe gap (1.46 versus 2.80 TFLOP/s),
  and say what result of each would point to which explanation. Do not claim an answer you have not measured.
]

#exercise("hard")[
  *Coding: predict, then measure.* Write a kernel `scale.metal` computing $y = 2x$ on a float32 array, 16 bytes per
  thread, modelled on `copy.metal`, plus a wrapper in `ops/probes.py`. (a) Before running it, compute its
  arithmetic intensity and predict its batched time on a 256 MiB input. (b) Measure it with `time_fn` on AC power,
  respecting the memory budget of Bug 3, and check correctness against `2 * x`. (c) Report your bandwidth as a
  percentage of the copy headline and explain any gap larger than the spread of the five headline copy rounds
  (78.3–87.8 GB/s).
]

#exercise("medium")[
  *How sure is "93% of the roof"?* (Added with the re-run of @sec:rerun, hence after the hard exercises.) A memory-bound kernel reaches 78.0 GB/s on a 256 MiB input in some session.
  (a) Express this as a percentage of the original roof (83.6 GB/s) and of the re-run roof (90.4 GB/s) of
  @tab:rerun. (b) Suppose the kernel's own number, measured in another session, could differ by any speed ratio
  in the p10–p90 range of the 64 MiB-and-above group of @tab:rerun-groups (0.94 to 1.12). If the kernel and the
  roof come from different sessions, what range of percent-of-roof figures could a reader end up with?
  (c) Originally `mx.sum` ran at 87.4 GB/s against our 83.6; in the re-run both ran at 90.4. Does measuring a
  kernel and the roof in the same session make the percentage safe? (d) Write the sentence you would publish
  about this kernel.
]

= Glossary <sec:glossary>

#glossary(
  ("Arithmetic intensity", [FLOPs performed per byte of DRAM traffic, $I$ (FLOP/B). Decides which roof limits a
    kernel.]),
  ("Asynchronous execution", [The CPU submits work to the GPU and continues without waiting; issuing and
    finishing work are separate events.]),
  ("Bandwidth", [Bytes moved per second, in GB/s with $1 "GB" = 10^9$ bytes. Our measured read bandwidth is
    $beta = 83.6$ GB/s.]),
  ("Batched timing", [Timing $k$ independent calls in one `mx.eval` and dividing by $k$; measures throughput
    with the fixed cost amortized (the harness's `inner=k`).]),
  ("Barrier", [A point in a kernel that no thread of a threadgroup passes until all of its threads have
    reached it.]),
  ("bf16, fp16, fp32", [Floating-point formats: fp32 is 32-bit; fp16 and bfloat16 (bf16) are 16-bit. bf16 keeps
    fp32's 8 exponent bits with 7 mantissa bits; fp16 has 5 and 10.]),
  ("Coalescing", [Adjacent threads of a SIMD-group accessing adjacent addresses, so the hardware can serve them
    with a few wide memory transactions (32 threads × 16 B = 512 contiguous bytes).]),
  ("Command buffer", [The encoded description of GPU work (kernels, buffers, grid sizes) that the CPU hands to
    the GPU's queue.]),
  ("Compulsory traffic", [The minimum DRAM traffic of a kernel: every input read once, every output written once.
    Using it gives a best-case intensity.]),
  ("Compute-bound", [Limited by arithmetic throughput: $I > I^*$.]),
  ("Constant memory", [The read-only `constant` address space, also in DRAM. MLX 0.32.4 uses it for inputs with
    fewer than 8 elements.]),
  ("Decode attention", [The attention step of language-model inference that produces one new token, reading
    the whole KV cache.]),
  ("Device memory", [The `device` address space: buffers in DRAM visible to all threads of a kernel.]),
  ("Dispatch", [Launching a kernel on a grid of threads.]),
  ("Dispatch overhead", [The fixed cost of getting work to the GPU and learning it has finished; about
    0.2–0.25 ms per `mx.eval` round trip on our machine.]),
  ("Divergence", [Lanes of one SIMD-group taking different sides of a branch; both sides then run, one after the
    other.]),
  ("DRAM", [The main memory chips (here, 8 GB shared by CPU and GPU).]),
  ("FLOP", [One floating-point operation. A fused multiply–add (FMA), $a times b + c$, counts as 2.]),
  ("Grid", [All threads launched by one kernel dispatch. In MLX's `metal_kernel`, `grid` gives the total number
    of threads, not of threadgroups.]),
  ("Grid-stride loop", [A loop in which thread $g$ of $N_t$ handles items $g, g + N_t, g + 2N_t, dots$; lets any
    grid size cover any array while keeping accesses coalesced.]),
  ("JIT compilation", [Compiling code when it is first used rather than ahead of time; MLX compiles each custom
    kernel on its first call (per input types, template arguments and address spaces).]),
  ("Kernel", [A function that runs on the GPU, once per thread of the grid.]),
  ("KiB, MiB, GiB", [$2^10$, $2^20$ and $2^30$ bytes; used for array sizes. Distinct from KB, MB and GB ($10^3$,
    $10^6$, $10^9$).]),
  ("KV cache", [The stored key and value vectors of all previous tokens, read by every decode step.]),
  ("Lane", [One thread's slot, 0 to 31, in a SIMD-group.]),
  ("Latency", [Time from issuing a request to receiving its result.]),
  ("Latency hiding", [Keeping a GPU core busy by switching to other resident SIMD-groups while some wait for
    memory.]),
  ("Lazy evaluation", [MLX builds a graph of operations and runs nothing until a result is needed (`mx.eval`).]),
  ("Little's law", [In a steady state, items in flight = throughput × latency; for memory, bytes in flight =
    bandwidth × latency.]),
  ("Median, p10, p90", [The middle sample, and the values below which 10% and 90% of samples fall. Robust to
    outliers, unlike the mean.]),
  ("Memory-bound", [Limited by memory bandwidth: $I < I^*$.]),
  ("Occupancy", [Informally, how many threads a GPU core keeps resident at once; more resident threads can hide
    more latency.]),
  ("Probe", [A minimal kernel written only to measure one hardware limit (our `copy`, `read_sum`, `fma_peak`).]),
  ("Registers", [The fastest storage, private to each thread.]),
  ("Ridge point", [$I^* = pi \/ beta$, where the memory and compute roofs meet; about 33.5 FLOP/B for our fp32
    roof.]),
  ("Roofline", [The model $P(I) = min(pi, beta I)$ of attainable performance versus arithmetic intensity.]),
  ("Run-to-run variation", [(Between sessions.) How much the same benchmark, on the same machine and code, moves
    between sessions run at different times. Larger than the spread of rounds within one session: our read roof
    measured 83.6 and, two days later, 90.4 GB/s (@sec:rerun).]),
  ("SIMD-group", [32 threads that execute in lockstep (NVIDIA calls this a warp).]),
  ("SIMD-group function", [A function such as `simd_sum` that exchanges values among the lanes of a SIMD-group
    without going through memory.]),
  ("Single-dispatch timing", [One call per `mx.eval`; includes the full fixed cost.]),
  ("Swap", [The operating system moving memory pages to disk when RAM runs out; very slow.]),
  ("Synchronization", [Waiting until the GPU has finished submitted work (`mx.synchronize()`), so a CPU clock
    measures GPU time.]),
  ("Thermal throttling", [A chip lowering its speed to limit temperature. Our 60 s memory-bound test showed no
    thermal decline in read bandwidth; we did not test a compute-bound load for that long.]),
  ("Thread", [One instance of a kernel, with its own registers and position in the grid.]),
  ("Threadgroup", [A block of threads that run on the same GPU core and can share threadgroup memory and
    barriers. We use 256 threads per threadgroup.]),
  ("Threadgroup memory", [Fast on-chip memory shared by the threads of one threadgroup.]),
  ("Throughput", [Work completed per unit time when many operations overlap.]),
  ("Token", [Roughly a word or word-piece: the unit of text a language model produces at each step.]),
  ("Unified memory", [One DRAM pool shared by CPU and GPU, so no copies over a separate bus are needed.]),
  ("Warmup", [Untimed calls before measurement, absorbing one-time costs such as JIT compilation of the Metal
    source and buffer allocation.]),
)

= Further reading <sec:further-reading>

- S. Williams, A. Waterman, D. Patterson. "Roofline: An Insightful Visual Performance Model for Multicore
  Architectures." _Communications of the ACM_, 2009. The paper that introduced the roofline model; short and
  readable, with the same two-roof picture as @fig:roofline plus refinements (multiple ceilings) we did not need.
- R. E. Bryant, D. R. O'Hallaron. _Computer Systems: A Programmer's Perspective_. Pearson. The memory-hierarchy
  chapter explains caches and locality from the CPU side; its lessons about access patterns (stride, spatial
  locality) carry over directly to coalescing on GPUs.
- J. L. Hennessy, D. A. Patterson. _Computer Architecture: A Quantitative Approach_. Morgan Kaufmann. The chapter
  on data-level parallelism covers SIMD, vector and GPU architectures with an architect's view of why GPUs trade
  latency for throughput.
- J. D. C. Little. "A Proof for the Queuing Formula: $L = lambda W$." _Operations Research_, 1961. The origin of
  Little's law, which we used to reason about threads and bandwidth.
- Apple. _Metal Shading Language Specification_. The authoritative reference for address spaces (`device`,
  `constant`, `threadgroup`), vector types, SIMD-group functions such as `simd_sum`, and kernel attributes such
  as `thread_position_in_grid`.
- MLX documentation, "Custom Metal Kernels". Describes `mx.fast.metal_kernel`, the API every kernel in this book
  is launched through, including how it generates kernel signatures from input and output names.

#appendix[
= Solutions to exercises <sec:solutions>

#solution[
  (a) Per element: one FMA, $W = 2$ FLOPs; traffic: read `x` and `y` (2 bytes each in fp16) and write `y`
  (2 bytes), $Q = 6$ bytes. So $I = 2 \/ 6 = 1\/3$ FLOP/B, far left of the fp16 ridge (37.8). The roofline allows
  $P = min(3164, 83.6 \/ 3) approx 27.9$ GFLOP/s, which is $27.9 \/ 3164 approx 0.88%$ of $pi_"fp16"$. Compare the
  fp32 version in Section 0.7 ($I = 1\/6$, 13.9 GFLOP/s): halving the bytes per element doubled the ceiling, and
  the kernel is still purely a bandwidth problem.

  (b) Compulsory intensity for fp16 is $I = 2n \/ (3s) = n \/ 3 = 128 \/ 3 approx 42.7$ FLOP/B. The fp16 ridge is
  $37.8$ FLOP/B, so the roofline calls it (just) compute-bound. (As Exercise 9 shows, such a small matmul will in
  practice fall far below *both* roofs.)

  (c) Under the matmul roof, $beta I = 83.6 times 20 = 1672$ GFLOP/s $< 2800$, so the kernel is memory-bound
  with a ceiling of 1.67 TFLOP/s. Under the FMA-probe roof, $min(1462, 1672) = 1462$ GFLOP/s: compute-bound. The
  ridge moved from 33.5 to 17.5 FLOP/B. The classification of a kernel near the ridge depends on which compute
  roof you trust — one more reason to resolve the FMA open problem rather than ignore it.
]

#solution[
  (a) $1 "GiB" = 2^30 = #[1,073,741,824]$ bytes. At $beta$: $1.0737 times 10^9 \/ (83.6 times 10^9) approx
  12.8$ ms. At 100 GB/s: $10.7$ ms. However clever its arithmetic, a kernel for that step cannot beat about
  12.8 ms at the bandwidth we can actually reach, and cannot beat 10.7 ms even on paper.

  (b) A copy moves $2 times 128 times 2^20 = #[268,435,456]$ bytes. At 84.9 GB/s that is
  $#[268,435,456]\/ (84.9 times 10^9) approx 3.16$ ms $= 3162$ µs. The measured 3221.3 µs (83.3 GB/s, with
  $k = 4$ calls per eval because of the memory cap) is 1.9% slower — well inside the spread of the five headline
  copy rounds (up to 7.9% below their median). The prediction works.
]

#solution[
  The measured bytes-per-second value is fixed; only the unit changes. Reported in "GB" of $2^30$ bytes, the
  number is smaller by a factor $2^30 \/ 10^9 = 1.0737$, i.e. it is $1 - 1 \/ 1.0737 approx 6.9%$ lower than the
  decimal GB/s value. (Equivalently, the decimal value is 7.4% higher.) A 7% error is comparable to the
  differences we care about (our read kernel versus `mx.sum` differ by 4.5%), so a book that compares kernels
  in percent must fix the convention: sizes in MiB, bandwidth in decimal GB/s.
]

#solution[
  (a) $t(1) = c + F = 253.7$ and $t(2) = c + F\/2 = 127.6$. Subtracting, $F \/ 2 = 126.1$, so $F = 252.2$ µs and
  $c = 1.5$ µs. Prediction: $t(64) = 1.5 + 252.2 \/ 64 approx 5.4$ µs, versus 7.97 µs measured — too optimistic
  by about a third.

  (b) $t(32) - t(64) = F\/32 - F\/64 = F \/ 64 = 10.47 - 7.97 = 2.50$, so $F = 160$ µs and
  $c = 7.97 - 2.50 = 5.47$ µs. Prediction: $t(1) = 5.47 + 160 approx 165$ µs, versus 253.7 µs measured — too
  optimistic by a third the other way.

  (c) No single pair $(c, F)$ fits the whole curve, so the two-parameter model is too simple. The data even rule
  it out directly: with $c >= 0$ and $c + F = 253.7$, the model gives $t(4) = 63.4 + 0.75 c >= 63.4$ µs, but the
  measured $t(4)$ is 50.5 µs, faster than $1\/k$ scaling allows. Still, both fits agree
  on the shape: a large shared cost of order 0.2 ms per evaluation, and a per-call cost of a few microseconds
  (1.5 to 5.5 µs) that batching cannot remove. The practical conclusion holds either way: never launch work in
  its own round trip, and expect even well-batched tiny kernels to cost several microseconds each.
]

#solution[
  From @eq:single-model, efficiency $e = (B\/beta) \/ (t_0 + B\/beta)$. Solving for $B$: $B = beta t_0 dot e \/
  (1 - e)$. With $beta t_0 = 83.6 times 10^9 times 2 times 10^(-4) = 1.672 times 10^7$ bytes:

  - $e = 0.5$: $B = 1.672 times 10^7$ B $approx 15.9$ MiB. Measured at 16 MiB: $37.9 \/ 83.6 approx 45%$. Close.
  - $e = 0.9$: $B = 9 times 1.672 times 10^7 = 1.505 times 10^8$ B $approx 143.5$ MiB. Measured: 128 MiB gives
    $67.3 \/ 83.6 approx 81%$ (the model predicts 89%); 256 MiB gives $80.7 \/ 83.6 approx 97%$ (model: 94%).

  The model is right to within about 8 percentage points, comparable to the spread we see between repeated
  rounds. Rule of thumb: on this machine a single kernel must move on the
  order of 100 MiB before its own launch cost stops mattering.
]

#solution[
  (a) No. A sweep row is one experiment: the median of its 15 samples, all taken within about a second
  ($15 times 16$ reads of about 3.5 ms each) at one moment of the run. The sustained-load test shows that this machine has dips: 41 of 379
  samples (11%) of the very same 256 MiB read fell below 75 GB/s, and the lowest was 57.5 GB/s. A row at
  75.7 GB/s is what a measurement that lands in a slow stretch looks like. The single-versus-batched inversion
  has the same explanation. The fixed cost should make a single 256 MiB read slower than a batched one, but only
  by about $0.2 "ms"\/ 3.2 "ms" approx 6%$; a dip of 10% or more in one of the two rows easily reverses that. We
  do not know what causes the dips, so we do not claim a cause.

  (b) The headline, 83.6 GB/s. It is the median over five rounds separated by cool-downs, and those rounds
  agree to within 82.6–87.6 GB/s; a single sweep row has no such protection. The procedure exists exactly
  because one row can land in a dip (or, for small inputs, be helped by caches): the median of rounds is
  reproducible within a session (between sessions it moved by 8%, @sec:rerun), and the cool-downs keep earlier experiments' heat from leaking into later ones on a fanless
  machine. A maximum would be no better; it rewards a lucky outlier or a timing artifact.
]

#solution[
  (a) Bytes in flight $= 16 N_t$. $L = 16 N_t \/"BW"$:
  256 threads: $4096 \/ (14.4 times 10^9) approx 284$ ns. 1,024 threads: $#[16,384]\/ (31.8 times 10^9) approx 515$ ns.
  4,096 threads: $#[65,536]\/ (45.2 times 10^9) approx 1.45$ µs.

  (b) DRAM latency is a property of the memory system; it should not grow fivefold because we launched more threads.
  So the model "bandwidth = threads × 16 B ÷ fixed latency" does not describe this curve. Possible failures:
  the compiler may unroll the grid-stride loop and keep several loads per thread in flight (more bytes in flight than
  assumed, so the true latency would be even larger than computed for that point); the 256-thread case uses a
  single threadgroup and therefore a single GPU core, whose own limits on outstanding requests may bind before
  DRAM does; and latency itself can rise as the memory system gets busier (queueing). We cannot distinguish
  these with the data we have.

  (c) A *pointer-chasing* kernel: one thread follows a chain `i = next[i]` through a large array arranged in a
  random cycle, so each load's address depends on the previous load and only one request can ever be in flight.
  Time per step ≈ latency. Using a random order defeats caches and prefetching.
]

#solution[
  A minimal script:
  ```python
  import json
  b = json.load(open("results/bandwidth.json"))
  beta = {"read": 83.6e9, "copy": 84.9e9}
  for r in b["sweep"]:
      if r["impl"].startswith("metal"):
          ideal = r["bytes_moved"] / beta[r["kind"]]
          print(f'{r["kind"]:4s} {r["mode"]:7s} {r["size_mib"]:5d} MiB  '
                f'measured {r["median_s"]*1e6:8.1f} us  ideal {ideal*1e6:8.1f} us  '
                f'excess {(r["median_s"] - ideal)*1e6:7.1f} us')
  ```
  Single-dispatch reads of 1 to 64 MiB show an excess of 193, 174, 170, 208, 242, 249 and 250 µs: roughly constant
  at about 0.2 ms, which is $t_0$. Batched reads from 2 MiB to 128 MiB show excesses within ±25 µs of zero —
  the fixed cost is amortized; batched copies from 2 MiB to 128 MiB scatter more (up to 84 µs at 32 MiB, still
  small next to 0.2 ms). The 1 MiB batched rows show about 10–12 µs: the per-call floor.
  The pattern breaks at large sizes. The 1 GiB single read shows an excess of about 1.2 ms; at 256 MiB the
  batched copy is 149 µs slow and the batched read 336 µs slow (about 10%, more than the single-dispatch
  $t_0$); and some large rows show *negative* excess (512 MiB copy: about −0.2 ms single and −0.4 ms
  "batched", though at that size the memory cap forces $k = 1$, so both rows are single dispatches). That is not
  a negative overhead. The five headline copy rounds differed by up to 12% (78.3 versus 87.8 GB/s); for a 12 ms
  measurement even a 5% fluctuation is 0.6 ms, which swamps a 0.2 ms constant. Overhead can only be read off
  where it is large relative to the noise — at small sizes.
]

#solution[
  (a) $I = n \/ 6 = 512 \/ 6 approx 85.3$ FLOP/B, well right of the fp32 ridge (33.5), so the roofline predicts
  $min(2.80, 0.0836 times 85.3) = min(2.80, 7.13) = 2.80$ TFLOP/s. The work is $2 times 512^3 = #[268,435,456]$
  FLOPs, so the predicted time is $#[268,435,456]\/ (2.80 times 10^12) approx 95.9$ µs. The measured 188.7 µs is
  about twice that: $1.42 \/ 2.80 approx 51%$ of the roof (at $n = 256$, Section 0.7 found only 12%). Violated
  assumptions: (i) *no fixed costs* — @tab:overhead shows a tiny kernel costs 15.4 µs per call even at 16 calls
  per eval (the matmul benchmark uses 16 for $n <= 1024$), about 8% of 188.7 µs: real, but not enough on its own
  to explain a factor of two; (ii) *enough parallel work to fill every core* — a $512 times 512$ output is
  modest, and the thread sweep showed that too little parallelism costs a factor of several in bandwidth; we
  have not measured the analogous effect for matmul, so we can only call it a candidate; (iii) *only compulsory
  traffic* — a real matmul may re-read data, though at $n = 512$ the matrices (3 MiB in fp32) are small. The
  model is an upper bound, and here at least one omitted limit binds; the growth from 12% at $n = 256$ to 51%
  at $n = 512$ and 92% at $n = 1024$ is the signature of fixed costs being amortized by more work.

  (b) Examples. *Experiment 1:* write a matmul (or a pure-FMA loop) with Metal's `simdgroup_matrix` operations and
  compare its fp32 throughput with `fma_peak`. If it reaches about 2.8 TFLOP/s, the gap is about which
  instructions the probe compiles to, not about the hardware's fp32 rate. *Experiment 2:* sweep the number of
  threads (from one threadgroup per core upward) and record TFLOP/s; if throughput saturates at a small
  thread count far below 2.8 TFLOP/s, the probe is limited inside each core (for example by its instruction mix),
  not by having too few threads. *Experiment 3:* inspect the probe's shader in Xcode's GPU tools and look at
  what the compiler generated. In each case, write down the prediction *before* running, and record negative
  results as Bug 7 did.
]

#solution[
  (a) Per element: one multiply (1 FLOP), a 4-byte read and a 4-byte write, so $I = 1 \/ 8$ FLOP/B — far
  left of the ridge, memory-bound, identical in traffic to a copy. Prediction: $2 times 256 "MiB" =
  #[536,870,912]$ bytes at 84.9 GB/s, i.e. about 6.32 ms per call, and $10.6$ GFLOP/s. The multiply is free.

  (b) One possible implementation. `src/metal_attention/kernels/scale.metal` — copy the `@@header` section
  (the two `load_float4` overloads) from `copy.metal` unchanged, then:
  ```metal
  // @@body
  uint i = thread_position_in_grid.x;
  if (i < uint(n_vec)) {
      device float4* dst = reinterpret_cast<device float4*>(out);
      dst[i] = 2.0f * load_float4(inp, i);
  }
  ```
  In `ops/probes.py`, next to `_copy`:
  ```python
  _scale = _kernel("scale", ["inp", "n_vec"], ["out"])

  def scale2(x: mx.array) -> mx.array:
      """Return 2 * x for a float32 array whose size is a multiple of 4."""
      assert x.dtype == mx.float32 and x.size % 4 == 0
      n_vec = x.size // 4
      (out,) = _scale(
          inputs=[x, n_vec],
          grid=(_ceil_to(n_vec, THREADGROUP), 1, 1),
          threadgroup=(THREADGROUP, 1, 1),
          output_shapes=[x.shape],
          output_dtypes=[x.dtype],
      )
      return out
  ```
  The scalar 2 is written into the kernel so that no extra input is needed. To measure (on AC power):
  ```python
  import mlx.core as mx
  from bench.harness import require_ac_power, time_fn
  from metal_attention.ops import probes

  require_ac_power()
  MiB = 1 << 20
  x = mx.random.uniform(shape=(256 * MiB // 4,), dtype=mx.float32)
  mx.eval(x)
  assert mx.allclose(probes.scale2(x), 2 * x).item()
  # 2 live outputs x 256 MiB = 512 MiB: within MAX_LIVE_OUT (Bug 3)
  t = time_fn(lambda: probes.scale2(x), warmup=3, iters=15, inner=2)
  print(2 * 256 * MiB / t.median_s / 1e9, "GB/s")
  ```
  We checked the kernel's correctness (it matches $2x$ for 4, 1024 and $2^(26)$ elements) but deliberately
  did not record a timing in `results/`: measuring it is your exercise.

  (c) Expect a result within the spread of the headline copy rounds (78.3–87.8 GB/s), or, if you measure in a
  different session from ours, within the wider between-session variation of @sec:rerun (the re-run copy
  headline was 90.3 GB/s), because the kernel is a copy with one extra multiply
  per element and multiplies are nowhere near the binding limit at $I = 1\/8$. If you see a much larger gap, check
  the usual suspects from the bug list before suspecting the kernel: power source, other running apps, a missing
  warmup, and whether you divided by the right number of bytes (reads plus writes).
]

#solution[
  (a) $78.0 \/ 83.6 approx 93.3%$ of the original roof, and $78.0 \/ 90.4 approx 86.3%$ of the re-run roof. The
  same measurement gives two percentages seven points apart, depending only on which session's roof it is
  divided by.

  (b) In another session the kernel could measure between $78.0 times 0.94 approx 73.3$ and
  $78.0 times 1.12 approx 87.4$ GB/s. The lowest percentage pairs the slow kernel with the fast roof:
  $73.3 \/ 90.4 approx 81%$; the highest pairs the fast kernel with the slow roof: $87.4 \/ 83.6 approx 104.5%$.
  So "93%" could have been reported as anything from about 81% to about 105%. This is pessimistic (it combines two
  extremes, and p10–p90 is not a hard bound), but it shows why the chapter says "roughly ±10%".

  (c) Not automatically. `mx.sum` was $87.4 \/ 83.6 approx 104.5%$ of our read roof originally and
  $90.4 \/ 90.4 = 100.0%$ in the re-run: a same-session ratio that changed by about 4% (104.5% to 100.0%). That is less than the
  8.1% the read roof itself moved, but more than the 3.5% that `mx.sum` moved. One pair of runs cannot tell us
  whether same-session ratios are generally more stable; measuring kernel and roof together, interleaved, is
  still good practice, but it does not remove between-session variation, and you should check rather than assume.

  (d) For example: "The kernel reached 78.0 GB/s, 93% of the 83.6 GB/s read roof we measured on this machine; a
  re-run of the roof benchmark two days later measured 90.4 GB/s (86%), so we regard the percentage as uncertain
  by about ±10%." The sentence names the roof, the session question and the uncertainty, and makes no claim the
  data do not support.
]

]
