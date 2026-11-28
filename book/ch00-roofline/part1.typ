// Chapter 0, part 1: objectives, prerequisites, motivation, CPUs vs GPUs,
// Metal's execution model, latency/bandwidth/parallelism.
// Every number below comes from results/bandwidth.json or results/compute.json
// (commit c8df901), or is arithmetic shown in the text, or is explicitly
// labelled as hypothetical / illustrative.
#import "../template.typ": *
#import "@preview/cetz:0.4.2"

= Learning objectives

#objectives(
  [Explain why a GPU is built for *throughput* rather than *latency*, and when that makes it faster (or slower) than a CPU.],
  [Describe Apple's *unified memory* — what it buys us, and what it does not.],
  [Use Metal's vocabulary correctly: *kernel*, *grid*, *threadgroup*, *SIMD-group*, *thread*, and the *register*, *threadgroup*, *device* and *constant* memory spaces; compute a thread's threadgroup, SIMD-group and lane from its grid position.],
  [Apply *Little's law* to estimate how much parallelism is needed to saturate memory bandwidth, and explain *coalescing*.],
  [Compute the *arithmetic intensity* of a kernel by hand and place it on a *roofline* built from the M2 numbers we measured.],
  [Benchmark GPU code correctly: account for asynchronous execution, MLX's lazy evaluation, warmup, synchronization and dispatch overhead, and report medians with p10/p90.],
  [Read the Milestone 0 probe kernels and benchmark harness line by line.],
)

= Prerequisites and where this fits

You need to be comfortable reading code in a C-like language (if you know Java, Metal's syntax will look
familiar; it is a dialect of C++), reading Python, and doing arithmetic with units such as bytes, seconds and
powers of ten. A little linear algebra — what a matrix product is and how many multiplications it takes — is
enough for the roofline section. You do *not* need any prior GPU experience: every GPU term is defined when it
first appears.

*Where this fits.* The project builds attention kernels for Apple Silicon in eight milestones. *M0* (this
chapter) measures the machine: how many bytes per second the GPU can actually pull from memory and how many
floating-point operations per second it can do. *M1* writes our first real Metal kernels (vector add,
reductions, softmax). *M2* derives attention and writes a naive decode kernel. *M3* makes decode attention fast
with online softmax and split-K ("flash decoding"). *M4* adds a paged KV cache, *M5* a quantized (int8/int4)
KV cache, *M6* DeepSeek-style multi-head latent attention, and *M7* plugs our kernels into a small language
model end to end. Do not worry if most of these names mean nothing yet; each is defined in its own chapter. For
now it is enough to know that every one of them is a way to make the same memory-bound computation read fewer
bytes or read them faster. Every later chapter grades its kernels against the ceilings measured here, so this
chapter is the ruler for the whole book.

All code listings and numbers in this chapter come from commit `c8df901`; every number is taken from
`results/bandwidth.json` or `results/compute.json`, or is arithmetic we show you, or is explicitly marked as a
hypothetical value chosen for illustration. The one exception is @sec:rerun ("A second run, two days later"),
together with Bug 24 and Exercise 11: they use re-run files added later (`results/rerun-2026-11-27-ac/`, written
with `bench/compare_rerun.py`) and `results/gpu_clock.json`.

= Motivation

The workload this book cares about is *decode attention*: the step of language-model inference that produces
one new *token* at a time (a token, roughly a word or a piece of a word, is the unit of text a language model
produces at each step). We will derive it properly in Chapter 2, but the shape of the problem is easy to
state now. To produce each token, the attention kernel must read a large table of previously computed
vectors (the *KV cache*) from memory, while doing only a little arithmetic on each byte it reads. A kernel
like that is *memory-bound*: its running time is set by how fast bytes can be moved from memory, not by how
fast the arithmetic units can compute. (Section 0.7 makes "memory-bound" precise.)

If a kernel is memory-bound, the single most important number about the machine is its *memory bandwidth*:
the rate, in bytes per second, at which data can be moved between memory and the processor. Throughout this
book we write bandwidth in GB/s with $1 "GB" = 10^9$ bytes (not $2^30$). Array sizes, by contrast, use binary
units: $1 "KiB" = 2^10$, $1 "MiB" = 2^20$ and $1 "GiB" = 2^30$ bytes. So before writing a single attention kernel,
we ask a blunt question:

#align(center)[_How fast can this machine possibly go?_]

Apple's published figure for the M2 is 100 GB/s of unified-memory bandwidth. That is a number from a spec
sheet, not something we measured. When we wrote the simplest kernel we could think of — one that just reads a
256 MiB array as fast as possible — and timed it carefully, the *median* over five interleaved rounds was
*83.6 GB/s* (the five rounds ranged from 82.6 to 87.6 GB/s). The median is the middle value when the
measurements are sorted; Section 0.8 explains why we prefer it to the mean. We call a minimal kernel like this
one, written only to measure one hardware limit, a *probe*. So our measured ceiling is

$ 83.6 / 100 = 0.836 approx 84% $

of the advertised number. That gap is normal — peak figures assume conditions real kernels never quite reach —
but it matters: if a later attention kernel achieves 80 GB/s, it is running at about 96% of what *we have ever
seen this machine do*, not at 80% of some ideal. Grading against a measured ceiling is honest grading.

The ceiling tells us how long a memory-bound kernel must take at best. As a *hypothetical* example (the size is
chosen for easy arithmetic, not taken from a real model), suppose a decode step had to read 1 GB of KV cache.
At our measured bandwidth, that takes at least

$ (10^9 "B") / (83.6 times 10^9 "B/s") approx 0.01196 "s" approx 12.0 "ms", $

and no amount of clever arithmetic can make it faster: the only ways to win are to read fewer bytes (Chapters
5 and 6) or to read them at closer to the ceiling (Chapter 3).

There is a second number in our measurements that will shape everything. Launching even a trivially small
GPU job from Python, waiting for it, and getting control back took a median of *0.254 ms* (253.7 µs, for a job
that touched only 8 KiB). We call this fixed cost *dispatch overhead*. How much data could the GPU have moved
in that time at full speed?

$ 83.6 times 10^9 "B/s" times 253.7 times 10^(-6) "s" approx 21.2 times 10^6 "B" = 21.2 "MB". $

In other words, a single isolated GPU call has to move tens of megabytes before the data movement, rather than
the overhead, dominates its running time. We will see this effect directly: copying 1 MiB with one isolated
call measured only 10.1 GB/s, while the same copy issued 16 times back to back measured 60.1 GB/s per copy (some of that gain may come from caches rather than DRAM, as Section 0.10
explains).
Small GPU jobs are not "fast versions of big jobs"; they are a different regime.

#block(breakable: false)[#key-idea[
  Before optimizing anything, measure the ceiling. In this book "fast" always means "close to the
  *measured* limit of this machine" — 83.6 GB/s for reading memory on our M2 — not "faster than
  last time".
]]

The rest of this chapter builds the tools to understand these numbers: what a GPU is (Sections 0.4–0.5),
why reaching full bandwidth requires thousands of threads (Section 0.6), the roofline model that combines
bandwidth and compute into one picture (Section 0.7), how to measure GPU code without fooling yourself
(Section 0.8), the code itself (Section 0.9), and the results (Section 0.10).

= CPUs and GPUs

== Two ways to spend a billion transistors

A processor's designers have a fixed budget of chip area and power. A *CPU* (central processing unit) spends
much of that budget making *one stream of instructions* finish as soon as possible. Its cores contain large
caches (small, fast memories that keep recently used data close to the core), branch predictors (which guess
which way an `if` will go so the core does not have to wait), and out-of-order execution machinery (which
finds independent instructions and runs them early). All of this reduces *latency*: the time from when you ask
for a result until you have it. A CPU is *latency-optimized*.

A *GPU* (graphics processing unit) makes the opposite bet. It assumes the program contains a *huge number of
independent, identical pieces of work* — originally, one per pixel on the screen. Instead of a few big,
clever cores, it has many small, simple execution units that run the same instructions on different data. Any
single piece of work may finish *later* than it would on a CPU, but because tens of thousands are in progress
at once, the total amount of work completed per second — the *throughput* — is far higher. A GPU is
*throughput-optimized*.

== A worked analogy

Let's make the trade-off concrete with a toy machine. The numbers below are *hypothetical*, chosen for easy
arithmetic; they do not describe the M2.

- *CPU-like core:* finishes one operation every 1 ns.
- *GPU-like unit:* has 1,000 lanes; each lane finishes one operation every 4 ns, and all lanes work at once.

*Job A: one million independent operations* (say, adding two arrays of a million numbers). The CPU-like core
needs $10^6 times 1 "ns" = 1 "ms"$. The GPU-like unit splits the work into $10^6 \/ 1000 = 1000$ operations per
lane, so it needs $1000 times 4 "ns" = 4 "µs"$ — 250 times faster.

*Job B: a chain of one thousand dependent operations* (each step needs the previous step's answer, like
$x_(k+1) = f(x_k)$). Now only one lane can do useful work at any moment. The CPU-like core needs
$1000 times 1 "ns" = 1 "µs"$; the GPU-like unit needs $1000 times 4 "ns" = 4 "µs"$ — four times *slower*.

The same hardware is a huge win or a loss depending on one property of the problem: *how much independent work
it exposes.* A GPU is not a faster CPU. It is a machine that rewards parallelism and punishes its absence.

#block(breakable: false)[#pitfall[
  "The GPU has more cores, so it is faster" is wrong in general. A GPU only wins when the problem has
  enough independent work to keep its many units busy, *and* enough work in total to pay for the fixed cost
  of launching a job (the 0.254 ms dispatch overhead we measured). Job B above, or any job smaller than a
  few megabytes, may well be faster on the CPU.
]]

== Our machine: Apple M2

The machine this book runs on is a MacBook Air (model identifier `Mac14,15`) with an *Apple M2* chip and 8 GB
of memory, running macOS 15.6 and MLX 0.32.4. `system_profiler` reports a *10-core GPU*. "Core" means
something different on a GPU than on a CPU: a GPU core is a cluster of execution units that runs many threads
at once (Section 0.5 makes this precise). MLX reports the GPU architecture as `applegpu_g14g`; we record it in
every results file but will not rely on undocumented details of it.

Two facts about this particular machine matter for benchmarking. First, the MacBook Air is *fanless*: it
cools passively, so a long, heavy workload can in principle heat it until the chip slows itself down. Second,
it is a laptop, so its behaviour depends on its power source. Our first benchmark runs, taken on battery at
low charge, were noisy and inconsistent and were thrown away (we tell that story in Section 0.11). The harness
now refuses to start on battery, and each results file records the power state at the end of the run (AC, 80%
battery, Low Power Mode off).

== Unified memory

On a typical desktop with a separate ("discrete") graphics card, the CPU and GPU each have their *own* memory:
the CPU uses the computer's main memory, and the GPU has its own memory soldered onto the graphics card. To run
a GPU computation on data the CPU produced, the program must first copy the data across a connecting bus
(usually PCIe), run the computation, and then copy the results back. Those copies cost time and force the
programmer to manage two copies of everything.

Apple Silicon uses *unified memory*: the CPU and the GPU share *one* pool of *DRAM* (dynamic random-access
memory, the main memory chips) — 8 GB on our machine. A buffer allocated by the CPU can be read by a GPU kernel
directly, with no copy across a bus. When MLX creates an array, the CPU and GPU see the
same bytes.

That is a genuine simplification, but it is easy to over-read. Unified memory does *not* mean:

+ *That memory is fast.* The GPU still reaches DRAM through the same memory system whose ceiling we measured:
  83.6 GB/s. "No copy" removes a transfer *step*; it does not make each access cheaper. Everything in Section
  0.6 about latency and bandwidth still applies.
+ *That the CPU and GPU get separate bandwidth budgets.* They share the same DRAM, so they also share its
  bandwidth. A busy CPU can take bandwidth from a GPU kernel. (We have not measured how much on our machine;
  this is one reason benchmarks on a busy laptop are noisy.)
+ *That all 8 GB are available to the GPU.* The operating system and every other program live in the same 8 GB.
  Metal reports a *recommended maximum working set* for the GPU, which on our machine is
  5,726,633,984 bytes $approx$ 5.73 GB. In practice we keep our benchmark working sets to about 1.5 GB, and one
  of our bugs (Section 0.11) was a benchmark that ignored this and pushed the machine into gigabytes of *swap* (the operating system moving memory pages out to disk when RAM
runs out, which is very slow).
+ *That the CPU and GPU see each other's results instantly.* The GPU runs *asynchronously*: the CPU submits work
  and carries on. The CPU must explicitly wait for the GPU to finish before reading its output. Section 0.8 is
  largely about this.
+ *That no copies happen.* Unified memory removes copies *between processors*. Copies your program asks for —
  for instance an operation that writes its result into a new array — still read and write DRAM, and still cost
  bandwidth.

#block(breakable: false)[#check[
  A classmate says: "Apple Silicon has unified memory, so the GPU reads arrays at the same speed as the CPU
  reads its L1 cache." What is wrong with this claim? _Answer:_ unified memory means the CPU and GPU share one
  DRAM pool with no bus copies; it says nothing about speed. GPU reads of DRAM are limited by the memory system,
  which we measured at 83.6 GB/s — far slower than a core's private caches.
]]

= Metal's execution model

*Metal* is Apple's programming interface for the GPU, and the *Metal Shading Language* (MSL) is the C++-based
language in which GPU code is written. In this book we keep MSL source in `.metal` files; a small loader reads
each file and hands its text to *MLX* — Apple's array library for Python, comparable to NumPy but able to run on
the GPU — which compiles and launches it for us through `mx.fast.metal_kernel`. This section introduces the vocabulary; Section 0.9 walks through the real code.

== Kernels, threads and grids

A *kernel* is a function that runs on the GPU. You do not call it once; you *dispatch* it, asking the GPU to run
many copies of it at the same time. Each running copy is called a *thread*. All threads execute the same
kernel code, but each one knows its own *position* and uses it to decide which data to work on. The set of all
threads in one dispatch is the *grid*. A grid can be one-, two- or three-dimensional; all of Milestone 0 uses
one-dimensional grids, so a thread's position is a single integer $g in {0, 1, dots, N_t - 1}$ where $N_t$ is
the total number of threads. (We write $N_t$, with a subscript for "threads", and keep a plain $N$ for numbers of
array elements.)

Here is the heart of our copy kernel. (In MLX we write only the *body* of the kernel; MLX generates the
function signature around it, declaring `inp`, `out`, `n_vec` and the position variables we use. Section 0.9
shows the full file and explains the generated parts.)

#code-listing("src/metal_attention/kernels/copy.metal", lines: "25–32")[#numbered(25)[
```metal
// @@body
uint i = thread_position_in_grid.x;
if (i < uint(n_vec)) {
    // Treat the float buffers as float4 buffers so each load/store is one
    // 16-byte transaction instead of four 4-byte ones.
    device float4* dst = reinterpret_cast<device float4*>(out);
    dst[i] = load_float4(inp, i);
}
```
]]

Read it as "thread number $i$ copies 16-byte chunk number $i$". A `float4` is a vector of four 32-bit floats,
16 bytes in all, so the array of `4 * n_vec` floats is treated as `n_vec` chunks. To copy 1 MiB
($2^20 = #[1,048,576]$ bytes), there are $#[1,048,576]\/ 16 = #[65,536]$ chunks, so we dispatch 65,536 threads, one per
chunk. Notice there is no loop over the array: *the loop has become the grid.* This is the most important
mental shift in GPU programming. The `if` guards against threads whose index is past the end of the data, which
happens when the grid is rounded up to a convenient size.

== Threadgroups

The grid is divided into blocks of consecutive threads called *threadgroups*. All of them have the size you
choose at dispatch time, except that the last one may be smaller if the grid is not a multiple of it. (Our Python
wrappers round the grid up to a multiple of 256 instead, which is why the kernels need the bounds check above.)
Metal caps the threadgroup size (the largest we have used on this GPU is 1,024 threads; our arithmetic-throughput
probe ran with threadgroups from 32 to 1,024), and our probes use 256. Threadgroups matter for two reasons:

- *Scheduling.* A whole threadgroup runs on a single GPU core, and stays there until all its threads finish.
  Different threadgroups may run on different cores, in any order, or at different times. Your kernel must
  therefore never assume anything about the order in which threadgroups run.
- *Cooperation.* Threads in the same threadgroup can share a fast on-chip scratchpad, *threadgroup memory*,
  and can wait for each other at a *barrier* (a point in the code that no thread in the group passes until all
  have reached it). Threads in *different* threadgroups cannot cooperate this way during a dispatch.

With 65,536 threads and 256 threads per threadgroup, the 1 MiB copy has $#[65,536]\/ 256 = 256$ threadgroups.
With 10 GPU cores, that is far more threadgroups than cores; the GPU keeps several threadgroups resident on each
core and starts new ones as old ones finish.

== SIMD-groups: 32 threads in lockstep

Inside a threadgroup, the hardware does not actually run each thread independently. It bundles 32 consecutive
threads into a *SIMD-group* ("single instruction, multiple data") and issues *one instruction at a time for
all 32*: the 32 threads execute in *lockstep*, each on its own data. Each thread in a SIMD-group is called a
*lane*, numbered 0 to 31. (NVIDIA GPUs have the same idea and call it a *warp*; you will see that word in many
papers and blog posts.) A 256-thread threadgroup therefore contains $256 \/ 32 = 8$ SIMD-groups.

Lockstep execution has a consequence you must internalize: *divergence*. If the 32 lanes of a SIMD-group take
different sides of an `if`, the SIMD-group cannot run both sides at once. It runs the `then` side with the
"else" lanes switched off, then the `else` side with the "then" lanes switched off. Both sides cost time. In the
copy kernel the `if (i < uint(n_vec))` is harmless: at most one SIMD-group in the whole grid straddles the end of
the data. A kernel whose branches split lanes unpredictably can lose much of its throughput.

Lockstep also enables cheap cooperation *within* a SIMD-group: lanes can exchange register values directly,
without going through memory. Our read kernel ends with `simd_sum(x)`, which adds up the values of `x` across
all 32 lanes and returns the total to every lane. You will see it in Section 0.9 and use it heavily in Chapter 1.

== Where am I? The position variables

A kernel discovers its place in this hierarchy through built-in variables. These are the ones we use; the names
are Metal's own (MSL attributes), and MLX makes any of them available when the kernel body mentions it.

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
    inset: (x: 6pt, y: 4pt),
    table.header([*Variable*], [*Meaning (1-D case)*]),
    [`thread_position_in_grid`], [This thread's global index $g$, from 0 to $N_t - 1$.],
    [`threads_per_grid`], [Total number of threads $N_t$ in the grid.],
    [`threadgroup_position_in_grid`], [Which threadgroup this thread belongs to.],
    [`thread_position_in_threadgroup`], [This thread's index within its threadgroup.],
    [`threads_per_threadgroup`], [Threadgroup size (256 in our probes).],
    [`simdgroup_index_in_threadgroup`], [Which SIMD-group within the threadgroup.],
    [`thread_index_in_simdgroup`], [This thread's lane, 0 to 31.],
  ),
  caption: [Metal's built-in position variables for a one-dimensional dispatch. The three-dimensional versions
  are vectors; with a 1-D grid we read only the `.x` component, as in `thread_position_in_grid.x`.],
) <tab:position-vars>

For a one-dimensional grid with threadgroup size $B$ and SIMD width 32, the variables are related by integer
division ($floor(dot)$) and remainder ($mod$):

$ "threadgroup" = floor(g \/ B), med "local" = g mod B, med "SIMD-group" = floor("local"\/ 32), med "lane" = "local" mod 32 $ <eq:indexing>

*Worked example.* In the 1 MiB copy ($B = 256$), where does thread $g = 1000$ live? It is in threadgroup
$floor(1000 \/ 256) = 3$ (threadgroup 3 covers threads 768–1023). Its local index is $1000 - 3 times 256 = 232$.
Its SIMD-group within the threadgroup is $floor(232 \/ 32) = 7$ (SIMD-group 7 covers local indices 224–255), and
its lane is $232 - 7 times 32 = 8$. It copies `float4` number 1000, i.e. bytes 16,000 through 16,015 of the
array. @fig:hierarchy draws exactly this example.

#figure(
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let hl = rgb("#2a78d6")
    let hl-soft = rgb("#e8f1fb")
    let grey = rgb("#f3f2ee")
    let ink = rgb("#52514e")

    // ---- Row 1: the grid as 256 threadgroups
    content((7, 7.55), text(size: 8.5pt, weight: "bold")[Grid: 65,536 threads = 256 threadgroups × 256 threads])
    let tg-labels = ("TG 0", "TG 1", "TG 2", "TG 3", "…", "TG 255")
    for (k, lab) in tg-labels.enumerate() {
      let x0 = 0.5 + k * 2.2
      let is-hl = k == 3
      if lab == "…" {
        content((x0 + 1.0, 6.55), text(size: 10pt)[…])
      } else {
        rect((x0, 6.15), (x0 + 2.0, 6.95),
          fill: if is-hl { hl-soft } else { grey },
          stroke: if is-hl { 1.2pt + hl } else { 0.5pt + ink })
        content((x0 + 1.0, 6.55), text(size: 8pt)[#lab])
      }
    }
    content((0.5 + 3 * 2.2 + 1.0, 5.85), box(fill: white, inset: 2pt, text(size: 7pt, fill: ink)[threads 768–1023]))

    // zoom lines from TG 3 to row 2
    line((0.5 + 3 * 2.2, 6.15), (0.2, 4.65), stroke: (paint: hl, thickness: 0.5pt, dash: "dashed"))
    line((0.5 + 3 * 2.2 + 2.0, 6.15), (13.8, 4.65), stroke: (paint: hl, thickness: 0.5pt, dash: "dashed"))

    // ---- Row 2: threadgroup 3 as 8 SIMD-groups
    for k in range(8) {
      let x0 = 0.2 + k * 1.7
      let is-hl = k == 7
      rect((x0, 3.85), (x0 + 1.6, 4.65),
        fill: if is-hl { hl-soft } else { grey },
        stroke: if is-hl { 1.2pt + hl } else { 0.5pt + ink })
      content((x0 + 0.8, 4.25), text(size: 7.5pt)[SG #k])
    }
    let tg3-label = box(fill: white, inset: 2pt, text(size: 7.5pt, fill: ink)[Threadgroup 3: 8 SIMD-groups × 32 threads (SG 7 = local indices 224–255)])

    // zoom lines from SG 7 to row 3
    line((0.2 + 7 * 1.7, 3.85), (0.2, 2.35), stroke: (paint: hl, thickness: 0.5pt, dash: "dashed"))
    line((0.2 + 7 * 1.7 + 1.6, 3.85), (13.8, 2.35), stroke: (paint: hl, thickness: 0.5pt, dash: "dashed"))

    content((7, 5.0), tg3-label)

    // ---- Row 3: SIMD-group 7 as 32 lanes
    let w = 13.6 / 32
    for l in range(32) {
      let x0 = 0.2 + l * w
      let is-hl = l == 8
      rect((x0, 1.75), (x0 + w, 2.35),
        fill: if is-hl { hl } else { white },
        stroke: 0.4pt + ink)
      if calc.rem(l, 4) == 0 or l == 31 {
        content((x0 + w / 2, 1.5), text(size: 6pt, fill: ink)[#l])
      }
    }
    content((7, 1.0), text(size: 7.5pt, fill: ink)[SIMD-group 7: 32 lanes executing in lockstep])
    // label sits inside the zoom wedge, with a leader line down to lane 8
    content((4.7, 2.68), anchor: "west", text(size: 7.5pt, fill: hl, weight: "bold")[thread 1000 = lane 8])
    line((4.65, 2.66), (0.2 + 8.5 * w, 2.4), mark: (end: ">"), stroke: 0.6pt + hl)
  }),
  caption: [The thread hierarchy for the 1 MiB copy (threadgroup size 256). The grid is cut into threadgroups;
  each threadgroup into SIMD-groups of 32; each SIMD-group into 32 lanes. Thread $g = 1000$ is lane 8 of
  SIMD-group 7 of threadgroup 3, as computed with @eq:indexing.],
) <fig:hierarchy>

#block(breakable: false)[#check[
  With threadgroups of 256 threads, which threadgroup, SIMD-group and lane does thread $g = 5000$ belong to?
  _Answer:_ $floor(5000\/256) = 19$, local index $5000 - 4864 = 136$, SIMD-group $floor(136\/32) = 4$, lane
  $136 - 128 = 8$.
]]

== Memory spaces

Every pointer and variable in Metal lives in an *address space*, which says where the data is stored and who
can see it. Four matter to us; @fig:memory shows how they map onto the hardware.

- *Registers* (thread-private). Ordinary local variables, such as `uint i` in the copy kernel, live in
  registers: the fastest storage on the chip, private to one thread, and gone when the thread finishes. Registers
  are a shared, finite resource on each GPU core: a kernel that uses many registers per thread leaves room for
  fewer threads at a time.
- *Threadgroup memory* (`threadgroup` address space). A small on-chip scratchpad belonging to one threadgroup,
  shared by its threads and discarded when the threadgroup finishes. It is much faster than DRAM but small —
  on the order of tens of kilobytes per threadgroup (Metal reports the exact limit through the device property
  `maxThreadgroupMemoryLength`; we have not used it yet). Milestone 0's probes do not use it; Chapter 1's
  reductions do.
- *Device memory* (`device` address space). Buffers in DRAM, readable and writable by every thread of every
  threadgroup, and by the CPU. All our input and output arrays live here. It is large (gigabytes) and slow
  (every access goes through the memory system whose bandwidth we measured).
- *Constant memory* (`constant` address space). Read-only data, also stored in DRAM, intended for small values
  that many threads read, such as sizes and parameters. MLX 0.32.4 places very small inputs (fewer than 8
  elements) in the `constant` space instead of `device`. This tripped us up (Section 0.11): a Metal pointer's
  address space is part of its type, so a `const constant float*` cannot be cast to a `const device float4*`.
  That is why the copy kernel loads through an overloaded helper, `load_float4`, with one version per address
  space.

Between the cores and DRAM sit hardware caches, as on a CPU. Their sizes and behaviour on the M2 GPU are not
something we have measured, so we do not draw them in detail; we will see their effect indirectly in Section
0.10, where small arrays that fit in cache appear to move faster than DRAM allows.

#figure(
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let hl = rgb("#2a78d6")
    let hl-soft = rgb("#e8f1fb")
    let grey = rgb("#f3f2ee")
    let ink = rgb("#52514e")
    let okc = rgb("#1a7f55")
    let ok-soft = rgb("#e7f5ee")

    // chip outline
    rect((0, 2.6), (14, 9.2), stroke: (paint: ink, thickness: 0.6pt, dash: "dashed"), radius: 0.15)
    content((0.25, 8.95), anchor: "north-west", text(size: 8pt, weight: "bold", fill: ink)[Apple M2])

    // CPU block
    rect((0.4, 3.0), (2.9, 8.3), fill: grey, stroke: 0.5pt + ink, radius: 0.1)
    content((1.65, 7.9), text(size: 8pt, weight: "bold")[CPU])
    content((1.65, 5.6), align(center, text(size: 7pt, fill: ink)[CPU cores\ and their\ caches]))

    // GPU block
    rect((3.3, 3.0), (13.6, 8.3), fill: hl-soft, stroke: 0.8pt + hl, radius: 0.1)
    content((8.45, 7.95), text(size: 8pt, weight: "bold")[GPU: 10 cores])

    // two GPU cores drawn, plus ellipsis
    for (k, x0) in ((0, 3.6), (1, 7.2)) {
      rect((x0, 3.3), (x0 + 3.3, 7.5), fill: white, stroke: 0.6pt + hl, radius: 0.08)
      content((x0 + 1.65, 7.2), text(size: 7.5pt, weight: "bold")[GPU core #k])
      // threadgroup memory
      rect((x0 + 0.2, 5.6), (x0 + 3.1, 6.8), fill: ok-soft, stroke: 0.5pt + okc)
      content((x0 + 1.65, 6.4), text(size: 7pt)[threadgroup memory])
      content((x0 + 1.65, 5.95), text(size: 6.5pt, fill: ink)[shared by one threadgroup])
      // registers: little boxes per thread
      for t in range(6) {
        let tx = x0 + 0.25 + t * 0.47
        rect((tx, 4.2), (tx + 0.4, 4.95), fill: grey, stroke: 0.4pt + ink)
      }
      content((x0 + 1.65, 3.85), text(size: 6.5pt, fill: ink)[registers (one set per thread)])
    }
    content((12.2, 5.4), text(size: 14pt, fill: hl)[…])
    content((12.2, 4.8), text(size: 6.5pt, fill: ink)[8 more cores])

    // DRAM
    rect((0, 0), (14, 1.6), fill: grey, stroke: 0.8pt + ink, radius: 0.1)
    content((7, 1.05), text(size: 8pt, weight: "bold")[DRAM — 8 GB unified memory])
    content((7, 0.5), text(size: 7pt, fill: ink)[`device` and `constant` buffers live here; shared by CPU and GPU])

    // arrows
    line((1.65, 3.0), (1.65, 1.6), mark: (start: ">", end: ">"), stroke: 0.8pt + ink)
    line((8.45, 3.0), (8.45, 1.6), mark: (start: ">", end: ">"), stroke: 1.2pt + hl)
    content((8.65, 2.1), anchor: "west", text(size: 7pt, fill: hl)[GPU reads measured at 83.6 GB/s (median)])
  }),
  caption: [Metal's memory spaces on the M2. Registers and threadgroup memory are on the GPU cores; `device`
  and `constant` buffers are in DRAM, which the CPU and GPU share (unified memory). Moving down the figure,
  storage gets larger and slower. Only two of the ten GPU cores are drawn; caches are omitted because we have
  not measured them.],
) <fig:memory>

#block(breakable: false)[#key-idea[
  A dispatch is a *grid* of threads, cut into *threadgroups* (which run on one core and can share threadgroup
  memory), which are cut into *SIMD-groups* of 32 lanes that execute in lockstep. Data lives in *registers*
  (per thread), *threadgroup memory* (per threadgroup), or *device* or *constant* memory (DRAM, shared by
  everyone, including the CPU). Fast storage is small and private; big storage is slow and shared.
]]

= Latency, bandwidth, and parallelism

== Two different speeds

There are two independent ways to say how "fast" memory is, and confusing them is the most common mistake in
performance reasoning.

- *Latency* is how long *one* request takes: from the moment a thread asks for some bytes until they arrive.
  It is measured in seconds (in practice, nanoseconds).
- *Bandwidth* is how many bytes per second the memory system *delivers in total* when it is kept busy. It is a
  kind of *throughput*: the general term for amount of work completed per unit time.

A highway is the classic picture. Latency is how long one car takes to drive from one end to the other.
Bandwidth is how many cars per hour pass a checkpoint. Building more lanes raises bandwidth without making any
single car arrive sooner; raising the speed limit lowers latency. And — this is the crucial point — the highway
only delivers its full bandwidth if it is *full of cars*. One car on an empty eight-lane highway gets superb
latency and terrible throughput.

== Little's law

How full must the highway be? The answer is a result from queueing theory known as *Little's law*. For any
system in a steady state, the average number of items inside the system equals the rate at which items pass
through times the average time each item spends inside. Apply it to memory, with the items being bytes:

$ "bytes in flight" = "bandwidth" times "latency". $ <eq:little>

"Bytes in flight" means bytes that have been requested but have not yet arrived. Read @eq:little backwards and
it is a *requirement*: to sustain a bandwidth $beta$ when every request takes latency $L$, the program must keep
$beta times L$ bytes of requests outstanding at all times. If it keeps fewer, bandwidth drops in proportion,
because the memory system sits partly idle waiting for new requests.

Why is it true? Picture requests issued continuously at a steady rate. Each byte requested now arrives $L$
seconds later, so at any instant the bytes "in the pipe" are exactly those requested during the last $L$
seconds. At rate $beta$, that is $beta times L$ bytes.

*Worked example.* We have *not* measured the M2's memory latency, so for this example we *assume an
illustrative latency of $L = 500$ ns* — a round number of the right general order for a GPU reaching DRAM, used
only to show the method. With our measured bandwidth $beta = 83.6$ GB/s:

$ 83.6 times 10^9 "B/s" times 500 times 10^(-9) "s" = #[41,800] "B" approx 41.8 "KB in flight". $

Our kernels load one `float4` (16 bytes) at a time per thread, so that is

$ #[41,800]\/ 16 approx #[2,600] "loads in flight", $

or about $#[41,800]\/ 512 approx 82$ SIMD-groups each with one full 32-lane load outstanding — roughly 8 per GPU
core. Now look at the other side. A *single* thread that issues one 16-byte load, waits $L$, and issues the next,
achieves

$ (16 "B") / (500 times 10^(-9) "s") = 3.2 times 10^7 "B/s" = 0.032 "GB/s", $

about $1\/#[2,600]$ of the ceiling. Under this assumption, one thread at a time would take $256 "MiB"\/ 0.032
"GB/s" approx 8.4$ seconds to read our 256 MiB test array, rather than about 3 ms.

#block(breakable: false)[#pitfall[
  The 500 ns latency above is an *assumption for illustration*, not a measurement. The method — multiply the
  bandwidth you want by the latency you face — is what to remember. Measuring the actual latency is a good
  project in its own right.
]]

== Why GPUs need so many threads

Little's law explains the GPU's design. A CPU fights latency by *avoiding* it: big caches, prediction, and
running ahead. A GPU *tolerates* latency by having so much other work available that waiting does not matter.
When a SIMD-group issues a load, the GPU core does not wait; it switches to another resident SIMD-group that is
ready to run, and another, and comes back when the data has arrived. This is *latency hiding*, and it only
works if each core has many SIMD-groups resident at once. We use the word *occupancy*, informally, for how full
the cores are with resident SIMD-groups; higher occupancy means more requests can be in flight. (Registers and
threadgroup memory are what limit occupancy: each resident thread needs its share of both.)

Our measurements show this directly. The read kernel lets us fix the number of threads, $N_t$, and have each
thread loop over the array with stride $N_t$ (a *grid-stride loop*, shown in Section 0.9). Reading the same
256 MiB array with different $N_t$ (batched medians from `thread_sweep` in `results/bandwidth.json`; the full
data are in Section 0.10): 256 threads reached only 14.4 GB/s, 4,096 threads 45.2 GB/s, and 16,384 threads
87.3 GB/s. Larger grids, up to $2^20$ threads, gave between 82.3 and 87.7 GB/s.


Too few threads, and the memory system starves: 256 threads reach only about a sixth of the ceiling. Somewhere
between 4,096 and 16,384 threads there are finally enough requests in flight, and beyond that, more threads do
not help — the memory system itself is the limit. The variations above 16K threads (82.3 to 87.7 GB/s) are about
as large as the spread between the five headline rounds of the same read (82.6 to 87.6 GB/s), so we do not read
them as real differences.

Notice that the numbers do not follow our toy estimate exactly. With 256 threads, each holding *one* 16-byte
load in flight, the illustrative 500 ns latency would allow only $256 times 16 "B"\/ 500 "ns" approx 8.2$ GB/s,
yet we measured 14.4 GB/s. So either the real latency is shorter than our assumed 500 ns, or each thread keeps
more than one load in flight (nothing in the read loop forces a thread to wait for one load before *issuing* the
next if, say, the compiler unrolls the loop), or both. We have not measured either, so we do not know which. The
qualitative lesson is solid and is the one to keep: *bandwidth requires parallelism*, and on this machine
"enough" is on the order of ten thousand threads.

#block(breakable: false)[#check[
  If a hypothetical memory system had latency 1 µs and you wanted 50 GB/s from it, how many bytes would need to
  be in flight? How many 16-byte loads? _Answer:_ $50 times 10^9 times 10^(-6) = #[50,000]$ B, i.e. 3,125 loads.
]]

== Coalescing

Parallelism is not enough on its own; the *pattern* of addresses matters too. The memory system does not move
individual bytes. It moves contiguous chunks, and it is most efficient when the 32 lanes of a SIMD-group,
executing one load instruction together, ask for addresses that lie next to each other. When they do, the
hardware can merge the 32 requests into a few large, contiguous transfers. This is called *coalescing*, and an
access pattern with this property is *coalesced*.

Our copy kernel is coalesced by construction. Lane $ell$ of a SIMD-group whose first thread has global index
$g_0$ loads `float4` number $g_0 + ell$, so the 32 lanes together read

$ 32 "lanes" times 16 "B" = 512 "B" $

of *contiguous* memory, from byte $16 g_0$ to byte $16 g_0 + 511$. The grid-stride read kernel keeps this
property at every step of its loop: on iteration $k$, lane $ell$ reads `float4` number $g_0 + ell + k N_t$, so the
SIMD-group still reads one contiguous 512-byte span per step.

Contrast a kernel in which thread $g$ instead reads `float4` number $32 g$. Neighbouring lanes are now $32 times
16 = 512$ bytes apart, and one load instruction touches 32 separate 16-byte pieces spread over about 16 KB. The memory
system moves data in chunks larger than 16 bytes (we have not measured the M2's chunk size, so we do not quote
one), so most of every chunk fetched would be thrown away, and bandwidth spent on unused bytes is wasted. We will
measure the cost of patterns like this in Chapter 1.

#block(breakable: false)[#key-idea[
  To reach the bandwidth ceiling, a kernel needs (1) *enough bytes in flight* — by Little's law,
  bandwidth × latency, which on our M2 took on the order of ten thousand threads — and (2) *coalesced
  accesses*, so that the 32 lanes of each SIMD-group read one contiguous span (512 bytes for 32 `float4`
  loads). Every fast kernel in this book is designed around these two rules.
]]
