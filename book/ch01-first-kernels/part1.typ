// Chapter 1, part 1: objectives, prerequisites, motivation, from Python call to
// running kernel, vector add line by line.
// Every number below comes from results/vector_add.json, results/reduction.json,
// results/softmax.json, or results/bandwidth.json (summary.peak_read_gbps), or is
// arithmetic shown in the text. Listings are verbatim from commit 9cea1a5.
// The generated kernel source in @lst:generated is verbatim program output of a
// throwaway script (shown in @lst:peek-script) run with MLX 0.32.4.
#import "../template.typ": *
#import "@preview/cetz:0.4.2"

= Learning objectives

#objectives(
  [Trace a call to `mx.fast.metal_kernel` from Python down to the Metal function that actually runs: predict
    its generated signature, which address space each argument lands in, and how template arguments become a
    compiled *specialization* with its own name.],
  [Write an *elementwise* kernel with a correctly sized grid and bounds check, compute its arithmetic
    intensity, and turn the measured bandwidth ceiling into a lower bound on its running time.],
  [Explain what a *data race* is and use *threadgroup memory* and `threadgroup_barrier` to make threads of one
    threadgroup cooperate safely.],
  [Implement a parallel *reduction* four ways (serial, tree, SIMD-group intrinsics, many elements per
    thread), reason about its *work* and *span*, and explain why a floating-point sum depends on the order of
    the additions.],
  [Derive the numerically stable *softmax* (subtract the maximum; prove shift invariance), compute it by hand,
    and state when the naive formula overflows in float32 and float16.],
  [Choose between a one-threadgroup-per-row and a one-SIMD-group-per-row design, and tell a *latency-bound*
    kernel from a *bandwidth-bound* one with the time-per-item test.],
  [Read a benchmark plot honestly, including points that are inflated by caches.],
)

= Prerequisites and where this fits

This chapter builds directly on Chapter 0. From there you need the Metal execution model (a *kernel* runs
as a *grid* of *threads*, cut into *threadgroups* of up to 1,024 threads (the largest size used in this book), which the hardware runs as
*SIMD-groups* of 32 lanes in lockstep; Section 0.5), the memory spaces (registers, threadgroup memory,
`device` and `constant` memory in DRAM; Section 0.5), *coalescing* and Little's law (Section 0.6), arithmetic
intensity and the roofline (Section 0.7), and the rules for timing GPU code: MLX is lazy, the first call
compiles, report medians, and say whether a number is a single dispatch or batched (Section 0.8). From the
programming side, you should be able to read C-like code (Metal's shading language is a dialect of C++, and
if you know Java the syntax will look familiar) and Python. No more mathematics is needed than the exponential
function, sums, and the fact that $e^(a - b) = e^a \/ e^b$.

*Where this fits.* The project builds attention kernels for Apple Silicon in eight milestones. M0 measured
the machine: our M2 reads memory at a median of 83.6 GB/s (`results/bandwidth.json`,
`summary.peak_read_gbps`), and that number is the ruler for everything that follows. *M1 (this chapter)
writes the toolbox*: an elementwise kernel, reductions, and softmax. M2 derives attention and writes a naive
decode kernel; M3 makes it fast with online softmax and split-K ("flash decoding"); M4 adds a paged KV cache;
M5 a quantized KV cache; M6 multi-head latent attention; M7 runs our kernels inside a small language model.

Why these three kernels? Because attention, which Chapter 2 derives properly, is built from exactly these
pieces. For one query vector $q$ and stored key vectors $k_1, dots, k_L$, attention computes the *scores*
$s_j = q dot k_j$ (each a dot product: an elementwise multiply followed by a *sum reduction*), turns the
scores into weights with a *softmax*, and returns a weighted sum of value vectors (another reduction).
*Attention is a softmax over dot products.* If you can write a fast reduction and a fast, numerically safe
softmax, the rest of the book is about arranging them well.

= Motivation <sec:ch1-motivation>

Writing a GPU kernel that produces the right answer is the easy part. Here is what is at stake in this
chapter, measured on our machine (all batched timings, `results/reduction.json` and `results/softmax.json`).

*The same sum, twelve times apart.* Summing $2^24 = #[16,777,216]$ float32 numbers means reading
$2^24 times 4 = #[67,108,864]$ bytes (64 MiB) and doing about one addition per number. We wrote four kernels for
this job. The first, in which one thread per threadgroup adds up 256 values one after the other, took a median
of 9.31 ms per sum, a bandwidth of 7.2 GB/s. The third, which lets the 32 lanes of each SIMD-group add their
values together in hardware, took 0.770 ms, or 87.2 GB/s. The arithmetic is essentially the same. (Any way of
combining $n$ values into one with a binary operation uses exactly $n - 1$ operations, because each operation
turns two values into one.) Yet

$ (9.31 "ms") / (0.770 "ms") approx 12.1. $

Put differently: in the time the first version needs for one sum, the GPU could have read the whole 64 MiB
array about twelve times. The fast version is also slightly *above* our 83.6 GB/s read ceiling (by about 4%);
the ceiling is a median of noisy measurements, not a law of physics, and @sec:ch1-results
discusses every point that exceeds it.

*Half the bytes, the same time.* Softmax (defined later in this chapter) normalizes each row of a matrix.
We timed our first softmax kernel, which assigns one threadgroup to each row, on $2^22 = #[4,194,304]$ elements
arranged as rows of 128. In float32 it took 451.5 µs per call. In float16, where every element is half as
large, it took 451.7 µs: the same time for half the bytes, so the effective bandwidth fell from 74.3 to
37.1 GB/s. Across row lengths from 32 to 1024 the float16 version stayed between 36.2 and 37.1 GB/s. A
redesign that gives each row to a single SIMD-group brought the same float16 job down to 165.9 µs, about
$451.7 \/ 165.9 approx 2.7$ times faster. When halving the bytes does not halve the time, *memory is not the
bottleneck*. Learning to see that from the numbers, and what to do about it, is one of the main lessons of
this chapter.

#block(breakable: false)[#key-idea[
  Two kernels can perform identical arithmetic on identical data and differ in speed by an order of
  magnitude. The difference is *how the work is spread over threads* and *how long threads wait for each
  other*. This chapter is about learning to see those costs before you measure them, and to confirm them
  when you do.
]]

We start with the plumbing: what exactly happens between a line of Python and a kernel running on the GPU.

= From Python call to running kernel <sec:from-python>

In Chapter 0 we used `mx.fast.metal_kernel` as a black box that turns a kernel *body* into a runnable GPU
function. In this chapter we open the box, because every kernel we write depends on what MLX generates around
our code: the names our body may use, the types of the pointers, the address spaces, and how template
arguments get compiled. @fig:pipeline gives the whole path; the subsections walk through it.

#figure(
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let ink = rgb("#52514e")
    let hl = rgb("#2a78d6")
    let hl-soft = rgb("#e8f1fb")
    let grey = rgb("#f3f2ee")
    let w = 4.3
    let h = 1.45
    let box-at(x, y, fill, title, body) = {
      rect((x, y), (x + w, y + h), fill: fill, stroke: 0.6pt + ink, radius: 0.08)
      content((x + w / 2, y + h - 0.32), text(size: 7.6pt, weight: "bold", title))
      content((x + w / 2, y + 0.5), box(width: (w - 0.25) * 1cm, { set par(justify: false); show raw: set text(size: 6.6pt); align(center, text(size: 7pt, body)) }))
    }
    // top row, left to right
    box-at(0, 2.6, grey, [1. Source file], [`kernels/vector_add.metal`: comments, then `// @@body`])
    box-at(4.95, 2.6, grey, [2. Loader], [`load_kernel_source(name)` returns the `(header, body)` strings])
    box-at(9.9, 2.6, grey, [3. Kernel object], [`mx.fast.metal_kernel(…)` with name, parameter names, body, header])
    // bottom row, right to left
    box-at(9.9, 0, hl-soft, [4. Call], [`kernel(inputs, template, grid, threadgroup, …)`])
    box-at(4.95, 0, hl-soft, [5. Generate + compile], [full Metal source with a specialized name; compiled once per name])
    box-at(0, 0, hl-soft, [6. Dispatch], [GPU runs `grid` threads in threadgroups; they fill the outputs])
    // arrows
    let arr = (mark: (end: ">"), stroke: 0.8pt + ink)
    line((w, 2.6 + h / 2), (4.95, 2.6 + h / 2), ..arr)
    line((4.95 + w, 2.6 + h / 2), (9.9, 2.6 + h / 2), ..arr)
    line((9.9 + w / 2, 2.6), (9.9 + w / 2, h), ..arr)
    line((9.9, h / 2), (4.95 + w, h / 2), ..arr)
    line((4.95, h / 2), (w, h / 2), ..arr)
    // annotations
    content((7.1, 2.3), text(size: 6.8pt, fill: ink)[steps 1–3 happen once, when `ops/basics.py` is imported])
    content((7.1, -0.35), text(size: 6.8pt, fill: hl)[steps 4–6 happen per call; 5–6 run when the result is evaluated (MLX is lazy)])
  }),
  caption: [From a `.metal` file to a running kernel. The top row builds a kernel object once; the bottom row
  is what each call does. Because MLX is lazy (Section 0.8), the call in step 4 only records the operation;
  source generation, compilation (the first time a given specialization is needed) and dispatch happen when
  the output is evaluated.],
) <fig:pipeline>

== The source file and the loader

We keep every kernel in a real `.metal` file so that it can be read in an editor with syntax highlighting. MLX,
however, wants two strings: a *header* (helper functions and constants, pasted above the kernel function) and
a *body* (the statements that every thread executes; MLX writes the function signature itself). The loader
from Chapter 0 cuts the file at two marker comments, `// @@header` and `// @@body`. At commit `9cea1a5` it
gained one more feature, which the reductions in this chapter rely on: *includes*.

#code-listing("src/metal_attention/ops/_loader.py", lines: "28–69")[#numbered(28)[
````python
_HEADER = "// @@header"
_BODY = "// @@body"


_INCLUDE = "// @@include "


def _split(name: str) -> tuple[str, str]:
    text = (KERNEL_DIR / f"{name}.metal").read_text()
    if _BODY not in text:
        if _HEADER not in text:
            return "", text  # body-only file
        pre, body = text, ""  # header-only file (a shared helper)
    else:
        pre, body = text.split(_BODY, 1)
    header = pre.split(_HEADER, 1)[1] if _HEADER in pre else ""
    return header, body


def _expand(header: str, seen: set[str]) -> str:
    out = []
    for line in header.splitlines():
        if line.strip().startswith(_INCLUDE):
            dep = line.strip()[len(_INCLUDE):].strip()
            if dep not in seen:
                seen.add(dep)
                out.append(f"// ---- begin {dep}.metal ----")
                out.append(_expand(_split(dep)[0], seen))
                out.append(f"// ---- end {dep}.metal ----")
        else:
            out.append(line)
    return "\n".join(out)


@lru_cache(maxsize=None)
def load_kernel_source(name: str) -> tuple[str, str]:
    """Return ``(header, body)`` for ``kernels/<name>.metal``."""
    header, body = _split(name)
    if not body.strip():
        raise ValueError(f"{name}.metal has no `{_BODY}` section")
    header = _expand(header, {name})
    return header.strip("\n") + "\n", body.strip("\n") + "\n"
````
]] <lst:loader>

`_split` (lines 35–44) handles three kinds of file. A file with neither marker is all body. A file with a
header marker but no body marker is a *shared helper*: it has a header and nothing else. A normal kernel file
is split at the first `// @@body`; whatever follows `// @@header` (if present) is the header, and everything
before that marker, typically the explanatory comments at the top of the file, is dropped. That is why the
explanatory comments at the top of each `.metal` file never reach the compiler. Comments inside the header or
body sections are passed through unchanged.

`_expand` (lines 47–59) implements the `// @@include` mechanism. Walking the header line by line, it replaces
a line `// @@include reduce_common` with the header of `reduce_common.metal`, bracketed by
`// ---- begin …` and `// ---- end …` comments so that the generated source shows where the pasted text came
from. The call is recursive, so an included file may include others, and the set `seen` (which starts with the
kernel's own name, line 68) makes each file appear at most once, which also stops an include cycle from looping
forever. This is the C preprocessor's `#include` in miniature, done in Python because `mx.fast.metal_kernel`
compiles a single string and has no file system to include from. All four reduction kernels and the softmax
kernel include `reduce_common.metal`, so a helper is written once and used everywhere.

Finally, `load_kernel_source` (lines 62–69) refuses a file with an empty body (a shared helper cannot be
launched on its own), and returns both strings stripped of leading and trailing blank lines with one final
newline. `@lru_cache` means each kernel file is read and expanded once per process.

== Building the kernel object

The wrapper module for this chapter, `ops/basics.py`, builds every kernel object once, at import time, with
this helper:

#code-listing("src/metal_attention/ops/basics.py", lines: "14–18")[#numbered(14)[
````python
def _kernel(name: str, inputs: list[str], outputs: list[str] = ["out"]):
    header, body = load_kernel_source(name)
    return mx.fast.metal_kernel(
        name=name, input_names=inputs, output_names=outputs, source=body, header=header
    )
````
]] <lst:basics-kernel>

The five arguments of `mx.fast.metal_kernel` that we use are:

- `name`: a base name for the kernel. MLX builds the real function name from it (we will see how).
- `input_names` and `output_names`: the *parameter names* of the generated function, in order. These are
  the only names our body can use for its data. For vector add they are `["a", "b", "n"]` and `["out"]`.
- `source`: the body. Despite the argument's name, this is not a whole program, only the statements inside
  the function.
- `header`: text pasted above the function, for helpers.

`mx.fast.metal_kernel` also takes `ensure_row_contiguous` (default `True`), which we keep at its default and
discuss below, and two more arguments we leave at their defaults: `atomic_outputs` and `compile_options`. The
latter selects the compiler's math mode; its default, `"safe"`, is documented to keep IEEE behavior for special
values such as $exp(-infinity) = 0$, which the SIMD-group softmax of @sec:ch1-softmax-simd relies on. Nothing is compiled at this point; the call returns a Python object that remembers the strings.

== What MLX generates: a real example

The best way to understand the generated code is to look at it. Calling a kernel object with `verbose=True`
makes MLX print the full Metal source it generates. The script in @lst:peek-script builds the vector-add
kernel exactly as `ops/basics.py` does, then runs it on an 8-element float32 input with `verbose=True`. It is
a throwaway script written for this chapter, not part of the repository.

#code-listing("(throwaway script, not in the repository)", caption: [A script that prints the source MLX
  generates for the vector-add kernel. Run from the repository root with `src` on the Python path; MLX
  0.32.4.])[
````python
import mlx.core as mx
from metal_attention.ops._loader import load_kernel_source

header, body = load_kernel_source("vector_add")
kernel = mx.fast.metal_kernel(name="vector_add", input_names=["a", "b", "n"],
                              output_names=["out"], source=body, header=header)
a = mx.arange(8).astype(mx.float32)          # [0, 1, ..., 7]
b = mx.full((8,), 10.0)                      # [10, 10, ..., 10]
(out,) = kernel(inputs=[a, b, 8], template=[("T", mx.float32)],
                grid=(256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(8,)], output_dtypes=[mx.float32], verbose=True)
print(out.tolist())
````
] <lst:peek-script>

Its complete output, copied verbatim (the line numbers are ours, added for reference):

#code-listing("(program output)", caption: [Complete output of @lst:peek-script, verbatim. Lines 2 and 20 are
  Markdown code fences that MLX prints around the generated source. The last line is the result
  printed by the script.])[#numbered(1)[
````text
Generated source code for `vector_add`:
```

template <typename T>
[[kernel]] void custom_kernel_vector_add__float_float_float_int32_ts_float(
  const device float* a [[buffer(0)]],
  const device float* b [[buffer(1)]],
  const constant int32_t& n [[buffer(2)]],
  device float* out [[buffer(3)]],
  uint3 thread_position_in_grid [[thread_position_in_grid]]) {
uint i = thread_position_in_grid.x;
if (i < uint(n)) {
    out[i] = a[i] + b[i];
}

}

template [[host_name("custom_kernel_vector_add__float_float_float_int32_ts_float")]] [[kernel]] decltype(custom_kernel_vector_add__float_float_float_int32_ts_float<float>) custom_kernel_vector_add__float_float_float_int32_ts_float<float>;

```
[10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]
````
]] <lst:generated>

The result is right: $a_i + b_i = i + 10$ for $i = 0, dots, 7$. Now read the generated source line by line.

*Line 3, the header slot.* MLX pastes the header above everything else. `vector_add.metal` has no
`// @@header` marker, so its header is empty, and nothing but a blank line appears here. For a reduction kernel
this is where the expanded `reduce_common.metal` would go.

*Line 4, `template <typename T>`.* The kernel is a C++ *function template*: a function with a type parameter
`T` that is filled in at compile time, like a generic method `<T> void f(...)` in Java or a polymorphic
function in OCaml, except that C++ compiles a *separate copy* of the function for every type it is used with.
The `T` comes from our `template=[("T", mx.float32)]` argument. (Notice that the body of vector add never
mentions `T`: the element type is already spelled out in the generated pointer types. Kernels that must name
the element type themselves, for example to convert a float32 result back to the input type in softmax, do
use it.)

*Line 5, the kernel declaration.* `[[kernel]]` is a Metal *attribute* marking a function that can be launched
from the CPU as a grid of threads; it must return `void`, because threads communicate results only by writing
memory. The long name is built by MLX; we decode it below.

*Lines 6–9, one parameter per input and output, in order.* This is where `input_names` and `output_names`
went:

- `a` and `b` are `const device float*`: pointers into the `device` address space (DRAM, Section 0.5) that the
  kernel may only read (`const`). The element type is `float` because we passed float32 arrays.
- `n` was a plain Python integer in `inputs`. MLX passed it as a 32-bit integer, `int32_t`, by `const`
  reference (`&`) in the `constant` address space. This is why the body compares against `uint(n)`: `n` is
  signed, and the cast avoids comparing a signed number with the unsigned `i`.
- `out` is `device float*`, without `const`: the one buffer the kernel writes.
- Each parameter carries `[[buffer(k)]]`, the slot number through which the CPU side binds that argument:
  inputs first, in the order of `input_names`, then outputs.

*Line 10, the position variable.* Our body uses `thread_position_in_grid`, so MLX declared it as a parameter
with the attribute of the same name, which tells Metal to fill it with each thread's grid position. MLX adds
only the position variables that the body mentions (Section 0.5). The type is `uint3`, a vector of three
unsigned integers, because grids can be three-dimensional; with our 1-D grid we read `.x`.

*Lines 11–14, our body*, pasted verbatim inside the braces of the function (followed by a blank line and, on
line 16, the function's closing brace).

*Line 18, explicit instantiation.* A template is not code until it is instantiated with concrete types. This
line instantiates the kernel with `T = float` and gives the resulting function a *host name* (`host_name`):
the name under which the CPU-side code looks up and launches the compiled function. `decltype(…)` is C++ for
"the type of this expression", here the type of the instantiated function. You never write this line; it is
the reason the generated function can be found and launched at all.

=== Decoding the specialized name

The name `custom_kernel_vector_add__float_float_float_int32_ts_float` encodes more than our base name. To see
what, we ran the same kind of script with other inputs and compared the names MLX printed
(@tab:kernel-names).

#figure(
  {
    set text(size: 8.4pt)
    table(
      columns: (auto, auto),
      align: (left, left),
      stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
      inset: (x: 5pt, y: 4pt),
      table.header([*Call*], [*Generated kernel name*]),
      [vector add, float32, $n = 8$], [`custom_kernel_vector_add__float_float_float_int32_ts_float`],
      [vector add, float16, $n = 8$], [`custom_kernel_vector_add__float16_t_float16_t_float16_t_int32_ts_float16_t`],
      [vector add, float32, $n = 4$], [`custom_kernel_vector_add__float_floatc_floatc_int32_ts_float`],
      [`reduce_simd`, float32, OP = 0], [`custom_kernel_reduce_simd__float_0_float_int32_ts_float`],
      [`reduce_simd`, float32, OP = 1], [`custom_kernel_reduce_simd__float_1_float_int32_ts_float`],
    )
  },
  caption: [Kernel names printed by MLX 0.32.4 with `verbose=True` for five calls. The `reduce_simd` calls
  used an 8-element float32 input and `template=[("T", mx.float32), ("OP", op)]`.],
) <tab:kernel-names>

Reading the rows against each other, the pattern is: the prefix `custom_kernel_`, the base name, then the
*values of the template arguments* (`float`; or `float` and `0`), then one piece per input (`float` for `a`,
`float` for `b`, `int32_ts` for the scalar `n`), then the output type. A float16 input shows up as
`float16_t`, and an input that MLX placed in the `constant` address space gets a `c` appended (`floatc`):
with four elements, the vector-add inputs are bound as `const constant float*` instead of
`const device float*`. That is the address-space rule from Chapter 0: in MLX 0.32.4, inputs with fewer than 8
elements go to `constant` memory. It is also Bug 5 of `PROGRESS.md`, which the Bugs and lessons section of this
chapter (@sec:ch1-bugs) recalls. We have described the naming pattern only as far as these five observations show it; MLX's exact
naming rules are an implementation detail that we do not rely on.

The point of the name is identity. Two calls that differ in a template value (`OP = 0` versus `OP = 1`), an
input type, or an input's address space produce *different functions*, with different names, and each is
compiled separately. We call each of these compiled variants a *specialization* of the kernel.

#block(breakable: false)[#key-idea[
  `mx.fast.metal_kernel` does not compile "your kernel"; it compiles one *specialization* per distinct
  combination of template values, input types and input address spaces, each with its own generated name.
  When something works for large inputs and fails for tiny ones, suspect a different specialization:
  print it with `verbose=True`.
]]

== Template parameters

The `template` argument is a list of `(name, value)` pairs. Each pair becomes a C++ template parameter of the
kernel: a `Dtype` value such as `mx.float32` becomes a type parameter (`typename T`, instantiated as `float`),
and an integer such as `("OP", 0)` becomes an integer parameter (the reductions' generated kernel is declared
`template <typename T, int OP>`). In MLX 0.32.4 the values must be dtypes, integers or booleans; passing a
string such as `"half4"` raises `Invalid template argument` (Bug 1 of `PROGRESS.md`, from Chapter 0). If you
need a derived type, write it inside the kernel, as in `using T4 = vec<T, 4>;`.

Why make something a template parameter rather than an ordinary input? Because a template value is a
*compile-time constant*. In the reductions, `OP` selects sum or max, and the helper
`reduce_combine<OP>(a, b)` is written as `OP == OP_SUM ? a + b : metal::max(a, b)`. With `OP` known to the
compiler, the comparison can be decided before the program runs and the untaken branch removed from the
compiled code (the comment in `reduce_common.metal` relies on exactly this): one source file serves both
operations, and neither pays for a run-time test of which one it is. An ordinary input like
`n`, in contrast, is known only when the kernel runs, so code depending on it must be general. Integer template
parameters can also size arrays, which ordinary inputs cannot; the SIMD-group softmax later in this chapter
uses that to keep a whole row in registers. The price is compilation: every new template value is a new
specialization to compile.

== Compilation, caching, and the first call

*Just-in-time (JIT) compilation* means compiling a program while the application runs, at the moment the
code is first needed, rather than ahead of time. `mx.fast.metal_kernel` works this way: the Metal compiler
is invoked while our Python program runs (macOS runs it in a helper process, `MTLCompilerService`). The first evaluation that needs a specialization pays for generating and
compiling it; later calls that need the same specialization reuse the compiled function. This is why the
benchmarking rules of Chapter 0 insist on *warmup* calls before timing (Section 0.8): the first call of each
specialization measures the compiler, not the kernel. Our benchmarks call each kernel at least three times
before timing it.

Two consequences are worth remembering. First, a benchmark sweep that changes a template value at every step
(for example the row-length parameter of the SIMD-group softmax) compiles a new specialization at every step,
and must warm up each one. Second, a tiny test input (fewer than 8 elements) is compiled into a *different*
specialization from the large inputs in a benchmark, so a passing benchmark does not prove that the tiny case
compiles, and vice versa. Our test suite therefore includes tiny shapes.

== Grid, threadgroups, and outputs

Calling the kernel object takes the arguments we have already met in Chapter 0:

- `inputs`: arrays and Python scalars, in the order of `input_names`.
- `grid`: the *total number of threads* in each of the three dimensions. MLX passes it to Metal's
  `dispatchThreads`. It is *not* a number of threadgroups.
- `threadgroup`: the number of threads per threadgroup in each dimension.
- `output_shapes` and `output_dtypes`: MLX *allocates* the outputs before the kernel runs; the kernel only
  fills them.
- `template`, discussed above, and `verbose`, which prints the generated source.

There is one more option, `init_value`. By default the output arrays are *uninitialized*: they contain
whatever bytes happened to be in that memory. If `init_value` is given, MLX first fills every output element
with it. None of our kernels uses it, which puts an obligation on us:

#pitfall[
  Every element of an output must be written by some thread, because nothing else writes it. A kernel that
  skips some elements (for example because the grid was sized too small) does not fail; it returns garbage in
  those positions, and the garbage may even look plausible if that memory last held a similar array. Size the
  grid to cover all outputs, and test with sizes that are not multiples of the threadgroup size.
]

*`ensure_row_contiguous`.* An MLX array is a block of memory plus a *shape* and *strides* that say how
to find element $(i, j, dots)$ in it. Some operations, a transpose for instance, produce a *view* whose
elements are not stored in plain row-major order. With `ensure_row_contiguous=True` (the default, which we
keep), MLX copies any such input into a fresh *row-contiguous* array, stored row after row with no gaps, before
the kernel runs. Our kernels can then treat every input as a flat array and compute addresses with simple
arithmetic: element $(r, c)$ of a matrix with `cols` columns is at flat index $r dot "cols" + c$, which is
exactly what the softmax kernels assume. The cost is a possible extra copy, which never happens in our
benchmarks because their inputs are freshly created and already contiguous. (If you turn the option off,
your kernel must handle strides itself; when the body mentions, say, `a_shape`, MLX adds a parameter
`const constant int* a_shape` to the signature. We checked this with a small experiment; this book does not
use it.)

#block(breakable: false)[#check[
  You call the vector-add kernel object with float16 inputs of 1,000 elements. (a) What is the type of
  parameter `a` in the generated signature? (b) Is it a new specialization compared with the float32 call of
  @lst:generated? (c) What about float16 inputs of 3 elements?
  _Answer:_ (a) `const device float16_t*`. (b) Yes: a different input type gives a different name
  (@tab:kernel-names), so a separate compilation. (c) Another one: with fewer than 8 elements the inputs are
  bound in the `constant` address space.
]]

= Vector add, line by line <sec:vadd>

Every GPU programming course begins with vector add, $c_i = a_i + b_i$, and so do we. It is an *elementwise*
operation: each output element depends only on the input elements at the same index, so all of them can be
computed independently and in any order. That makes it the perfect first kernel: no thread ever needs
anything from another thread.

== The kernel

#code-listing("src/metal_attention/kernels/vector_add.metal", lines: "1–14")[#numbered(1)[
````cpp
// vector_add.metal — the "hello world" of GPU programming.
//
// One thread per output element: thread i computes out[i] = a[i] + b[i].
// The grid is rounded up to a multiple of the threadgroup size, so the last
// threadgroup may contain threads whose index is past the end of the arrays;
// the bounds check makes those threads do nothing.
//
// Template: T (element type). Inputs: a, b (T, length n), n (int).

// @@body
uint i = thread_position_in_grid.x;
if (i < uint(n)) {
    out[i] = a[i] + b[i];
}
````
]] <lst:vadd-metal>

That is the whole file. Lines 1–8 are comments that the loader drops; line 10 is the body marker; lines 11–14
are the body you saw pasted into @lst:generated.

*Line 11* reads this thread's global index. There is no loop over the array anywhere: the GPU runs this body
once per thread, and the grid provides the loop (Section 0.5). Thread 0 handles element 0, thread 1 element 1,
and so on.

*Line 12* is the *bounds check*: a test that keeps a thread from touching memory past the end of an array.
It is needed because the grid can be larger than $n$, as the wrapper below makes it, and a thread with
$i >= n$ must do nothing. Without the check, those threads would read past the end of `a` and `b` (whatever
lies there) and, worse, write past the end of `out`, corrupting memory that belongs to some other array. Metal
does not check array bounds for you: there is no `ArrayIndexOutOfBoundsException` on the GPU.

*Line 13* does the work: two loads, one add, one store. The types of `a`, `b`, `out` come from the generated
signature, so the same line adds `float`s or `float16_t`s (Metal's `half`).

== The wrapper

#code-listing("src/metal_attention/ops/basics.py", lines: "21–40")[#numbered(21)[
````python
def _ceil_to(x: int, m: int) -> int:
    return (x + m - 1) // m * m


# ----------------------------------------------------------------- vector add
_vadd = _kernel("vector_add", ["a", "b", "n"])


def vector_add(a: mx.array, b: mx.array, threadgroup: int = 256) -> mx.array:
    assert a.shape == b.shape and a.dtype == b.dtype
    n = a.size
    (out,) = _vadd(
        inputs=[a, b, n],
        template=[("T", a.dtype)],
        grid=(_ceil_to(n, threadgroup), 1, 1),
        threadgroup=(threadgroup, 1, 1),
        output_shapes=[a.shape],
        output_dtypes=[a.dtype],
    )
    return out
````
]] <lst:vadd-py>

*Line 26* builds the kernel object once, at import. The output name defaults to `"out"` (@lst:basics-kernel).

*Line 30* checks that the two inputs match. Elementwise addition of arrays of different shapes or types is not
what this kernel does, and failing loudly here is better than reading past the end of the shorter array.

*Line 31* takes `n = a.size`, the total number of elements, whatever the shape. Because the inputs are
row-contiguous (`ensure_row_contiguous=True`), a 2-D array can be treated as one flat run of `n` elements, and
*line 37* gives the output the same shape as `a`: element $i$ of the flat output is element $i$ of the flat
inputs, in row-major order, for any shape.

*Line 35* sizes the grid: $n$ rounded *up* to a multiple of the threadgroup size,
$ceil(n \/ 256) dot 256$, computed by `_ceil_to` (lines 21–22) with integer arithmetic. Rounding up guarantees
that every element has a thread (so every output is written, as the pitfall above demands); the bounds check
takes care of the extra threads.

*Worked example: $n = 1000$.* The grid is $ceil(1000 \/ 256) dot 256 = 4 dot 256 = 1024$ threads in 4
threadgroups. Threads 0–999 each add one pair; threads 1000–1023, all in threadgroup 3, fail the bounds check
and exit. Which SIMD-groups are affected? Threadgroup 3 covers threads 768–1023, and its SIMD-group 7 covers
threads $768 + 7 dot 32 = 992$ through 1023. So lanes 0–7 of that SIMD-group (threads 992–999) do work and
lanes 8–31 (threads 1000–1023) do not; every other SIMD-group in the grid is fully active.
@fig:vadd-grid draws it. Only that one SIMD-group *diverges* (its lanes take different sides of the `if`,
Section 0.5), and only for one short statement, so the cost of the bounds check is negligible. The 24 idle
threads are $24 \/ 1024 approx 2.3%$ of the grid; for large $n$ the waste is at most 255 threads out of
millions.

#figure(placement: auto,
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let hl = rgb("#2a78d6")
    let hl-soft = rgb("#e8f1fb")
    let grey = rgb("#f3f2ee")
    let ink = rgb("#52514e")
    let idle = rgb("#d4d3ce")
    // Row 1: 4 threadgroups
    content((7, 7.55), text(size: 8.5pt, weight: "bold")[$n = 1000$: grid of 1024 threads = 4 threadgroups × 256])
    let tg-ranges = ("0–255", "256–511", "512–767", "768–1023")
    for k in range(4) {
      let x0 = 0.2 + k * 3.45
      let is-hl = k == 3
      rect((x0, 6.15), (x0 + 3.25, 6.95),
        fill: if is-hl { hl-soft } else { grey },
        stroke: if is-hl { 1.2pt + hl } else { 0.5pt + ink })
      content((x0 + 1.625, 6.55), text(size: 7.5pt)[TG #k: threads #tg-ranges.at(k)])
    }
    // zoom lines TG3 -> row 2
    line((0.2 + 3 * 3.45, 6.15), (0.2, 4.65), stroke: (paint: hl, thickness: 0.5pt, dash: "dashed"))
    line((0.2 + 3 * 3.45 + 3.25, 6.15), (13.8, 4.65), stroke: (paint: hl, thickness: 0.5pt, dash: "dashed"))
    // Row 2: TG3 as 8 SIMD-groups
    for k in range(8) {
      let x0 = 0.2 + k * 1.7
      let is-hl = k == 7
      rect((x0, 3.85), (x0 + 1.6, 4.65),
        fill: if is-hl { hl-soft } else { grey },
        stroke: if is-hl { 1.2pt + hl } else { 0.5pt + ink })
      content((x0 + 0.8, 4.25), text(size: 7pt)[SG #k])
    }
    content((7, 5.05), box(fill: white, inset: 2pt, text(size: 7.2pt, fill: ink)[Threadgroup 3: SG 0–6 fully active; SG 7 = threads 992–1023]))
    // zoom lines SG7 -> row 3
    line((0.2 + 7 * 1.7, 3.85), (0.2, 2.35), stroke: (paint: hl, thickness: 0.5pt, dash: "dashed"))
    line((0.2 + 7 * 1.7 + 1.6, 3.85), (13.8, 2.35), stroke: (paint: hl, thickness: 0.5pt, dash: "dashed"))
    // Row 3: 32 lanes, 0-7 active
    let w = 13.6 / 32
    for l in range(32) {
      let x0 = 0.2 + l * w
      rect((x0, 1.75), (x0 + w, 2.35),
        fill: if l < 8 { hl } else { idle },
        stroke: 0.4pt + ink)
      if calc.rem(l, 4) == 0 or l == 31 {
        content((x0 + w / 2, 1.5), text(size: 6pt, fill: ink)[#l])
      }
    }
    content((0.2 + 4 * w, 1.0), text(size: 7.2pt, fill: hl, weight: "bold")[lanes 0–7: threads 992–999 add])
    content((0.2 + 20 * w, 1.0), text(size: 7.2pt, fill: ink)[lanes 8–31: threads 1000–1023 fail $i < n$, do nothing])
  }),
  caption: [The grid for `vector_add` with $n = 1000$ and threadgroups of 256. Only SIMD-group 7 of
  threadgroup 3 straddles the end of the data: its first 8 lanes do the addition, its last 24 lanes fail the
  bounds check. (Thread 1000, which in the copy example of Chapter 0 was lane 8 of the same SIMD-group, is here the
  first idle thread.)],
) <fig:vadd-grid>

*Why 256 threads per threadgroup?* Vector add has no cooperation between threads, so the threadgroup size is
mostly a scheduling choice. Three things constrain it. It should be a multiple of 32, so that no SIMD-group is
partly empty by construction. It must not exceed the hardware limit (1,024 is the largest any kernel in this
repository uses). And it should be large enough that each GPU core has plenty of SIMD-groups to switch between
while loads are in flight (Section 0.6). 256 satisfies all three and is the size our Chapter 0 probes used;
we did not sweep the threadgroup size for vector add, so we make no claim that 256 is optimal, only that the
results below reach the bandwidth ceiling with it.

#block(breakable: false)[#check[
  With $n = #[70,000]$ and threadgroups of 256: how many threads and threadgroups are launched, how many threads
  are idle, and which SIMD-group (if any) diverges?
  _Answer:_ $ceil(70000\/256) = 274$ threadgroups, $274 dot 256 = #[70,144]$ threads, $144$ idle. The last
  element, 69,999, is local index $#[69,999] - 273 dot 256 = 111$ of threadgroup 273, in SIMD-group
  $floor(111\/32) = 3$ at lane 15. So SIMD-group 3 of threadgroup 273 diverges (16 active lanes, 16 idle) and
  SIMD-groups 4–7 of that threadgroup are entirely idle: $16 + 4 dot 32 = 144$. ✓
]]

== Memory access: coalesced by construction

Consider one SIMD-group of 32 consecutive threads, $g_0, g_0 + 1, dots, g_0 + 31$. When they execute the load
`a[i]` together, they ask for 32 consecutive float32 elements: $32 times 4 = 128$ contiguous bytes. The same is
true for `b[i]` and for the store to `out[i]`. Accesses where neighbouring lanes touch neighbouring addresses
are *coalesced* (Section 0.6): the memory system can serve them with a few wide transfers instead of 32
separate ones. In float16 each SIMD-group touches 64 contiguous bytes per array.

The copy probe of Chapter 0 loaded a `float4` (16 bytes) per thread so that one SIMD-group moved 512 bytes per
instruction. Vector add uses plain scalar loads. As the results below show, at large sizes it still reaches the
bandwidth ceiling, so for this kernel scalar coalesced loads were enough. (We did not write a `float4` vector
add to compare; the reductions later in this chapter do test wider loads.)

== How fast can it possibly be?

Chapter 0 worked out vector add's arithmetic intensity (Section 0.7); briefly: per element, one addition
($W = n$ FLOPs) and three memory accesses of 4 bytes each in float32 ($Q = 12 n$ bytes: read $a_i$, read
$b_i$, write $c_i$), so

$ I = W / Q = n / (12 n) = 1 / 12 approx 0.083 "FLOP/byte", $

far to the left of the ridge point of Chapter 0. Vector add is *memory-bound* beyond any doubt: its speed is the speed
of moving bytes. In float16, $Q = 6n$ and $I = 1\/6$.

For a memory-bound kernel the useful form of the roofline is a lower bound on time,

$ T >= Q / beta = (12 n) / beta, $ <eq:vadd-tmin>

with $beta = 83.6$ GB/s, our measured read ceiling. For the largest size we ran, $n = 2^26 = #[67,108,864]$
float32 elements, $Q = 12 dot 2^26 = #[805,306,368]$ bytes, and

$ T >= (#[805,306,368] "B") / (83.6 times 10^9 "B/s") approx 9.63 "ms". $

The kernel's measured single-dispatch median was 9.40 ms (85.6 GB/s). That is about 2% *faster* than the
"lower bound", at a size (768 MiB moved) far too large for any cache to hold. The resolution is that
$beta = 83.6$ GB/s is the median of our *read* probe, not a physical limit: individual rounds of the probe ran
above it (Chapter 0), and a kernel that mixes reads and writes need not be limited in exactly the same way. We
read the result as "vector add runs *at* the measured ceiling", and we keep @eq:vadd-tmin as a yardstick, not
as an inviolable bound.

#pitfall[
  Report the bytes you used in a bandwidth number. Our vector-add figures count $Q = 3 n dot "itemsize"$, the
  *compulsory* traffic (each input read once, the output written once). If the hardware moved more (for
  example, if writing part of a cache line forced a read of the rest), the true traffic would be higher and
  our GB/s figure would understate it; if a cache served some reads, it would overstate it.
]

== Results

The benchmark (`bench/vector_add.py`) times our kernel and MLX's own `a + b` (the built-in elementwise add,
which we call `mx.add`) for $n = 2^12$ to $2^26$ in float32 and float16, in both single-dispatch and batched
mode (Section 0.8). @fig:vector-add plots the batched numbers; @tab:vadd lists float32 in full, with the time
@eq:vadd-tmin would allow.

#figure(
  placement: auto,
  image("../../results/plots/m1_vector_add.svg", width: 88%),
  caption: [Vector add, batched mode: effective bandwidth $3 n dot "itemsize" \/ T$ for our kernel (solid) and
  `mx.add` (dashed), float32 and float16. The dotted line is our measured read ceiling, 83.6 GB/s. Points above
  it at mid sizes are cache-inflated (see text). Data: `results/vector_add.json`.],
) <fig:vector-add>

#figure(placement: auto,
  {
    set text(size: 8.4pt)
    table(
      columns: (auto, auto, auto, auto, auto, auto),
      align: (right, right, right, right, right, right),
      stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
      inset: (x: 5pt, y: 3.4pt),
      table.header([$n$], [$Q$ (bytes)], [$Q \/ beta$ (µs)], [ours, single], [ours, batched], [`mx.add`, batched]),
      [$2^12$], [49,152], [0.59], [268.8 µs (0.2)], [26.8 µs (1.8)], [21.1 µs (2.3)],
      [$2^14$], [196,608], [2.35], [252.2 µs (0.8)], [20.2 µs (9.8)], [14.4 µs (13.6)],
      [$2^16$], [786,432], [9.40], [183.4 µs (4.3)], [19.9 µs (39.5)], [16.4 µs (47.9)],
      [$2^18$], [3,145,728], [37.62], [198.4 µs (15.9)], [35.0 µs (89.8)], [31.9 µs (98.6)],
      [$2^20$], [12,582,912], [150.47], [365.7 µs (34.4)], [140.9 µs (89.3)], [144.4 µs (87.1)],
      [$2^22$], [50,331,648], [601.86], [863.9 µs (58.3)], [580.0 µs (86.8)], [575.3 µs (87.5)],
      [$2^24$], [201,326,592], [2407.44], [3012.0 µs (66.8)], [2451.1 µs (82.1)], [2273.9 µs (88.5)],
      [$2^26$], [805,306,368], [9629.77], [9404.3 µs (85.6)], [9079.2 µs (88.7)], [8973.6 µs (89.7)],
    )
  },
  caption: [Vector add in float32: median time per call, with effective bandwidth in GB/s in parentheses.
  $Q \/ beta$ is @eq:vadd-tmin with the unrounded $beta = 83.63$ GB/s (`summary.peak_read_gbps`). Batched mode issues 16 calls per evaluation, except 8
  at $2^24$ and 2 at $2^26$, where the cap on live output memory (Section 0.8) limits the batch:
  $8 times 64 "MiB" = 2 times 256 "MiB" = 512$ MiB. Data: `results/vector_add.json`.],
) <tab:vadd>

Read the table from top to bottom; there are three regimes.

*Small $n$: fixed costs dominate.* At $n = 2^12$ the data could move in 0.59 µs, but a single dispatch took a
median of 268.8 µs. That is the dispatch overhead of Chapter 0 (a round trip from Python to the GPU and back), and
it is roughly the same whether the kernel adds 4,096 numbers
or 262,144: the single-dispatch times for $2^12$ through $2^18$ all lie between 183 and 269 µs. Batching
removes most of the round trip (at $2^12$, $268.8 - 26.8 = 242$ µs per call), but a call still costs 20–27 µs at $2^12$ to $2^16$. At $2^16$, for
instance, the bytes need 9.40 µs and the call takes 19.9 µs, so roughly half the time is overhead. GB/s
figures in this regime measure overhead, not memory.

*Mid $n$ (batched): faster than our read roof predicts.* At $n = 2^18$ the batched call took 35.0 µs, *less*
than the 37.62 µs that @eq:vadd-tmin allows; at $2^20$, 140.9 µs against 150.47 µs. On their own these two
points (89.8 and 89.3 GB/s) prove little: our roof is a median of noisy measurements (its own runs range up to
87.6 GB/s), and at $2^26$, where the inputs total 512 MiB and caching is far less plausible, both kernels
reach the same rates (88.7 and 89.7 GB/s). The clearer evidence is elsewhere. `mx.add` reaches 98.6 GB/s at $2^18$,
and in float16 at $2^20$ our kernel reaches 96.7 GB/s and `mx.add` 105.7 GB/s, well above anything measured at
large sizes. In batched mode the 16 calls reuse the same inputs `a` and `b`, which at these sizes total only a
few MiB, so the plausible explanation is that some reads are served from an on-chip cache rather than DRAM.
We have not measured the GPU's cache sizes, so we cannot prove this, but rates well above the roof at exactly
the sizes where inputs are small and reused are the signature of it. @sec:ch1-results returns to these
*cache-inflated* points.

*Large $n$: at the ceiling.* From $2^22$ upward the float32 batched numbers sit near 83.6 GB/s (82.1 to 89.7;
the 82.1 at $2^24$ is discussed below), and at
$2^26$ even a single dispatch reaches 85.6 GB/s, because 9.4 ms of work makes a round trip of a few hundred
microseconds a small fraction of the total. A kernel with four lines of body runs at the measured limit of the machine. There is nothing left
to optimize: by @eq:vadd-tmin, the only way to make vector add faster is to move fewer bytes, for example by
using float16 (half the bytes; the float16 run at $2^26$ took 5.03 ms single, against 9.40 ms in float32).

*Ours versus `mx.add`.* At the largest size the two are indistinguishable (9.40 versus 9.33 ms single, 9.08
versus 8.97 ms batched). At small sizes in batched mode `mx.add` is consistently a few microseconds cheaper per
call (16.4 versus 19.9 µs at $2^16$), a fixed per-call difference rather than a bandwidth difference; we have
not investigated where it comes from. One point does not fit either pattern: at $n = 2^24$ in float32, a single
dispatch of our kernel took 3012.0 µs against 2568.1 µs for `mx.add`, and the two distributions do not even
overlap (our 10th percentile, 2895.4 µs, is above `mx.add`'s 90th, 2755.8 µs). In batched mode at the same size
the distributions overlap. We have one run of this benchmark and no explanation; we record it rather than
guess. The honest next step is to rerun it, and only if the gap survives, to investigate.

#block(breakable: false)[#key-idea[
  For a memory-bound kernel, the whole performance story is (1) a lower bound $T >= Q\/beta$ from bytes and
  bandwidth, (2) a fixed per-call cost that dominates small problems, and (3) caches that can make small,
  reused inputs look faster than memory. Vector add shows all three in one table. Once a kernel sits on the
  ceiling, only moving fewer bytes helps.
]]

#block(breakable: false)[#check[
  Using @eq:vadd-tmin, what is the fastest possible float16 vector add of $n = 2^26$ elements on our machine,
  and how close did our single dispatch (5033.6 µs) come?
  _Answer:_ $Q = 6 dot 2^26 = #[402,653,184]$ bytes; $Q \/ beta = #[402,653,184] \/ (83.63 times 10^9)$ s
  $approx 4.81$ ms. The measured 5.03 ms is $4.81 \/ 5.03 approx 96%$ of that bound, i.e. about 80.0 GB/s.
]]

Vector add is embarrassingly parallel: no thread needs another's result. The next kernel, a reduction, is the
opposite. Every output depends on every input, and making thousands of threads cooperate on one answer is
where data races, barriers and SIMD-group intrinsics come in.
