"""Python wrappers for the Milestone-0 hardware probes.

These kernels do no useful work; they exist to *measure the machine*:
``copy`` and ``read_sum`` measure memory bandwidth, ``fma_peak`` measures
arithmetic throughput. Their numbers become the roofline every later kernel
is graded against.
"""

from __future__ import annotations

import mlx.core as mx

from ._loader import load_kernel_source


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
