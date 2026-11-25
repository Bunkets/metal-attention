"""Milestone-1 kernels: vector add, reductions (4 versions), row softmax.

Every op takes/returns ``mx.array`` and runs one or more custom Metal kernels.
The fp32 reference implementations live in ``metal_attention.reference``.
"""

from __future__ import annotations

import mlx.core as mx

from ._loader import load_kernel_source


def _kernel(name: str, inputs: list[str], outputs: list[str] = ["out"]):
    header, body = load_kernel_source(name)
    return mx.fast.metal_kernel(
        name=name, input_names=inputs, output_names=outputs, source=body, header=header
    )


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


# ----------------------------------------------------------------- softmax
_softmax = {"stable": _kernel("softmax", ["x", "cols"]), "naive": _kernel("softmax_naive", ["x", "cols"])}
_softmax_simd = _kernel("softmax_simd", ["x", "rows", "cols"])

# Rows up to 32 lanes * 32 registers = 1024 elements use the SIMD-group kernel.
SIMD_MAX_PER_LANE = 32
SIMD_ROWS_PER_THREADGROUP = 8


def softmax_threadgroup_size(cols: int) -> int:
    """Enough threads to cover the row (rounded to whole SIMD-groups), at most 1024."""
    return min(1024, _ceil_to(max(cols, 1), 32))


def softmax(x: mx.array, stable: bool = True, threadgroup: int | None = None,
            variant: str = "auto") -> mx.array:
    """Softmax over the last axis.

    variant: "threadgroup" (one threadgroup per row, 3 passes over memory),
    "simd" (one SIMD-group per row, row held in registers; cols <= 1024), or
    "auto" (simd when it fits). ``stable=False`` selects the naive
    (overflow-prone) threadgroup kernel, for teaching only.
    """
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
