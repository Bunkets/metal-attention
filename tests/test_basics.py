"""Milestone 1: vector add, reductions, softmax vs the fp64 reference."""

import mlx.core as mx
import numpy as np
import pytest

from metal_attention import reference as ref
from metal_attention.ops import basics

DTYPES = [mx.float32, mx.float16, mx.bfloat16]
# Sizes chosen to hit edge cases: below 8 (MLX uses the `constant` address
# space), not a multiple of 4 (vector tail), around threadgroup boundaries.
SIZES = [1, 3, 4, 7, 8, 31, 32, 33, 255, 256, 257, 1000, 4099, 65536, 1 << 20]


def _tol(dtype):
    return {mx.float32: 1e-6, mx.float16: 1e-3, mx.bfloat16: 8e-3}[dtype]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 7, 256, 257, 100_000])
def test_vector_add(n, dtype):
    a = mx.random.normal((n,)).astype(dtype)
    b = mx.random.normal((n,)).astype(dtype)
    got = np.asarray(basics.vector_add(a, b).astype(mx.float32))
    # Compare to MLX's own add in the same dtype: rounding must be identical.
    want = np.asarray((a + b).astype(mx.float32))
    assert np.array_equal(got, want)


def test_vector_add_2d_shape():
    a, b = mx.ones((3, 5)), mx.ones((3, 5))
    out = basics.vector_add(a, b)
    assert out.shape == (3, 5) and mx.all(out == 2).item()


@pytest.mark.parametrize("variant", basics.REDUCE_VARIANTS)
@pytest.mark.parametrize("n", SIZES)
def test_reduce_sum_f32(variant, n):
    x = mx.random.normal((n,))
    got = basics.reduce(x, "sum", variant).item()
    want = ref.reduce_sum(x)
    # fp32 accumulation error grows ~ sqrt(n) * eps * typical magnitude
    assert got == pytest.approx(want, abs=1e-6 * np.sqrt(n) * 10 + 1e-5)


@pytest.mark.parametrize("variant", basics.REDUCE_VARIANTS)
@pytest.mark.parametrize("n", SIZES)
def test_reduce_max_f32_exact(variant, n):
    # max is exact (no rounding): must equal the reference bit for bit.
    x = mx.random.normal((n,)) - 100.0  # all negative: catches a 0-identity bug
    assert basics.reduce(x, "max", variant).item() == float(ref.reduce_max(x))


@pytest.mark.parametrize("variant", basics.REDUCE_VARIANTS)
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("op", ["sum", "max"])
def test_reduce_low_precision_inputs(variant, dtype, op):
    x = mx.random.uniform(shape=(12345,)).astype(dtype)
    got = basics.reduce(x, op, variant).item()
    want = ref.reduce_sum(x) if op == "sum" else ref.reduce_max(x)
    # Inputs are exact in fp32, accumulation is fp32: tight tolerance.
    assert got == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize("variant", basics.REDUCE_VARIANTS)
@pytest.mark.parametrize("tg", [32, 64, 1024])
def test_reduce_threadgroup_sizes(variant, tg):
    x = mx.random.normal((50_001,))
    assert basics.reduce(x, "max", variant, threadgroup=tg).item() == float(ref.reduce_max(x))
    assert basics.reduce(x, "sum", variant, threadgroup=tg).item() == pytest.approx(ref.reduce_sum(x), abs=1e-2)


def test_reduce_multidim_input():
    x = mx.random.normal((17, 33, 5))
    assert basics.reduce(x, "max").item() == float(ref.reduce_max(x))


def test_reduce_rejects_non_power_of_two():
    with pytest.raises(AssertionError):
        basics.reduce(mx.ones((10,)), "sum", "tree", threadgroup=96)


# ----------------------------------------------------------------- softmax
@pytest.mark.parametrize("variant", ["threadgroup", "simd"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows,cols", [(1, 1), (1, 5), (3, 32), (3, 33), (9, 64), (64, 128), (17, 513), (8, 1000),
                                       (5, 1024), (4, 4096), (2, 10_000)])
def test_softmax_matches_reference(rows, cols, dtype, variant):
    if variant == "simd" and cols > 1024:
        pytest.skip("simd variant handles rows up to 1024")
    x = (mx.random.normal((rows, cols)) * 3).astype(dtype)
    got = np.asarray(basics.softmax(x, variant=variant).astype(mx.float32))
    want = ref.softmax(x)
    assert np.allclose(got, want, atol=_tol(dtype) * 4, rtol=_tol(dtype) * 8)
    assert np.allclose(got.sum(-1), 1.0, atol=max(_tol(dtype) * cols * 0.1, 1e-4))


def test_softmax_3d_input_rows_are_last_axis():
    x = mx.random.normal((2, 3, 50))
    assert np.allclose(np.asarray(basics.softmax(x)), ref.softmax(x), atol=1e-6)


def test_softmax_simd_rows_not_multiple_of_rows_per_threadgroup():
    # 8 rows per threadgroup: 13 rows leaves 3 SIMD-groups with no row (must exit cleanly).
    x = mx.random.normal((13, 200))
    assert np.allclose(np.asarray(basics.softmax(x, variant="simd")), ref.softmax(x), atol=1e-6)


def test_softmax_shift_invariance():
    x = mx.random.normal((4, 300))
    a = np.asarray(basics.softmax(x))
    b = np.asarray(basics.softmax(x + 1000.0))
    assert np.allclose(a, b, atol=1e-5)


def test_softmax_large_logits_stable_vs_naive():
    # 100 > log(float32 max) ≈ 88.7: the naive kernel overflows to inf/inf = NaN.
    x = mx.array([[100.0, 99.0, 98.0, -5.0]] * 3 + [[0.0, 1.0, 2.0, 3.0]] * 5)  # 8 rows -> device memory
    stable = np.asarray(basics.softmax(x))
    assert np.allclose(np.asarray(basics.softmax(x, variant="threadgroup")), ref.softmax(x), atol=1e-6)
    naive = np.asarray(basics.softmax(x, stable=False))
    assert np.allclose(stable, ref.softmax(x), atol=1e-6)
    assert np.isnan(naive[0]).any()
    assert np.allclose(naive[3:], ref.softmax(x)[3:], atol=1e-6)  # small rows fine


def test_softmax_half_overflow_threshold():
    # exp(12) = 162755 > 65504 (fp16 max). Our naive kernel computes exp in
    # float32 and only the *output* is half, so it survives here; the stable
    # kernel must too. (The danger in half is real when exp is computed in half.)
    x = mx.full((2, 64), 12.0).astype(mx.float16)
    assert np.allclose(np.asarray(basics.softmax(x).astype(mx.float32)), 1 / 64, atol=1e-4)


def test_softmax_extreme_values():
    x = mx.array([[-np.inf, 0.0, 1.0], [-1e30, 1e30, 0.0]])
    got = np.asarray(basics.softmax(x))
    assert np.allclose(got, ref.softmax(np.array([[-np.inf, 0.0, 1.0], [-1e30, 1e30, 0.0]])), atol=1e-6)
