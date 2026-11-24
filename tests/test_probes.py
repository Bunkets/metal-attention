import mlx.core as mx
import numpy as np
import pytest

from metal_attention.ops import probes


@pytest.mark.parametrize("n", [4, 1024, 4 * 1000, 4 * 256 * 3 + 4])  # incl. non-multiple of threadgroup
def test_copy_exact(n):
    x = mx.random.normal((n,))
    assert mx.array_equal(probes.copy(x), x).item()


def test_copy_preserves_shape():
    x = mx.random.normal((8, 16))
    y = probes.copy(x)
    assert y.shape == x.shape and mx.array_equal(x, y).item()


@pytest.mark.parametrize("n_threads", [256, 1024, 8192])
@pytest.mark.parametrize("n", [4, 4096, 4 * 12345])
def test_read_sum_matches_numpy(n, n_threads):
    x = mx.random.uniform(shape=(n,))
    got = probes.read_sum(x, n_threads=n_threads).sum().item()
    ref = np.asarray(x, dtype=np.float64).sum()
    assert got == pytest.approx(ref, rel=1e-4)


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_fma_peak_matches_closed_form(dtype):
    # Each chain follows a_{k+1} = b*a_k + c, a geometric recurrence with
    # closed form a_k = b^k a_0 + c (1 - b^k)/(1 - b). Verify the kernel really
    # ran `iters` steps by comparing to that formula in float64.
    iters, b, c = 37, 0.999, 0.001
    seed = mx.full((256,), 0.5).astype(dtype)
    out = np.asarray(probes.fma_peak(seed, iters).astype(mx.float32))
    bk = b ** iters
    chains = [bk * (0.5 + j) + c * (1 - bk) / (1 - b) for j in range(8)]
    expected = 4 * sum(chains)
    tol = 1e-4 if dtype == mx.float32 else 2e-2
    assert np.allclose(out, expected, rtol=tol)


def test_fma_flops_formula():
    assert probes.fma_flops(1, 1) == 64
