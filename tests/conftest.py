"""Shared pytest setup: import path for `bench`, and Metal-GPU detection.

Most tests run hand-written Metal kernels through ``mx.fast.metal_kernel`` and
therefore need a working Metal GPU. CI runners (GitHub-hosted macOS VMs) may not
give MLX one, so at session start we probe — in a subprocess, because a failed
Metal initialisation can abort the process instead of raising — whether MLX can
compile and run a tiny kernel. If it cannot, every test marked ``gpu`` is
skipped with the probe's reason, and the CPU-only tests still run.

Every test is marked ``gpu`` automatically unless it is listed in ``CPU_SAFE``
below (tests of the NumPy references, cache bookkeeping, quantisation maths,
argument validation and the timing harness). Defaulting to ``gpu`` means a new
kernel test is skipped, not crashed, on a machine without Metal; to make a new
test run there, add it to ``CPU_SAFE`` and check it with
``METAL_ATTENTION_FAKE_NO_GPU=1``.

Environment variables:

* ``METAL_ATTENTION_REQUIRE_GPU=1`` — no GPU is an error: each ``gpu`` test
  fails instead of being skipped.
* ``METAL_ATTENTION_FAKE_NO_GPU=1`` — pretend the probe failed (for testing the
  skip path on a Mac that does have a GPU). MLX's default device is set to the
  CPU and ``mx.fast.metal_kernel`` returns kernels that raise when called, so
  any test wrongly listed in ``CPU_SAFE`` fails loudly.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

# Make `bench` importable from tests (it lives at the repo root, not in src/).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ALL = "*"
# Tests that need no Metal GPU, by module -> test function names (ALL = the whole module).
CPU_SAFE: dict[str, object] = {
    "test_paged_cache.py": ALL,
    "test_attention.py": {
        "test_reference_matches_mlx_sdpa_prefill_causal",
        "test_reference_decode_is_last_row_of_causal_prefill",
        "test_reference_single_key_returns_value",
        "test_reference_gqa_equals_mha_with_repeated_kv",
        "test_decode_rejects_bad_shapes",
    },
    "test_basics.py": {"test_reduce_rejects_non_power_of_two"},
    "test_decode_flash.py": {
        "test_choose_splits_bounds",
        "test_unknown_variant",
        "test_head_dim_must_be_multiple_of_32",
    },
    "test_harness.py": {
        "test_percentile_interpolates",
        "test_summarize_orders_stats",
        "test_time_fn_counts_samples_and_is_positive",
        "test_time_fn_inner_divides_per_call",
        "test_save_results_has_metadata",
    },
    "test_mla.py": {
        "test_absorption_is_exact",
        "test_mla_equals_mha_on_materialized_heads",
        "test_rope_properties",
        "test_kv_bytes",
    },
    "test_probes.py": {"test_fma_flops_formula"},
    "test_quant.py": {
        "test_roundtrip_error_within_half_step",
        "test_shapes_and_dtypes",
        "test_int4_nibble_order",
        "test_constant_group_is_exact",
        "test_extremes_hit_end_codes",
        "test_bytes_per_token",
        "test_capacity_exceeded",
    },
}

# Compile and run a one-line kernel; prints OK only if the result is right.
_PROBE = r"""
import mlx.core as mx
assert mx.metal.is_available(), "mx.metal.is_available() is False"
k = mx.fast.metal_kernel(
    name="ci_probe", input_names=["x"], output_names=["y"],
    source="uint i = thread_position_in_grid.x; y[i] = x[i] * 2.0f + 1.0f;")
x = mx.arange(64, dtype=mx.float32)
(y,) = k(inputs=[x], grid=(64, 1, 1), threadgroup=(32, 1, 1),
         output_shapes=[x.shape], output_dtypes=[x.dtype], stream=mx.gpu)
assert mx.array_equal(y, x * 2 + 1).item(), "probe kernel gave a wrong result"
print("OK")
"""


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip() not in ("", "0", "false", "False")


def _probe_gpu() -> tuple[bool, str]:
    if _env_flag("METAL_ATTENTION_FAKE_NO_GPU"):
        return False, "METAL_ATTENTION_FAKE_NO_GPU is set (simulated machine without Metal)"
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return False, "Metal probe timed out"
    if r.returncode == 0 and r.stdout.strip().endswith("OK"):
        return True, "Metal kernel probe passed"
    tail = (r.stderr.strip().splitlines() or [f"exit code {r.returncode}"])[-1]
    return False, f"MLX cannot run a Metal kernel here ({tail})"


def _isolate_from_metal() -> None:
    """Without a usable GPU: run plain MLX ops on the CPU and make custom kernels inert.

    Kernels are built at import time in ``metal_attention.ops``; building returns a
    stub here so test modules still import, and calling one raises.
    """
    import mlx.core as mx

    mx.set_default_device(mx.cpu)

    class _NoMetalKernel:
        def __init__(self, *args, name: str = "?", **kwargs):
            self.name = name

        def __call__(self, *args, **kwargs):
            raise RuntimeError(f"Metal kernel {self.name!r} called but no Metal GPU is available")

    mx.fast.metal_kernel = _NoMetalKernel


GPU_OK, GPU_REASON = True, ""


def pytest_configure(config):
    global GPU_OK, GPU_REASON
    config.addinivalue_line("markers", "gpu: needs a Metal GPU that MLX can run custom kernels on "
                                       "(applied automatically; see tests/conftest.py)")
    GPU_OK, GPU_REASON = _probe_gpu()
    if not GPU_OK:
        _isolate_from_metal()


def pytest_report_header(config):
    req = " (METAL_ATTENTION_REQUIRE_GPU=1)" if _env_flag("METAL_ATTENTION_REQUIRE_GPU") else ""
    return f"metal-attention: GPU {'available' if GPU_OK else 'NOT available'}: {GPU_REASON}{req}"


def _cpu_safe(item) -> bool:
    names = CPU_SAFE.get(item.path.name)
    if names is ALL:
        return True
    return bool(names) and item.originalname in names


def pytest_collection_modifyitems(config, items):
    for item in items:
        if not _cpu_safe(item):
            item.add_marker(pytest.mark.gpu)


def pytest_runtest_setup(item):
    if GPU_OK or item.get_closest_marker("gpu") is None:
        return
    if _env_flag("METAL_ATTENTION_REQUIRE_GPU"):
        pytest.fail(f"METAL_ATTENTION_REQUIRE_GPU=1 but {GPU_REASON}", pytrace=False)
    pytest.skip(f"needs a Metal GPU: {GPU_REASON}")
