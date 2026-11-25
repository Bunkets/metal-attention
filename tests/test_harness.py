import json

import mlx.core as mx
import pytest

from bench import harness


def test_percentile_interpolates():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert harness.percentile(xs, 0) == 1.0
    assert harness.percentile(xs, 50) == 3.0
    assert harness.percentile(xs, 100) == 5.0
    assert harness.percentile(xs, 10) == pytest.approx(1.4)
    assert harness.percentile(xs, 90) == pytest.approx(4.6)


def test_summarize_orders_stats():
    t = harness.summarize([5.0, 1.0, 3.0, 2.0, 4.0])
    assert t.min_s == 1.0 and t.median_s == 3.0 and t.n_samples == 5
    assert t.p10_s <= t.median_s <= t.p90_s


def test_time_fn_counts_samples_and_is_positive():
    x = mx.ones((1024,))
    t = harness.time_fn(lambda: x + 1, warmup=1, iters=7, heat_s=0, rewarm_s=0)
    assert t.n_samples == 7
    assert t.median_s > 0


def test_time_fn_inner_divides_per_call():
    x = mx.ones((1024,))
    t = harness.time_fn(lambda: x + 1, warmup=1, iters=5, inner=8, heat_s=0, rewarm_s=0)
    assert t.n_samples == 5 and t.median_s > 0


def test_save_results_has_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "RESULTS_DIR", tmp_path)
    path = harness.save_results("unit_test", {"x": 1})
    doc = json.loads(path.read_text())
    assert doc["x"] == 1 and doc["benchmark"] == "unit_test"
    md = doc["metadata"]
    for key in ("mlx_version", "device_name", "macos_version", "timestamp_utc"):
        assert md[key]
    assert md["mlx_version"] == mx.__version__


def test_gpu_heat_runs_for_requested_time():
    import time
    t0 = time.perf_counter()
    harness.gpu_heat(0.05)
    assert time.perf_counter() - t0 >= 0.05
