"""Benchmark harness shared by every script in ``bench/``.

Timing GPU code correctly is subtle, for two reasons that compound:

1. **MLX is lazy.** ``y = f(x)`` only builds a graph; nothing runs until a
   result is needed (``mx.eval``, ``.item()``, printing, ...). Timing the
   call to ``f`` alone measures graph construction, not GPU work.
2. **The GPU is asynchronous.** Even ``mx.eval`` submits work to a command
   queue. We call ``mx.synchronize()`` so the CPU clock stops only after the
   GPU has finished.

So one timed sample is: ``t0 = now(); mx.eval(fn()); mx.synchronize();
t1 = now()``.

That sample also includes a fixed per-``eval`` cost (Python → MLX → Metal
command buffer → GPU → completion back to the CPU), measured at roughly
0.2 ms on our M2 (see ``results/bandwidth.json``, ``dispatch_overhead``).
For a 1 MiB kernel that overhead is most of the sample! Setting ``inner=k``
puts k independent calls of ``fn`` into one ``eval`` and divides by k: this
measures *throughput* — what the kernel costs when the GPU queue is kept full,
as in a real model where hundreds of kernels are queued back to back.
Caveat: repeating a kernel on the same small input lets later repetitions
hit in on-chip caches, so batched numbers for small inputs are optimistic. We also run *warmup* iterations first (the first call JIT
compiles the Metal source and allocates buffers) and report the median and
p10/p90 of many samples rather than the mean: a few slow outliers (OS
interrupts, clock ramp-up) would drag a mean around but barely move a median.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import mlx.core as mx

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"


_HEAT_BUF: mx.array | None = None


def gpu_heat(seconds: float) -> None:
    """Keep the GPU busy with a memory-bound load for ``seconds``.

    Apple GPUs scale their clock with load. After even ~2 s idle, a short
    kernel runs 2-3x slower than the same kernel on a busy GPU (PROGRESS.md
    bug #9). A real decode loop keeps the GPU busy, so we time kernels on a
    "hot" GPU: heat first, then measure.
    """
    global _HEAT_BUF
    if seconds <= 0:
        return
    if _HEAT_BUF is None:
        _HEAT_BUF = mx.zeros((16 * 2**20,), dtype=mx.float32)  # 64 MiB
        mx.eval(_HEAT_BUF)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        mx.eval([_HEAT_BUF * 1.0 for _ in range(2)])
    mx.synchronize()


@dataclass
class Timing:
    """Summary statistics of one benchmark, all in seconds."""

    median_s: float
    p10_s: float
    p90_s: float
    min_s: float
    n_samples: int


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
    heat_s: float = 1.0,
    rewarm_s: float = 0.01,
) -> Timing:
    """Time ``fn`` on the GPU. ``fn`` must return an mx.array (or a tree of them).

    Returned times are *per call of fn*: each sample evaluates ``inner``
    independent calls in a single ``mx.eval`` and divides by ``inner``.

    ``heat_s``: busy the GPU this long before warmup (clock ramp-up).
    ``rewarm_s``: busy it this long before EVERY sample, so short kernels are
    always timed on a hot GPU (the heating itself is not timed).

    If ``min_time_s`` > 0, keep sampling past ``iters`` until that much total
    time has elapsed (useful for very short kernels to get stable stats).
    """
    def run() -> None:
        if inner == 1:
            mx.eval(fn())
        else:
            mx.eval([fn() for _ in range(inner)])
        mx.synchronize()

    gpu_heat(heat_s)
    for _ in range(warmup):
        run()

    samples: list[float] = []
    start = time.perf_counter()
    while len(samples) < iters or (time.perf_counter() - start) < min_time_s:
        if rewarm_s > 0:
            gpu_heat(rewarm_s)
        t0 = time.perf_counter()
        run()
        samples.append((time.perf_counter() - t0) / inner)
        if len(samples) >= 10 * max(iters, 1):  # hard stop
            break
    return summarize(samples)


MAX_LIVE_OUT_BYTES = 512 * 2**20


def batch_size(out_bytes: int, k: int = 16, max_live: int = MAX_LIVE_OUT_BYTES) -> int:
    """Largest batch <= k whose live outputs (k * out_bytes) stay under max_live.

    Batched timing keeps every output of the batch alive until the eval
    finishes; without this cap a 512 MiB-output kernel batched 16x needs 8 GiB
    (see PROGRESS.md, bug #3).
    """
    return max(1, min(k, max_live // max(out_bytes, 1)))


def peak_read_gbps() -> float:
    """The measured memory roof from results/bandwidth.json (Milestone 0)."""
    return json.loads((RESULTS_DIR / "bandwidth.json").read_text())["summary"]["peak_read_gbps"]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def power_state() -> dict:
    """Power source and Low Power Mode (macOS ``pmset``). A fanless laptop on a
    low battery can throttle hard, so every result records this."""
    out: dict = {"power_source": None, "battery_percent": None, "low_power_mode": None}
    try:
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        if "AC Power" in batt:
            out["power_source"] = "AC"
        elif "Battery Power" in batt:
            out["power_source"] = "battery"
        for tok in batt.replace(";", " ").split():
            if tok.endswith("%") and tok[:-1].isdigit():
                out["battery_percent"] = int(tok[:-1])
        for line in subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout.splitlines():
            if line.strip().startswith("lowpowermode"):
                out["low_power_mode"] = line.split()[-1] == "1"
    except FileNotFoundError:
        pass
    return out


def require_ac_power() -> None:
    """Refuse to benchmark on battery (numbers would not be comparable).

    Override with METAL_ATTENTION_ALLOW_BATTERY=1 (Low Power Mode is never
    allowed); the power state is recorded in every result file either way.
    """
    ps = power_state()
    if ps["low_power_mode"]:
        raise SystemExit(f"Refusing to benchmark in Low Power Mode: {ps}.")
    if ps["power_source"] == "battery" and os.environ.get("METAL_ATTENTION_ALLOW_BATTERY") == "1":
        print(f"WARNING: benchmarking on battery (owner-approved override): {ps}")
        return
    if ps["power_source"] == "battery":
        raise SystemExit(f"Refusing to benchmark: {ps}. Plug in and disable Low Power Mode.")
    wait_for_quiet()


# A benchmark should not share the machine with a person or a busy background job: the CPU,
# the GPU (window compositing) and the unified-memory bus are all shared.
QUIET_MIN_IDLE_S = 300.0   # no keyboard/mouse input for 5 minutes
QUIET_MAX_LOAD_1M = 4.0    # 1-minute load average (8-core M2)


def user_idle_s() -> float | None:
    """Seconds since the last keyboard/mouse input (macOS IOHIDSystem HIDIdleTime)."""
    try:
        out = subprocess.run(["ioreg", "-c", "IOHIDSystem"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if "HIDIdleTime" in line:
                return int(line.split("=")[-1].strip()) / 1e9
    except (FileNotFoundError, ValueError):
        pass
    return None


def system_load() -> dict:
    """Aggregate load snapshot recorded with every result (no process names: results are public)."""
    l1, l5, l15 = os.getloadavg()
    return {"load_avg_1m": round(l1, 2), "load_avg_5m": round(l5, 2), "load_avg_15m": round(l15, 2),
            "user_idle_s": user_idle_s()}


def wait_for_quiet(min_idle_s: float = QUIET_MIN_IDLE_S, max_load_1m: float = QUIET_MAX_LOAD_1M) -> dict:
    """Block until nobody has used the machine for ``min_idle_s`` and the 1-minute load average is
    at most ``max_load_1m``. Skip with METAL_ATTENTION_NO_QUIET_WAIT=1 (recorded via system_load)."""
    if os.environ.get("METAL_ATTENTION_NO_QUIET_WAIT") == "1":
        return system_load()
    last = 0.0
    while True:
        s = system_load()
        idle = s["user_idle_s"]
        if (idle is None or idle >= min_idle_s) and s["load_avg_1m"] <= max_load_1m:
            return s
        if time.time() - last > 300:
            print(f"waiting for a quiet machine (need idle >= {min_idle_s:.0f} s and load <= {max_load_1m}): {s}",
                  flush=True)
            last = time.time()
        time.sleep(15)


def cool_down(seconds: float) -> None:
    """Idle so a fanless chip sheds heat before the next experiment."""
    mx.synchronize()
    time.sleep(seconds)


def machine_metadata() -> dict:
    """Everything needed to interpret (and reproduce) a result file."""
    info = mx.device_info()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device_name": info.get("device_name"),
        "gpu_architecture": info.get("architecture"),
        "memory_size_bytes": info.get("memory_size"),
        "max_recommended_working_set_bytes": info.get("max_recommended_working_set_size"),
        "macos_version": platform.mac_ver()[0],
        "kernel": platform.release(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "mlx_version": mx.__version__,
        "git_commit": _git_commit(),
        "hw_model": _sysctl("hw.model"),
        **power_state(),
        **system_load(),
    }


def _sysctl(key: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip() or None
    except FileNotFoundError:
        return None


def save_results(name: str, payload: dict) -> Path:
    """Write ``results/<name>.json`` with machine metadata attached."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    doc = {"benchmark": name, "metadata": machine_metadata(), **payload}
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return path


def timing_dict(t: Timing) -> dict:
    return asdict(t)
