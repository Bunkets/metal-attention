"""Milestone 7: end-to-end decode speed of a real model.  Writes results/e2e.json.

Model: mlx-community/Qwen2.5-1.5B-Instruct-4bit (28 layers, 12 query / 2 KV heads, head dim 128).
For context length L in LENGTHS and each cache kind:
  stock   mlx-lm KVCache + mx.fast SDPA
  fp16    our decode kernels (auto dispatch) on the same cache buffers
  int8    our int8 cache + fused-dequant kernel
  k8v4    8-bit keys / 4-bit values
  no_attn TIMING ONLY: attention replaced by a zero tensor of the right shape — the
          time of everything except decode attention (for Amdahl's law). Output is garbage.
Procedure: prefill L tokens in chunks of 2048 (as mlx-lm does), then time DECODE_STEPS
greedy steps, each synchronized with .item() like a real generation loop. Reports the
median step time, tokens/s, KV-cache bytes and peak memory. ROUNDS interleaved rounds
(kinds alternate within a round); hot GPU (the prefill heats it).
Run:  uv run python -m bench.e2e
"""

from __future__ import annotations

import contextlib
import importlib
import statistics
import time

import mlx.core as mx
from mlx_lm import load

from bench.harness import REPO_ROOT, cool_down, require_ac_power, save_results
from metal_attention.integration import make_cache, patch_mlx_lm
from metal_attention.integration import mlx_lm_patch as patch_mod
from metal_attention.integration.mlx_lm_patch import cache_nbytes

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
LENGTHS = [512, 2048, 8192, 16384]
KINDS = ["stock", "fp16", "int8", "k8v4", "no_attn"]
DECODE_STEPS = 64
ROUNDS = 2
PREFILL_CHUNK = 2048


def tokens_of_length(tok, L: int) -> list[int]:
    base = tok.encode((REPO_ROOT / "PROJECT_SPEC.md").read_text())
    ids = (base * (L // len(base) + 1))[:L]
    return ids


@contextlib.contextmanager
def attention_disabled_for_decode():
    """TIMING ONLY: decode attention returns zeros (prefill unchanged)."""
    saved = {}
    for name in patch_mod.PATCHED_MODULES:
        mod = importlib.import_module(name)
        saved[name] = mod.scaled_dot_product_attention
        stock = patch_mod._originals[name]

        def no_attention(q, k, v, cache, scale, mask, sinks=None, _stock=stock):
            if q.shape[2] == 1:
                return mx.zeros_like(q)
            return _stock(q, k, v, cache=cache, scale=scale, mask=mask)

        mod.scaled_dot_product_attention = no_attention
    try:
        yield
    finally:
        for name, fn in saved.items():
            importlib.import_module(name).scaled_dot_product_attention = fn


def run_one(model, ids, kind):
    cache = make_cache(model, "fp16" if kind == "no_attn" else kind)
    x = mx.array(ids)[None]
    for s in range(0, len(ids), PREFILL_CHUNK):
        logits = model(x[:, s:s + PREFILL_CHUNK], cache=cache)
        mx.eval([c.state for c in cache])
    y = mx.argmax(logits[:, -1, :], -1)
    mx.eval(y)
    mx.reset_peak_memory()
    steps = []
    for _ in range(DECODE_STEPS):
        t0 = time.perf_counter()
        y = mx.argmax(model(y[:, None], cache=cache)[:, -1, :], -1)
        y.item()
        steps.append(time.perf_counter() - t0)
    info = {"kv_cache_bytes": cache_nbytes(cache), "peak_memory_bytes": mx.get_peak_memory()}
    del cache
    mx.clear_cache()
    return statistics.median(steps), info


def main() -> None:
    require_ac_power()
    model, tok = load(MODEL)
    patch_mlx_lm()
    rows = []
    for L in LENGTHS:
        ids = tokens_of_length(tok, L)
        per = {k: [] for k in KINDS}
        info = {}
        for _ in range(ROUNDS):
            for kind in KINDS:
                if kind == "no_attn":
                    with attention_disabled_for_decode():
                        t, info[kind] = run_one(model, ids, kind)
                else:
                    t, info[kind] = run_one(model, ids, kind)
                per[kind].append(t)
        for kind in KINDS:
            t = statistics.median(per[kind])
            rows.append({"L": L, "kind": kind, "median_step_s": t, "round_medians_s": per[kind],
                         "tokens_per_s": 1 / t, **info[kind]})
        print(f"L={L:6d}: " + "  ".join(f"{r['kind']}={r['tokens_per_s']:.1f} tok/s" for r in rows[-len(KINDS):]))
        cool_down(3)
    save_results("e2e", {"model": MODEL, "decode_steps": DECODE_STEPS, "rounds": ROUNDS, "rows": rows,
                         "note": "no_attn = timing-only variant with decode attention replaced by zeros"})


if __name__ == "__main__":
    main()
