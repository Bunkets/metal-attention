"""Generate text with an mlx-lm model whose decode attention runs on metal-attention kernels.

Examples:
  uv run python examples/generate.py --prompt "Explain the roofline model in two sentences."
  uv run python examples/generate.py --cache k8v4 --max-tokens 200
  uv run python examples/generate.py --cache stock      # mlx-lm's own path, for comparison

--cache: stock (mlx-lm KVCache + mx.fast SDPA), fp16 (our kernels, same cache format),
         int8, k8v4 (8-bit keys / 4-bit values), int4 (see Chapter 5: int4 keys hurt quality).
"""

from __future__ import annotations

import argparse
import time

import mlx.core as mx
from mlx_lm import load

from metal_attention.integration import make_cache, patch_mlx_lm
from metal_attention.integration.mlx_lm_patch import cache_nbytes

DEFAULT_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default="Explain, in a short paragraph, why decoding with a large language "
                                        "model is limited by memory bandwidth.")
    ap.add_argument("--cache", default="fp16", choices=["stock", "fp16", "int8", "k8v4", "int4"])
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()

    model, tok = load(args.model)
    patch_mlx_lm()
    messages = [{"role": "user", "content": args.prompt}]
    prompt = tok.apply_chat_template(messages, add_generation_prompt=True) if tok.chat_template else tok.encode(args.prompt)
    x = mx.array(prompt)[None]
    cache = make_cache(model, args.cache)

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    logits = model(x, cache=cache)[:, -1, :]
    y = mx.argmax(logits, axis=-1)
    mx.eval(y)
    t_prefill = time.perf_counter() - t0

    out = []
    t1 = time.perf_counter()
    for _ in range(args.max_tokens):
        tid = y.item()
        if tid in tok.eos_token_ids:
            break
        out.append(tid)
        print(tok.decode([tid]), end="", flush=True)
        y = mx.argmax(model(y[:, None], cache=cache)[:, -1, :], axis=-1)
    mx.eval(y)
    t_decode = time.perf_counter() - t1
    print()
    print(f"\n[cache={args.cache}] prompt {len(prompt)} tok in {t_prefill:.2f} s | "
          f"generated {len(out)} tok at {len(out) / t_decode:.1f} tok/s | "
          f"KV cache {cache_nbytes(cache) / 2**20:.1f} MiB | peak memory {mx.get_peak_memory() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
