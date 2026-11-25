"""Milestone 7: our kernels inside a real mlx-lm model (skipped if the model is not downloaded)."""

import mlx.core as mx
import numpy as np
import pytest

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


def _model():
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL, local_files_only=True)
    except Exception:
        pytest.skip("model not in the local Hugging Face cache")
    from mlx_lm import load
    return load(MODEL)


@pytest.fixture(scope="module")
def model_tok():
    from metal_attention.integration import patch_mlx_lm, unpatch_mlx_lm
    m, t = _model()
    patch_mlx_lm()
    yield m, t
    unpatch_mlx_lm()


def _teacher_forced_logits(model, ids, cache, prefill=16):
    x = mx.array(ids)[None]
    out = [model(x[:, :prefill], cache=cache)[:, -1, :]]
    for t in range(prefill, len(ids) - 1):
        out.append(model(x[:, t:t + 1], cache=cache)[:, -1, :])
    return mx.concatenate(out).astype(mx.float32)


def test_fp16_logits_match_stock(model_tok):
    from metal_attention.integration import make_cache
    model, tok = model_tok
    ids = tok.encode("Paged attention stores the key-value cache in fixed-size blocks, much like an "
                     "operating system stores a process's memory in pages. " * 3)
    ref = _teacher_forced_logits(model, ids, make_cache(model, "stock"))
    ours = _teacher_forced_logits(model, ids, make_cache(model, "fp16"))
    assert mx.abs(ours - ref).max().item() < 0.25            # fp16 rounding of attention outputs
    agree = (mx.argmax(ours, -1) == mx.argmax(ref, -1)).astype(mx.float32).mean().item()
    assert agree >= 0.98


def test_greedy_generation_identical_fp16(model_tok):
    from metal_attention.integration import make_cache
    model, tok = model_tok
    x = mx.array(tok.encode("The capital of France is"))[None]
    outs = []
    for kind in ("stock", "fp16"):
        cache = make_cache(model, kind)
        y = mx.argmax(model(x, cache=cache)[:, -1, :], -1)
        ids = []
        for _ in range(12):
            ids.append(y.item())
            y = mx.argmax(model(y[:, None], cache=cache)[:, -1, :], -1)
        outs.append(ids)
    assert outs[0] == outs[1]


@pytest.mark.parametrize("kind", ["int8", "k8v4"])
def test_quantized_cache_close_to_stock(model_tok, kind):
    from metal_attention.integration import make_cache
    model, tok = model_tok
    ids = tok.encode("Quantizing the KV cache trades a little accuracy for a lot of memory. " * 4)
    ref = _teacher_forced_logits(model, ids, make_cache(model, "stock"))
    ours = _teacher_forced_logits(model, ids, make_cache(model, kind))
    agree = (mx.argmax(ours, -1) == mx.argmax(ref, -1)).astype(mx.float32).mean().item()
    assert agree >= 0.9


def test_patch_is_reversible():
    import mlx_lm.models.qwen2 as qwen2
    from metal_attention.integration import patch_mlx_lm, unpatch_mlx_lm
    unpatch_mlx_lm()                       # start from the stock state (a fixture may have patched)
    before = qwen2.scaled_dot_product_attention
    patch_mlx_lm()
    patch_mlx_lm()                         # idempotent
    assert qwen2.scaled_dot_product_attention is not before
    assert qwen2.scaled_dot_product_attention.__wrapped__ is before
    unpatch_mlx_lm()
    assert qwen2.scaled_dot_product_attention is before
