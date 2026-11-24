"""Load Metal kernel source from ``src/metal_attention/kernels/*.metal``.

``mx.fast.metal_kernel`` wants two strings: an optional *header* (helper
functions, constants, ``#include``s) and the *body* of the kernel function
(MLX generates the ``[[kernel]] void name(...)`` signature for us from the
input/output names). We keep kernels in real ``.metal`` files so they are
readable and syntax-highlighted, and split them with two marker comments:

    // @@header
    ...helpers...
    // @@body
    ...statements that run once per thread...

A file with no markers is treated as body-only.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels"

_HEADER = "// @@header"
_BODY = "// @@body"


@lru_cache(maxsize=None)
def load_kernel_source(name: str) -> tuple[str, str]:
    """Return ``(header, body)`` for ``kernels/<name>.metal``."""
    text = (KERNEL_DIR / f"{name}.metal").read_text()
    if _BODY not in text:
        return "", text
    pre, body = text.split(_BODY, 1)
    header = pre.split(_HEADER, 1)[1] if _HEADER in pre else ""
    return header.strip("\n") + "\n", body.strip("\n") + "\n"
