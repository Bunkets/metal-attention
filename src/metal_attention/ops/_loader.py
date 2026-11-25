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

Shared helpers live in their own ``.metal`` files (header section only) and
are pulled in with a line ``// @@include <name>`` inside a header; the loader
pastes that file's header in place (once per kernel, recursively).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels"

_HEADER = "// @@header"
_BODY = "// @@body"


_INCLUDE = "// @@include "


def _split(name: str) -> tuple[str, str]:
    text = (KERNEL_DIR / f"{name}.metal").read_text()
    if _BODY not in text:
        if _HEADER not in text:
            return "", text  # body-only file
        pre, body = text, ""  # header-only file (a shared helper)
    else:
        pre, body = text.split(_BODY, 1)
    header = pre.split(_HEADER, 1)[1] if _HEADER in pre else ""
    return header, body


def _expand(header: str, seen: set[str]) -> str:
    out = []
    for line in header.splitlines():
        if line.strip().startswith(_INCLUDE):
            dep = line.strip()[len(_INCLUDE):].strip()
            if dep not in seen:
                seen.add(dep)
                out.append(f"// ---- begin {dep}.metal ----")
                out.append(_expand(_split(dep)[0], seen))
                out.append(f"// ---- end {dep}.metal ----")
        else:
            out.append(line)
    return "\n".join(out)


@lru_cache(maxsize=None)
def load_kernel_source(name: str) -> tuple[str, str]:
    """Return ``(header, body)`` for ``kernels/<name>.metal``."""
    header, body = _split(name)
    if not body.strip():
        raise ValueError(f"{name}.metal has no `{_BODY}` section")
    header = _expand(header, {name})
    return header.strip("\n") + "\n", body.strip("\n") + "\n"
