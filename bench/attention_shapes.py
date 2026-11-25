"""Model shapes used by every decode-attention benchmark (Milestones 2-7).

Head counts/dims are those of real, small open models (checked against their
published config.json files when integrating in M7); B = 1 (single-user
decode). KV bytes per token per layer = 2 * Hkv * D * itemsize.
"""

SHAPES = {
    # name: (Hq, Hkv, D)
    "llama3.2-1b": (32, 8, 64),
    "qwen2.5-1.5b": (12, 2, 128),
    "llama3-8b": (32, 8, 128),
}
CONTEXT_LENGTHS = [128, 512, 1024, 2048, 4096, 8192, 16384, 32768]


def kv_bytes(Hkv: int, L: int, D: int, itemsize: int, B: int = 1) -> int:
    """Compulsory DRAM traffic of one decode step: read all of K and V once."""
    return 2 * B * Hkv * L * D * itemsize
