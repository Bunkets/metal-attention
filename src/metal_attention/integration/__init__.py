import importlib.util as _importlib_util

if _importlib_util.find_spec("mlx_lm") is None:
    raise ImportError(
        "metal_attention.integration needs mlx-lm (the optional [lm] extra). Install it with "
        "`pip install mlx-lm`, or reinstall with "
        "`pip install \"metal-attention[lm] @ git+https://github.com/YOUR-GITHUB-USER/metal-attention\"`."
    )

from .mlx_lm_patch import MetalKVCache, MetalQuantKVCache, make_cache, patch_mlx_lm, unpatch_mlx_lm  # noqa: E402

__all__ = ["MetalKVCache", "MetalQuantKVCache", "make_cache", "patch_mlx_lm", "unpatch_mlx_lm"]
