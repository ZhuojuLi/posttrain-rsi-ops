"""Minimal external plugin for ms-swift / mcore-bridge Qwen3 / GatedDeltaNet training.

Switches mcore_bridge GatedDeltaNet `causal_conv1d` backend from default 'triton'
to 'cuda' (Tri Dao's preinstalled causal_conv1d kernel), eliminating FLA #758
length-bucket Triton autotune recompilation with identical BF16 numerics and
zero extra GPU memory.

Usage:
  megatron sft ... --external_plugins /path/to/mcore_gdn_cuda_conv1d_plugin.py
"""
import os


def _patch_gdn_causal_conv1d() -> None:
    backend = os.environ.get("MCORE_GDN_CONV1D_BACKEND", "cuda").strip().lower()
    if backend not in ("cuda", "mix"):
        return
    import mcore_bridge.model.modules.gated_delta_net as gdn_mod

    orig_fn = getattr(gdn_mod, "causal_conv1d", None)
    if orig_fn is None or getattr(orig_fn, "_gdn_cuda_patched", False):
        return

    def _patched_causal_conv1d(*args, **kwargs):
        kwargs.setdefault("backend", backend)
        return orig_fn(*args, **kwargs)

    _patched_causal_conv1d._gdn_cuda_patched = True  # type: ignore[attr-defined]
    gdn_mod.causal_conv1d = _patched_causal_conv1d
    if os.environ.get("RANK", "0") == "0":
        print(
            f"[mcore_gdn_cuda_conv1d_plugin] Patched GatedDeltaNet causal_conv1d backend={backend!r}",
            flush=True,
        )


_patch_gdn_causal_conv1d()
