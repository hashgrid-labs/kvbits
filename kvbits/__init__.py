"""KVBits — The 2KB Token: cross-layer int4 KV-cache compression with zero-materialization Triton decode."""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"

_CACHE_EXPORTS = {"Codec", "KVBitsCache", "band_indices", "band_slices", "register_attention"}
_KERNEL_EXPORTS = {"Decoder", "Layer", "layers", "pack"}

__all__ = sorted(_CACHE_EXPORTS | _KERNEL_EXPORTS | {"__version__"})


def __getattr__(name: str) -> Any:
    if name in _CACHE_EXPORTS:
        from kvbits import cache

        return getattr(cache, name)
    if name in _KERNEL_EXPORTS:
        from kvbits import decode_kernel

        return getattr(decode_kernel, name)
    raise AttributeError(f"module 'kvbits' has no attribute {name!r}")
