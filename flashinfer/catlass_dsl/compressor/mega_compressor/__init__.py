"""Ascend950 MegaCompressor kernels implemented with CATLASS DSL."""


def prepare(*args, **kwargs):
    """Warm the plan/caches a graph-captured MegaCompressor call reuses (see kernels.prepare)."""
    from .kernels import prepare as _prepare

    return _prepare(*args, **kwargs)
