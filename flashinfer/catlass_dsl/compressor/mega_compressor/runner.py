"""Compile the MegaCompressor kernels with CATLASS DSL and launch them on the calling stream."""

from flashinfer import config


class CatlassDslMegaCompressorRunner:
    def __init__(self, _descriptor):
        pass

    def __call__(self, x, wkv, wgate, state_cache, norm_w, state_block_table=None,
                 cu_seqlens=None, seqused=None, start_pos=None, output=None,
                 *, cmp_ratio=2, num_cores=None, eps=None):
        import torch

        # Imported here, not at module scope: metadata-only discovery must not pull
        # in torch or the CATLASS DSL (kernels.py imports both).
        from . import kernels

        if config.jit_disabled():
            raise RuntimeError("CATLASS DSL requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        try:
            from catlass import tla  # noqa: F401  (kernels.py traces with it)
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError(
                "CATLASS DSL requires ascend-catlass 2.3.0. Install the 'catlass-dsl' extra."
            ) from error

        empty = (int(x.shape[0]) == 0 if x.dim() == 2
                 else int(x.shape[0]) * int(x.shape[1]) == 0)
        if empty:
            # No rows at all: the reference returns a result whose row count is zero
            # and never touches the cache, so there is nothing to launch.
            return
        with torch.npu.device(x.device):
            plan = kernels._plan(x, state_cache, cmp_ratio, state_block_table,
                                 cu_seqlens, seqused, start_pos, num_cores)
            # eps (V4.1) is a runtime kernel scalar: it rides in the launch payload
            # (``_desc`` -> scalars -> ``_launch``), not in the metadata plan.
            kernels._launch(
                kernels._desc(x, wkv, wgate, state_cache, norm_w, output, plan, eps=eps))
