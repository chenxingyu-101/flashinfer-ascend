"""Ascend950 MegaCompressor: dual projection, ratio pooling, RMSNorm and ring cache update."""

import itertools

from flashinfer.operators.author_api import CatlassDslImplementation, DimRange, PythonKernel, Support
from flashinfer.operators.compressor.mega_compressor.operator import (
    HEAD,
    HIDDEN,
    MAX_BLOCKS,
    MAX_ROWS,
    MAX_SLOTS,
    OPERATOR,
    ROW,
)
from flashinfer.runtime import CapabilityCase, KernelConstraints

from .runner import CatlassDslMegaCompressorRunner


def _dtype_signatures():
    """Five required tensors, four optional int32 tensors (present or ``none``), one output."""
    return tuple(
        ("bfloat16", "bfloat16", "bfloat16", "float32", "bfloat16")
        + present
        + ("bfloat16",)
        for present in itertools.product(("int32", "none"), repeat=4)
    )


def _nd_only(signature):
    """Reject NZ inputs; absent optional tensors have no physical layout to check."""
    if any(layout and layout != "ND" for layout in signature.physical_layouts):
        return ("implementation requires ND physical layouts",)
    return ()


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/compressor/mega_compressor/Ascend950",
    target_soc="Ascend950",
    support=Support(
        dimensions={
            "T": DimRange(1, MAX_ROWS),
            "G": DimRange(1, MAX_ROWS),
            "H": DimRange(HIDDEN, HIDDEN),
            "D": DimRange(HEAD, HEAD),
            "ROW": DimRange(ROW, ROW),
            "BLK": DimRange(1, MAX_BLOCKS),
            "SLC": DimRange(1, MAX_SLOTS),
        },
        dtypes=("bfloat16", "float32", "int32", "none"),
        soc_models=("Ascend950",),
        # physical_layouts is declared through the admission hook instead: the
        # capability check rejects a None optional tensor (empty layout string),
        # while the kernel accepts every declared-absent control tensor.
        specializations=(
            ("tensor_contract", ("supported",)),
            ("sequence_layout", ("th_packed", "bsh")),
        ),
        cases=(CapabilityCase(
            name="dual_projection_pool_rmsnorm",
            compute_dtypes=("float32",),
            accumulator_dtypes=("float32",),
        ),),
        contiguous=True,
    ),
    admission=_nd_only,
    constraints=KernelConstraints(dtype_signatures=_dtype_signatures()),
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=CatlassDslMegaCompressorRunner,
)
