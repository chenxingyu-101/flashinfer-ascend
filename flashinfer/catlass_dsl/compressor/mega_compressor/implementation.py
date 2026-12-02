"""Ascend950 MegaCompressor: dual projection, ratio pooling, RMSNorm and ring cache update."""

import itertools

from flashinfer.operators.author_api import CatlassDslImplementation, DimRange, PythonKernel, Support
from flashinfer.operators.compressor.mega_compressor.operator import (
    HEAD,
    HIDDEN,
    MAX_BLOCKS,
    MAX_ROWS,
    MAX_SLOTS,
    NZ_SHAPE,
    OPERATOR,
    ROW,
)
from flashinfer.runtime import CapabilityCase, GraphCapability, KernelConstraints, ShapeRange
from flashinfer.runtime.schema import GraphReplaySpec

from .runner import CatlassDslMegaCompressorRunner

_KERNEL_ID = "catlass_dsl/compressor/mega_compressor/Ascend950"

# A captured launch reuses the plan prepare() built for the exact buffers and
# control values: no host parameter is rewritten before replay.
_GRAPH_REPLAY = GraphReplaySpec(
    validated_kernel_id=_KERNEL_ID,
    validation_tests=(
        "tests/framework/test_mega_compressor_graph_npu.py::test_graph_capture_replay_matches_eager",
    ),
    validated_environment="Ascend950DT_9582; torch 2.14.0+cpu; torch_npu 2.14.0; CANN 9.2.1",
    strategy="none",
)


def _dtype_signatures():
    """Five required tensors, four optional int32 tensors (present or ``none``), one output."""
    return tuple(
        ("bfloat16", "bfloat16", "bfloat16", "float32", "bfloat16")
        + present
        + ("bfloat16",)
        for present in itertools.product(("int32", "none"), repeat=4)
    )


def _weight_ranges(axes):
    """w_kv / w_gate (tensors 1 and 2) at exactly ``axes``."""
    return tuple(ShapeRange(name, tensor, axis, size, size)
                 for tensor in (1, 2) for axis, (name, size) in enumerate(axes))


WEIGHT_AXES_ND = (("D", HEAD), ("H", HIDDEN))                         # the [512, 5120] matrix
WEIGHT_AXES_NZ = tuple(zip(("k1", "h1", "h0", "k0"), NZ_SHAPE))       # its FRACTAL_NZ physical view [320, 32, 16, 16]


def _weight_layouts(signature):
    """Physical layouts the kernel reads: w_kv / w_gate (tensors 1 / 2) as ND or as FRACTAL_NZ (the 2-D tensor
    carrying the NZ tag, or its physical [320, 32, 16, 16] view -- the same bytes), both in one layout; every other
    present tensor ND.  Absent optional tensors and tensors without a format tag (empty string) have nothing to
    check; infer() rejects an unknown NPU format."""
    layouts = signature.physical_layouts
    if any(layout and layout != "ND" for index, layout in enumerate(layouts) if index not in (1, 2)):
        return ("implementation requires ND physical layouts for every tensor but w_kv / w_gate",)
    if len(layouts) > 2 and (any(layout not in ("", "ND", "NZ") for layout in layouts[1:3])
                             or layouts[1] != layouts[2]):
        return ("implementation requires w_kv / w_gate both ND or both FRACTAL_NZ (NZ: the 2-D tensor or its "
                "physical [320, 32, 16, 16] view)",)
    return ()


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=_KERNEL_ID,
    target_soc="Ascend950",
    support=Support(
        dimensions={
            "T": DimRange(1, MAX_ROWS),
            "G": DimRange(1, MAX_ROWS),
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
            ("sequence_layout", ("th_packed",)),
        ),
        # The weight axes are pinned per case (the two layouts are different shapes of the same matrix);
        # cases are OR-ed, everything else is AND-ed as before.
        cases=(
            CapabilityCase(
                name="dual_projection_pool_rmsnorm",
                compute_dtypes=("float32",),
                accumulator_dtypes=("float32",),
                shape_ranges=_weight_ranges(WEIGHT_AXES_ND),
            ),
            CapabilityCase(
                name="dual_projection_pool_rmsnorm_fractal_nz_weights",
                compute_dtypes=("float32",),
                accumulator_dtypes=("float32",),
                shape_ranges=_weight_ranges(WEIGHT_AXES_NZ),
            ),
        ),
        contiguous=True,
    ),
    admission=_weight_layouts,
    constraints=KernelConstraints(dtype_signatures=_dtype_signatures()),
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=CatlassDslMegaCompressorRunner,
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=_GRAPH_REPLAY,
)
