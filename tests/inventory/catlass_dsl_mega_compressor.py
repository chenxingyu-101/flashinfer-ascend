"""Reviewed hardware and shape limits for the MegaCompressor CATLASS DSL kernel."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec, InputSignature, ShapeRange
from tests.inventory import ReviewedKernel, shape_ranges


def _weight_ranges(axes):
    """w_kv / w_gate (tensors 1 and 2) at exactly ``axes``."""
    return tuple(ShapeRange(name, tensor, axis, size, size)
                 for tensor in (1, 2) for axis, (name, size) in enumerate(axes))


WEIGHT_AXES_ND = (("D", 512), ("H", 5120))                               # the [512, 5120] matrix
WEIGHT_AXES_NZ = tuple(zip(("k1", "h1", "h0", "k0"), (320, 32, 16, 16)))  # its FRACTAL_NZ physical view


KERNELS = (
    ReviewedKernel(
        "catlass_dsl/compressor/mega_compressor/Ascend950",
        CapabilitySpec(
            op="compressor.mega_compressor",
            dtypes=("bfloat16", "float32", "int32", "none"),
            soc_models=("Ascend950",),
            # ND / FRACTAL_NZ weights are admitted by the implementation hook: a
            # None optional tensor has no physical layout to check against a fixed set.
            specializations=(
                ("tensor_contract", ("supported",)),
                ("sequence_layout", ("th_packed",)),
            ),
            # The two weight layouts are different shapes of the same [512, 5120]
            # matrix: one case per shape (OR), everything else AND-ed as before.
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
            shape_ranges=shape_ranges(
                # x is packed TH only (leading axis T; the BSH layout is not
                # supported). The trailing axes of x are fixed by infer(), which
                # also requires cu_seqlens. w_kv / w_gate carry no shared axis
                # name (ND [512, 5120] or FRACTAL_NZ [320, 32, 16, 16]: see the
                # cases). The four optional control tensors carry no range: an
                # absent one has no axis to check (infer() validates their
                # lengths instead).
                (
                    ("T",), (), (), ("BLK", "SLC", "ROW"),
                    ("D",), (), (), (), (), ("G",),
                ),
                {
                    "T": (1, 65536),
                    "G": (1, 65536),
                    "D": (512, 512),
                    "ROW": (1024, 1024),
                    "BLK": (1, 65536),
                    "SLC": (1, 4096),
                },
            ),
        ),
        backend="catlass_dsl",
        source=("catlass_dsl", "Ascend950"),
        smoke_signature=InputSignature(
            "compressor.mega_compressor",
            dtypes=("bfloat16", "bfloat16", "bfloat16", "float32", "bfloat16",
                    "int32", "int32", "int32", "int32", "bfloat16"),
            shapes=((96, 5120), (512, 5120), (512, 5120), (8, 64, 1024), (512,),
                    (3,), (4,), (3,), (3,), (96, 512)),
            physical_layouts=("ND",) * 10,
            specializations=(("tensor_contract", "supported"),),
        ),
    ),
)
