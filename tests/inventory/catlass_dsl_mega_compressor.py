"""Reviewed hardware and shape limits for the MegaCompressor CATLASS DSL kernel."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec, InputSignature
from tests.inventory import ReviewedKernel, shape_ranges


KERNELS = (
    ReviewedKernel(
        "catlass_dsl/compressor/mega_compressor/Ascend950",
        CapabilitySpec(
            op="compressor.mega_compressor",
            dtypes=("bfloat16", "float32", "int32", "none"),
            soc_models=("Ascend950",),
            # ND-only is enforced by the implementation admission hook: a None
            # optional tensor has no physical layout to check against a fixed set.
            specializations=(
                ("tensor_contract", ("supported",)),
                ("sequence_layout", ("th_packed",)),
            ),
            cases=(CapabilityCase(
                name="dual_projection_pool_rmsnorm",
                compute_dtypes=("float32",),
                accumulator_dtypes=("float32",),
            ),),
            shape_ranges=shape_ranges(
                # x is packed TH only (leading axis T; the BSH layout is not
                # supported). The trailing axes of x are fixed by infer(), which
                # also requires cu_seqlens. The four optional control tensors carry
                # no range: an absent one has no axis to check (infer() validates
                # their lengths instead).
                (
                    ("T",), ("D", "H"), ("D", "H"), ("BLK", "SLC", "ROW"),
                    ("D",), (), (), (), (), ("G",),
                ),
                {
                    "T": (1, 65536),
                    "G": (1, 65536),
                    "H": (5120, 5120),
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
