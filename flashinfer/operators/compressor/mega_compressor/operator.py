"""MegaCompressor: dual projection, ratio pooling, RMSNorm and ring cache update.

One logical operator: ``cmp_kv = compressor(x, w_kv, w_gate, state_cache,
cmp_ratio, norm_weight_cmpkv, state_block_table=None, cu_seqlens=None, seqused=None,
start_pos=None, eps=None)``.  The contract is the Triton
reference implementation (``references/triton_compressor.py``):

* ``x`` is packed TH ``[T, 5120]`` only and ``cu_seqlens`` is required (the
  ``[B + 1]`` INT32 segment offsets): the BSH layout ``[B, S, 5120]`` is not
  supported; ``w_kv``/``w_gate`` are the ``[512, 5120]`` BF16 matrices, held as the
  ND row-major tensor or as torch_npu FRACTAL_NZ (the 2-D tensor carrying the NZ
  format, or its physical ``[320, 32, 16, 16]`` view ``(k1, h1, h0, k0)`` -- the
  same bytes); the layout is auto-detected from the format tag, both weights must
  share it, and there is no parameter for it; ``norm_weight_cmpkv`` is ``[512]``
  BF16;
* ``state_cache`` is ``[blocks, slots, 1024]`` FP32 and is **updated in place**
  with the last ``slots`` projected rows of every segment (kv in the first 512
  columns, score in the last 512), at ``pos % slots`` of ``state_block_table[b]``;
* ``cmp_ratio`` is the pooling group size in ``[2, 128]``;
* ``state_block_table``/``seqused``/``start_pos`` are optional INT32 device
  tensors (``None`` keeps the implicit default: identity block table, full
  segments, zero start positions);
* ``eps`` is the RMSNorm epsilon (a non-negative float; the default ``1e-20`` is
  the reference's constant, and ``None`` is accepted by the runner as the same
  value).  It is a runtime kernel scalar: no value of ``eps`` recompiles or
  specialises the kernel;
* the returned ``cmp_kv`` is BF16 and **token-aligned** (V4.1): ``[T, 512]``.
  The g-th complete group of segment ``b`` is normalised and written at the row
  of its last token, ``lo + (g + 1) * cmp_ratio - start_pos[b] % cmp_ratio - 1``
  with ``lo = cu_seqlens[b]``; every other row is 0.  The caller must not apply
  another RMSNorm to the output.

The author schema cannot annotate the in-place cache write (the framework's
``Tensor(a!)`` form is reserved for ``torch_declarations``, which an operator
without an ACLNN package does not use); the side effect is part of this
contract and is verified by ``cases.verify_effect``.
"""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "compressor.mega_compressor"
HIDDEN = 5120
HEAD = 512
ROW = 2 * HEAD
MIN_RATIO = 2
MAX_RATIO = 128
MIN_ROWS = 1
MAX_ROWS = 65536
MIN_SLOTS = 1
MAX_SLOTS = 4096
MIN_BLOCKS = 1
MAX_BLOCKS = 65536
STREAMS = 2  # projection streams: [kv | score]
NZ_SHAPE = (HIDDEN // 16, HEAD // 16, 16, 16)  # physical (k1, h1, h0, k0) = [320, 32, 16, 16] of a BF16
                                                # FRACTAL_NZ [512, 5120]: 16 x 16 fractals, k0 fastest

INPUT_NAMES = (
    "x", "w_kv", "w_gate", "state_cache", "norm_weight_cmpkv",
    "state_block_table", "cu_seqlens", "seqused", "start_pos",
)
OUTPUT_NAMES = ("cmp_kv",)
OPTIONAL_INPUTS = INPUT_NAMES[5:]


def _shape(tensor):
    return tuple(int(dim) for dim in tensor.shape)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _segment_count(x, cu_seqlens):
    """(B, T) of one call: B is the segment count of ``cu_seqlens`` (required -- a packed ``x`` has no implicit
    segment layout), T is the row count of ``x``."""
    if cu_seqlens is None:
        raise ValueError("cu_seqlens is required for the packed [T, 5120] input")
    if len(cu_seqlens.shape) != 1 or int(cu_seqlens.shape[0]) < 2:
        raise ValueError("cu_seqlens must be [B + 1] with B >= 1")
    return int(cu_seqlens.shape[0]) - 1, int(x.shape[0])


def _weight_form(tensor, name, layout):
    """``True`` for a FRACTAL_NZ weight, ``False`` for the ND one; both are the logical ``[512, 5120]`` BF16 matrix.
    ND is the 2-D row-major tensor; FRACTAL_NZ is the 2-D tensor carrying the NZ format tag, or its physical
    ``[320, 32, 16, 16]`` view ``(k1, h1, h0, k0)`` (k0 fastest; the same bytes).  ``layout`` is the framework's
    physical layout of the tensor (``"ND"`` / ``"NZ"`` / ``"unknown"``; ``None`` when layouts are not checked).
    A 4-D ``[320, 32, 16, 16]`` tensor without the NZ tag is a row-major (h, k) buffer, not the NZ bytes: rejected
    like every other shape, as is an unknown format tag."""
    shape = _shape(tensor)
    if shape == (HEAD, HIDDEN) and layout in (None, "ND", "NZ"):
        return layout == "NZ"
    if shape == NZ_SHAPE and layout in (None, "NZ"):
        return True
    raise ValueError(
        "%s: shape %s with physical layout %s is not a weight; a weight is the ND [512, 5120] row-major tensor, "
        "or the same [512, 5120] matrix as FRACTAL_NZ (the 2-D tensor, or its physical [320, 32, 16, 16] view)"
        % (name, shape, layout))


def infer(arguments, layouts):
    """Validate metadata and describe the fresh output; never read Tensor values."""
    x = arguments["x"]
    w_kv = arguments["w_kv"]
    w_gate = arguments["w_gate"]
    cache = arguments["state_cache"]
    norm_weight_cmpkv = arguments["norm_weight_cmpkv"]
    ratio = arguments["cmp_ratio"]
    eps = arguments.get("eps")
    cu_seqlens = arguments.get("cu_seqlens")
    if type(ratio) is not int or not MIN_RATIO <= ratio <= MAX_RATIO:
        raise ValueError("cmp_ratio must be an integer in [2, 128]")
    if eps is not None and not (isinstance(eps, (int, float)) and eps >= 0):
        raise ValueError("eps must be a non-negative float or None")
    if len(x.shape) != 2:
        raise ValueError("x requires [T, 5120]: the BSH layout is not supported")
    if int(x.shape[-1]) != HIDDEN:
        # The kernel reads x as [T, 5120] row-major; a narrower last axis would be
        # over-read on device, so it is rejected before dispatch.
        raise ValueError("x requires 5120 hidden columns")
    kv_nz = _weight_form(w_kv, "w_kv", layouts.get("w_kv") if layouts else None)
    gate_nz = _weight_form(w_gate, "w_gate", layouts.get("w_gate") if layouts else None)
    if kv_nz != gate_nz or w_kv.dim() != w_gate.dim():
        raise ValueError(
            "w_kv and w_gate must share one layout and form: both the ND [512, 5120] row-major tensors, both "
            "the [512, 5120] FRACTAL_NZ tensors, or both FRACTAL_NZ as the physical [320, 32, 16, 16] view")
    if len(cache.shape) != 3 or int(cache.shape[2]) != ROW:
        raise ValueError("state_cache requires shape [blocks, slots, 1024]")
    if _shape(norm_weight_cmpkv) != (HEAD,):
        raise ValueError("norm_weight_cmpkv requires shape [512]")
    if not cache.is_contiguous():
        # The kernel updates the cache through its [blocks * slots, 1024] view: a
        # non-contiguous cache would be written at rows the caller does not own.
        raise ValueError("state_cache must be contiguous")
    for tensor, name in ((x, "x"), (w_kv, "w_kv"), (w_gate, "w_gate"), (norm_weight_cmpkv, "norm_weight_cmpkv")):
        if _dtype(tensor) != "bfloat16":
            raise ValueError("%s requires bfloat16" % name)
    if _dtype(cache) != "float32":
        raise ValueError("state_cache requires float32")
    for name in OPTIONAL_INPUTS:
        tensor = arguments.get(name)
        if tensor is None:
            continue
        if _dtype(tensor) != "int32" or len(tensor.shape) != 1:
            raise ValueError("%s requires a flat int32 tensor" % name)
        if not tensor.is_contiguous():
            raise ValueError("%s must be contiguous" % name)
    batch, tokens = _segment_count(x, cu_seqlens)
    for name in ("state_block_table", "seqused", "start_pos"):
        tensor = arguments.get(name)
        if tensor is not None and int(tensor.shape[0]) != batch:
            raise ValueError("%s requires %d rows" % (name, batch))
    if int(cache.shape[0]) < batch:
        raise ValueError("state_cache requires one block row per segment")
    # V4.1 token-aligned output (packed TH only): one row per input token, [T, 512];
    # the complete groups land on their last token's row, every other row is 0.
    shape = (tokens, HEAD)
    return Invocation(
        (x, w_kv, w_gate, cache, norm_weight_cmpkv) + tuple(arguments.get(n) for n in OPTIONAL_INPUTS),
        (OutputSpec(shape, "bfloat16", x.device),),
        {"cmp_ratio": ratio, "eps": eps},
        InferenceSpec(compute_dtype="float32", accumulator_dtype="float32"),
    )


OPERATOR = OperatorDefinition(
    name="mega_compressor",
    domain="compressor",
    op=OP,
    schema=(
        "(Tensor x, Tensor w_kv, Tensor w_gate, Tensor state_cache, "
        "int cmp_ratio, Tensor norm_weight_cmpkv, Tensor? state_block_table=None, "
        "Tensor? cu_seqlens=None, Tensor? seqused=None, Tensor? start_pos=None, "
        "float eps=1e-20) -> Tensor"
    ),   # eps: a concrete default (the reference constant), not None: the author schema grammar has no
        #     "float?" and torch rejects None for a plain "float" argument; the runner also takes eps=None
    output_names=OUTPUT_NAMES,
    infer=infer,
    tensor_shapes=(
        # x is packed TH only ([T, 5120]; the BSH layout is not supported): the
        # capability pins its leading axis T and infer() fixes H = 5120, so the
        # trailing axes of x are not declared here; the output's G equals T.
        # w_kv / w_gate are the [512, 5120] matrix in ND or FRACTAL_NZ (the 2-D
        # tensor or its physical [320, 32, 16, 16] view): their axes are pinned
        # per capability case and validated by infer(), not by a shared name.
        # The optional control tensors are flat and are validated by infer().
        ("T",), (), (), ("BLK", "SLC", "ROW"), ("D",),
        (1,), (1,), (1,), (1,), ("G",),
    ),
    description=(
        "MegaCompressor (Triton mode-2 contract): dual BF16 projection "
        "x @ [w_kv | w_gate]^T, softmax-weighted pooling of every complete "
        "cmp_ratio group (segment-head residual rows come from state_cache), "
        "BF16 rounding, RMSNorm with norm_weight_cmpkv and eps (runtime scalar, default "
        "1e-20) and an in-place ring update of state_cache. x is packed TH "
        "only ([T, 5120] with cu_seqlens required; the BSH layout is not "
        "supported) and the output is token-aligned ([T, 512]): each complete "
        "group is written at its last token's row, all other rows are 0, and "
        "the caller must not normalise again. w_kv / w_gate are [512, 5120] in "
        "ND or FRACTAL_NZ (auto-detected from the format tag, both in one "
        "layout, no parameter for it). The capability pins the leading "
        "axis and the fixed projection/cache dimensions, and infer() fixes "
        "H = 5120. The cache write (last `slots` rows of every segment, kv in "
        "columns [0, 512), score in [512, 1024)) is a side effect of the call "
        "and is not a declared output."
    ),
)
