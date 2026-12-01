"""MegaCompressor: dual projection, ratio pooling, RMSNorm and ring cache update.

One logical operator: ``cmp_kv = compressor(x, wkv, wgate, state_cache,
cmp_ratio, norm_w, state_block_table=None, cu_seqlens=None, seqused=None,
start_pos=None, num_cores=None, eps=None)``.  The contract is the Triton
reference implementation (``references/triton_compressor.py``):

* ``x`` is ``[T, 5120]`` (packed) or ``[B, S, 5120]`` (BSH); ``wkv``/``wgate``
  are ``[512, 5120]`` BF16, ``norm_w`` is ``[512]`` BF16;
* ``state_cache`` is ``[blocks, slots, 1024]`` FP32 and is **updated in place**
  with the last ``slots`` projected rows of every segment (kv in the first 512
  columns, score in the last 512), at ``pos % slots`` of ``state_block_table[b]``;
* ``cmp_ratio`` is the pooling group size in ``[2, 128]``;
* ``state_block_table``/``cu_seqlens``/``seqused``/``start_pos`` are optional
  INT32 device tensors (``None`` keeps the implicit default: identity block
  table, ``x`` segments, full segments, zero start positions);
* ``num_cores`` is an optional scheduling hint; the result does not depend on it;
* ``eps`` is the RMSNorm epsilon (a non-negative float; the default ``1e-20`` is
  the reference's constant, and ``None`` is accepted by the runner as the same
  value).  It is a runtime kernel scalar: no value of ``eps`` recompiles or
  specialises the kernel;
* the returned ``cmp_kv`` is BF16 and **token-aligned** (V4.1): ``[T, 512]``
  packed, ``[B, S, 512]`` for BSH.  The g-th complete group of segment ``b`` is
  normalised and written at the row of its last token,
  ``lo + (g + 1) * cmp_ratio - start_pos[b] % cmp_ratio - 1`` with
  ``lo = cu_seqlens[b]`` (packed) or ``b * S`` (BSH); every other row is 0.  The
  caller must not apply another RMSNorm to the output.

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

INPUT_NAMES = (
    "x", "wkv", "wgate", "state_cache", "norm_w",
    "state_block_table", "cu_seqlens", "seqused", "start_pos",
)
OUTPUT_NAMES = ("cmp_kv",)
OPTIONAL_INPUTS = INPUT_NAMES[5:]


def _shape(tensor):
    return tuple(int(dim) for dim in tensor.shape)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _segment_count(x, cu_seqlens):
    """(B, T, packed) of one call; packed is defined by ``cu_seqlens`` exactly as in the reference."""
    if cu_seqlens is not None:
        if len(cu_seqlens.shape) != 1 or int(cu_seqlens.shape[0]) < 2:
            raise ValueError("cu_seqlens must be [B + 1] with B >= 1")
        return int(cu_seqlens.shape[0]) - 1, int(x.shape[0]), True
    if len(x.shape) == 2:
        return int(x.shape[0]), int(x.shape[0]), False
    return int(x.shape[0]), int(x.shape[0]) * int(x.shape[1]), False


def infer(arguments, layouts):
    """Validate metadata and describe the fresh output; never read Tensor values."""
    x = arguments["x"]
    wkv = arguments["wkv"]
    wgate = arguments["wgate"]
    cache = arguments["state_cache"]
    norm_w = arguments["norm_w"]
    ratio = arguments["cmp_ratio"]
    num_cores = arguments.get("num_cores")
    eps = arguments.get("eps")
    cu_seqlens = arguments.get("cu_seqlens")
    if type(ratio) is not int or not MIN_RATIO <= ratio <= MAX_RATIO:
        raise ValueError("cmp_ratio must be an integer in [2, 128]")
    if num_cores is not None and (type(num_cores) is not int or num_cores < 1):
        raise ValueError("num_cores must be a positive integer or None")
    if eps is not None and not (isinstance(eps, (int, float)) and eps >= 0):
        raise ValueError("eps must be a non-negative float or None")
    if len(x.shape) not in (2, 3):
        raise ValueError("x requires [T, 5120] (packed) or [B, S, 5120] (BSH)")
    if int(x.shape[-1]) != HIDDEN:
        # The kernel reads x as [T, 5120] row-major; a narrower last axis would be
        # over-read on device, so it is rejected before dispatch.
        raise ValueError("x requires 5120 hidden columns")
    if _shape(wkv) != (HEAD, HIDDEN) or _shape(wgate) != (HEAD, HIDDEN):
        raise ValueError("wkv/wgate require shape [512, 5120]")
    if len(cache.shape) != 3 or int(cache.shape[2]) != ROW:
        raise ValueError("state_cache requires shape [blocks, slots, 1024]")
    if _shape(norm_w) != (HEAD,):
        raise ValueError("norm_w requires shape [512]")
    if not cache.is_contiguous():
        # The kernel updates the cache through its [blocks * slots, 1024] view: a
        # non-contiguous cache would be written at rows the caller does not own.
        raise ValueError("state_cache must be contiguous")
    for tensor, name in ((x, "x"), (wkv, "wkv"), (wgate, "wgate"), (norm_w, "norm_w")):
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
    batch, tokens, packed = _segment_count(x, cu_seqlens)
    for name in ("state_block_table", "seqused", "start_pos"):
        tensor = arguments.get(name)
        if tensor is not None and int(tensor.shape[0]) != batch:
            raise ValueError("%s requires %d rows" % (name, batch))
    if packed and int(cu_seqlens.shape[0]) != batch + 1:
        raise ValueError("cu_seqlens requires B + 1 rows")
    if int(cache.shape[0]) < batch:
        raise ValueError("state_cache requires one block row per segment")
    # V4.1 token-aligned output: one row per input token (TH [T, 512], BSH [B, S, 512]);
    # the complete groups land on their last token's row, every other row is 0.
    if packed:
        shape = (tokens, HEAD)
    else:
        shape = (batch, int(x.shape[1]), HEAD)
    return Invocation(
        (x, wkv, wgate, cache, norm_w) + tuple(arguments.get(n) for n in OPTIONAL_INPUTS),
        (OutputSpec(shape, "bfloat16", x.device),),
        {"cmp_ratio": ratio, "num_cores": num_cores, "eps": eps},
        InferenceSpec(compute_dtype="float32", accumulator_dtype="float32"),
    )


OPERATOR = OperatorDefinition(
    name="mega_compressor",
    domain="compressor",
    op=OP,
    schema=(
        "(Tensor x, Tensor wkv, Tensor wgate, Tensor state_cache, "
        "int cmp_ratio, Tensor norm_w, Tensor? state_block_table=None, "
        "Tensor? cu_seqlens=None, Tensor? seqused=None, Tensor? start_pos=None, "
        "int? num_cores=None, float eps=1e-20) -> Tensor"
    ),   # eps: a concrete default (the reference constant), not None: the author schema grammar has no
        #     "float?" and torch rejects None for a plain "float" argument; the runner also takes eps=None
    output_names=OUTPUT_NAMES,
    infer=infer,
    tensor_shapes=(
        # The leading axis is T for packed inputs and B for BSH; the trailing
        # axes of x are only fixed at runtime (H = 5120), because one capability
        # signature cannot describe both ranks.  The optional control tensors are
        # flat and are validated by infer().
        ("T",), ("D", "H"), ("D", "H"), ("BLK", "SLC", "ROW"), ("D",),
        (1,), (1,), (1,), (1,), ("G",),
    ),
    description=(
        "MegaCompressor (Triton mode-2 contract): dual BF16 projection "
        "x @ [wkv | wgate]^T, softmax-weighted pooling of every complete "
        "cmp_ratio group (segment-head residual rows come from state_cache), "
        "BF16 rounding, RMSNorm with norm_w and eps (runtime scalar, default "
        "1e-20) and an in-place ring update of state_cache. x is [T, 5120] "
        "packed or [B, S, 5120] BSH; the output is token-aligned ([T, 512] / "
        "[B, S, 512]): each complete group is written at its last token's row, "
        "all other rows are 0, and the caller must not normalise again. The "
        "capability pins the leading axis and the fixed projection/cache "
        "dimensions, and infer() fixes H = 5120 for both ranks. The cache write "
        "(last `slots` rows of every segment, kv in columns [0, 512), score in "
        "[512, 1024)) is a side effect of the call and is not a declared output."
    ),
)
