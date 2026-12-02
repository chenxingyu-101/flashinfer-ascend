"""Device-side CATLASS DSL sources and the host launch plan of MegaCompressor.

One mixed Cube+Vector kernel (``fused_kernel`` for T >= 256 and ``sp_kernel``
for the short single-tile shapes) implements the whole operator: dual BF16
projection GEMM, softmax-weighted ratio pooling (segment-head residual rows are
read back from ``state_cache``), BF16 rounding, RMSNorm and the in-place ring
update of ``state_cache``.  ``stage_x_kernel`` stages x into a zero-padded
scratch for the T < 256 shapes that do not run the segment-parallel kernel.
The module also owns the metadata-derived launch plan (``_plan``), the argument
binding (``_desc``) and the steady-state launcher (``_launch``); the runner in
``runner.py`` only adds the JIT/device guards and the per-call sequence.

Kernel layout (one mixed kernel, ``block_num = NB <= 28`` AI cores):
  cube  : flag-synced [256, 256, 128] / L0 [256, 256, 32] GEMM
          x[T, 5120] @ [w_kv^T | w_gate^T] with the raw BF16 weights read in place
          as column-major [K, 128] tiles per N tile (no host repack, no resident
          copy).  Work items are (M tile, N tile) cells dealt round-robin to the
          blocks so the four N tiles of one M tile run on four blocks and share
          the A tile through L2.  The FP32 tile is fixpiped from L0C straight into
          the two AIVs' UB (SPLIT_M), with no GM round trip.
  vector: each AIV owns 128 rows of the tile window, pools the complete groups
          whose last row is in its half, updates the cache rows and publishes the
          pooled chunks.  A group straddling a tile boundary is handed over
          through GM slots plus one grid barrier; the residual-history ordering
          and the pooled-chunk ordering use GM sequence flags.  After its item an
          AIV RMSNorms the pooled rows ``i % 4 == nt`` of both halves.
  short shapes (T < 256) run ``sp_kernel``: one M tile, one segment per AIV, the
  same cube/vector protocol with the x staging done inside the kernel.
Output (V4.1, token-aligned): packed TH only, ``[T, 512]`` (``cu_seqlens`` is
required; the BSH layout is not supported, V4.2).  The g-th complete group of
segment b is written at row ``lo + (g + 1) R - start[b] % R - 1`` (its last
token's row, ``lo = cu_seqlens[b]``); every other row of the fresh output is
written 0 by the AIV that owns it (a static share of the rows, after all norm
stores).  RMSNorm takes ``eps`` as a runtime scalar (default ``NORM_EPS``).
"""

from __future__ import annotations

import heapq
import os
import struct
import sys
import weakref
from collections import OrderedDict
from threading import Lock

import numpy as np
import torch
import torch_npu  # noqa: F401
import catlass.tla as tla

HIDDEN = 5120
HEAD = 512
ROW = 2 * HEAD          # [kv | score]: projection row == cache row
NZ_FORMAT = 29          # torch_npu ACL_FORMAT_FRACTAL_NZ (``get_npu_format``); ND is 0 (NCHW tag) or 2
NZ_SHAPE = (HIDDEN // 16, HEAD // 16, 16, 16)        # physical (k1, h1, h0, k0) = [320, 32, 16, 16] of a bf16
                                                        # FRACTAL_NZ [512, 5120]: 16 x 16 fractals, k0 fastest
NORM_EPS = 1e-20
VL = 64                 # one FP32 vector register = 64 lanes
META_SLOTS = 256        # pinned host metadata ring: one slot per in-flight call (1 MB; wraps only when the host runs > 256 launches ahead)
META_CAP = 1024         # int32 words per slot

_TLA_DT = {torch.bfloat16: tla.BFloat16, torch.float32: tla.Float32, torch.int32: tla.Int32}


# ---------------------------------------------------------------------------
# kernel-side helpers (plain Python: evaluated while the kernel is traced)
# ---------------------------------------------------------------------------
def _lay(n):
    return tla.make_layout(tla.make_shape(n), tla.make_stride(1))


def _lay2(r, c, stride_r):
    return tla.make_layout(tla.make_shape(r, c), tla.make_stride(stride_r, 1))


def _flat(ptr, n, coord=0):
    """1-D tile of ``n`` elements at ``ptr + coord`` (the offset may be runtime)."""
    return tla.make_tensor(ptr + coord, _lay(n))


def _chunk(ub, c, n=VL):
    """c-th n-lane chunk of a UB tensor (tile_view takes tile indices)."""
    return tla.tile_view(ub, tla.make_shape(n), tla.make_coord(c))


def _cast_params():
    return tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_RINT,
    )


@tla.jit
def _round_bf16_emul(v, preg):
    """f32 vector holding the exactly bf16-rounded (ties-to-even) values of ``v``.

    16-bit VectorSSA lanes are 32-bit slots in this DSL (a bf16 tile load reads
    every other element), so the rounding is emulated on the f32 bits: bf16 keeps
    7 mantissa bits -> bits + 0x7FFF + lsb(of the kept part), low 16 bits
    cleared.  Pooled values are finite and normal.
    """
    bits = v.bitcast(tla.Int32)
    parity = tla.bitwise_and(tla.shift_right(bits, 16), tla.full(1, dtype=tla.Int32))
    rounded = tla.bitwise_and(
        tla.add(tla.add(bits, tla.full(0x7FFF, dtype=tla.Int32), mask=preg), parity, mask=preg),
        tla.full(-65536, dtype=tla.Int32),
    )
    return rounded.bitcast(tla.Float32)


# ===========================================================================
# host side
# ===========================================================================
_CORES = {}
_BIND_CACHE = OrderedDict()       # (data_ptr, shape, strides, dtype, dynamic, device) -> host tensor
_GAMMA_F32 = OrderedDict()        # (id, data_ptr, version, device) -> (weakref, fp32 contiguous [512])
_META_RINGS = {}                  # device -> pinned host ring
_COMPILED = {}                    # compile key -> JitCompiledFunction


def _device_index(t):
    idx = t.device.index
    return torch.npu.current_device() if idx is None else int(idx)


def _core_nums(device_index):
    cores = _CORES.get(device_index)
    if cores is None:
        props = torch.npu.get_device_properties(device_index)
        cores = (int(props.cube_core_num), int(props.vector_core_num))
        _CORES[device_index] = cores
    return cores


def _ints(v):
    """Host control values as a plain list (list / ndarray / tensor; a device tensor costs one D2H)."""
    if v is None:
        return None
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().tolist()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return list(v)


def _capturing():
    """True while the calling thread's current stream is being captured."""
    return bool(torch_npu.npu.is_current_stream_capturing())


def _graph_ident(value):
    """Host-visible identity of one plan input; never reads device memory.

    An NPU tensor is identified by address/version/shape: the plan depends on its
    values, so prepare() and the captured call must pass the same tensor after its
    last write. Host tensors, ndarrays and lists are read directly (no stream op).
    """
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.device.type != "npu":
            return ("host", tuple(int(v) for v in value.tolist()))
        return ("npu", int(value.data_ptr()), int(value._version), tuple(int(v) for v in value.shape))
    if isinstance(value, np.ndarray):
        return ("host", tuple(int(v) for v in value.tolist()))
    return ("host", tuple(int(v) for v in value))


def _graph_key(x, state_cache, cmp_ratio, state_block_table, cu_seqlens, seqused, start_pos):
    """Buffer identity of a captured launch; computable without a D2H."""
    return (_device_index(x), int(cmp_ratio), tuple(int(v) for v in x.shape),
            tuple(int(v) for v in state_cache.shape),
            _graph_ident(state_block_table), _graph_ident(cu_seqlens),
            _graph_ident(seqused), _graph_ident(start_pos))


class _MetaRing:
    """Pinned host ring (one slot per in-flight call); upload = one H2D on the current stream.  Before the
    ring wraps (host more than ``nslots`` launches ahead of the device) the host waits for the event recorded
    after the previous round's last H2D, so a slot is never rewritten while its copy is still queued."""

    def __init__(self, device, nslots, cap):
        self.device = device
        self.n = nslots
        self.buf = torch.empty((nslots, cap), dtype=torch.int32, pin_memory=True)
        self.i = 0
        self.ev = None

    def upload(self, arr):
        if arr.size > self.buf.shape[1]:
            self.buf = torch.empty((self.n, arr.size), dtype=torch.int32, pin_memory=True)
        slot = self.i
        self.i = (self.i + 1) % self.n
        if slot == 0 and self.ev is not None:
            self.ev.synchronize()
        row = self.buf[slot, :arr.size]
        row.copy_(torch.from_numpy(arr))
        dst = row.to(self.device, non_blocking=True)
        if slot == self.n - 1:
            self.ev = torch.npu.Event()
            self.ev.record()
        return dst


def _meta_upload(arr, device):
    ring = _META_RINGS.get(device)
    if ring is None:
        ring = _META_RINGS[device] = _MetaRing(device, META_SLOTS, META_CAP)
    return ring.upload(arr)


def _bind_ptr(data_ptr, dtype, shape, strides, dynamic, device_index):
    """Host tensor for an explicit device address (pure address/layout metadata, cached)."""
    key = (int(data_ptr), tuple(shape), tuple(strides), dtype, bool(dynamic), device_index)
    entry = _BIND_CACHE.get(key)
    if entry is not None:
        _BIND_CACHE.move_to_end(key)
        return entry
    ptr = tla.make_ptr(_TLA_DT[dtype], int(data_ptr), tla.AddressSpace.gm)
    layout = tla.make_layout(tla.make_shape(*shape), tla.make_stride(*strides))
    tt = tla.make_tensor(ptr, layout)
    if dynamic:
        tt = tt.mark_layout_dynamic()
    _BIND_CACHE[key] = tt
    while len(_BIND_CACHE) > 256:
        _BIND_CACHE.popitem(last=False)
    return tt


def _gamma_f32(t, device_index):
    """FP32 contiguous copy of norm_weight_cmpkv (bf16 -> fp32 is exact), cached per source tensor identity."""
    try:
        version = t._version
    except RuntimeError:
        return t.float().contiguous()
    key = (id(t), t.data_ptr(), version, t.device)
    entry = _GAMMA_F32.get(key)
    if entry is not None and entry[0]() is t:
        _GAMMA_F32.move_to_end(key)
        return entry[1]
    value = t.detach().float().contiguous()
    _GAMMA_F32[key] = (weakref.ref(t), value)
    while len(_GAMMA_F32) > 8:
        _GAMMA_F32.popitem(last=False)
    return value


def _compile(key, fn, args):
    entry = _COMPILED.get(key)
    if entry is None:
        entry = tla.compile(fn, *args, options="--npu-arch 3510")
        entry._get_executor()  # load the binary now
        _COMPILED[key] = entry
    return entry

BM = 256
BN = 256          # [kv 128 | score 128] of one 128-feature block
BK = 128
BK0 = 32
BK0S = 64        # R33-01: L0 K step of sp_kernel (half the MTE1 -> MMAD hand-offs of the [T <= 256] tile loop)
NT = 4            # N tiles per M tile (1024 / 256)
HPR = 128         # rows per AIV half
RING = NT         # fp32 GM tile slots (slot == nt): only the short last tile of the launch uses them
BK0_KS = 64         # R41: L0 K step of the K-split cube loop (half the MTE1 -> MMAD hand-offs of BK0 = 32; L0A/L0B
                   #   2 x 32 KB each at BMX = 256, the budget sp_kernel uses with BK0S = 64); KG == 1 keeps BK0
RC_KS = 16          # R40 default K-split reduction: rows per MTE2 chunk of a partial tile (16 x 256 f32 = 16 KB, x2);
                   #   halved when HIST > 16 (UB: the history buffer grows to 32 / 64 rows, see fused_kernel)
FW = 64           # one software flag slot = 64 int32 words (256 B: one SIMD store / one MTE block).
                  #   residual flags: one slot per (segment, N tile): the finaliser publishes (b, nt) after its
                  #   history read of N tile nt, a writer of that segment's cache rows polls (b, nt) before its
                  #   MTE3 write of nt.  pchg flags: one slot per (M tile, N tile, AIV): published by that AIV after
                  #   its pchg copy, polled by the other N-tile blocks of the M tile at the same AIV index before
                  #   their norm pass (the two AIVs of a block publish independently).
STW = 384         # straddle state words: per column block (m, s, acc) = 3 x 64
SLB = 8           # GM straddle state slots per M tile: [0, 4) head state (AIV1 of the item (t-1, nt) -> owner of
                  #   tile t), [4, 8) tail state (AIV0 of the item (t, nt) -> owner of tile t); the mid-tile slots
                  #   ([0, 4 NB) by block and N tile) precede them in the same buffer

_WS_FUSED = {}    # device index -> workspace dict
_TBL32 = {}       # int64 device block table identity -> int32 device copy (cast once per tensor identity)
_SEQ = {}         # device index -> next sequence number for GM flags
_META_CACHE = {}   # metadata key -> launch plan (host-side scheduling only; no tensor data)
_PLAN_LOCK = Lock()  # guards _META_CACHE insertion (the plan itself is read-only afterwards)
_PREPARED = OrderedDict()  # graph key -> plan built by prepare() (a captured launch looks it up by buffer identity)
_PREPARED_MAX = 16
_LAUNCHERS = {}   # (compiled key, metadata key) -> _Launcher (payload template; host-side only)
_FAST_LAUNCH = os.environ.get("MEGA_FAST_LAUNCH", "1") != "0"
# MEGA_FAST_LAUNCH_CHECK=1 compares the patched payload with the packer's on every launch (validation runs)
_FAST_LAUNCH_CHECK = os.environ.get("MEGA_FAST_LAUNCH_CHECK", "0") == "1"


try:   # aclrtStream handle of torch's current stream in one C call (~0.15 us; torch.npu.current_stream()
    import torch_npu  # noqa: F401  # .npu_stream costs ~3.5 us of Python per call -- same handle, verified on the
    _raw_stream = torch_npu._C._npu_getCurrentRawStream  # default stream and inside a torch.npu.stream() context)
except Exception:  # pragma: no cover
    _raw_stream = None


def _current_stream(device):
    """RT stream handle for the Ascend launch (the CATLASS adapter's value; the adapter itself as fallback)."""
    if _raw_stream is not None:
        try:
            return int(_raw_stream(device))
        except Exception:
            pass
    from catlass.base_dsl.runtime.ascend_stream_adapter import current_stream
    return int(current_stream(device))


class _Launcher:
    """Direct launch of a compiled mixed kernel with a patched payload (host-side scheduling only).

    The CATLASS executor rebuilds the whole launch payload on every call (argument rectification, per-slot type and
    range checks, memref field extraction, byte assembly; ~0.06 ms of the ~0.09 ms host time per call at
    T = 65536, of which the acl launch itself is ~0.026 ms).  The payload layout is a property of the compiled
    function and every non-pointer field of it is a property of the metadata key (shapes/strides of the bound
    tensors), so the payload CATLASS builds for the first call of a (compiled key, metadata key) pair is kept as a
    template and only the fields that change per call are rewritten: the tensor pointers and the int32 scalars.
    Two ABI forms: descriptor form (dynamic-layout tensors: 13-field / 3+2R-field memref runs, pointer = fields
    0/1) and, since R7 for the fused kernel / R10 for sp_kernel, direct form (every tensor bound with a static
    layout -> bare pointer
    slots, 8 bytes each; see compressor_fused).  The first launch of every launcher (and every launch under
    MEGA_FAST_LAUNCH_CHECK=1) is verified byte-equal to CATLASS's own payload for the same arguments; any mismatch
    or any unexpected executor state (debug print config, no ABI packer, adapter-rectified arguments) permanently
    disables the launcher and the standard ``fn(*args, block_num=NB)`` path is used instead."""

    def __init__(self, fn, args, device_index):
        self.ok = False
        self.direct = False
        self.fn = fn
        self.device = device_index
        try:
            from catlass import execution as execution_mod
            from catlass.base_dsl.jit_executor import _resolved_dyn_ubuf_bytes
            ex = fn._get_executor()
            module = ex.jit_module
            pc = module.print_config
            if pc.uses_scalar_print or pc.uses_tensor_print or pc.print_argument_layout:
                return
            if int(ex.device) != int(device_index):
                return
            ea = module.execution_args
            packer = ea.abi_packer
            if packer is None or len(args) != packer.logical_count:
                return
            KIND = execution_mod.KernelAbiArgumentKind
            if ea._direct_abi_arguments:
                # direct form: pointer slots (8 bytes) in argument order, then the contiguous 4-byte i32 scalars
                ps = [s for s in packer.slots if s.argument.kind is KIND.POINTER]
                sc = [s for s in packer.slots if s.argument.kind is KIND.SCALAR]
                if (len(ps) + len(sc) != len(packer.slots) or len(ps) != sum(isinstance(a, tla.Tensor) for a in args)
                        or any(s.end - s.start != 8 for s in ps) or not sc or any(s.end - s.start != 4 for s in sc)
                        or any(sc[i + 1].start - sc[i].start != 4 for i in range(len(sc) - 1))
                        or [s.start for s in ps] != sorted(s.start for s in ps) or max(s.start for s in ps) >= sc[0].start):
                    return
                self.direct = True
                self.poff = [s.start for s in ps]
                self.soff = sc[0].start
            else:
                if tuple(ea.get_rectified_args(args)) != tuple(args):
                    return
                # pointer slots: fields 0/1 (allocated, aligned) of every memref run; scalar slots: 4-byte i32 each
                self.poff = [run.start for run in packer.memref_runs]
                sc = [s for s in packer.slots if s.argument.kind is KIND.SCALAR]
                if not sc or not self.poff or any(s.end - s.start != 4 for s in sc) or \
                        any(sc[i + 1].start - sc[i].start != 4 for i in range(len(sc) - 1)):
                    return
                self.soff = sc[0].start
            payload = bytearray(ea.generate_launch_payload(args))
            payload = bytearray(execution_mod._append_debug_print_workspace_payload(
                bytes(payload), enabled=pc.uses_scalar_print))
            self.payload = payload
            self.function_handle = ex.function_handle
            self.dyn_ubuf_bytes = _resolved_dyn_ubuf_bytes(module, 0)
            self.print_config = pc
            self.launch_kernel = execution_mod.launch_kernel
            self.packer = (ea, packer)
            self.checked = False
            self._init_fast(execution_mod, payload, sc)
            self.ok = True
        except Exception:
            self.ok = False

    def _init_fast(self, execution_mod, payload, sc):
        """Steady-state launch state (R11): one persistent ctypes buffer holding the payload (only the pointer slots
        and the int32 scalars change per call), the launch attributes, and the acl entry point.  ``self.fast`` stays
        False when the state cannot be built (then the CATLASS wrapper path is used, as before)."""
        self.fast = False
        import ctypes
        import acl
        from catlass.base_dsl.runtime import ascend as _asc
        self.buf = (ctypes.c_uint8 * len(payload)).from_buffer(payload)
        self.baddr = ctypes.addressof(self.buf)
        self.blen = len(payload)
        self.cfg = ([{"id": _asc._ACL_LAUNCH_ATTR_DYN_UBUF_SIZE, "value": int(self.dyn_ubuf_bytes)}]
                    if self.dyn_ubuf_bytes > 0 else [])
        self.empty = []
        self.acl_launch = acl.rt.launch_kernel_with_host_args
        self.check_acl = _asc.check_acl_errors
        self.sfmt = f"<{len(sc)}i"
        self.nsc = len(sc)
        gaps = [self.poff[i + 1] - self.poff[i] for i in range(len(self.poff) - 1)]
        self.dup = False
        if self.direct and all(g == 8 for g in gaps):
            self.pfmt = f"<{len(self.poff)}Q"                        # contiguous 8-byte pointer slots
        elif not self.direct and all(g >= 16 for g in gaps):
            # memref runs: fields 0/1 (allocated, aligned) of every run get the data pointer, one pack_into per run
            # (struct 'x' pads are WRITTEN as zeros and would wipe the offset / size / stride fields of the run);
            # dup = the pointer is written twice per run
            self.pfmt = "<QQ"
            self.dup = True
        else:
            return
        self.fast = True

    def _verify(self, args, nb, p):
        """First launch of this launcher (or every launch under MEGA_FAST_LAUNCH_CHECK=1): the patched payload must
        be byte-equal to the one CATLASS builds for the same arguments.  ``p``: the patched payload buffer."""
        if args is None:
            raise RuntimeError("mega_compressor._Launcher.launch: argument tensors required for the payload check")
        ea, packer = self.packer
        ref = ea.generate_launch_payload(args)
        if bytes(p) != ref:
            self.ok = False
            print("[fused] direct-launch payload differs from the CATLASS packer's; using the standard path",
                  file=sys.stderr, flush=True)
            self.fn(*args, block_num=nb)
            return False
        self.checked = True
        return True

    def launch(self, args, ptrs, scalars, nb):
        """ptrs: the tensor data pointers in argument order; scalars: the int32 values in order.  ``args`` (the
        kernel's argument tensors) is only needed when this launch's payload is compared with the CATLASS packer's
        output (the launcher's first launch, or every launch under MEGA_FAST_LAUNCH_CHECK=1); None otherwise."""
        if self.fast:
            # steady state (R11): patch the persistent buffer in place and call acl directly (see _init_fast)
            if len(scalars) != self.nsc or len(ptrs) != len(self.poff):
                raise RuntimeError("mega_compressor._Launcher.launch: argument count differs from the compiled signature")
            if self.dup:
                for off, p in zip(self.poff, ptrs):
                    struct.pack_into(self.pfmt, self.buf, off, p, p)
            else:
                struct.pack_into(self.pfmt, self.buf, self.poff[0], *ptrs)
            struct.pack_into(self.sfmt, self.buf, self.soff, *scalars)
            if _FAST_LAUNCH_CHECK or not self.checked:
                if not self._verify(args, nb, self.buf):
                    return
            rc = self.acl_launch(self.function_handle, nb, _current_stream(self.device), self.cfg,
                                 self.baddr, self.blen, self.empty, 0)
            if int(rc) != 0:
                self.check_acl(rc, "acl.rt.launch_kernel_with_host_args")
            return
        p = bytearray(self.payload)
        if self.direct:
            for off, ptr in zip(self.poff, ptrs):
                p[off:off + 8] = ptr.to_bytes(8, "little")
        else:
            for off, ptr in zip(self.poff, ptrs):
                p[off:off + 16] = ptr.to_bytes(8, "little") * 2
        p[self.soff:self.soff + 4 * len(scalars)] = struct.pack(f"<{len(scalars)}i", *scalars)
        if _FAST_LAUNCH_CHECK or not self.checked:
            if not self._verify(args, nb, p):
                return
        self.launch_kernel(function_handle=self.function_handle, stream=_current_stream(self.device),
                           block_num=nb, payload=bytes(p), dyn_ubuf_bytes=self.dyn_ubuf_bytes,
                           print_config=self.print_config, device_id=self.device)


@tla.kernel
def stage_x_kernel(x: tla.Tensor, scratch: tla.Tensor, T: tla.Int32) -> None:
    """T < BM: x[T, 5120] -> scratch rows [BM - T, BM) (rows [0, BM - T) zeroed), one AIV per block.  The fused
    kernel is then given the scratch under a pointer bias of -(BM - T) rows, so its GEMM window [T - BM, T)
    (the Design Q shift of the single short M tile) reads exactly the staged rows and never past x.  x and
    scratch are bound as flat 1-D tiles (a kernel argument's rank must match its tiles).  Two UB buffers:
    ``ub0`` holds the zero pattern (written once by SIMD, only read by MTE3), ``ub`` the MTE2 -> MTE3 data path."""
    f_z = tla.flag("sx_z", tla.pipes.VECTOR, tla.pipes.MTE3)
    f_loaded = tla.flag("sx_loaded", tla.pipes.MTE2, tla.pipes.MTE3)
    f_drained = tla.flag("sx_drained", tla.pipes.MTE3, tla.pipes.MTE2)
    dtype16 = x.ptr.dtype
    ub = tla.make_tensor(tla.allocate(HIDDEN, dtype16, tla.AddressSpace.ub, 512), _lay(HIDDEN))
    ub0 = tla.make_tensor(tla.allocate(HIDDEN, dtype16, tla.AddressSpace.ub, 512), _lay(HIDDEN))
    H64 = tla.Int64(HIDDEN)
    zrows = BM - T
    with tla.vector():
        with tla.vec.func(mode="simd"):
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            cp = _cast_params()
            store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
            mask16 = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype16)
            z = tla.full(0.0, dtype=tla.Float32)
            for c2 in tla.range_constexpr(HIDDEN // VL):
                _chunk(ub0, c2).store(z.to(dtype16, cp, preg), store, mask=mask16)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        tla.set_flag(f_z)
        tla.wait_flag(f_z)
        # the copy branch consumes and re-arms f_drained (pre-armed here); the zero branch touches no flag
        tla.set_flag(f_drained)
        for r in tla.range(tla.arch.block_idx(), BM, tla.arch.block_num()):
            off = r.to(tla.Int64) * H64
            if r < zrows:
                tla.copy(_flat(scratch.ptr, HIDDEN, off), ub0)
            else:
                tla.wait_flag(f_drained)
                tla.copy(ub, _flat(x.ptr, HIDDEN, (r - zrows).to(tla.Int64) * H64))
                tla.set_flag(f_loaded)
                tla.wait_flag(f_loaded)
                tla.copy(_flat(scratch.ptr, HIDDEN, off), ub)
                tla.set_flag(f_drained)


_LAUNCHER_MAX = 128   # bounded _LAUNCHERS cache: a long run over many shapes / start positions must not keep a
                      # payload template (and its compiled-call reference) per (compiled key, metadata key) forever


def _trim_launchers():
    """Drop the oldest launcher templates beyond ``_LAUNCHER_MAX`` (FIFO, like ``_META_CACHE``); a dropped pair is
    rebuilt on its next call (the compiled function itself stays in ``_COMPILED``)."""
    while len(_LAUNCHERS) > _LAUNCHER_MAX:
        _LAUNCHERS.pop(next(iter(_LAUNCHERS)))


_STAGE_WS = {}    # device index -> [BM, HIDDEN] bf16 staging scratch (T < BM)


def _stage_small(x2d, T, device_index):
    """T < BM: stage x into the persistent scratch and return the biased data pointer under which logical
    row -(BM - T) is scratch row 0 (the kernel's GEMM window [T - BM, T) is then in bounds; a K-split M tile of
    BMX < BM rows reads the window [T - BMX, T) = scratch rows [BM - BMX, BM), zero rows then x, unchanged)."""
    buf = _STAGE_WS.get(device_index)
    if buf is None:
        buf = _STAGE_WS[device_index] = torch.zeros((BM, HIDDEN), dtype=torch.bfloat16, device=device_index)
    _, vec_cores = _core_nums(device_index)
    nb = min(int(vec_cores), BM)
    x_src = _bind_ptr(x2d.data_ptr(), torch.bfloat16, (T * HIDDEN,), (1,), True, device_index)
    sc_t = _bind_ptr(buf.data_ptr(), torch.bfloat16, (BM * HIDDEN,), (1,), True, device_index)
    args = (x_src, sc_t, tla.Int32(T))
    fn = _compile(("stage", device_index), stage_x_kernel, args)
    launched = False
    if _FAST_LAUNCH:
        lkey = ("stage", device_index, T)   # the template carries x's (dynamic) size T * HIDDEN
        L = _LAUNCHERS.get(lkey)
        if L is None:
            L = _LAUNCHERS[lkey] = _Launcher(fn, args, device_index)
            if not L.ok:
                _LAUNCHERS.pop(lkey, None)
            else:
                _trim_launchers()
        if L.ok:
            L.launch(args, (x2d.data_ptr(), buf.data_ptr()), (T,), nb)
            launched = True
    if not launched:
        fn(*args, block_num=nb)
    return buf.data_ptr() + (BM - T) * HIDDEN * 2


def _buckets(ratio):
    """UB geometry by cmp_ratio: (PROW = pooled rows kept per half-tile, HIST = history rows per chunk).
    Exact (single max) pooling whenever the history fits one chunk, i.e. ratio <= 65."""
    if ratio == 2:
        prow = 65
    elif ratio <= 4:
        prow = 44
    elif ratio <= 8:
        prow = 28
    elif ratio <= 16:
        prow = 16
    else:
        prow = 9
    if ratio <= 17:
        hist = 16
    elif ratio <= 33:
        hist = 32
    else:
        hist = 64
    return prow, hist




# ---------------------------------------------------------------------------
# kernel-side helpers
# ---------------------------------------------------------------------------
@tla.jit
def _publish(ubw, dst_ptr, value, f_v3_w, f_m3v_w):
    """Publish ``value`` (Int32) into a 256-B GM flag slot: full SIMD store to UB, then one MTE3 copy.
    Caller has waited ``f_m3v_w`` before the SIMD store if a previous publish is in flight.
    ``pipe_barrier(MTE3)`` first: the flag store is issued only after every earlier MTE3 store of this AIV has
    completed (the pchg rows guarded by a pflg slot), so a reader that observes the flag necessarily observes the
    data (software flags have no pipe attribution of their own, unlike cross_core_set_flag)."""
    tla.pipe_barrier(tla.pipes.MTE3)
    with tla.vec.func(mode="simd"):
        ubw.store(tla.full(value, dtype=tla.Int32))
    tla.set_flag(f_v3_w)
    tla.wait_flag(f_v3_w)
    tla.copy(tla.make_tensor(dst_ptr, _lay(FW)), ubw)
    tla.set_flag(f_m3v_w)


@tla.jit
def _poll(ubf, slot_ptr, seq, f_m2v_f):
    """Spin until the 256-B flag slot reads ``seq``: MTE2 copy, ``pipe_barrier(ALL)`` (the scalar pipe stalls
    until the copy has landed), then the scalar UB read.  Neither a VECTOR-pipe ``wait_flag`` nor
    ``pipe_barrier(MTE2)`` orders the scalar pipe: with either, the scalar read observed the *previous*
    poll's slot value (ubf still holds ``seq`` of the previous N tile) and the writer exited one N tile
    early -> the finaliser's history read of that N tile was clobbered (alternating N tiles wrong).
    ``f_m2v_f`` is unused (kept for call-site stability)."""
    v = tla.as_numeric(0)
    while v != seq:
        tla.copy(ubf, tla.make_tensor(slot_ptr, _lay(FW)))
        tla.pipe_barrier(tla.pipes.ALL)
        v = ubf[0]
    return v


@tla.jit
def _local_state(ubt_flat, ubh_flat, nh, ra, rb, cb, ubx, normalize):
    """Softmax partial state (m, s, acc) over ubh rows [0, nh) and ubt rows [ra, rb), column block cb,
    written to ubx chunks cb*3 + {0, 1, 2}.  Three passes like the oracle: max; exp(s - m) and sum;
    kv-weighted sum with the weight e * (1/s) when ``normalize`` == 1 (the Phase-A order), else e."""
    with tla.vec.func(mode="simd"):
        preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        one = tla.full(1.0, dtype=tla.Float32)
        m = tla.full(-3.0e38, dtype=tla.Float32)
        for h0 in tla.range(0, nh):
            m = tla.max(m, _chunk(ubh_flat, h0 * 4 + 2 + cb).load(), mask=preg)
        for r0 in tla.range(ra, rb):
            m = tla.max(m, _chunk(ubt_flat, r0 * 4 + 2 + cb).load(), mask=preg)
        s = tla.full(0.0, dtype=tla.Float32)
        for h1 in tla.range(0, nh):
            e1 = tla.exp(tla.sub(_chunk(ubh_flat, h1 * 4 + 2 + cb).load(), m, mask=preg), mask=preg)
            s = tla.add(s, e1, mask=preg)
        for r1 in tla.range(ra, rb):
            e2 = tla.exp(tla.sub(_chunk(ubt_flat, r1 * 4 + 2 + cb).load(), m, mask=preg), mask=preg)
            s = tla.add(s, e2, mask=preg)
        nf = tla.full(tla.as_numeric(normalize).to(tla.Float32), dtype=tla.Float32)
        inv = tla.add(tla.mul(tla.div(one, s, mask=preg), nf, mask=preg), tla.sub(one, nf, mask=preg), mask=preg)
        acc = tla.full(0.0, dtype=tla.Float32)
        for h2 in tla.range(0, nh):
            e3 = tla.exp(tla.sub(_chunk(ubh_flat, h2 * 4 + 2 + cb).load(), m, mask=preg), mask=preg)
            acc = tla.add(acc, tla.mul(_chunk(ubh_flat, h2 * 4 + cb).load(), tla.mul(e3, inv, mask=preg), mask=preg),
                          mask=preg)
        for r2 in tla.range(ra, rb):
            e4 = tla.exp(tla.sub(_chunk(ubt_flat, r2 * 4 + 2 + cb).load(), m, mask=preg), mask=preg)
            acc = tla.add(acc, tla.mul(_chunk(ubt_flat, r2 * 4 + cb).load(), tla.mul(e4, inv, mask=preg), mask=preg),
                          mask=preg)
        _chunk(ubx, cb * 3).store(m)
        _chunk(ubx, cb * 3 + 1).store(s)
        _chunk(ubx, cb * 3 + 2).store(acc)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _hist_state(ubh_flat, nh, cb, ubx):
    """Unnormalised softmax partial state (m, s, acc) over ubh rows [0, nh) only, column block cb -> ubx
    chunks cb*3 + {0, 1, 2} (one chunk of a long history)."""
    with tla.vec.func(mode="simd"):
        preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        m = tla.full(-3.0e38, dtype=tla.Float32)
        for h0 in tla.range(0, nh):
            m = tla.max(m, _chunk(ubh_flat, h0 * 4 + 2 + cb).load(), mask=preg)
        s = tla.full(0.0, dtype=tla.Float32)
        acc = tla.full(0.0, dtype=tla.Float32)
        for h1 in tla.range(0, nh):      # R19: one pass for s and acc (unnormalised chunk state: acc weighs by e, not e / s)
            e1 = tla.exp(tla.sub(_chunk(ubh_flat, h1 * 4 + 2 + cb).load(), m, mask=preg), mask=preg)
            s = tla.add(s, e1, mask=preg)
            acc = tla.add(acc, tla.mul(_chunk(ubh_flat, h1 * 4 + cb).load(), e1, mask=preg), mask=preg)
        _chunk(ubx, cb * 3).store(m)
        _chunk(ubx, cb * 3 + 1).store(s)
        _chunk(ubx, cb * 3 + 2).store(acc)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _merge_state(ubx, ubs, cb):
    """ubx = online-softmax merge of ubs (continuation / running state) and ubx (local partial)."""
    with tla.vec.func(mode="simd"):
        preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        m_c = _chunk(ubs, cb * 3).load()
        s_c = _chunk(ubs, cb * 3 + 1).load()
        a_c = _chunk(ubs, cb * 3 + 2).load()
        m_l = _chunk(ubx, cb * 3).load()
        s_l = _chunk(ubx, cb * 3 + 1).load()
        a_l = _chunk(ubx, cb * 3 + 2).load()
        m = tla.max(m_c, m_l, mask=preg)
        cc = tla.exp(tla.sub(m_c, m, mask=preg), mask=preg)
        cl = tla.exp(tla.sub(m_l, m, mask=preg), mask=preg)
        s = tla.add(tla.mul(s_c, cc, mask=preg), tla.mul(s_l, cl, mask=preg), mask=preg)
        a = tla.add(tla.mul(a_c, cc, mask=preg), tla.mul(a_l, cl, mask=preg), mask=preg)
        _chunk(ubx, cb * 3).store(m)
        _chunk(ubx, cb * 3 + 1).store(s)
        _chunk(ubx, cb * 3 + 2).store(a)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _copy_state(src_flat, dst_flat):
    with tla.vec.func(mode="simd"):
        preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        for c in tla.range_constexpr(6):
            _chunk(dst_flat, c).store(_chunk(src_flat, c).load(), mask=preg)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _finalize(ubx, cb, ubp_flat, pchunk, needs_inv):
    """Pooled column block = bf16-rounded(acc * (1/s)) (or acc when already normalised) -> ubp chunk."""
    with tla.vec.func(mode="simd"):
        preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        one = tla.full(1.0, dtype=tla.Float32)
        s = _chunk(ubx, cb * 3 + 1).load()
        a = _chunk(ubx, cb * 3 + 2).load()
        nf = tla.full(tla.as_numeric(needs_inv).to(tla.Float32), dtype=tla.Float32)
        inv = tla.add(tla.mul(tla.div(one, s, mask=preg), nf, mask=preg), tla.sub(one, nf, mask=preg), mask=preg)
        _chunk(ubp_flat, pchunk).store(_round_bf16_emul(tla.mul(a, inv, mask=preg), preg), mask=preg)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _norm_row_at(pooled_ub, j, gam_ub, out16_ub, orow, eps):
    """RMSNorm of row ``j`` of ``pooled_ub`` (1-D tile over [rows, 512] f32 rows) -> bf16 row
    ``orow`` of ``out16_ub`` (1-D tile over [rows, 512]); fp32 mean square + eps (V4.1: runtime scalar),
    rsqrt scale, gamma, bf16 store."""
    with tla.vec.func(mode="simd"):
        preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        dtype16 = out16_ub.ptr.dtype
        cp = _cast_params()
        store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        mask16 = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype16)
        sq = tla.full(0.0, dtype=tla.Float32)
        for c0 in tla.range_constexpr(HEAD // VL):
            p = _chunk(pooled_ub, j * (HEAD // VL) + c0).load()
            sq = tla.add(sq, tla.mul(p, p, mask=preg), mask=preg)
        total = sq.reduce(tla.ReductionOp.ADD, mask=preg)
        var = total * (1.0 / HEAD) + eps
        scale = tla.div(tla.full(1.0, dtype=tla.Float32),
                        tla.sqrt(tla.full(var, dtype=tla.Float32), mask=preg), mask=preg)
        for c1 in tla.range_constexpr(HEAD // VL):
            res = tla.mul(tla.mul(_chunk(pooled_ub, j * (HEAD // VL) + c1).load(), scale, mask=preg),
                          _chunk(gam_ub, c1).load(), mask=preg)
            _chunk(out16_ub, orow * (HEAD // VL) + c1).store(res.to(dtype16, cp, preg), store, mask=mask16)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _zero_row16(out16_flat, nrows=1):
    """SIMD fill of ``nrows`` consecutive bf16 rows of 512 (64-lane chunks) with 0."""
    with tla.vec.func(mode="simd"):
        preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        dtype16 = out16_flat.ptr.dtype
        cp = _cast_params()
        store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        mask16 = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype16)
        z = tla.full(0.0, dtype=tla.Float32)
        for c2 in tla.range_constexpr(nrows * HEAD // VL):
            _chunk(out16_flat, c2).store(z.to(dtype16, cp, preg), store, mask=mask16)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _seg_of_row(meta, B, b, row):
    """Index of the segment whose used rows contain ``row`` (segments sorted by base), else -1.
    meta: [base (B) | used (B) | ...]; the scan starts at ``b`` (<= the segment's index)."""
    res = tla.as_numeric(-1)
    while (b < B) and (meta[b] <= row):
        if meta[B + b] > row - meta[b]:
            res = b
        b = b + 1
    return res


@tla.jit
def _row_done(meta, B, row, R, R64, b0):
    """V4.1: the segment whose completed row ``row`` is (``lo + (g + 1) R - start % R - 1`` of one of its complete
    groups), else -1: the segment whose used rows contain ``row`` (``_seg_of_row`` scanned from ``b0``)."""
    bs = _seg_of_row(meta, B, b0, row)
    res = tla.as_numeric(-1)
    if bs >= 0:
        smod = (meta[2 * B + bs].to(tla.Int64) % R64).to(tla.Int32)
        d = row - meta[bs] + smod + 1
        if (d > 0) and (d % R == 0) and (d // R - 1 < meta[3 * B + bs]):
            res = bs
    return res


@tla.jit
def _zero_pass(out, ubo, meta, B, out_rows, a, A, R, R64, f_v3_o, f_m3v_o):
    """V4.1: every output row of this AIV's share [out_rows a / A, out_rows (a + 1) / A) that is not a completed
    row is written 0 (the output is a fresh buffer).  It runs after all norm stores of the AIV (``f_m3v_o`` is
    waited here, so ``ubo`` is free): SIMD fills ``ubo`` (8 bf16 rows) with 0, ``f_v3_o`` publishes it to MTE3,
    and consecutive holes go in one copy (up to 8 rows; a decode hole at R = 2 is a single row).  Completed rows
    are written only by their owner and never by this pass (the predicate is the complement), so no barrier."""
    HEAD64 = tla.Int64(HEAD)
    tla.wait_flag(f_m3v_o)                  # VECTOR: ubo free
    _zero_row16(ubo, 8)
    tla.set_flag(f_v3_o)
    tla.wait_flag(f_v3_o)                   # MTE3: the zero block is in ubo
    za = out_rows * a // A
    zb = out_rows * (a + 1) // A
    row = za
    bcur = tla.as_numeric(0)                # scan start of _seg_of_row (the rows are visited in order)
    run = tla.as_numeric(0)                 # length of the open hole
    run0 = tla.as_numeric(0)                # first row of the open hole
    bs = tla.as_numeric(-1)
    while row < zb:
        bs = _row_done(meta, B, row, R, R64, bcur)
        if bs >= 0:                         # a completed row: the norm pass wrote it
            bcur = bs
            if run > 0:
                tla.copy(tla.make_tensor(out.ptr + run0.to(tla.Int64) * HEAD64, _lay2(run, HEAD, HEAD)),
                         tla.make_tensor(ubo.ptr, _lay2(run, HEAD, HEAD)))
                run = 0
        else:
            if run == 0:
                run0 = row
            run = run + 1
            if run == 8:
                tla.copy(tla.make_tensor(out.ptr + run0.to(tla.Int64) * HEAD64, _lay2(8, HEAD, HEAD)),
                         tla.make_tensor(ubo.ptr, _lay2(8, HEAD, HEAD)))
                run = 0
        row = row + 1
    if run > 0:
        tla.copy(tla.make_tensor(out.ptr + run0.to(tla.Int64) * HEAD64, _lay2(run, HEAD, HEAD)),
                 tla.make_tensor(ubo.ptr, _lay2(run, HEAD, HEAD)))
    tla.set_flag(f_m3v_o)                   # MTE3: ubo drained


@tla.jit
def _straddle_at(meta, B, bs, row, R, R64):
    """1 iff the complete group of segment ``bs`` containing ``row`` starts strictly before ``row``
    (so its head lies in the previous half / M tile)."""
    lo = meta[bs]
    used = meta[B + bs]
    smod = (meta[2 * B + bs].to(tla.Int64) % R64).to(tla.Int32)
    p = smod + row - lo
    res = tla.as_numeric(0)
    if (lo < row) and (row < lo + used) and (p % R != 0) and ((p // R + 1) * R <= smod + used):
        res = 1
    return res


@tla.jit
def _hist_rows(ubh_ptr, state, row0, s0, n, cs, nt):
    """Cache rows (row0 + (s0 + i) % cs), i < n -> ubh rows [0, n): kv columns [128 nt, +128) of the cache
    row -> ubh columns [0, 128), score columns [512 + 128 nt, +128) -> ubh columns [128, 256).
    One run per slot wrap (the history may cycle through the small cache several times); each run as
    two [run, 128] f32 copies."""
    ROW64 = tla.Int64(ROW)
    row064 = row0.to(tla.Int64)
    off = tla.as_numeric(0)
    s = s0
    while off < n:
        n1 = cs - s
        if n1 > n - off:
            n1 = n - off
        s64 = s.to(tla.Int64)
        for part in tla.range_constexpr(2):
            src = tla.make_tensor(state.ptr + (row064 + s64) * ROW64 + tla.Int64(nt * 128 + part * 512),
                                  _lay2(n1, 128, ROW))
            dst = tla.make_tensor(ubh_ptr + off * BN + part * 128, _lay2(n1, 128, BN))
            tla.copy(dst, src)
        off = off + n1
        s = 0


@tla.jit
def _long_hist(ubh_ptr, ubt_ptr, state, row0, cs, st64, nh, cs64, nt, ubx, ubs, HIST, f_v2m_t, f_v2m_h, f_v2m_h2,
               f_m2v_h, f_m2v_h2, wait_t):
    """Long history (nh > HIST rows): running online merge over chunks of HIST rows -> ubs.  R18: the chunks alternate
    between ubh and ubt (ubt only receives the token rows after the merge), so the load of chunk c+1 overlaps the two
    passes over chunk c; R19: one pass for s and acc per chunk.  HIST = the kernel's constexpr (rows per chunk).
    Flag contract of the inline section it replaces (R27): consumes f_v2m_h, leaves f_v2m_h set and f_v2m_h2 consumed.
    wait_t == 1 (inline path): f_v2m_t is consumed first (ubt held the previous tile's token rows).  wait_t == 0 (R27
    prologue, before the barrier): ubt is free by construction and the f_v2m_t token is left in place for the token
    part that follows the barrier."""
    ubh_flat = tla.make_tensor(ubh_ptr, _lay(HIST * BN))
    ubt_flat = tla.make_tensor(ubt_ptr, _lay(128 * BN))
    nchunk = (nh + HIST - 1) // HIST
    nh64 = nh.to(tla.Int64)
    if tla.const_expr(wait_t):
        tla.wait_flag(f_v2m_t)        # VECTOR: ubt free (the previous tile's token rows are consumed)
    tla.wait_flag(f_v2m_h)            # VECTOR: ubh free
    n_c = nh
    if n_c > HIST:
        n_c = HIST
    slot0l = ((st64 - nh64) % cs64).to(tla.Int32)
    _hist_rows(ubh_ptr, state, row0, slot0l, n_c, cs, nt)     # chunk 0 -> ubh
    tla.set_flag(f_m2v_h)
    offc = tla.as_numeric(0)
    offn = tla.as_numeric(0)
    ncn = tla.as_numeric(0)
    slotn = tla.as_numeric(0)
    for c in tla.range(0, nchunk):
        offc = c * HIST
        n_c = nh - offc
        if n_c > HIST:
            n_c = HIST
        if c + 1 < nchunk:                      # MTE2: chunk c+1 -> the other buffer
            offn = offc + HIST
            ncn = nh - offn
            if ncn > HIST:
                ncn = HIST
            slotn = ((st64 - nh64 + offn.to(tla.Int64)) % cs64).to(tla.Int32)
            if c % 2 == 0:                      # -> ubt
                if c > 0:
                    tla.wait_flag(f_v2m_h2)     # VECTOR: the chunk in ubt is consumed
                _hist_rows(ubt_ptr, state, row0, slotn, ncn, cs, nt)
                tla.set_flag(f_m2v_h2)
            else:                               # -> ubh
                tla.wait_flag(f_v2m_h)
                _hist_rows(ubh_ptr, state, row0, slotn, ncn, cs, nt)
                tla.set_flag(f_m2v_h)
        if c % 2 == 0:                          # VECTOR: chunk c from ubh
            tla.wait_flag(f_m2v_h)
            for cbl in tla.range_constexpr(2):
                _hist_state(ubh_flat, n_c, cbl, ubx)
            tla.set_flag(f_v2m_h)              # VECTOR -> MTE2: ubh may be reloaded
        else:                                   # VECTOR: chunk c from ubt
            tla.wait_flag(f_m2v_h2)
            for cbl in tla.range_constexpr(2):
                _hist_state(ubt_flat, n_c, cbl, ubx)
            tla.set_flag(f_v2m_h2)             # VECTOR -> MTE2: ubt may be reloaded
        if c == 0:
            _copy_state(ubx, ubs)
        else:
            for cbm in tla.range_constexpr(2):
                _merge_state(ubx, ubs, cbm)
            _copy_state(ubx, ubs)
    tla.wait_flag(f_v2m_h2)    # VECTOR: the last chunk read from ubt is consumed (nchunk >= 2)


@tla.jit
def _cache_run(ubt_ptr, state, uboff64, row64, n, nt):
    """n consecutive cache rows starting at flat row ``row64`` <- ubt rows at word offset ``uboff64``
    (kv columns -> cache columns [128 nt, +128), score columns -> [512 + 128 nt, +128))."""
    ROW64 = tla.Int64(ROW)
    for part in tla.range_constexpr(2):
        tla.copy(tla.make_tensor(state.ptr + row64 * ROW64 + tla.Int64(nt * 128 + part * 512), _lay2(n, 128, ROW)),
                 tla.make_tensor(ubt_ptr + uboff64 + tla.Int64(part * 128), _lay2(n, 128, BN)))


@tla.jit
def _flush_rows(t64, k, pchg, ubn, ubo, out, ubg, i0, nb, orow, f_m2v_n, f_v3_o, f_m3v_o, f_m32_n, PROW, FN, RSTR,
                OSTR, eps):
    """RMSNorm + store of ``nb`` (<= 8) owned rows: pchg rows i0, i0 + RSTR, ... of this half -> output rows
    orow, orow + OSTR, ... (the four N-tile blocks of a tile each take the pooled rows i0 % 4 == nt; V4.1: the
    output stride is RSTR groups x R tokens, a runtime value).
    ``FN`` (development cut): bit 0 = RMSNorm, bit 1 = the MTE3 store."""
    HEAD64 = tla.Int64(HEAD)
    PROW64 = tla.Int64(PROW)
    PROW2_64 = tla.Int64(2 * PROW)
    k64 = k.to(tla.Int64)
    if tla.const_expr(FN & 4):              # development cut: enumeration only, no flush
        return
    tla.wait_flag(f_m32_n)                  # MTE2
    tla.copy(tla.make_tensor(ubn.ptr, _lay2(nb, HEAD, HEAD)),      # 2-D [nb, 512] (dynamic row count)
             tla.make_tensor(pchg.ptr + (t64 * PROW2_64 + k64 * PROW64 + i0.to(tla.Int64)) * HEAD64,
                              _lay2(nb, HEAD, RSTR * HEAD)))
    tla.set_flag(f_m2v_n)
    tla.wait_flag(f_m2v_n)                  # VECTOR
    tla.wait_flag(f_m3v_o)                  # VECTOR
    if tla.const_expr(FN & 1):
        for r in tla.range(0, nb):
            _norm_row_at(ubn, r, ubg, ubo, r, eps)
    tla.set_flag(f_v3_o)
    tla.wait_flag(f_v3_o)                   # MTE3
    if tla.const_expr(FN & 2):
        tla.copy(tla.make_tensor(out.ptr + orow.to(tla.Int64) * HEAD64, _lay2(nb, HEAD, OSTR * HEAD)),
                 tla.make_tensor(ubo.ptr, _lay2(nb, HEAD, HEAD)))
    tla.set_flag(f_m32_n)
    tla.set_flag(f_m3v_o)


@tla.jit
def _ks_reduce(ubt_flat, tilegm, t64, nt64, row0, rs, hb, re, f_m2v_r, f_v2m_r, ubr_flat, RC, BMX, KG):
    """R40 K-split reduction (KG > 1): the owner AIV (the block that pools this N tile, i.e. the pooled-row owner)
    sums the K slices kg = 1 .. KG - 1 of
    its N tile into its own ubt half -- ubt rows [rs - hb, re - hb) += slot (t NT + nt) KG + kg, rows
    [row0 + rs - hb, row0 + re - hb) (the slices' rows of the same tile rows; row0 = this half's first tile row) --
    in chunks of RC rows through the two UB chunk buffers (parity-unrolled ping-pong: a flag cannot be chosen by a
    runtime index in this DSL).  The slices are complete: loop A's grid barrier precedes the call.  Nothing to do
    for an empty half (re <= rs)."""
    n = re - rs
    if n > 0:
        nch2 = (n + 2 * RC - 1) // (2 * RC)
        BN64 = tla.Int64(BN)
        for kg in tla.range_constexpr(1, KG):
            slot = (t64 * tla.Int64(NT) + nt64) * tla.Int64(KG) + tla.Int64(kg)
            for c2 in tla.range(0, nch2):
                r0 = c2 * 2 * RC
                n0 = n - r0
                if n0 > RC:
                    n0 = RC
                tla.wait_flag(f_v2m_r[0])      # MTE2: chunk buffer 0 free
                src = tla.make_tensor(tilegm.ptr + slot * tla.Int64(BMX * BN)
                                      + (row0 + rs - hb + r0).to(tla.Int64) * BN64, _lay2(n0, BN, BN))
                tla.copy(tla.make_tensor(ubr_flat[0].ptr, _lay2(n0, BN, BN)), src)   # same [n0, BN] shape both sides
                tla.set_flag(f_m2v_r[0])
                tla.wait_flag(f_m2v_r[0])      # VECTOR
                _add_chunks(ubt_flat, rs - hb + r0, ubr_flat[0], n0)
                tla.set_flag(f_v2m_r[0])
                r1 = r0 + RC
                n1 = n - r1
                if n1 > 0:                     # second chunk of the pair (an odd chunk count ends on buffer 0)
                    if n1 > RC:
                        n1 = RC
                    tla.wait_flag(f_v2m_r[1])  # MTE2: chunk buffer 1 free
                    src = tla.make_tensor(tilegm.ptr + slot * tla.Int64(BMX * BN)
                                          + (row0 + rs - hb + r1).to(tla.Int64) * BN64, _lay2(n1, BN, BN))
                    tla.copy(tla.make_tensor(ubr_flat[1].ptr, _lay2(n1, BN, BN)), src)
                    tla.set_flag(f_m2v_r[1])
                    tla.wait_flag(f_m2v_r[1])  # VECTOR
                    _add_chunks(ubt_flat, rs - hb + r1, ubr_flat[1], n1)
                    tla.set_flag(f_v2m_r[1])


@tla.jit
def _add_chunks(ubt_flat, row0, ubr_flat, n):
    """SIMD: ubt rows [row0, row0 + n) += ubr (n x 256 f32, flat), 64-lane chunks (4 per row)."""
    with tla.vec.func(mode="simd"):
        preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        n4 = n * 4
        for ch in tla.range(0, n4):
            dstc = _chunk(ubt_flat, row0 * 4 + ch)
            srcc = _chunk(ubr_flat, ch)
            dstc.store(tla.add(dstc.load(), srcc.load(), mask=preg), mask=preg)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)



@tla.jit
def _copool_work(ubt_flat, ubt_ptr, ubh_ptr, ubh_flat, ubp_flat, ubx, ubw, ubf, pchg, flags, state, tilegm,
                 meta, tbl, nt, a, A, T, B, cs, R, seq, MTX, o_tws, o_ts, o_te, KG, BMX, HIST,
                 f_v2m_h, f_m2v_h, f_m23_h, f_v3_p, f_m3v_p, f_v3_w, f_m3v_w, f_m2v_f, f_m2v_t, f_m23_t, f_m32_t,
                 f_v2m2_t, f_m2v_r, f_v2m_r, ubr_flat, RC, f_v3_t, cv_free, ubs_c, f_vr_m2):
    """R41 co-pooling, the vector phase of one AIV between grid barrier #1 (all partials in GM) and the final grid
    barrier (the pchg exchange).  AIV ``a`` (of the A = 2 KG MT AIVs of N tile ``nt``: its KG blocks over all
    M tiles) owns the token rows [ra, rb) = [T a/A, T (a+1)/A) for the cache writes and the pooled groups
    [ja, jb) = [G a/A, G (a+1)/A) (global indices over the segments); it loads the kg = 0 slice of the union
    row span [rlo, rhi) -- split at M tile boundaries, every piece from its own tile's slots (tile row =
    token row - tws_t) -- sums the other slices (_ks_reduce), pools its groups whole (a history-extended first
    group reads the state cache; its
    finaliser publishes the residual flag), writes the cache rows of [ra, rb) and the pchg rows [ja, jb) (half 0,
    its N tile's columns)."""
    R64 = R.to(tla.Int64)
    cs64 = cs.to(tla.Int64)
    BN64 = tla.Int64(BN)
    FW64 = tla.Int64(FW)
    HEAD64 = tla.Int64(HEAD)
    nt64 = nt.to(tla.Int64)
    TS64 = tla.Int64(NT * KG * BMX * BN)   # partial slots per M tile
    G = tla.as_numeric(0)          # pooled rows of the launch (all segments)
    for b0 in tla.range(0, B):
        G = G + meta[3 * B + b0]
    # names (re)assigned inside the segment loops (DSL rule: initialise before a dynamic loop)
    lo = tla.as_numeric(0)
    used = tla.as_numeric(0)
    st64 = tla.Int64(0)
    tbl64 = tla.Int64(0)
    smod = tla.as_numeric(0)
    gb = tla.as_numeric(0)
    ob = tla.as_numeric(0)
    g = tla.as_numeric(0)
    g1 = tla.as_numeric(0)
    f0 = tla.as_numeric(0)
    f1 = tla.as_numeric(0)
    ra_g = tla.as_numeric(0)
    rb_g = tla.as_numeric(0)
    nh = tla.as_numeric(0)
    plain = tla.as_numeric(0)
    j = tla.as_numeric(0)
    slot0 = tla.as_numeric(0)
    ts1 = tla.as_numeric(0)
    te1 = tla.as_numeric(0)
    tws1 = tla.as_numeric(0)
    lo1 = tla.as_numeric(0)
    hi1 = tla.as_numeric(0)
    ts2 = tla.as_numeric(0)
    te2 = tla.as_numeric(0)
    tws2 = tla.as_numeric(0)
    lo2 = tla.as_numeric(0)
    hi2 = tla.as_numeric(0)
    nloc = tla.as_numeric(0)      # pooled rows in ubp
    hist_any = tla.as_numeric(0)
    ra = T * a // A
    rb = T * (a + 1) // A
    ja = G * a // A
    jb = G * (a + 1) // A
    rlo = ra                     # [rlo, rhi): the cache range plus the token rows of the groups [ja, jb)
    rhi = rb
    for b1 in tla.range(0, B):
        lo = meta[b1]
        used = meta[B + b1]
        smod = (meta[2 * B + b1].to(tla.Int64) % R64).to(tla.Int32)
        gb = meta[3 * B + b1]
        g0 = ja - j
        if g0 < 0:
            g0 = 0
        g1 = jb - j
        if g1 > gb:
            g1 = gb
        if g1 > g0:
            f_lo = lo + g0 * R - smod            # first row of the share's first group (>= lo)
            if f_lo < lo:
                f_lo = lo
            f_hi = lo + (g1 - 1) * R - smod + R  # end of its last group (<= lo + used)
            if f_hi > lo + used:
                f_hi = lo + used
            if f_lo < rlo:
                rlo = f_lo
            if f_hi > rhi:
                rhi = f_hi
        j = j + gb
    n = rhi - rlo
    if n > 0:
        # ---- the kg = 0 slice rows [rlo, rhi) -> ubt rows [0, n), piecewise per M tile (tile t: token rows
        #      [ts_t, te_t) live in slot rows [ts_t - tws_t, te_t - tws_t) of slot (t NT + nt) KG)
        tla.set_flag(f_vr_m2)
        tla.wait_flag(f_vr_m2)          # MTE2: ordered after the barrier wait
        tla.wait_flag(f_v2m2_t)         # MTE2: SIMD is done reading ubt
        tla.wait_flag(f_m32_t)          # MTE2: MTE3 is done reading ubt
        if MTX == 1:                     # MTX = NB / (NT KG): compile-time tile count (structural, like KG)
            tws1 = meta[o_tws]
            src = tla.make_tensor(tilegm.ptr + nt64 * tla.Int64(KG * BMX * BN) + (rlo - tws1).to(tla.Int64) * BN64,
                                  _lay2(n, BN, BN))
            tla.copy(tla.make_tensor(ubt_ptr, _lay2(n, BN, BN)), src)
        else:
            for t1 in range(0, MTX):
                ts1 = meta[o_ts + t1]
                te1 = meta[o_te + t1]
                tws1 = meta[o_tws + t1]
                lo1 = rlo
                if lo1 < ts1:
                    lo1 = ts1
                hi1 = rhi
                if hi1 > te1:
                    hi1 = te1
                if hi1 > lo1:
                    src = tla.make_tensor(tilegm.ptr + t1.to(tla.Int64) * TS64 + nt64 * tla.Int64(KG * BMX * BN)
                                          + (lo1 - tws1).to(tla.Int64) * BN64, _lay2(hi1 - lo1, BN, BN))
                    tla.copy(tla.make_tensor(ubt_ptr + (lo1 - rlo).to(tla.Int64) * BN64, _lay2(hi1 - lo1, BN, BN)), src)
        tla.set_flag(f_m2v_t)
        tla.set_flag(f_m23_t)
        tla.wait_flag(f_m2v_t)          # VECTOR: the slot rows are copied out
        tla.cross_core_set_flag(cv_free, tla.pipes.VECTOR)   # release the slot (ubt is private)
        if MTX == 1:
            _ks_reduce(ubt_flat, tilegm, tla.Int64(0), nt64, rlo - tws1, 0, 0, n, f_m2v_r, f_v2m_r, ubr_flat, RC, BMX, KG)
        else:
            for t2 in range(0, MTX):
                ts2 = meta[o_ts + t2]
                te2 = meta[o_te + t2]
                tws2 = meta[o_tws + t2]
                lo2 = rlo
                if lo2 < ts2:
                    lo2 = ts2
                hi2 = rhi
                if hi2 > te2:
                    hi2 = te2
                if hi2 > lo2:
                    _ks_reduce(ubt_flat, tilegm, t2.to(tla.Int64), nt64, rlo - tws2, lo2 - rlo, 0, hi2 - rlo,
                               f_m2v_r, f_v2m_r, ubr_flat, RC, BMX, KG)
    else:
        tla.cross_core_set_flag(cv_free, tla.pipes.VECTOR)   # empty share: release the slot unread (the cube's final wait)
    # ---- groups [ja, jb): pool whole (the token rows live in ubt rows [., rlo))
    j = tla.as_numeric(0)
    for b2 in tla.range(0, B):
        lo = meta[b2]
        used = meta[B + b2]
        st64 = meta[2 * B + b2].to(tla.Int64)
        smod = (st64 % R64).to(tla.Int32)
        gb = meta[3 * B + b2]
        ob = meta[4 * B + b2]
        if used > 0:
            tbl64 = tbl[b2].to(tla.Int64)
            g = ja - j
            if g < 0:
                g = 0
            g1 = jb - j
            if g1 > gb:
                g1 = gb
            while g < g1:
                f0 = lo + g * R - smod             # first row (precedes lo for a history-extended first group)
                f1 = f0 + R                        # <= lo + used (complete group)
                ra_g = f0
                if ra_g < lo:
                    ra_g = lo
                rb_g = f1
                nh = lo - f0
                if nh < 0:
                    nh = 0
                plain = 0
                if nh <= HIST:
                    plain = 1
                if nh > 0:
                    hist_any = 1
                    if nh <= HIST:
                        tla.wait_flag(f_v2m_h)     # VECTOR: previous history read complete
                        slot0 = ((st64 - nh.to(tla.Int64)) % cs64).to(tla.Int32)
                        _hist_rows(ubh_ptr, state, tbl64 * cs64, slot0, nh, cs, nt)
                        tla.set_flag(f_m2v_h)
                        tla.wait_flag(f_m2v_h)
                        for cb in tla.range_constexpr(2):
                            _local_state(ubt_flat, ubh_flat, nh, ra_g - rlo, rb_g - rlo, cb, ubx, plain)
                        tla.set_flag(f_v2m_h)     # VECTOR -> MTE2: ubh may be reloaded
                    else:
                        # long history (ratio > 65): running online merge over chunks of HIST rows
                        nchunk = (nh + HIST - 1) // HIST
                        nh64l = nh.to(tla.Int64)
                        for c in tla.range(0, nchunk):
                            off = c * HIST
                            n_c = nh - off
                            if n_c > HIST:
                                n_c = HIST
                            slot0l = ((st64 - nh64l + off.to(tla.Int64)) % cs64).to(tla.Int32)
                            tla.wait_flag(f_v2m_h)     # VECTOR: previous chunk's reads complete
                            _hist_rows(ubh_ptr, state, tbl64 * cs64, slot0l, n_c, cs, nt)
                            tla.set_flag(f_m2v_h)
                            tla.wait_flag(f_m2v_h)
                            for cbl in tla.range_constexpr(2):
                                _hist_state(ubh_flat, n_c, cbl, ubx)
                            tla.set_flag(f_v2m_h)     # VECTOR -> MTE2: ubh may be reloaded
                            if c == 0:
                                _copy_state(ubx, ubs_c)
                            else:
                                for cbm in tla.range_constexpr(2):
                                    _merge_state(ubx, ubs_c, cbm)
                                _copy_state(ubx, ubs_c)
                        for cbf in tla.range_constexpr(2):
                            _local_state(ubt_flat, ubh_flat, 0, ra_g - rlo, rb_g - rlo, cbf, ubx, 0)
                        for cbm2 in tla.range_constexpr(2):
                            _merge_state(ubx, ubs_c, cbm2)
                else:
                    for cb2 in tla.range_constexpr(2):
                        _local_state(ubt_flat, ubh_flat, 0, ra_g - rlo, rb_g - rlo, cb2, ubx, plain)
                for cb4 in tla.range_constexpr(2):
                    _finalize(ubx, cb4, ubp_flat, nloc * 2 + cb4, 1 - plain)
                nloc = nloc + 1
                if (g == 0) and (smod > 0):        # the segment's history-extended first group: residual flag
                    tla.wait_flag(f_m3v_w)
                    _publish(ubw, flags.ptr + (b2 * NT + nt).to(tla.Int64) * FW64, seq, f_v3_w, f_m3v_w)
                g = g + 1
        j = j + gb
    if hist_any == 1:
        tla.set_flag(f_m23_h)             # MTE2: all history reads are complete -> own cache write (MTE3)
    # ---- residual ordering: cache rows of a segment whose first group reads history wait for its finaliser
    j = tla.as_numeric(0)
    for b3 in tla.range(0, B):
        if (meta[6 * B + b3] != 0) and (meta[B + b3] > 0) and (meta[b3] < rb) and (meta[b3] + meta[B + b3] > ra):
            if (j < ja) or (j >= jb):     # this AIV does not pool that segment's group 0
                _poll(ubf, flags.ptr + (b3 * NT + nt).to(tla.Int64) * FW64, seq, f_m2v_f)
        j = j + meta[3 * B + b3]
    tla.set_flag(f_v3_t)                  # VECTOR -> MTE3: the residual polls passed
    # ---- pchg rows [ja, jb) of this N tile's columns (half 0)
    tla.set_flag(f_v3_p)
    tla.wait_flag(f_v3_p)                 # MTE3
    if nloc > 0:
        tla.copy(tla.make_tensor(pchg.ptr + ja.to(tla.Int64) * HEAD64 + nt64 * tla.Int64(128), _lay2(nloc, 128, HEAD)),
                 tla.make_tensor(ubp_flat.ptr, _lay2(nloc, 128, 128)))
        tla.set_flag(f_m3v_p)
        tla.wait_flag(f_m3v_p)            # VECTOR: ubp drained
    # ---- cache rows of [ra, rb): every segment's last min(used, cs) rows, this N tile's columns
    if n > 0:
        tla.wait_flag(f_m23_t)            # MTE3: the tile rows are loaded
        tla.wait_flag(f_v3_t)             # MTE3: the residual polls passed
        if hist_any == 1:
            tla.wait_flag(f_m23_h)        # MTE3: our own history reads have completed
        j = tla.as_numeric(0)
        for b4 in tla.range(0, B):
            used = meta[B + b4]
            if used > 0:
                lo = meta[b4]
                tbl64 = tbl[b4].to(tla.Int64)
                st64 = meta[2 * B + b4].to(tla.Int64)
                tail = used
                if tail > cs:
                    tail = cs
                wa = lo + used - tail
                if wa < ra:
                    wa = ra
                we = lo + used
                if we > rb:
                    we = rb
                if we > wa:
                    s0 = ((st64 + (wa - lo).to(tla.Int64)) % cs64).to(tla.Int32)
                    n1 = we - wa
                    if s0 + n1 > cs:
                        n1 = cs - s0
                    srcoff = tla.Int64((wa - rlo) * BN)
                    _cache_run(ubt_ptr, state, srcoff, tbl64 * cs64 + s0.to(tla.Int64), n1, nt)
                    if n1 < we - wa:
                        _cache_run(ubt_ptr, state, srcoff + tla.Int64(n1 * BN), tbl64 * cs64, we - wa - n1, nt)
        tla.set_flag(f_m32_t)             # MTE3: all reads of ubt are queued
        tla.set_flag(f_v2m2_t)            # VECTOR: SIMD is done reading ubt


@tla.jit
def _copool_norm(ubg, ubn, ubo, out, pchg, meta, B, nt, a, A, prowg, R, eps,
                 f_m2v_n, f_v3_o, f_m3v_o, f_m32_n):
    """R41-B R7: batched RMSNorm after the final grid barrier (every pchg row of the launch is visible).  AIV ``a``
    (of the A = 2 KG MT AIVs of N tile ``nt``) norms the pooled rows i == nt (mod 4) of its share [ja, jb) = [G a/A,
    G (a+1)/A) -- the four N-tile AIVs of a share split the rows, as in R41 -- but in batches: per segment b
    (global group range [j_b, j_b + gb)) the rows i == nt (mod 4) in [lo_r, lo_r + n_r) are pchg rows with stride 4
    and output rows lo_b + (i - j_b + 1) R - smod_b - 1 with stride 4 R (V4.1: token-aligned), so they go through
    _flush_rows (RSTR = 4, OSTR = 4 R) in batches of <= 8 rows: one flag handshake per batch instead of one per row."""
    R64 = R.to(tla.Int64)
    G = tla.as_numeric(0)
    for b0 in tla.range(0, B):
        G = G + meta[3 * B + b0]
    ja = G * a // A
    jb = G * (a + 1) // A
    j = tla.as_numeric(0)
    lo_r = tla.as_numeric(0)
    n_r = tla.as_numeric(0)
    i0 = tla.as_numeric(0)
    nb = tla.as_numeric(0)
    orow = tla.as_numeric(0)
    smod = tla.as_numeric(0)
    for bn in tla.range(0, B):
        gb = meta[3 * B + bn]
        if gb > 0:
            if (ja < j + gb) and (jb > j):
                lo_r = ja
                if lo_r < j:
                    lo_r = j
                n_r = jb
                if n_r > j + gb:
                    n_r = j + gb
                n_r = n_r - lo_r                  # rows of this segment in the share
                if n_r > 0:
                    i0 = lo_r + ((nt - lo_r % 4 + 4) % 4)   # first row of the share with i % 4 == nt
                    if i0 < lo_r + n_r:
                        nb = (lo_r + n_r - i0 + 3) // 4     # rows i == i0 + 4k in the share
                        smod = (meta[2 * B + bn].to(tla.Int64) % R64).to(tla.Int32)
                        orow = meta[4 * B + bn] + (i0 - j + 1) * R - smod - 1
                        while nb > 0:
                            nbb = nb
                            if nbb > 8:
                                nbb = 8
                            _flush_rows(tla.Int64(0), tla.as_numeric(0), pchg, ubn, ubo, out, ubg, i0, nbb, orow,
                                        f_m2v_n, f_v3_o, f_m3v_o, f_m32_n, prowg, 3, 4, 4 * R, eps)
                            i0 = i0 + 4 * nbb
                            orow = orow + 4 * nbb * R
                            nb = nb - nbb
        j = j + gb


# ---------------------------------------------------------------------------
# kernel
# ---------------------------------------------------------------------------
def _w_nz_tile(ptr, rows, h_blk, k_l1, dtype16):
    """W_NZ: one [rows, BK] tile of a weight held as torch_npu FRACTAL_NZ, i.e. the whole [HEAD, HIDDEN] weight as one
    GM zN tensor (``make_tensor`` binds the raw pointer; the layout is compile-time).  FRACTAL_NZ of a bf16 [512, 5120]
    is physical (k1, h1, h0, k0) = [320, 32, 16, 16] with k0 (= C0, 16 bf16 = 32 B) fastest, which is exactly the
    compact zN order of [heads, k]: h0 stride 16, h1 stride 256, k0 stride 1, k1 stride 512 * 16.  A [rows, 128 k] tile
    (rows | 128: a whole band of zN rows, head block h_blk, k block k_l1) is rows / 16 x 4 KB contiguous blocks and
    lands byte for byte in the compact L1 zN buffer (gm zN -> l1 zN: a plain block move).  The ND route reads the same
    tile as rows x 256 B rows with a 10240 B pitch; the L1 bytes are identical either way, so everything downstream of
    the L1 buffer (the nZ re-tag, the L0B tile_views, the MMAD) is unchanged."""
    return tla.tile_view(tla.make_tensor(ptr, tla.make_layout_with_tag((HEAD, HIDDEN), dtype16, tla.arch.zN)),
                         tla.make_shape(rows, BK), tla.make_coord(h_blk, k_l1))


def _w_tile(nd_ptr, ptr, row_w, rows, h_blk, k_l1, dtype16, W_NZ):
    """The GM tile of a weight for one MTE2 copy (fused KG == 1 / KG > 1 and sp NS == 1 share it).  ND: the row-major
    [rows, BK] tile (layout ``row_w``) at ``nd_ptr`` -- the 91cdb41 pointer expression, written out at the call site
    from the same ``ptr`` so the ND kernel is traced op for op as it was.  W_NZ: the zN fractal tile of the
    FRACTAL_NZ weight at ``ptr`` at head block h_blk (= N tile) and k block k_l1 (see _w_nz_tile)."""
    if tla.const_expr(W_NZ):
        return _w_nz_tile(ptr, rows, h_blk, k_l1, dtype16)
    return tla.make_tensor(nd_ptr, row_w)


@tla.kernel
def fused_kernel(x: tla.Tensor, w_kv: tla.Tensor, w_gate: tla.Tensor, state: tla.Tensor, out: tla.Tensor, tilegm: tla.Tensor,
                 flags: tla.Tensor, pflg: tla.Tensor, stg: tla.Tensor, pchg: tla.Tensor, meta: tla.Tensor, tbl: tla.Tensor,
                 gamma: tla.Tensor,
                 T: tla.Int32, MT: tla.Int32, B: tla.Int32, cs: tla.Int32,
                 out_rows: tla.Int32, R: tla.Int32, seq: tla.Int32, prowg: tla.Int32, eps: tla.Float32,
                 NB: tla.Constexpr[int], PROW: tla.Constexpr[int], HIST: tla.Constexpr[int],
                 KG: tla.Constexpr[int] = 1, BMX: tla.Constexpr[int] = BM,
                 STAGED: tla.Constexpr[bool] = False, COPOOL: tla.Constexpr[bool] = False,
                 W_NZ: tla.Constexpr[bool] = False) -> None:
    """R40 K split (KG > 1; the defaults trace the unchanged kernel): the core-starved fused path (B < NB_sp, one
    M tile per 256 rows = 4 MT items on 28 cube cores) deals every N tile as KG K-slice items (t, nt, kg_i), one
    per block, each a [BMX, BN, HIDDEN / KG] GEMM (BMX = the rows the single M tile carries).  The slices write
    fp32 partial tiles to GM slots; one extra mode-0 grid barrier precedes the pooling; the kg_i == 0 block (the
    "owner": the one that pools this N tile and RMSNorms its rows i % 4 == nt, i.e. the pooled-row owner) makes
    the tile whole for its halves by summing the other slices into its ubt (_ks_reduce), then pools as before.
    STAGED (T < BMX): x is bound raw and the AIVs copy its rows into the [BM, HIDDEN] scratch
    behind the partial slots (zero pad rows written once by the host) before one grid barrier, in place of the
    stage_x_kernel launch.  KG == 1 keeps the original code paths bit for bit (const_expr branches).
    ``eps``: the RMSNorm eps (runtime scalar, V4.1).  ``W_NZ``: the weights are torch_npu FRACTAL_NZ instead of
    ND (auto-detected by the launcher, see ``_weight_nz``); the GM tile views come from ``_w_tile``."""
    dtype16 = x.ptr.dtype
    bid = tla.arch.block_idx()
    K64 = tla.Int64(HIDDEN)
    BK64 = tla.Int64(BK)
    BN64 = tla.Int64(BN)
    HPR64 = tla.Int64(HPR)      # R26: heads per weight tile (kv | gate of one N tile)
    BK0X = BK0_KS if KG > 1 else BK0     # R41: L0 K step (KG == 1: the original BK0, every constant unchanged)
    KL0C = BK // BK0X                     # L0 steps per L1 K stage
    MIDB = NB * 8   # stg layout: [mid-tile slots: 8 per block (by N tile and item parity) | per M tile: head 4 | tail 4]
    # meta layout: [base B | used B | table B | start B | groups B | obase B | lens B | need_res B
    #               | first 2MT | tws MT | ts MT | te MT | ioff NB+1 | it 4MT | int 4MT]
    #               (ioff/it/int: the blocks' work lists -- item i of block b is (it[ioff[b] + i], int[ioff[b] + i]))
    #               R40 (KG > 1): | ikg 4 MT KG | vioff NB+1 | vit 4 MT | vint 4 MT   (K slice of each item; the
    #               vector-side work lists of the pooled-row owners -- empty for the helper blocks)
    o_first = 7 * B
    o_tws = o_first + 2 * MT
    o_ts = o_tws + MT
    o_te = o_ts + MT
    o_ioff = o_te + MT
    o_it = o_ioff + NB + 1
    if tla.const_expr(KG > 1):
        o_int = o_it + 4 * MT * KG               # the blocks' lists hold 4 MT KG items (one per block)
        o_ikg = o_int + 4 * MT * KG
        o_vioff = o_ikg + 4 * MT * KG
        o_vit = o_vioff + NB + 1
        o_vint = o_vit + 4 * MT
    else:
        o_int = o_it + 4 * MT
    io = meta[o_ioff + bid]
    nI = meta[o_ioff + bid + 1] - io
    if tla.const_expr(KG > 1):
        # R40: the staging scratch lives behind the partial slots of the tilegm allocation (same bytes, bf16 view);
        # the GEMM window [T - BMX, T) is scratch rows [BM - BMX, BM) under a bias of BM - T rows
        xs_base = tla.recast_ptr(tilegm.ptr, dtype=dtype16) + (MT * (NT * KG * BMX * BN * 2)).to(tla.Int64)
        xa = xs_base + tla.Int64((BM - T) * HIDDEN) if STAGED else x.ptr     # the cube's A operand base
    # ------------------------------------------------------------------ cube
    l1a_dr = (tla.flag("l1a0_dr", tla.pipes.MTE2, tla.pipes.MTE1), tla.flag("l1a1_dr", tla.pipes.MTE2, tla.pipes.MTE1))
    l1b_dr = (tla.flag("l1b0_dr", tla.pipes.MTE2, tla.pipes.MTE1), tla.flag("l1b1_dr", tla.pipes.MTE2, tla.pipes.MTE1))
    l1a_av = (tla.flag("l1a0_av", tla.pipes.MTE1, tla.pipes.MTE2), tla.flag("l1a1_av", tla.pipes.MTE1, tla.pipes.MTE2))
    l1b_av = (tla.flag("l1b0_av", tla.pipes.MTE1, tla.pipes.MTE2), tla.flag("l1b1_av", tla.pipes.MTE1, tla.pipes.MTE2))
    l0a_av = (tla.flag("l0a0_av", tla.pipes.CUBE, tla.pipes.MTE1), tla.flag("l0a1_av", tla.pipes.CUBE, tla.pipes.MTE1))
    l0b_av = (tla.flag("l0b0_av", tla.pipes.CUBE, tla.pipes.MTE1), tla.flag("l0b1_av", tla.pipes.CUBE, tla.pipes.MTE1))
    l0_ab_dr = tla.flag("l0_ab_dr", tla.pipes.MTE1, tla.pipes.CUBE)
    cv_ready = tla.cross_flag("cv_ready", mode=2)   # cube -> both AIVs: the N tile is in the AIVs' UB (or the GM slot)
    cv_free = tla.cross_flag("cv_free", mode=2)     # both AIVs -> cube: the destination may be overwritten
    xs01 = tla.cross_flag("xs01", mode=1)     # AIV0 -> AIV1 mid-tile handover (symmetric rendezvous)
    gbar = tla.cross_flag("g_bar", mode=0)    # grid barrier (FFTS SyncAll over all AIVs): cross-tile straddle states
    l1a_ptr = (tla.allocate(BMX * BK, dtype16, tla.AddressSpace.l1, 512), tla.allocate(BMX * BK, dtype16, tla.AddressSpace.l1, 512))
    # R26: L1 B = kv / gate [BK, 128] blocks, double buffered (4 x 32 KB = the former 2 x 64 KB)
    l1b_ptr = (tla.allocate(BK * HPR, dtype16, tla.AddressSpace.l1, 512), tla.allocate(BK * HPR, dtype16, tla.AddressSpace.l1, 512),
               tla.allocate(BK * HPR, dtype16, tla.AddressSpace.l1, 512), tla.allocate(BK * HPR, dtype16, tla.AddressSpace.l1, 512))
    l0a_ptr = (tla.allocate(BMX * BK0X, dtype16, tla.AddressSpace.l0a, 512), tla.allocate(BMX * BK0X, dtype16, tla.AddressSpace.l0a, 512))
    l0b_ptr = (tla.allocate(BK0X * BN, dtype16, tla.AddressSpace.l0b, 512), tla.allocate(BK0X * BN, dtype16, tla.AddressSpace.l0b, 512))
    l0c_ptr = tla.allocate(BMX * BN, tla.Float32, tla.AddressSpace.l0c, 1024)   # L0C capacity is 256 KB: no double buffering
    like_c = tla.make_tensor(x.ptr, _lay2(BMX, BN, BN))
    ubt_ptr = tla.allocate(HPR * BN, tla.Float32, tla.AddressSpace.ub, 256)   # Fixpipe SPLIT_M target (128 KB per AIV)
    ubt_full = tla.make_tensor(ubt_ptr, _lay2(BMX, BN, BN))   # cube view: rows [0, 128) -> AIV0 UB, [128, 256) -> AIV1 UB
    # R26: the raw weights w_kv / w_gate [N, K] row-major are read in place.  The GM tile of heads [128 nt, 128 nt + 128)
    # and columns [k64 * BK, +BK) is row-major [128, BK] (stride (HIDDEN, 1)): MTE2 GM RowMajor -> L1 zN with whole
    # 256 B rows; the zN bytes of the [heads, k] tile ARE the nZ layout of the [k, heads] view (probe MODE 6,
    # evidence/rounds/l0b_probe.log), so the L1 buffer is re-tagged nZ [BK, 128] for the k_l0 tile_views -> L0B nZ.
    # (The direct GM ColumnMajor -> L1 nZ route, variants/fused_r26c.py, reads the same bytes as 32 B fractal granules:
    # +3 us of MTE2 time on the saturated cube core of customer_087.)  L0B: ONE [BK0, BN] nZ tile (like_b is a [BK0, BN]
    # ColumnMajor shape/tag template; make_tensor_like maps it to nZ); its column halves [0, 128) (kv) and [128, 256)
    # (gate) are tile_views of that tile, written by two MTE1 copies.  (Two standalone [BK0, 128] nZ tiles at offsets
    # 0 / BK0 * HPR do not make up the [BK0, 256] operand: l0b_probe.log MODE 1 / 3.)
    row_w = tla.make_layout(tla.make_shape(HPR, BK), tla.make_stride(HIDDEN, 1))        # raw weight tile [heads, k]
    nz_w = tla.make_layout_with_tag((BK, HPR), dtype16, tla.arch.nZ)                     # the same bytes, [k, heads] view
    like_b = tla.make_tensor(w_gate.ptr, tla.make_layout(tla.make_shape(BK0X, BN), tla.make_stride(1, HIDDEN), layoutTag=tla.arch.ColumnMajor))
    k_l1_count = HIDDEN // BK
    k_l0_count = BK // BK0
    with tla.cube():
        for i in tla.range_constexpr(2):
            tla.set_flag(l1a_av[i])
            tla.set_flag(l1b_av[i])
            tla.set_flag(l0a_av[i])
            tla.set_flag(l0b_av[i])
        l1_buf = tla.as_numeric(0)
        l0_buf = tla.as_numeric(0)
        if tla.const_expr(STAGED):
            # the AIVs stage x before grid barrier #0 and release the A loads after it (MTE2-ordered); this is the
            # only extra cv_free consumption of the staged protocol (one pair of sets per block, see the vector side)
            if nI >= 1:
                tla.cross_core_wait_flag(cv_free, tla.pipes.MTE2)
        for i in tla.range(0, nI):
            t = meta[o_it + io + i]           # work item (t, nt) = one N tile of one M tile (this block's list)
            nt = meta[o_int + io + i]
            m0 = meta[o_tws + t]              # GEMM window start; short last tile: shifted back (rows [T-BMX, T))
            shifted = tla.as_numeric(0)
            if m0 != meta[o_ts + t]:
                shifted = 1   # ... its effective halves are not the UB halves -> GM slot + MTE2 (the AIVs' row0 = off)
            m64 = m0.to(tla.Int64)
            n64 = nt.to(tla.Int64)
            l0_c = tla.make_tensor_like(l0c_ptr, like_c, tla.arch.L0Clayout)
            if tla.const_expr(KG == 1):
                for k_l1 in tla.range(0, k_l1_count):
                    k64 = tla.Int64(k_l1)
                    gm_a = tla.make_tensor(x.ptr + m64 * K64 + k64 * BK64, _lay2(BMX, BK, HIDDEN))
                    kv_ptr = w_kv.ptr
                    gm_kv = _w_tile(kv_ptr + n64 * HPR64 * K64 + k64 * BK64, kv_ptr, row_w, HPR, nt, k_l1, dtype16, W_NZ)      # R26: kv heads of N tile nt
                    g_ptr = w_gate.ptr
                    gm_g = _w_tile(g_ptr + n64 * HPR64 * K64 + k64 * BK64, g_ptr, row_w, HPR, nt, k_l1, dtype16, W_NZ)       # gate heads (same range)
                    l1_a = tla.make_tensor_like(l1a_ptr[0] if l1_buf == 0 else l1a_ptr[1], gm_a)
                    l1_kv_ld = tla.make_tensor_like(l1b_ptr[0] if l1_buf == 0 else l1b_ptr[1], gm_kv)        # zN [128, BK] copy destination
                    l1_g_ld = tla.make_tensor_like(l1b_ptr[2] if l1_buf == 0 else l1b_ptr[3], gm_g)
                    l1_kv = tla.make_tensor(l1b_ptr[0] if l1_buf == 0 else l1b_ptr[1], nz_w)                 # nZ [BK, 128] view (same bytes)
                    l1_g = tla.make_tensor(l1b_ptr[2] if l1_buf == 0 else l1b_ptr[3], nz_w)
                    if l1_buf == 0:
                        tla.wait_flag(l1a_av[0])
                        tla.wait_flag(l1b_av[0])
                    else:
                        tla.wait_flag(l1a_av[1])
                        tla.wait_flag(l1b_av[1])
                    tla.copy(l1_a, gm_a)
                    tla.copy(l1_kv_ld, gm_kv)
                    tla.copy(l1_g_ld, gm_g)     # R26: MTE2 issues in order, l1b_dr (below) follows both segments
                    if l1_buf == 0:
                        tla.set_flag(l1a_dr[0])
                        tla.set_flag(l1b_dr[0])
                    else:
                        tla.set_flag(l1a_dr[1])
                        tla.set_flag(l1b_dr[1])
                    for k_l0 in tla.range(0, k_l0_count):
                        l1_a0 = tla.tile_view(l1_a, tla.make_shape(BMX, BK0), tla.make_coord(0, k_l0))
                        l1_kv0 = tla.tile_view(l1_kv, tla.make_shape(BK0, HPR), tla.make_coord(k_l0, 0))   # R26: kv / gate
                        l1_g0 = tla.tile_view(l1_g, tla.make_shape(BK0, HPR), tla.make_coord(k_l0, 0))      #   blocks of this k slice
                        lb_ptr = l0b_ptr[0] if l0_buf == 0 else l0b_ptr[1]
                        l0_a = tla.make_tensor_like(l0a_ptr[0] if l0_buf == 0 else l0a_ptr[1], l1_a0)
                        l0_b = tla.make_tensor_like(lb_ptr, like_b)                 # [BK0, BN] nZ for the MMAD
                        l0_kv = tla.tile_view(l0_b, tla.make_shape(BK0, HPR), tla.make_coord(0, 0))   # columns [0, 128)
                        l0_g = tla.tile_view(l0_b, tla.make_shape(BK0, HPR), tla.make_coord(0, 1))    # columns [128, 256)
                        if k_l0 == 0:
                            if l1_buf == 0:
                                tla.wait_flag(l1a_dr[0])
                                tla.wait_flag(l1b_dr[0])       # R26: set after both GM -> L1 segments
                            else:
                                tla.wait_flag(l1a_dr[1])
                                tla.wait_flag(l1b_dr[1])
                        if l0_buf == 0:
                            tla.wait_flag(l0a_av[0])
                            tla.wait_flag(l0b_av[0])
                        else:
                            tla.wait_flag(l0a_av[1])
                            tla.wait_flag(l0b_av[1])
                        tla.copy(l0_a, l1_a0)
                        tla.copy(l0_kv, l1_kv0)
                        tla.copy(l0_g, l1_g0)          # R26: MTE1 in order, the l1b_av release below follows both reads
                        if k_l0 == k_l0_count - 1:
                            if l1_buf == 0:
                                tla.set_flag(l1a_av[0])
                                tla.set_flag(l1b_av[0])
                            else:
                                tla.set_flag(l1a_av[1])
                                tla.set_flag(l1b_av[1])
                        tla.set_flag(l0_ab_dr)
                        tla.wait_flag(l0_ab_dr)
                        unit_flag = 0b11 if (k_l1 == k_l1_count - 1) and (k_l0 == k_l0_count - 1) else 0b10
                        init_c = True if (k_l1 == 0) and (k_l0 == 0) else False
                        tla.mmad(l0_c, l0_a, l0_b, init_c=init_c, unit_flag=unit_flag)
                        if l0_buf == 0:
                            tla.set_flag(l0a_av[0])
                            tla.set_flag(l0b_av[0])
                        else:
                            tla.set_flag(l0a_av[1])
                            tla.set_flag(l0b_av[1])
                        l0_buf = 1 - l0_buf
                    l1_buf = 1 - l1_buf
            else:
                # R40: this block's K slice [k0, k1) of the item (BK0-column steps; KG slices of the 160 steps,
                # the last one short); a k_l1 L1 tile that the slice enters or leaves midway is loaded whole and
                # only its k_l0 sub-range is multiplied.  init_c at the slice's first step, unit_flag at its last.
                kg = meta[o_ikg + io + i]
                KSTEPS = HIDDEN // BK0X                   # R41: K steps of BK0X columns per N tile (64: 80)
                KSTEPS_CE = (KSTEPS + KG - 1) // KG       # per slice (BK0X = 64, KG = 7: 12 x 6 + 8; KG = 3: 27 + 27 + 26)
                k0 = kg * KSTEPS_CE
                k1 = k0 + KSTEPS_CE
                if k1 > KSTEPS:
                    k1 = KSTEPS
                l1_0 = k0 // KL0C
                l1_1 = (k1 + KL0C - 1) // KL0C
                rows_a = T - m0                      # R41-B R5: valid rows of the tile's window (full tiles: BMX)
                if rows_a > BMX:
                    rows_a = BMX
                gm_a_full = tla.make_tensor(xa, _lay2(BMX, BK, HIDDEN))   # the L1 A tile's compile-time shape
                for k_l1 in tla.range(l1_0, l1_1):
                    k64 = tla.Int64(k_l1)
                    gm_a = tla.make_tensor(xa + m64 * K64 + k64 * BK64, _lay2(rows_a, BK, HIDDEN))
                    kv_ptr = w_kv.ptr
                    gm_kv = _w_tile(kv_ptr + n64 * HPR64 * K64 + k64 * BK64, kv_ptr, row_w, HPR, nt, k_l1, dtype16, W_NZ)      # R26: kv heads of N tile nt
                    g_ptr = w_gate.ptr
                    gm_g = _w_tile(g_ptr + n64 * HPR64 * K64 + k64 * BK64, g_ptr, row_w, HPR, nt, k_l1, dtype16, W_NZ)       # gate heads (same range)
                    l1_a = tla.make_tensor_like(l1a_ptr[0] if l1_buf == 0 else l1a_ptr[1], gm_a_full)
                    l1_kv_ld = tla.make_tensor_like(l1b_ptr[0] if l1_buf == 0 else l1b_ptr[1], gm_kv)        # zN [128, BK] copy destination
                    l1_g_ld = tla.make_tensor_like(l1b_ptr[2] if l1_buf == 0 else l1b_ptr[3], gm_g)
                    l1_kv = tla.make_tensor(l1b_ptr[0] if l1_buf == 0 else l1b_ptr[1], nz_w)                 # nZ [BK, 128] view (same bytes)
                    l1_g = tla.make_tensor(l1b_ptr[2] if l1_buf == 0 else l1b_ptr[3], nz_w)
                    if l1_buf == 0:
                        tla.wait_flag(l1a_av[0])
                        tla.wait_flag(l1b_av[0])
                    else:
                        tla.wait_flag(l1a_av[1])
                        tla.wait_flag(l1b_av[1])
                    tla.copy(tla.tile_view(l1_a, tla.make_shape(rows_a, BK), tla.make_coord(0, 0)), gm_a)   # R41-B R5: rows_a rows of the [BMX, BK] tile
                    tla.copy(l1_kv_ld, gm_kv)
                    tla.copy(l1_g_ld, gm_g)     # R26: MTE2 issues in order, l1b_dr (below) follows both segments
                    if l1_buf == 0:
                        tla.set_flag(l1a_dr[0])
                        tla.set_flag(l1b_dr[0])
                    else:
                        tla.set_flag(l1a_dr[1])
                        tla.set_flag(l1b_dr[1])
                    kl0_lo = k0 - k_l1 * KL0C
                    if kl0_lo < 0:
                        kl0_lo = 0
                    kl0_hi = k1 - k_l1 * KL0C
                    if kl0_hi > KL0C:
                        kl0_hi = KL0C
                    for k_l0 in tla.range(kl0_lo, kl0_hi):
                        l1_a0 = tla.tile_view(l1_a, tla.make_shape(BMX, BK0X), tla.make_coord(0, k_l0))
                        l1_kv0 = tla.tile_view(l1_kv, tla.make_shape(BK0X, HPR), tla.make_coord(k_l0, 0))   # R26: kv / gate
                        l1_g0 = tla.tile_view(l1_g, tla.make_shape(BK0X, HPR), tla.make_coord(k_l0, 0))      #   blocks of this k slice
                        lb_ptr = l0b_ptr[0] if l0_buf == 0 else l0b_ptr[1]
                        l0_a = tla.make_tensor_like(l0a_ptr[0] if l0_buf == 0 else l0a_ptr[1], l1_a0)
                        l0_b = tla.make_tensor_like(lb_ptr, like_b)                 # [BK0X, BN] nZ for the MMAD
                        l0_kv = tla.tile_view(l0_b, tla.make_shape(BK0X, HPR), tla.make_coord(0, 0))  # columns [0, 128)
                        l0_g = tla.tile_view(l0_b, tla.make_shape(BK0X, HPR), tla.make_coord(0, 1))   # columns [128, 256)
                        if k_l0 == kl0_lo:
                            if l1_buf == 0:
                                tla.wait_flag(l1a_dr[0])
                                tla.wait_flag(l1b_dr[0])       # R26: set after both GM -> L1 segments
                            else:
                                tla.wait_flag(l1a_dr[1])
                                tla.wait_flag(l1b_dr[1])
                        if l0_buf == 0:
                            tla.wait_flag(l0a_av[0])
                            tla.wait_flag(l0b_av[0])
                        else:
                            tla.wait_flag(l0a_av[1])
                            tla.wait_flag(l0b_av[1])
                        tla.copy(l0_a, l1_a0)
                        tla.copy(l0_kv, l1_kv0)
                        tla.copy(l0_g, l1_g0)          # R26: MTE1 in order, the l1b_av release below follows both reads
                        if k_l0 == kl0_hi - 1:         # the L1 tile is fully consumed by this slice
                            if l1_buf == 0:
                                tla.set_flag(l1a_av[0])
                                tla.set_flag(l1b_av[0])
                            else:
                                tla.set_flag(l1a_av[1])
                                tla.set_flag(l1b_av[1])
                        tla.set_flag(l0_ab_dr)
                        tla.wait_flag(l0_ab_dr)
                        kstep = k_l1 * KL0C + k_l0
                        unit_flag = 0b11 if kstep == k1 - 1 else 0b10
                        init_c = True if kstep == k0 else False
                        tla.mmad(l0_c, l0_a, l0_b, init_c=init_c, unit_flag=unit_flag)
                        if l0_buf == 0:
                            tla.set_flag(l0a_av[0])
                            tla.set_flag(l0b_av[0])
                        else:
                            tla.set_flag(l0a_av[1])
                            tla.set_flag(l0b_av[1])
                        l0_buf = 1 - l0_buf
                    l1_buf = 1 - l1_buf
            if tla.const_expr(KG == 1):
                # C/V pass-through: the AIVs have released their UB halves (cv_free) -> Fixpipe L0C -> the two
                # AIVs' UB directly (SPLIT_M: AIV k receives L0C rows [128k, 128k + 128)), no GM round trip.
                # The short last tile (window shifted back by off > 0) needs effective halves that are not the
                # UB halves -> the fp32 tile goes to GM slot nt instead and the AIVs MTE2 their effective halves
                # (row0 = off); same flag protocol, one slot per N tile (one such tile per launch).
                tla.cross_core_wait_flag(cv_free, tla.pipes.FIX)
                if shifted == 1:
                    dst = tla.make_tensor(tilegm.ptr + n64 * tla.Int64(BM * BN), _lay2(BM, BN, BN))
                    tla.copy(dst, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
                else:
                    tla.copy(ubt_full, l0_c,
                             tla.params.CopyL0C2DstParams(unit_flag=0b11, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
                tla.cross_core_set_flag(cv_ready, tla.pipes.FIX)
            else:
                # R40: the partial goes to GM slot (t NT + nt) KG + kg (one per slice; the owner adds the other
                # slices in UB, vector side: shifted route for every tile).  No SPLIT_M for a [BMX, BN] tile: its
                # row split between the two AIVs is only known for 256 rows.
                tla.cross_core_wait_flag(cv_free, tla.pipes.FIX)
                slot = (t * NT + nt).to(tla.Int64) * tla.Int64(KG) + kg.to(tla.Int64)
                dst = tla.make_tensor(tilegm.ptr + slot * tla.Int64(BMX * BN), _lay2(BMX, BN, BN))
                tla.copy(dst, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
                tla.cross_core_set_flag(cv_ready, tla.pipes.FIX)
        if nI >= 1:
            tla.cross_core_wait_flag(cv_free, tla.pipes.FIX)     # consumes the AIVs' pre-arm: all flags clear at exit
        tla.pipe_barrier(tla.pipes.ALL)
    # ------------------------------------------------------------------ vector
    f_vr_m2 = tla.flag("f_vr_m2", tla.pipes.VECTOR, tla.pipes.MTE2)     # ready seen -> the load may start
    f_v2m2_t = tla.flag("f_v2m2_t", tla.pipes.VECTOR, tla.pipes.MTE2)   # SIMD done reading ubt
    f_m2v_t = tla.flag("f_m2v_t", tla.pipes.MTE2, tla.pipes.VECTOR)     # ubt loaded
    f_m23_t = tla.flag("f_m23_t", tla.pipes.MTE2, tla.pipes.MTE3)       # ubt loaded -> cache write
    f_m32_t = tla.flag("f_m32_t", tla.pipes.MTE3, tla.pipes.MTE2)       # MTE3 done reading ubt
    f_v3_t = tla.flag("f_v3_t", tla.pipes.VECTOR, tla.pipes.MTE3)       # residual polls passed -> write
    f_m3v_t = tla.flag("f_m3v_t", tla.pipes.MTE3, tla.pipes.VECTOR)     # MTE3 done reading ubt -> release (cv_free)
    f_v23_t = tla.flag("f_v23_t", tla.pipes.VECTOR, tla.pipes.MTE3)     # cv_ready seen on VECTOR -> ubt valid for MTE3
    ubt = tla.make_tensor(ubt_ptr, _lay2(HPR, BN, BN))
    ubt_flat = tla.make_tensor(ubt_ptr, _lay(HPR * BN))
    f_v3_p = tla.flag("f_v3_p", tla.pipes.VECTOR, tla.pipes.MTE3)   # ubp filled -> publish
    f_m3v_p = tla.flag("f_m3v_p", tla.pipes.MTE3, tla.pipes.VECTOR) # ubp drained
    f_m32_p = tla.flag("f_m32_p", tla.pipes.MTE3, tla.pipes.MTE2)   # last pchg publish queued -> norm pass
    f_v3_x = tla.flag("f_v3_x", tla.pipes.VECTOR, tla.pipes.MTE3)   # ubx filled
    f_m3v_x = tla.flag("f_m3v_x", tla.pipes.MTE3, tla.pipes.VECTOR) # ubx drained
    f_m2v_c = tla.flag("f_m2v_c", tla.pipes.MTE2, tla.pipes.VECTOR) # consumed state loaded into ubc
    f_v2m_c = tla.flag("f_v2m_c", tla.pipes.VECTOR, tla.pipes.MTE2) # ubc consumed by the merge
    f_v3_c = tla.flag("f_v3_c", tla.pipes.VECTOR, tla.pipes.MTE3)   # continuation consumed -> write
    f_m2v_h = tla.flag("f_m2v_h", tla.pipes.MTE2, tla.pipes.VECTOR) # ubh loaded
    f_v2m_h = tla.flag("f_v2m_h", tla.pipes.VECTOR, tla.pipes.MTE2) # ubh reads complete -> next load (WAR)
    f_m23_h = tla.flag("f_m23_h", tla.pipes.MTE2, tla.pipes.MTE3)   # history reads -> own cache write
    f_v3_w = tla.flag("f_v3_w", tla.pipes.VECTOR, tla.pipes.MTE3)   # ubw filled
    f_m3v_w = tla.flag("f_m3v_w", tla.pipes.MTE3, tla.pipes.VECTOR) # ubw drained
    f_m2v_f = tla.flag("f_m2v_f", tla.pipes.MTE2, tla.pipes.VECTOR) # flag slot copied
    f_m2v_g = tla.flag("f_m2v_g", tla.pipes.MTE2, tla.pipes.VECTOR) # gamma loaded
    f_m2v_n = tla.flag("f_m2v_n", tla.pipes.MTE2, tla.pipes.VECTOR) # ubn loaded
    f_v3_o = tla.flag("f_v3_o", tla.pipes.VECTOR, tla.pipes.MTE3)   # ubo filled
    f_m3v_o = tla.flag("f_m3v_o", tla.pipes.MTE3, tla.pipes.VECTOR) # ubo drained
    f_m32_n = tla.flag("f_m32_n", tla.pipes.MTE3, tla.pipes.MTE2)   # ubo stored -> next ubn load
    f_m2v_x = tla.flag("f_m2v_x", tla.pipes.MTE2, tla.pipes.VECTOR) # tail state loaded into ubx (deferred row)
    f_v2m_x = tla.flag("f_v2m_x", tla.pipes.VECTOR, tla.pipes.MTE2) # ubx consumed by the merge
    ubh_ptr = tla.allocate(HIST * BN, tla.Float32, tla.AddressSpace.ub, 256)
    ubh_flat = tla.make_tensor(ubh_ptr, _lay(HIST * BN))
    ubp_ptr = tla.allocate(PROW * 128, tla.Float32, tla.AddressSpace.ub, 256)
    ubp_flat = tla.make_tensor(ubp_ptr, _lay(PROW * 128))
    ubg = tla.make_tensor(tla.allocate(HEAD, tla.Float32, tla.AddressSpace.ub, 256), _lay(HEAD))
    ubx = tla.make_tensor(tla.allocate(STW, tla.Float32, tla.AddressSpace.ub, 256), _lay(STW))
    ubs = tla.make_tensor(tla.allocate(STW, tla.Float32, tla.AddressSpace.ub, 256), _lay(STW))   # chunked running state
    ubc = tla.make_tensor(tla.allocate(STW, tla.Float32, tla.AddressSpace.ub, 256), _lay(STW))   # consumed state
    ubn = tla.make_tensor(tla.allocate(8 * HEAD, tla.Float32, tla.AddressSpace.ub, 256), _lay(8 * HEAD))
    ubo = tla.make_tensor(tla.allocate(8 * HEAD, dtype16, tla.AddressSpace.ub, 256), _lay(8 * HEAD))
    ubw = tla.make_tensor(tla.allocate(FW, tla.Int32, tla.AddressSpace.ub, 256), _lay(FW))
    ubf = tla.make_tensor(tla.allocate(FW, tla.Int32, tla.AddressSpace.ub, 256), _lay(FW))
    if tla.const_expr(KG > 1):                  # R40 reduction: the owner sums the other K slices into ubt
        RC = RC_KS if HIST <= 16 else RC_KS // 2  # UB budget: 246 KB at HIST 16, 250 KB at HIST 64 (limit 248 KiB usable)
        f_m2v_r = (tla.flag("f_m2v_r0", tla.pipes.MTE2, tla.pipes.VECTOR), tla.flag("f_m2v_r1", tla.pipes.MTE2, tla.pipes.VECTOR))
        f_v2m_r = (tla.flag("f_v2m_r0", tla.pipes.VECTOR, tla.pipes.MTE2), tla.flag("f_v2m_r1", tla.pipes.VECTOR, tla.pipes.MTE2))
        ubr_ptr = (tla.allocate(RC * BN, tla.Float32, tla.AddressSpace.ub, 256),     # two RC x 256 f32 chunks (ping-pong)
                   tla.allocate(RC * BN, tla.Float32, tla.AddressSpace.ub, 256))
        ubr = (tla.make_tensor(ubr_ptr[0], _lay2(RC, BN, BN)), tla.make_tensor(ubr_ptr[1], _lay2(RC, BN, BN)))
        ubr_flat = (tla.make_tensor(ubr_ptr[0], _lay(RC * BN)), tla.make_tensor(ubr_ptr[1], _lay(RC * BN)))
    else:
        f_m2v_r = f_v2m_r = ubr = ubr_flat = None
    if tla.const_expr(STAGED):                 # R40 fused staging: x row in UB -> scratch (MTE2 -> MTE3)
        f_s23 = tla.flag("f_s23", tla.pipes.MTE2, tla.pipes.MTE3)
        f_s32 = tla.flag("f_s32", tla.pipes.MTE3, tla.pipes.MTE2)
    else:
        f_s23 = f_s32 = None
    with tla.vector():
        k = tla.arch.sub_block_idx()
        R64 = R.to(tla.Int64)
        cs64 = cs.to(tla.Int64)
        k64 = k.to(tla.Int64)
        TWO64 = tla.Int64(2)
        HEAD64 = tla.Int64(HEAD)
        PROWG64 = prowg.to(tla.Int64)        # pchg rows per (tile, half): host bound >= PROW (see _owned_bound)
        PROWG_H64 = PROWG64 * HEAD64
        STW64 = tla.Int64(STW)
        FW64 = tla.Int64(FW)
        NT64 = tla.Int64(NT)
        if tla.const_expr(STAGED):
            # R40 fused staging (sp_kernel's STAGED protocol): x[T, 5120] -> scratch rows [BM - T, BM) (x is the raw
            # input; the scratch is biased by BM - T rows on the cube side), one row per copy through 10 KB of ubt
            # (free here), rows strided over the 2 NB AIVs; rows [0, BM - T) are zero once and for all (host).
            # Grid barrier #0: every row is in place -> the release below opens the cubes' A loads (their pre-loop
            # MTE2 wait); the pre-arm that follows is the per-item Fixpipe wait's token, as in the unstaged protocol.
            tla.set_flag(f_s32)
            aid = bid * 2 + k
            NA = 2 * NB
            ubrow = tla.make_tensor(tla.recast_ptr(ubt_ptr, dtype=dtype16), _lay(HIDDEN))
            for r in tla.range(aid, T, NA):
                tla.wait_flag(f_s32)                                # MTE2: the previous row has left UB
                tla.copy(ubrow, _flat(x.ptr, HIDDEN, r.to(tla.Int64) * K64))
                tla.set_flag(f_s23)
                tla.wait_flag(f_s23)                                # MTE3
                tla.copy(_flat(xs_base, HIDDEN, (BM - T + r).to(tla.Int64) * K64), ubrow)
                tla.set_flag(f_s32)
            tla.pipe_barrier(tla.pipes.ALL)
            tla.cross_core_set_flag(gbar, tla.pipes.MTE3)
            tla.cross_core_wait_flag(gbar, tla.pipes.MTE2)
            tla.cross_core_set_flag(cv_free, tla.pipes.MTE2)         # -> the cubes' pre-loop MTE2 wait (A loads): same pipe as the barrier wait
        # pre-arms: buffers free / nothing in flight (each is waited once per use and re-set after it).
        # STAGED: on MTE2, i.e. ordered after the barrier wait above -- on VECTOR the token could be the one the cubes'
        # pre-loop wait consumes, before the staged x rows are in place (the barrier wait stalls MTE2 only).
        tla.set_flag(f_v2m2_t)
        tla.set_flag(f_m32_t)
        tla.cross_core_set_flag(cv_free, tla.pipes.MTE2 if STAGED else tla.pipes.VECTOR)   # the UB halves / GM slots are free: opens the hand-off
        gam_done = tla.as_numeric(0)
        # carried across the item loop into the deferred phase after the grid barrier (DSL rule: initialise
        # before a dynamic loop): ubx published and not yet drained
        x_dirty = tla.as_numeric(0)
        # names (re)assigned inside the deferred loop after the grid barrier
        t2 = tla.as_numeric(0)
        nt2 = tla.as_numeric(0)
        ts2 = tla.as_numeric(0)
        first2 = tla.as_numeric(0)
        bsbx = tla.as_numeric(-1)
        cbsx = tla.as_numeric(0)
        gstx = tla.as_numeric(0)
        smodx = tla.as_numeric(0)
        orowx = tla.as_numeric(0)
        tla.set_flag(f_m3v_w)
        tla.set_flag(f_m3v_o)
        tla.set_flag(f_m32_n)
        tla.set_flag(f_v2m_c)
        tla.set_flag(f_v2m_x)
        tla.set_flag(f_v2m_h)     # ubh free (no history read in flight)
        tla.copy(ubg, _flat(gamma.ptr, HEAD))
        tla.set_flag(f_m2v_g)
        if tla.const_expr(KG > 1):
            tla.set_flag(f_v2m_r[0])            # R40: reduction chunk buffers free
            tla.set_flag(f_v2m_r[1])
            io = meta[o_vioff + bid]            # R40: the vector work list holds the pooled-row owners' items (kg == 0;
            nIv = meta[o_vioff + bid + 1] - io  #     the helper blocks pool nothing and only take part in the barriers)
            o_it_v, o_int_v = o_vit, o_vint
            # ---- loop A: cube hand-off of this block's slice (one item per block in a K-split plan).  Every block
            #      waits its own cv_ready (its partial is in the GM slot); a helper (kg != 0, nothing to pool) releases
            #      its cube for the final wait here, an owner releases it inside its item (the slot read).  Then ONE grid
            #      barrier (mode 0): the owners' reduction reads follow every helper's write.
            ioc = meta[o_ioff + bid]
            nIc = meta[o_ioff + bid + 1] - ioc
            for ia in tla.range(0, nIc):
                tla.cross_core_wait_flag(cv_ready, tla.pipes.VECTOR)               # this block's slice is written
                if tla.const_expr(not COPOOL):                                    # (co-pooling: _copool_work releases once per AIV)
                    if meta[o_ikg + ioc + ia] != 0:
                        tla.cross_core_set_flag(cv_free, tla.pipes.VECTOR)         # helper: -> the cube's final wait
            tla.pipe_barrier(tla.pipes.ALL)
            tla.cross_core_set_flag(gbar, tla.pipes.MTE3)
            tla.cross_core_wait_flag(gbar, tla.pipes.MTE2)
            if tla.const_expr(COPOOL):
                # R41: one M tile -- the 2 KG AIVs of every N tile co-pool it (no owner items); the final grid
                # barrier below is the pchg exchange, the norm pass follows it
                nIv = 0
                _copool_work(ubt_flat, ubt_ptr, ubh_ptr, ubh_flat, ubp_flat, ubx, ubw, ubf, pchg, flags, state, tilegm,
                             meta, tbl, meta[o_int + ioc], (meta[o_it + ioc] * KG + meta[o_ikg + ioc]) * 2 + k,
                             (2 * NB) // NT, T, B, cs, R, seq, NB // (NT * KG), o_tws, o_ts, o_te, KG, BMX, HIST,
                             f_v2m_h, f_m2v_h, f_m23_h, f_v3_p, f_m3v_p, f_v3_w, f_m3v_w, f_m2v_f, f_m2v_t, f_m23_t, f_m32_t,
                             f_v2m2_t, f_m2v_r, f_v2m_r, ubr_flat, RC, f_v3_t, cv_free, ubs, f_vr_m2)
        else:
            io = meta[o_ioff + bid]
            nIv = meta[o_ioff + bid + 1] - io
            o_it_v, o_int_v = o_it, o_int
        for i in tla.range(0, nIv):
            t = meta[o_it_v + io + i]           # work item (t, nt): one N tile of one M tile (this block's list)
            nt = meta[o_int_v + io + i]
            tws = meta[o_tws + t]               # GEMM window start (the tile's rows are [tws, tws + 256))
            ts = meta[o_ts + t]                 # effective row range of the tile [ts, te)
            te = meta[o_te + t]
            t64 = t.to(tla.Int64)
            nt64 = nt.to(tla.Int64)
            # short last tile (window shifted back by off > 0): the window rows [tws, ts) are recomputed
            # overlap.  AIV0 takes its half from the effective start (row min(off, HPR)) so that the effective
            # halves are [ts, ts + 128) and [ts + 128, te) exactly as for an unshifted tile (AIV1 of a heavily
            # shifted tile, off > 128, is empty).
            off = ts - tws
            shifted = tla.as_numeric(0)        # short last tile: the tile came through the GM slots (cube side: same predicate)
            if off > 0:
                shifted = 1
            if tla.const_expr(KG > 1):
                shifted = 1                     # R40: every tile comes through the GM slots (cube side: same branch)
            if off > HPR:
                off = HPR
            row0 = k * HPR
            if k == 0:
                row0 = off
            hb = tws + row0                 # effective row of ubt row 0 (ubt row i <-> row hb + i)
            rs = ts + k * HPR               # effective row range [rs, re)
            re = hb + HPR
            if re > te:
                re = te
            first = meta[o_first + t * 2 + k]
            # symmetric predicates (identical on both AIVs): a complete group straddles the half boundary
            # (row ts + HPR: mid, handed over inside this block through the mid-tile slot) ...
            mid = tla.as_numeric(0)
            if te > ts + HPR:
                bsm = _seg_of_row(meta, B, first, ts + HPR)
                if bsm >= 0:
                    mid = _straddle_at(meta, B, bsm, ts + HPR, R, R64)
            # ... or a tile boundary.  The four N tiles of a tile are four work items of four different
            # blocks, so a tile-boundary straddle group is always cross-block: the head and tail halves
            # publish their unnormalised local states into GM slots of the tile (by N tile) and the owner
            # block of the tile (the one computing (t, 0)) merges / finalises / RMSNorms the row after the
            # grid barrier.
            #      cbs: a complete group straddles this tile's start -> this tile's AIV0 holds the tail rows
            #           (publishes the tail state; the row is not part of the norm pass)
            #      cbp: a complete group straddles this tile's end -> this tile's AIV1 holds the head rows
            #           (+ history), publishes the head state into the next tile's slot and, for the
            #           segment's first group, the residual flag after its history read
            cbs = tla.as_numeric(0)
            bst = tla.as_numeric(0)
            gst = tla.as_numeric(0)
            if t > 0:
                bsb = _seg_of_row(meta, B, first, ts)
                if bsb >= 0:
                    cbs = _straddle_at(meta, B, bsb, ts, R, R64)
                    if cbs == 1:
                        bst = bsb
                        gst = ((meta[2 * B + bsb].to(tla.Int64) % R64).to(tla.Int32) + ts - meta[bsb]) // R
            cbp = tla.as_numeric(0)
            bsh = tla.as_numeric(0)
            if t + 1 < MT:
                bsq = _seg_of_row(meta, B, first, te)
                if bsq >= 0:
                    cbp = _straddle_at(meta, B, bsq, te, R, R64)
                    bsh = bsq
            # names assigned inside the item and reused by the norm / zero passes after it
            # (DSL rule: initialise at the top level before a dynamic loop; a const-if block does not count)
            n_owned = tla.as_numeric(0)
            a = tla.as_numeric(0)
            b = tla.as_numeric(0)
            e = tla.as_numeric(0)
            f1 = tla.as_numeric(0)
            g = tla.as_numeric(0)
            g_last = tla.as_numeric(0)
            lo = tla.as_numeric(0)
            smod = tla.as_numeric(0)
            used = tla.as_numeric(0)
            st64 = tla.Int64(0)
            ob = tla.as_numeric(0)
            orow = tla.as_numeric(0)
            ln = tla.as_numeric(0)
            jj = tla.as_numeric(0)
            zrow = tla.as_numeric(0)
            rb = tla.as_numeric(0)
            tbl64 = tla.Int64(0)
            cb_base = tla.as_numeric(0)    # pooled rows of this N tile already copied from ubp to pchg (chunked: ubp holds PROW rows)
            n_loc = tla.as_numeric(0)      # ubp rows of the current chunk (= n_owned - cb_base)
            dst0 = tla.as_numeric(0)       # first pchg row of the current chunk (DSL rule: initialised before the loop)
            if tla.const_expr(KG == 1):
                tla.cross_core_wait_flag(cv_ready, tla.pipes.VECTOR)   # this N tile is in ubt (SPLIT_M) / in GM slot nt
            if shifted == 1:
                tla.set_flag(f_vr_m2)
                tla.wait_flag(f_vr_m2)          # MTE2: ordered after the ready wait
                tla.wait_flag(f_v2m2_t)         # MTE2: SIMD is done reading ubt
                tla.wait_flag(f_m32_t)          # MTE2: MTE3 is done reading ubt
                if tla.const_expr(KG == 1):
                    src = tla.make_tensor(tilegm.ptr + nt64 * tla.Int64(BM * BN) + tla.Int64(row0 * BN), _lay2(HPR, BN, BN))
                else:
                    slot = (t64 * tla.Int64(NT) + nt64) * tla.Int64(KG * BMX * BN)   # R40: the owner's own slice, slot (t NT + nt) KG
                    src = tla.make_tensor(tilegm.ptr + slot + tla.Int64(row0 * BN), _lay2(HPR, BN, BN))
                if tla.const_expr(STAGED):
                    tla.wait_flag(f_s32)          # MTE2: the staging row (ubt's first 10 KB) has been copied out
                tla.copy(ubt, src)
                tla.set_flag(f_m2v_t)
                tla.set_flag(f_m23_t)
            else:
                tla.set_flag(f_v23_t)           # VECTOR: ubt valid for the MTE3 cache writes of this N tile
            pend = tla.as_numeric(0)    # a consumed (mid-tile: head in this block's AIV0) group: processed after the loop
            pend_idx = tla.as_numeric(0)   # its pooled row index (reserved at its loop position: the norm pass enumerates
            pendx = tla.as_numeric(0)   # a consumed group whose head is in another block's tile: deferred to after the barrier
            pb = tla.as_numeric(0)
            pg = tla.as_numeric(0)
            pf0 = tla.as_numeric(0)
            pf1 = tla.as_numeric(0)
            hist_any = tla.as_numeric(0)
            if shifted == 1:
                tla.wait_flag(f_m2v_t)      # VECTOR: the GM slot has been copied out
                tla.cross_core_set_flag(cv_free, tla.pipes.VECTOR)   # release the slot now (ubt is private)
            if tla.const_expr(KG > 1):
                _ks_reduce(ubt_flat, tilegm, t64, nt64, row0, rs, hb, re, f_m2v_r, f_v2m_r, ubr_flat, RC, BMX, KG)
            if i > 0:
                tla.wait_flag(f_m3v_p)   # VECTOR: ubp drained by the previous item's publish
            # ---- main pass (loop 1): groups whose last row is in this half; a group whose head lies
            #      in the previous half / tile is deferred (processed last, after the rendezvous)
            b = first
            while (b < B) and (meta[b] < re):
                lo = meta[b]
                used = meta[B + b]
                if used > 0:
                    tbl64 = tbl[b].to(tla.Int64)
                    st64 = meta[2 * B + b].to(tla.Int64)
                    a = lo
                    if a < rs:
                        a = rs
                    e = lo + used
                    if e > re:
                        e = re
                    if e > a:
                        smod = (st64 % R64).to(tla.Int32)
                        g = (smod + (a - lo)) // R        # relative group index (0 = first complete group)
                        g_last = (smod + (e - 1 - lo)) // R
                        while (g <= g_last) and ((g + 1) * R <= smod + used):
                            f0 = lo + g * R - smod             # first row (may precede lo: history)
                            f1 = f0 + R
                            hist = tla.as_numeric(0)
                            if (f0 < lo) and (lo >= rs):
                                hist = 1
                            head_here = tla.as_numeric(0)
                            if f0 >= rs:
                                head_here = 1
                            tail_here = tla.as_numeric(0)
                            if f1 <= re:
                                tail_here = 1
                            ra = f0
                            if ra < lo:
                                ra = lo
                            if ra < rs:
                                ra = rs
                            rb = f1
                            if rb > re:
                                rb = re
                            nh = tla.as_numeric(0)
                            if hist == 1:
                                nh = lo - f0
                            consume = tla.as_numeric(0)
                            if (head_here == 0) and (hist == 0):
                                consume = 1
                            plain = tla.as_numeric(0)
                            if (tail_here == 1) and (consume == 0) and (nh <= HIST):
                                plain = 1
                            if consume == 1:
                                pb = b
                                pg = g
                                pf0 = f0
                                pf1 = f1
                                if (cbs == 1) and (k == 0):
                                    pendx = 1       # head rows are in the previous tile (another block): after the grid barrier
                                else:
                                    pend = 1
                                    pend_idx = n_owned   # reserve the pooled row at its loop position (norm-pass order)
                                    n_owned = n_owned + 1
                            else:
                                if hist == 1:
                                    hist_any = 1
                                    if nh <= HIST:
                                        nh64 = nh.to(tla.Int64)
                                        slot0 = ((st64 - nh64) % cs64).to(tla.Int32)
                                        tla.wait_flag(f_v2m_h)     # VECTOR: previous history read complete
                                        _hist_rows(ubh_ptr, state, tbl64 * cs64, slot0, nh, cs, nt)
                                        tla.set_flag(f_m2v_h)
                                        tla.wait_flag(f_m2v_h)
                                        for cb in tla.range_constexpr(2):
                                            if x_dirty == 1:
                                                tla.wait_flag(f_m3v_x)
                                                x_dirty = 0
                                            _local_state(ubt_flat, ubh_flat, nh, ra - hb, rb - hb, cb, ubx,
                                                        plain)
                                        tla.set_flag(f_v2m_h)     # VECTOR -> MTE2: ubh may be reloaded
                                    else:
                                        # long history (ratio > 65): running online merge over chunks of HIST rows
                                        nchunk = (nh + HIST - 1) // HIST
                                        nh64l = nh.to(tla.Int64)
                                        for c in tla.range(0, nchunk):
                                            off = c * HIST
                                            n_c = nh - off
                                            if n_c > HIST:
                                                n_c = HIST
                                            slot0l = ((st64 - nh64l + off.to(tla.Int64)) % cs64).to(tla.Int32)
                                            tla.wait_flag(f_v2m_h)     # VECTOR: previous chunk's reads complete
                                            _hist_rows(ubh_ptr, state, tbl64 * cs64, slot0l, n_c, cs, nt)
                                            tla.set_flag(f_m2v_h)
                                            tla.wait_flag(f_m2v_h)
                                            for cbl in tla.range_constexpr(2):
                                                if x_dirty == 1:
                                                    tla.wait_flag(f_m3v_x)
                                                    x_dirty = 0
                                                _hist_state(ubh_flat, n_c, cbl, ubx)
                                            tla.set_flag(f_v2m_h)     # VECTOR -> MTE2: ubh may be reloaded
                                            if c == 0:
                                                _copy_state(ubx, ubs)
                                            else:
                                                for cbm in tla.range_constexpr(2):
                                                    _merge_state(ubx, ubs, cbm)
                                                _copy_state(ubx, ubs)
                                        for cbf in tla.range_constexpr(2):
                                            _local_state(ubt_flat, ubh_flat, 0, ra - hb, rb - hb, cbf, ubx, 0)
                                        for cbm2 in tla.range_constexpr(2):
                                            _merge_state(ubx, ubs, cbm2)
                                else:
                                    for cb2 in tla.range_constexpr(2):
                                        if x_dirty == 1:
                                            tla.wait_flag(f_m3v_x)
                                            x_dirty = 0
                                        _local_state(ubt_flat, ubh_flat, 0, ra - hb, rb - hb, cb2, ubx, plain)
                                if tail_here == 1:
                                    for cb4 in tla.range_constexpr(2):
                                        _finalize(ubx, cb4, ubp_flat, n_loc * 2 + cb4, 1 - plain)
                                    n_owned = n_owned + 1
                                    n_loc = n_loc + 1
                                    if n_loc == PROW:
                                        # ubp chunk full (many one-row groups per half: short segments
                                        # with a residual group each): copy it to this half's pchg rows
                                        # and continue with an empty ubp.  pchg row 0 of a half with a
                                        # deferred consumed group is that group's row (written by the
                                        # pend path), so the first chunk starts at row 1 there
                                        dst0 = cb_base + pend
                                        if cb_base > 0:
                                            dst0 = cb_base
                                        tla.set_flag(f_v3_p)
                                        tla.wait_flag(f_v3_p)      # MTE3
                                        tla.copy(tla.make_tensor(
                                            pchg.ptr + ((t64 * TWO64 + k64) * PROWG64
                                                        + dst0.to(tla.Int64)) * HEAD64
                                            + nt64 * tla.Int64(128),
                                            _lay2(PROW, 128, HEAD)),
                                            tla.make_tensor(ubp_ptr, _lay2(PROW, 128, 128)))
                                        tla.set_flag(f_m3v_p)
                                        tla.wait_flag(f_m3v_p)      # VECTOR: ubp drained -> reusable
                                        cb_base = dst0 + PROW
                                        n_loc = 0
                                    histgrp = tla.as_numeric(0)
                                    if (g == 0) and (smod > 0):        # the segment's history-extended first group
                                        histgrp = 1
                                    if histgrp == 1:
                                        tla.wait_flag(f_m3v_w)
                                        _publish(ubw, flags.ptr + (b * NT + nt).to(tla.Int64) * FW64, seq,
                                                 f_v3_w, f_m3v_w)
                                else:
                                    # straddling group: unnormalised state to the peer's slot (MTE3 copy; the
                                    # rendezvous below / the grid barrier makes it visible)
                                    pslot = tla.as_numeric(-1)
                                    pxb = tla.as_numeric(0)
                                    if (k == 0) and (mid == 1):
                                        # consumed by this tile's AIV1 (this block's mid-tile slot); two slots per
                                        # (block, N tile) alternate with the item parity, so AIV0's write for item i + 1
                                        # can never overtake AIV1's read for item i (AIV1's set for item i + 1, which
                                        # releases AIV0's MTE3 pipe, is issued after that read in AIV1's program order)
                                        pslot = bid * 8 + nt * 2 + i % 2
                                    if (k == 1) and (cbp == 1):
                                        pslot = MIDB + (t + 1) * 8 + nt   # consumed by the owner of tile t + 1 (after g_bar)
                                        pxb = 1
                                    if pslot >= 0:
                                        if x_dirty == 1:
                                            tla.wait_flag(f_m3v_x)
                                            x_dirty = 0
                                        tla.set_flag(f_v3_x)
                                        tla.wait_flag(f_v3_x)      # MTE3
                                        tla.copy(tla.make_tensor(stg.ptr + pslot.to(tla.Int64) * STW64, _lay(STW)), ubx)
                                        tla.set_flag(f_m3v_x)
                                        x_dirty = 1
                                        if (pxb == 1) and (g == 0) and (smod > 0):
                                            # the segment's history-extended first group: all its history rows lie in
                                            # this half (f0 < lo < C_b) and have been read -> publish the residual flag
                                            tla.wait_flag(f_m3v_w)
                                            _publish(ubw, flags.ptr + (b * NT + nt).to(tla.Int64) * FW64, seq,
                                                     f_v3_w, f_m3v_w)
                            g = g + 1
                b = b + 1
            if hist_any == 1:
                tla.set_flag(f_m23_h)     # MTE2: all history reads of this N tile are complete
            # ---- deferred consumed group (processed last so that the peer's pass overlaps this half's own
            #      groups).  AIV1: symmetric rendezvous with AIV0 (which sets on MTE3 after its publish).
            if (k == 1) and (mid == 1):
                tla.cross_core_set_flag(xs01, tla.pipes.MTE2)
                tla.cross_core_wait_flag(xs01, tla.pipes.MTE2)
            if pendx == 1:
                # cross-block straddle group: publish this half's unnormalised tail state into the tile's
                # tail slot (the owner of the tile finalises the row after the grid barrier with the head state)
                rb = pf1
                if rb > re:
                    rb = re
                if x_dirty == 1:
                    tla.wait_flag(f_m3v_x)
                    x_dirty = 0
                for cbq in tla.range_constexpr(2):
                    _local_state(ubt_flat, ubh_flat, 0, rs - hb, rb - hb, cbq, ubx, 0)
                tla.set_flag(f_v3_x)        # VECTOR
                tla.wait_flag(f_v3_x)       # MTE3
                tla.copy(tla.make_tensor(stg.ptr + (MIDB + t * 8 + 4 + nt).to(tla.Int64) * STW64, _lay(STW)), ubx)
                tla.set_flag(f_m3v_x)
                x_dirty = 1
            if pend == 1:
                lo = meta[pb]
                used = meta[B + pb]
                st64 = meta[2 * B + pb].to(tla.Int64)
                smod = (st64 % R64).to(tla.Int32)
                f0 = pf0
                f1 = pf1
                rb = f1
                if rb > re:
                    rb = re
                if (k == 1) and (mid == 1):
                    tla.wait_flag(f_v2m_c)  # MTE2
                    tla.copy(ubc, tla.make_tensor(stg.ptr + (bid * 8 + nt * 2 + i % 2).to(tla.Int64) * STW64, _lay(STW)))
                    tla.set_flag(f_m2v_c)
                if x_dirty == 1:
                    tla.wait_flag(f_m3v_x)
                    x_dirty = 0
                tla.wait_flag(f_m2v_c)      # VECTOR: the consumed state is in ubc
                for cbr in tla.range_constexpr(2):
                    _local_state(ubt_flat, ubh_flat, 0, rs - hb, rb - hb, cbr, ubx, 0)
                for cb3 in tla.range_constexpr(2):
                    _merge_state(ubx, ubc, cb3)
                tla.set_flag(f_v2m_c)       # VECTOR: ubc consumed (MTE2 may reload it next item)
                # the group's tail ends inside this half (a mid-tile straddle spans at most one half
                # boundary, so f1 <= re): finalise into the reserved pooled row.  The row is staged in ubs
                # (free here: a consumed group has no history, so the chunked-history state is not in use) and
                # MTE3 copies it to its pchg row after f_v3_c (ubp may have been flushed and refilled since
                # the reservation)
                for cb4p in tla.range_constexpr(2):
                    _finalize(ubx, cb4p, ubs, cb4p, 1)
                tla.set_flag(f_v3_c)        # VECTOR
                if (pg == 0) and (smod > 0):
                    tla.wait_flag(f_m3v_w)
                    _publish(ubw, flags.ptr + (pb * NT + nt).to(tla.Int64) * FW64, seq, f_v3_w, f_m3v_w)
            if (k == 0) and (mid == 1):
                tla.cross_core_set_flag(xs01, tla.pipes.MTE3)   # after all publishes of this N tile
                tla.cross_core_wait_flag(xs01, tla.pipes.MTE3)
            # ---- residual ordering: a half that writes cache rows of a segment whose first group
            #      reads history must wait for the finalizer of that group (sequence flag), unless
            #      it is the head half (own read, f_m23_h) or the finalizer itself (f_v3_c)
            if re > rs:
                b = first
                while (b < B) and (meta[b] < re):
                    if meta[B + b] > 0:
                        lo = meta[b]
                        used = meta[B + b]
                        wlo = lo
                        if used > cs:
                            wlo = lo + used - cs
                        if (wlo < re) and (lo + used > rs) and (rs > lo) and (meta[6 * B + b] != 0):
                            smod = (meta[2 * B + b].to(tla.Int64) % R64).to(tla.Int32)
                            tail_row = lo + R - 1 - smod
                            own = tla.as_numeric(1)      # this half finalises the first group (publishes itself)
                            if (tail_row < rs) or (tail_row >= re):
                                own = 0
                            if (k == 0) and (cbs == 1) and (b == bst):
                                own = 0                 # cross-block straddle: the head half publishes
                            if (k == 1) and (cbp == 1) and (b == bsh):
                                ghh = ((meta[2 * B + bsh].to(tla.Int64) % R64).to(tla.Int32) + te - meta[bsh]) // R
                                if ghh == 0:
                                    own = 1             # cross-block straddle of the first group: this half read its history
                            if own == 0:
                                _poll(ubf, flags.ptr + (b * NT + nt).to(tla.Int64) * FW64, seq, f_m2v_f)
                    b = b + 1
                tla.set_flag(f_v3_t)
            # ---- cache rows of this half (loop 2: all history reads precede all writes)
            if shifted == 1:
                tla.wait_flag(f_m23_t)  # MTE3: the tile is loaded
            else:
                tla.wait_flag(f_v23_t)  # MTE3: the tile is in ubt (Fixpipe) and the VECTOR wait has passed
            if re > rs:
                tla.wait_flag(f_v3_t)   # MTE3: the residual polls passed
            if hist_any == 1:
                tla.wait_flag(f_m23_h)  # MTE3: our own history reads have completed
            if pend == 1:
                tla.wait_flag(f_v3_c)   # MTE3: the consumed state included the history
                tla.copy(tla.make_tensor(pchg.ptr + ((t64 * TWO64 + k64) * PROWG64
                                                     + pend_idx.to(tla.Int64)) * HEAD64
                                         + nt64 * tla.Int64(128), _lay2(1, 128, HEAD)),
                         tla.make_tensor(ubs.ptr, _lay2(1, 128, 128)))   # -> its pchg row (before the publish)
            b = first
            while (b < B) and (meta[b] < re):
                used = meta[B + b]
                if used > 0:
                    lo = meta[b]
                    tbl64 = tbl[b].to(tla.Int64)
                    st64 = meta[2 * B + b].to(tla.Int64)
                    tail = used
                    if tail > cs:
                        tail = cs
                    wa = lo + used - tail
                    if wa < rs:
                        wa = rs
                    we = lo + used
                    if we > re:
                        we = re
                    if we > wa:
                        s0 = ((st64 + (wa - lo).to(tla.Int64)) % cs64).to(tla.Int32)
                        n = we - wa
                        n1 = n
                        if s0 + n > cs:
                            n1 = cs - s0
                        srcoff = tla.Int64((wa - hb) * BN)
                        _cache_run(ubt_ptr, state, srcoff, tbl64 * cs64 + s0.to(tla.Int64), n1, nt)
                        if n1 < n:
                            n2 = n - n1
                            _cache_run(ubt_ptr, state, srcoff + tla.Int64(n1 * BN), tbl64 * cs64, n2, nt)
                b = b + 1
            if shifted == 1:
                tla.set_flag(f_m32_t)      # MTE3: all reads of ubt of this N tile are queued
                tla.set_flag(f_v2m2_t)     # VECTOR: SIMD is done reading ubt
            else:
                # release the UB half: after the MTE3 reads (the VECTOR reads are ordered on the VECTOR pipe)
                tla.set_flag(f_m3v_t)      # MTE3
                tla.wait_flag(f_m3v_t)     # VECTOR
                tla.cross_core_set_flag(cv_free, tla.pipes.VECTOR)   # -> the cube may fixpipe the next item
            tla.set_flag(f_v3_p)          # VECTOR: ubp rows of this N tile are complete
            tla.wait_flag(f_v3_p)         # MTE3
            if n_loc > 0:                      # the last (partial) ubp chunk -> pchg rows [dst0, dst0 + n_loc)
                dst0 = cb_base + pend          # row 0 belongs to the deferred consumed group (see above)
                if cb_base > 0:
                    dst0 = cb_base
                tla.copy(tla.make_tensor(pchg.ptr + ((t64 * TWO64 + k64) * PROWG_H64)
                                         + dst0.to(tla.Int64) * HEAD64 + nt64 * tla.Int64(128),
                                         _lay2(n_loc, 128, HEAD)),
                         tla.make_tensor(ubp_ptr, _lay2(n_loc, 128, 128)))
            tla.set_flag(f_m3v_p)         # MTE3: ubp drained (waited at the start of the next item)
            # pchg ready: after the pchg copy on the same MTE3 pipe; one slot per (tile, N tile, AIV):
            # the other three blocks of the tile poll the slot of their own AIV index before reading
            # this half's pooled rows (the two AIVs of this block publish independently)
            tla.wait_flag(f_m3v_w)
            _publish(ubw, pflg.ptr + ((t64 * NT64 + nt64) * TWO64 + k64) * FW64, seq, f_v3_w, f_m3v_w)
            if (n_owned > 0) and (re > rs):
                # the other three N tiles of this tile were pooled by other blocks: wait for their pchg
                # publishes (sequence flags written after the pchg copy) -- the four blocks of a tile each
                # RMSNorm the pooled rows i % 4 == nt of both halves, so the norm work is spread evenly
                for ntp in tla.range_constexpr(0, NT):
                    if ntp != nt:
                        _poll(ubf, pflg.ptr + ((t64 * NT64 + tla.Int64(ntp)) * TWO64 + k64) * FW64, seq, f_m2v_f)
                tla.set_flag(f_m32_p)          # MTE3: this half's own pchg publish is queued
            if re > rs:
                if n_owned > 0:
                    tla.wait_flag(f_m32_p)      # MTE2
                if gam_done == 0:
                    tla.wait_flag(f_m2v_g)
                    gam_done = 1
                i_row = tla.as_numeric(0)
                nb = tla.as_numeric(0)
                bt_orow = tla.as_numeric(0)
                bt_i0 = tla.as_numeric(0)
                b = first
                while (b < B) and (meta[b] < re):
                    used = meta[B + b]
                    if used > 0:
                        lo = meta[b]
                        st64 = meta[2 * B + b].to(tla.Int64)
                        ob = meta[4 * B + b]
                        a = lo
                        if a < rs:
                            a = rs
                        e = lo + used
                        if e > re:
                            e = re
                        if e > a:
                            smod = (st64 % R64).to(tla.Int32)
                            g = (smod + (a - lo)) // R
                            g_last = (smod + (e - 1 - lo)) // R
                            while (g <= g_last) and ((g + 1) * R <= smod + used):
                                f1 = lo + g * R - smod + R
                                if (f1 <= re) and ((cbs == 0) or (b != bst) or (g != gst)):
                                    # owned (tail here); the cross-tile straddle row is finalised after the barrier
                                    if (i_row % NT) == nt:
                                        orow = ob + (g + 1) * R - smod - 1     # V4.1: the group's last token row
                                        if (nb > 0) and (orow != bt_orow + nb * NT * R):
                                            _flush_rows(t64, k, pchg, ubn, ubo, out, ubg, bt_i0, nb, bt_orow,
                                                        f_m2v_n, f_v3_o, f_m3v_o, f_m32_n, prowg,
                                                        3, NT, NT * R, eps)
                                            nb = 0
                                        if nb == 0:
                                            bt_orow = orow
                                            bt_i0 = i_row
                                        nb = nb + 1
                                        if nb == 8:
                                            _flush_rows(t64, k, pchg, ubn, ubo, out, ubg, bt_i0, nb, bt_orow,
                                                        f_m2v_n, f_v3_o, f_m3v_o, f_m32_n, prowg,
                                                        3, NT, NT * R, eps)
                                            nb = 0
                                    i_row = i_row + 1
                                g = g + 1
                    b = b + 1
                if nb > 0:
                    _flush_rows(t64, k, pchg, ubn, ubo, out, ubg, bt_i0, nb, bt_orow, f_m2v_n, f_v3_o, f_m3v_o,
                                f_m32_n, prowg, 3, NT, NT * R, eps)
        # ---- grid barrier: all AIVs rendezvous once (mode-0 FFTS flag; set on MTE3 so every AIV's publishes
        #      precede it, wait on MTE2 so the deferred reads follow it) -> block-boundary states are visible
        tla.pipe_barrier(tla.pipes.ALL)
        tla.cross_core_set_flag(gbar, tla.pipes.MTE3)
        tla.cross_core_wait_flag(gbar, tla.pipes.MTE2)
        if tla.const_expr(COPOOL):
            # R41: pooled rows i % 4 == nt of this AIV's share, from the four N tiles' pchg rows
            if gam_done == 0:
                tla.wait_flag(f_m2v_g)
                gam_done = 1
            _copool_norm(ubg, ubn, ubo, out, pchg, meta, B, meta[o_int + meta[o_ioff + bid]],
                         (meta[o_it + meta[o_ioff + bid]] * KG + meta[o_ikg + meta[o_ioff + bid]]) * 2 + k,
                         (2 * NB) // NT, prowg, R, eps, f_m2v_n, f_v3_o, f_m3v_o, f_m32_n)
        # deferred rows of the cross-tile straddle groups (after the grid barrier all states are visible):
        # for each of this block's items (t, 0) whose tile start lies inside such a group (predicate
        # recomputed), AIV0 merges per N tile the head state (slot (t, ntx) "head": published by the AIV1 of
        # the item (t - 1, ntx)) with the tail state (slot (t, ntx) "tail": published by the AIV0 of the item
        # (t, ntx)), finalises one norm row, RMSNorms and stores it
        for i2 in tla.range(0, nIv):
            t2 = meta[o_it_v + io + i2]
            nt2 = meta[o_int_v + io + i2]
            if (nt2 == 0) and (t2 > 0) and (k == 0):
                ts2 = meta[o_ts + t2]
                first2 = meta[o_first + t2 * 2]
                bsbx = _seg_of_row(meta, B, first2, ts2)
                cbsx = tla.as_numeric(0)
                if bsbx >= 0:
                    cbsx = _straddle_at(meta, B, bsbx, ts2, R, R64)
                if cbsx == 1:
                    smodx = (meta[2 * B + bsbx].to(tla.Int64) % R64).to(tla.Int32)
                    gstx = (smodx + ts2 - meta[bsbx]) // R
                    orowx = meta[4 * B + bsbx] + (gstx + 1) * R - smodx - 1      # V4.1: the group's last token row
                    if gam_done == 0:
                        tla.wait_flag(f_m2v_g)
                        gam_done = 1
                    if x_dirty == 1:
                        tla.wait_flag(f_m3v_x)
                        x_dirty = 0
                    tla.wait_flag(f_m3v_o)          # VECTOR: ubo free
                    for ntx in tla.range_constexpr(0, NT):
                        tla.wait_flag(f_v2m_c)      # MTE2: ubc free
                        tla.wait_flag(f_v2m_x)      # MTE2: ubx free
                        tla.copy(ubc, tla.make_tensor(stg.ptr + (MIDB + t2 * 8 + ntx).to(tla.Int64) * STW64,
                                                      _lay(STW)))            # head state
                        tla.set_flag(f_m2v_c)
                        tla.copy(ubx, tla.make_tensor(stg.ptr + (MIDB + t2 * 8 + 4 + ntx).to(tla.Int64) * STW64,
                                                      _lay(STW)))            # tail state
                        tla.set_flag(f_m2v_x)
                        tla.wait_flag(f_m2v_c)      # VECTOR
                        tla.wait_flag(f_m2v_x)
                        for cbx in tla.range_constexpr(2):
                            _merge_state(ubx, ubc, cbx)
                        for cbfx in tla.range_constexpr(2):
                            _finalize(ubx, cbfx, ubn, ntx * 2 + cbfx, 1)
                        tla.set_flag(f_v2m_c)       # VECTOR: ubc consumed
                        tla.set_flag(f_v2m_x)       # VECTOR: ubx consumed
                    _norm_row_at(ubn, 0, ubg, ubo, 0, eps)
                    tla.set_flag(f_v3_o)
                    tla.wait_flag(f_v3_o)           # MTE3
                    tla.copy(tla.make_tensor(out.ptr + orowx.to(tla.Int64) * HEAD64, _lay2(1, HEAD, HEAD)),
                             tla.make_tensor(ubo.ptr, _lay2(1, HEAD, HEAD)))
                    tla.set_flag(f_m3v_o)
        # V4.1: the non-completed rows of this AIV's share of the output are written 0 (after every norm store)
        _zero_pass(out, ubo, meta, B, out_rows, bid * 2 + k, 2 * NB, R, R64, f_v3_o, f_m3v_o)
        tla.pipe_barrier(tla.pipes.ALL)


# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# segment-parallel kernel for one M tile with many segments (T <= 256, B >= NB)
# ---------------------------------------------------------------------------
@tla.jit
def _prologue_s(meta, tbl, o_sord, B, aid, NA, p, state, cs, cs64, R, R64, HIST, ubh_ptr, ubt_ptr, ubx, ubs6_ptr,
                f_v2m_t, f_v2m_h, f_v2m_h2, f_m2v_h, f_m2v_h2):
    """R33-04: R27/R28 prologue of the AIV's segment at position p (j = aid + p NA): the chunked history (nh > HIST)
    of its first group into the running-state slot p (NT N tiles).  Same conditions and calls as the two inlined
    blocks it replaces; wait_t = 0 (ubt free by construction, the f_v2m_t token stays for the token part)."""
    pj = aid + p * NA
    if pj < B:
        pb_b = meta[o_sord + pj]
        pb_used = meta[B + pb_b]
        if pb_used > 0:
            pb_st64 = meta[2 * B + pb_b].to(tla.Int64)
            pb_smod = (pb_st64 % R64).to(tla.Int32)          # history rows of group 0 (f0 = lo - smod < lo)
            if ((pb_smod + pb_used) // R > 0) and (pb_smod > HIST):
                pb_tbl64 = tbl[pb_b].to(tla.Int64)
                for pnt in tla.range_constexpr(NT):
                    ubs_p = tla.make_tensor(ubs6_ptr + (pnt + NT * p) * STW, _lay(STW))
                    _long_hist(ubh_ptr, ubt_ptr, state, pb_tbl64 * cs64, cs, pb_st64, pb_smod, cs64, pnt, ubx, ubs_p,
                               HIST, f_v2m_t, f_v2m_h, f_v2m_h2, f_m2v_h, f_m2v_h2, 0)


@tla.kernel
def sp_kernel(x: tla.Tensor, w_kv: tla.Tensor, w_gate: tla.Tensor, state: tla.Tensor, out: tla.Tensor, tilegm: tla.Tensor,
              tbl: tla.Tensor, meta: tla.Tensor, gamma: tla.Tensor, xr: tla.Tensor,
              T: tla.Int32, B: tla.Int32, cs: tla.Int32,
              out_rows: tla.Int32, R: tla.Int32, eps: tla.Float32,
              NB: tla.Constexpr[int], HIST: tla.Constexpr[int],
              STAGED: tla.Constexpr[bool], BMX: tla.Constexpr[int], NS: tla.Constexpr[int],
              PDBM: tla.Constexpr[int], PS: tla.Constexpr[int],
              W_NZ: tla.Constexpr[bool] = False) -> None:   # R33-04: prologue slots; W_NZ: FRACTAL_NZ weights (see _w_tile)
    """Segment-parallel pooling for one M tile with many segments (``T <= 256``, ``B >= NB``; the half-parallel
    path of ``fused_kernel`` leaves 2 NB - 4 AIVs idle there and serialises every residual segment behind flag
    round trips).  Cube: the four N tiles of the window [T - BM, T) go to the GM slots ``tilegm`` (slot nt) as in
    the shifted-tile route; the AIVs of the four cube blocks release them (``cv_ready`` / ``cv_free``).
    Vector: after one grid barrier every AIV (2 NB of them) takes the segments ``sord[j]``, j = 2 bid + k,
    + 2 NB, ... (host list, longest history first) and pools every complete group at full width: per group and
    N tile the history rows (cache) and the group's token rows (tilegm) are loaded and the softmax state is
    formed with the same three passes in the same row order as the half-parallel path (bit-identical: single
    max when the history fits one chunk, chunked running state otherwise); the pooled row is RMSNormed and
    stored in batches, and the segment's cache rows are written by the same AIV after its history reads
    (MTE2 -> MTE3 flags), so no residual / pchg / straddle flags are needed.  The non-completed output rows
    of each AIV's share are written 0 here as well (V4.1, ``_zero_pass``)."""
    dtype16 = x.ptr.dtype
    bid = tla.arch.block_idx()
    K64 = tla.Int64(HIDDEN)
    # BMX: rows of the cube M tile (ceil32(T) clamped to [64, 256]): the MMAD / A-load work of the 256-row tile
    # whose upper rows are pad, sized to the rows the tile actually carries.
    BK64 = tla.Int64(BK)
    BN64 = tla.Int64(BN)
    HPR64 = tla.Int64(HPR)      # R26: heads per weight tile (kv | gate of one N tile)
    # meta layout: [base B | used B | start B | groups B | obase B | lens B | need_res B | first 2 | tws | ts | te
    #               | ioff NB+1 | it 4 NS | int 4 NS | ins 4 NS | sord B]   (single M tile: MT = 1; ins = N sub-tile
    #               of the item, 0 unless NS > 1; sord = segment order)
    o_first = 7 * B
    o_tws = o_first + 2
    o_ts = o_tws + 1
    o_te = o_ts + 1
    o_ioff = o_te + 1
    o_it = o_ioff + NB + 1
    o_int = o_it + 4 * NS
    o_ins = o_int + 4 * NS
    o_sord = o_ins + 4 * NS
    BNX = BN // NS                    # N split (R14): columns of W per item; every element keeps its MMAD sequence
    io = meta[o_ioff + bid]
    nI = meta[o_ioff + bid + 1] - io
    # ------------------------------------------------------------------ cube (GM route for every item)
    l1a_dr = (tla.flag("l1a0_dr", tla.pipes.MTE2, tla.pipes.MTE1), tla.flag("l1a1_dr", tla.pipes.MTE2, tla.pipes.MTE1))
    l1b_dr = (tla.flag("l1b0_dr", tla.pipes.MTE2, tla.pipes.MTE1), tla.flag("l1b1_dr", tla.pipes.MTE2, tla.pipes.MTE1))
    l1a_av = (tla.flag("l1a0_av", tla.pipes.MTE1, tla.pipes.MTE2), tla.flag("l1a1_av", tla.pipes.MTE1, tla.pipes.MTE2))
    l1b_av = (tla.flag("l1b0_av", tla.pipes.MTE1, tla.pipes.MTE2), tla.flag("l1b1_av", tla.pipes.MTE1, tla.pipes.MTE2))
    l0a_av = (tla.flag("l0a0_av", tla.pipes.CUBE, tla.pipes.MTE1), tla.flag("l0a1_av", tla.pipes.CUBE, tla.pipes.MTE1))
    l0b_av = (tla.flag("l0b0_av", tla.pipes.CUBE, tla.pipes.MTE1), tla.flag("l0b1_av", tla.pipes.CUBE, tla.pipes.MTE1))
    l0_ab_dr = tla.flag("l0_ab_dr", tla.pipes.MTE1, tla.pipes.CUBE)
    cv_ready = tla.cross_flag("cv_ready", mode=2)   # cube -> both AIVs: the N tile is in the GM slot
    cv_free = tla.cross_flag("cv_free", mode=2)     # both AIVs -> cube: the destination may be overwritten
    gbar = tla.cross_flag("g_bar", mode=0)          # grid barrier (FFTS SyncAll over all AIVs)
    l1a_ptr = (tla.allocate(BMX * BK, dtype16, tla.AddressSpace.l1, 512), tla.allocate(BMX * BK, dtype16, tla.AddressSpace.l1, 512))
    # R26: raw weights [N, K] read in place: GM row-major [heads, k] tile -> L1 zN (whole rows), re-tagged nZ [k, heads]
    # (fused_kernel).  NS == 1 (BNX = 256): the item spans kv heads [128 nt, 128 nt + 128) and the same gate heads ->
    # two [BK, 128] segments per buffer (kv / gate, double buffered: 4 x 32 KB); NS > 1 (BNX <= 128): one segment
    # from kv or gate (by the item's first column).
    if tla.const_expr(NS == 1):
        l1b_ptr = (tla.allocate(BK * HPR, dtype16, tla.AddressSpace.l1, 512), tla.allocate(BK * HPR, dtype16, tla.AddressSpace.l1, 512),
                   tla.allocate(BK * HPR, dtype16, tla.AddressSpace.l1, 512), tla.allocate(BK * HPR, dtype16, tla.AddressSpace.l1, 512))
        row_w = tla.make_layout(tla.make_shape(HPR, BK), tla.make_stride(HIDDEN, 1))       # raw weight tile [heads, k]
        nz_w = tla.make_layout_with_tag((BK, HPR), dtype16, tla.arch.nZ)                     # the same bytes, [k, heads] view
        like_b = tla.make_tensor(w_gate.ptr, tla.make_layout(tla.make_shape(BK0S, BN), tla.make_stride(1, HIDDEN), layoutTag=tla.arch.ColumnMajor))   # [BK0S, 256] nZ template: kv columns [0, 128) | gate [128, 256)
    else:
        l1b_ptr = (tla.allocate(BK * BNX, dtype16, tla.AddressSpace.l1, 512), tla.allocate(BK * BNX, dtype16, tla.AddressSpace.l1, 512))
        row_w = tla.make_layout(tla.make_shape(BNX, BK), tla.make_stride(HIDDEN, 1))
        nz_w = tla.make_layout_with_tag((BK, BNX), dtype16, tla.arch.nZ)
    l0a_ptr = (tla.allocate(BMX * BK0S, dtype16, tla.AddressSpace.l0a, 512), tla.allocate(BMX * BK0S, dtype16, tla.AddressSpace.l0a, 512))
    l0b_ptr = (tla.allocate(BK0S * BNX, dtype16, tla.AddressSpace.l0b, 512), tla.allocate(BK0S * BNX, dtype16, tla.AddressSpace.l0b, 512))
    l0c_ptr = tla.allocate(BMX * BNX, tla.Float32, tla.AddressSpace.l0c, 1024)
    like_c = tla.make_tensor(x.ptr, _lay2(BMX, BNX, BNX))
    k_l1_count = HIDDEN // BK
    k_l0_count = BK // BK0S
    with tla.cube():
        for i in tla.range_constexpr(2):
            tla.set_flag(l1a_av[i])
            tla.set_flag(l1b_av[i])
            tla.set_flag(l0a_av[i])
            tla.set_flag(l0b_av[i])
        l1_buf = tla.as_numeric(0)
        l0_buf = tla.as_numeric(0)
        if tla.const_expr(STAGED):
            # x is staged into the GM scratch by the AIVs before the grid barrier (T < BM): the first A load
            # (MTE2) must follow their release.  This is the only cv_free wait of the staged protocol (every GM
            # slot is written once), balanced by the AIVs' single post-barrier release.
            if nI >= 1:                        # (empty blocks: their AIVs release nothing)
                tla.cross_core_wait_flag(cv_free, tla.pipes.MTE2)
        for i in tla.range(0, nI):
            t = meta[o_it + io + i]
            nt = meta[o_int + io + i]
            ins = meta[o_ins + io + i]          # N sub-tile of the item (0 unless NS > 1)
            m0 = meta[o_tws + t]
            m64 = m0.to(tla.Int64)
            n64 = nt.to(tla.Int64)
            c64 = n64 * tla.Int64(BN) + ins.to(tla.Int64) * tla.Int64(BNX)   # first W column of the item
            # R26: W column 256 nt + cc is kv head 128 nt + cc (cc < 128) or gate head 128 nt + cc - 128
            cc64 = c64 - n64 * BN64                                         # cc: the item's first column inside the block
            l0_c = tla.make_tensor_like(l0c_ptr, like_c, tla.arch.L0Clayout)
            for k_l1 in tla.range(0, k_l1_count):
                k64 = tla.Int64(k_l1)
                gm_a = tla.make_tensor(x.ptr + m64 * K64 + k64 * BK64, _lay2(BMX, BK, HIDDEN))
                l1_a = tla.make_tensor_like(l1a_ptr[0] if l1_buf == 0 else l1a_ptr[1], gm_a)
                if tla.const_expr(NS == 1):
                    kv_ptr = w_kv.ptr
                    gm_kv = _w_tile(kv_ptr + n64 * HPR64 * K64 + k64 * BK64, kv_ptr, row_w, HPR, nt, k_l1, dtype16, W_NZ)      # R26: kv heads of N tile nt
                    g_ptr = w_gate.ptr
                    gm_g = _w_tile(g_ptr + n64 * HPR64 * K64 + k64 * BK64, g_ptr, row_w, HPR, nt, k_l1, dtype16, W_NZ)       # gate heads (same range)
                    l1_kv_ld = tla.make_tensor_like(l1b_ptr[0] if l1_buf == 0 else l1b_ptr[1], gm_kv)        # zN [128, BK] copy destination
                    l1_g_ld = tla.make_tensor_like(l1b_ptr[2] if l1_buf == 0 else l1b_ptr[3], gm_g)
                    l1_kv = tla.make_tensor(l1b_ptr[0] if l1_buf == 0 else l1b_ptr[1], nz_w)                 # nZ [BK, 128] view (same bytes)
                    l1_g = tla.make_tensor(l1b_ptr[2] if l1_buf == 0 else l1b_ptr[3], nz_w)
                else:
                    kv = cc64 < HPR64                                       # R26: the whole item comes from kv or from gate
                    src_ptr = w_kv.ptr if kv else w_gate.ptr
                    h64 = c64 - n64 * HPR64 if kv else c64 - n64 * HPR64 - HPR64   # kv head 128 nt + cc / gate head 128 nt + cc - 128
                    if tla.const_expr(W_NZ):
                        # NZ: the item's head range [h64, h64 + BNX) is a whole band of BNX rows (BNX | 128) of the selected
                        # weight: the zN tile at (h64 / BNX, k_l1).  Only the pointer is selected at runtime (a runtime tensor
                        # selection does not lower); the coord is Int32 like the other tile_views (Int64 // int does not lower).
                        gm_b = _w_nz_tile(src_ptr, BNX, h64.to(tla.Int32) // BNX, k_l1, dtype16)
                    else:
                        gm_b = tla.make_tensor(src_ptr + h64 * K64 + k64 * BK64, row_w)
                    l1_b_ld = tla.make_tensor_like(l1b_ptr[0] if l1_buf == 0 else l1b_ptr[1], gm_b)         # zN [BNX, BK] copy destination
                    l1_b = tla.make_tensor(l1b_ptr[0] if l1_buf == 0 else l1b_ptr[1], nz_w)                # nZ [BK, BNX] view (same bytes)
                if l1_buf == 0:
                    tla.wait_flag(l1a_av[0])
                    tla.wait_flag(l1b_av[0])
                else:
                    tla.wait_flag(l1a_av[1])
                    tla.wait_flag(l1b_av[1])
                tla.copy(l1_a, gm_a)
                if tla.const_expr(NS == 1):
                    tla.copy(l1_kv_ld, gm_kv)
                    tla.copy(l1_g_ld, gm_g)     # R26: MTE2 issues in order, l1b_dr (below) follows both segments
                else:
                    tla.copy(l1_b_ld, gm_b)
                if l1_buf == 0:
                    tla.set_flag(l1a_dr[0])
                    tla.set_flag(l1b_dr[0])
                else:
                    tla.set_flag(l1a_dr[1])
                    tla.set_flag(l1b_dr[1])
                for k_l0 in tla.range(0, k_l0_count):
                    l1_a0 = tla.tile_view(l1_a, tla.make_shape(BMX, BK0S), tla.make_coord(0, k_l0))
                    lb_ptr = l0b_ptr[0] if l0_buf == 0 else l0b_ptr[1]
                    l0_a = tla.make_tensor_like(l0a_ptr[0] if l0_buf == 0 else l0a_ptr[1], l1_a0)
                    if tla.const_expr(NS == 1):
                        l1_kv0 = tla.tile_view(l1_kv, tla.make_shape(BK0S, HPR), tla.make_coord(k_l0, 0))   # R26: kv / gate
                        l1_g0 = tla.tile_view(l1_g, tla.make_shape(BK0S, HPR), tla.make_coord(k_l0, 0))      #   blocks of this k slice
                        l0_b = tla.make_tensor_like(lb_ptr, like_b)                 # [BK0S, BN] nZ for the MMAD
                        l0_kv = tla.tile_view(l0_b, tla.make_shape(BK0S, HPR), tla.make_coord(0, 0))   # columns [0, 128)
                        l0_g = tla.tile_view(l0_b, tla.make_shape(BK0S, HPR), tla.make_coord(0, 1))    # columns [128, 256)
                    else:
                        l1_b0 = tla.tile_view(l1_b, tla.make_shape(BK0S, BNX), tla.make_coord(k_l0, 0))
                        l0_b = tla.make_tensor_like(lb_ptr, l1_b0)
                    if k_l0 == 0:
                        if l1_buf == 0:
                            tla.wait_flag(l1a_dr[0])
                            tla.wait_flag(l1b_dr[0])       # R26: set after both GM -> L1 segments
                        else:
                            tla.wait_flag(l1a_dr[1])
                            tla.wait_flag(l1b_dr[1])
                    if l0_buf == 0:
                        tla.wait_flag(l0a_av[0])
                        tla.wait_flag(l0b_av[0])
                    else:
                        tla.wait_flag(l0a_av[1])
                        tla.wait_flag(l0b_av[1])
                    tla.copy(l0_a, l1_a0)
                    if tla.const_expr(NS == 1):
                        tla.copy(l0_kv, l1_kv0)
                        tla.copy(l0_g, l1_g0)      # R26: MTE1 in order, the l1b_av release below follows both reads
                    else:
                        tla.copy(l0_b, l1_b0)
                    if k_l0 == k_l0_count - 1:
                        if l1_buf == 0:
                            tla.set_flag(l1a_av[0])
                            tla.set_flag(l1b_av[0])
                        else:
                            tla.set_flag(l1a_av[1])
                            tla.set_flag(l1b_av[1])
                    tla.set_flag(l0_ab_dr)
                    tla.wait_flag(l0_ab_dr)
                    unit_flag = 0b11 if (k_l1 == k_l1_count - 1) and (k_l0 == k_l0_count - 1) else 0b10
                    init_c = True if (k_l1 == 0) and (k_l0 == 0) else False
                    tla.mmad(l0_c, l0_a, l0_b, init_c=init_c, unit_flag=unit_flag)
                    if l0_buf == 0:
                        tla.set_flag(l0a_av[0])
                        tla.set_flag(l0b_av[0])
                    else:
                        tla.set_flag(l0a_av[1])
                        tla.set_flag(l0b_av[1])
                    l0_buf = 1 - l0_buf
                l1_buf = 1 - l1_buf
            # C -> GM slot nt (every AIV reads the tile after the grid barrier): the AIVs have released the slot.
            # Staged: no slot wait -- the SP protocol writes every slot once, so the pre-loop wait above is the
            # only cv_free consumption (one pair of sets per block: the AIVs' post-barrier release)
            if tla.const_expr(not STAGED):
                tla.cross_core_wait_flag(cv_free, tla.pipes.FIX)
            # N split: the [BMX, BNX] block goes to column offset ins * BNX of slot nt (row stride BN): the AIVs
            # read whole [ntok, BN] rows of the slot after the grid barrier, unchanged
            dst = tla.make_tensor(tilegm.ptr + n64 * tla.Int64(BMX * BN) + ins.to(tla.Int64) * tla.Int64(BNX),
                                  _lay2(BMX, BNX, BN))
            tla.copy(dst, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
            tla.cross_core_set_flag(cv_ready, tla.pipes.FIX)
        if tla.const_expr(not STAGED):
            if nI >= 1:
                tla.cross_core_wait_flag(cv_free, tla.pipes.FIX)  # consumes the AIVs' release: all flags clear at exit
        tla.pipe_barrier(tla.pipes.ALL)
    # ------------------------------------------------------------------ vector (segment-parallel)
    f_m2v_t = tla.flag("f_m2v_t", tla.pipes.MTE2, tla.pipes.VECTOR)      # ubt (token rows) loaded
    f_v2m_t = tla.flag("f_v2m_t", tla.pipes.VECTOR, tla.pipes.MTE2)      # SIMD done reading ubt -> next load
    f_m23_t = tla.flag("f_m23_t", tla.pipes.MTE2, tla.pipes.MTE3)        # ubt loaded -> the cache write may read it
    f_m32_t = tla.flag("f_m32_t", tla.pipes.MTE3, tla.pipes.MTE2)        # MTE3 done reading ubt -> next load
    f_v23_t = tla.flag("f_v23_t", tla.pipes.VECTOR, tla.pipes.MTE3)      # SIMD done reading ubt -> cache write
    f_m2v_h = tla.flag("f_m2v_h", tla.pipes.MTE2, tla.pipes.VECTOR)      # ubh (history) loaded
    f_v2m_h = tla.flag("f_v2m_h", tla.pipes.VECTOR, tla.pipes.MTE2)      # ubh consumed -> next load
    f_m2v_h2 = tla.flag("f_m2v_h2", tla.pipes.MTE2, tla.pipes.VECTOR)    # R18: ubt as history buffer loaded
    f_v2m_h2 = tla.flag("f_v2m_h2", tla.pipes.VECTOR, tla.pipes.MTE2)    # R18: ubt history chunk consumed
    f_m2v_t1 = tla.flag("f_m2v_t1", tla.pipes.MTE2, tla.pipes.VECTOR)    # R29: plain-path half 1 (ubt rows [64, 128)) loaded
    f_v2m_t1 = tla.flag("f_v2m_t1", tla.pipes.VECTOR, tla.pipes.MTE2)    # R29: half 1 consumed -> next load
    f_m23_h = tla.flag("f_m23_h", tla.pipes.MTE2, tla.pipes.MTE3)        # all history reads done -> tail cache write
    f_v3_o = tla.flag("f_v3_o", tla.pipes.VECTOR, tla.pipes.MTE3)        # ubo rows filled
    f_m3v_o = tla.flag("f_m3v_o", tla.pipes.MTE3, tla.pipes.VECTOR)      # ubo drained
    f_m2v_g = tla.flag("f_m2v_g", tla.pipes.MTE2, tla.pipes.VECTOR)      # gamma loaded
    f_s23 = tla.flag("f_s23", tla.pipes.MTE2, tla.pipes.MTE3)            # staging: one x row in UB
    f_s32 = tla.flag("f_s32", tla.pipes.MTE3, tla.pipes.MTE2)            # staging: the row is in the scratch
    ubrow = tla.make_tensor(tla.allocate(HIDDEN, dtype16, tla.AddressSpace.ub, 512), _lay(HIDDEN))
    ubh_ptr = tla.allocate(HIST * BN, tla.Float32, tla.AddressSpace.ub, 256)
    ubh_flat = tla.make_tensor(ubh_ptr, _lay(HIST * BN))
    ubt_ptr = tla.allocate(128 * BN, tla.Float32, tla.AddressSpace.ub, 256)
    ubt_flat = tla.make_tensor(ubt_ptr, _lay(128 * BN))
    ubp_ptr = tla.allocate(8 * VL, tla.Float32, tla.AddressSpace.ub, 256)   # one pooled row: 8 chunks = N tile nt, part cb
    ubp_flat = tla.make_tensor(ubp_ptr, _lay(8 * VL))
    ubo = tla.make_tensor(tla.allocate(8 * HEAD, dtype16, tla.AddressSpace.ub, 256), _lay(8 * HEAD))
    ubg = tla.make_tensor(tla.allocate(HEAD, tla.Float32, tla.AddressSpace.ub, 256), _lay(HEAD))
    ubx = tla.make_tensor(tla.allocate(STW, tla.Float32, tla.AddressSpace.ub, 256), _lay(STW))
    # R27/R28: running state per N tile for the two prologue slots (slot 0 = the AIV's first segment j == aid, slot 1 =
    # its second segment j == aid + NA; the prologue fills both before the barrier, the loop uses the view of its own N
    # tile in the slot of its segment); the name ubs is only the slot-0 / nt-0 view here
    ubs6_ptr = tla.allocate(PS * NT * STW, tla.Float32, tla.AddressSpace.ub, 256)   # R33-04: PS prologue slots (2 before)
    ubs = tla.make_tensor(ubs6_ptr, _lay(STW))
    with tla.vector():
        k = tla.arch.sub_block_idx()
        aid = bid * 2 + k                   # AIV index in [0, 2 NB)
        NA = 2 * NB
        aid2 = aid + NA                      # R28: the AIV's second segment (position in sord), if aid + NA < B
        R64 = R.to(tla.Int64)
        cs64 = cs.to(tla.Int64)
        HEAD64 = tla.Int64(HEAD)
        HID64 = tla.Int64(HIDDEN)         # x row stride is HIDDEN elements (HEAD is the per-head width)
        BN64v = tla.Int64(BN)
        TB64 = tla.Int64(BMX * BN)          # f32 words per GM tile slot
        # pre-arms: buffers free / nothing in flight
        tla.set_flag(f_v2m_t)
        tla.set_flag(f_v2m_h)
        if tla.const_expr(PDBM != 0):       # R29: plain-path half 1 free (PDBM == 0 never uses it)
            tla.set_flag(f_v2m_t1)
        tla.set_flag(f_m3v_o)
        io = meta[o_ioff + bid]
        nIv = meta[o_ioff + bid + 1] - io
        if tla.const_expr(STAGED):
            # x[T, 5120] -> the scratch rows [BM - T, BM) (x is bound under the pointer bias -(BM - T) rows, so
            # x row r is x.ptr + r * HIDDEN there); rows [0, BM - T) keep stale data (never pooled, never cached).
            # One row per copy (10 KB), rows strided over all AIVs; MTE2 -> MTE3 through one UB row.
            tla.set_flag(f_s32)
            for r in tla.range(aid, T, NA):
                tla.wait_flag(f_s32)                             # MTE2: the previous row has left UB
                tla.copy(ubrow, _flat(xr.ptr, HIDDEN, r.to(tla.Int64) * HID64))
                tla.set_flag(f_s23)
                tla.wait_flag(f_s23)                             # MTE3
                tla.copy(_flat(x.ptr, HIDDEN, r.to(tla.Int64) * HID64), ubrow)
                tla.set_flag(f_s32)
            # grid barrier #1: every x row is in the scratch (the cube blocks read all rows).  The release
            # follows on MTE2 (ordered after the barrier wait); the cube's first A load waits for it.
            tla.pipe_barrier(tla.pipes.ALL)
            tla.cross_core_set_flag(gbar, tla.pipes.MTE3)
            tla.cross_core_wait_flag(gbar, tla.pipes.MTE2)
            if nIv >= 1:
                tla.cross_core_set_flag(cv_free, tla.pipes.MTE2)   # consumed by the cube's MTE2 wait
        if tla.const_expr(not STAGED):
            if nIv >= 1:
                tla.cross_core_set_flag(cv_free, tla.pipes.VECTOR)   # the GM slot is free: opens the hand-off
        tla.copy(ubg, _flat(gamma.ptr, HEAD))
        tla.set_flag(f_m2v_g)
        gam_done = tla.as_numeric(0)
        # ---- R27 prologue (before the cube hand-off and the grid barrier): the history-extended first group (g == 0) of
        #      the AIV's first segment (j == aid) does not depend on the cube output when its history is chunked
        #      (nh > HIST): the running states of its NT N tiles are computed here, while the cube blocks still load and
        #      multiply, into ubs6[0][nt] (slot 0).  After the barrier the token part of exactly that group merges with them (the
        #      loop skips its history section under the same condition: nh == smod for g == 0).  The plain path
        #      (nh <= HIST) fuses history and token rows in _local_state and is not split (rounding).  GM: history reads
        #      only (the state cache is pure input before the barrier; nothing has been written to it yet).
        # R33-04: the first PS positions of this AIV (R27: position 0, R28: position 1; see _prologue_s)
        for ppr in tla.range_constexpr(PS):
            _prologue_s(meta, tbl, o_sord, B, aid, NA, ppr, state, cs, cs64, R, R64, HIST, ubh_ptr, ubt_ptr, ubx, ubs6_ptr,
                        f_v2m_t, f_v2m_h, f_v2m_h2, f_m2v_h, f_m2v_h2)
        # cube hand-off: the N tile(s) of this block are in GM.  (After the prologue: a block with several items waits
        # for the second release -- only NB < 4 NS plans, no customer plan; every customer plan has one item per block.)
        for i in tla.range(0, nIv):
            tla.cross_core_wait_flag(cv_ready, tla.pipes.VECTOR)  # the N tile is in GM slot nt
            if tla.const_expr(not STAGED):
                tla.cross_core_set_flag(cv_free, tla.pipes.VECTOR)    # release (read by every AIV after the barrier)
        # ---- grid barrier: every AIV rendezvous once the four N tiles are in GM (mode-0 FFTS flag; set on MTE3
        #      so every AIV's earlier stores precede it, wait on MTE2 so the tilegm reads follow it)
        tla.pipe_barrier(tla.pipes.ALL)
        tla.cross_core_set_flag(gbar, tla.pipes.MTE3)
        tla.cross_core_wait_flag(gbar, tla.pipes.MTE2)
        tws = meta[o_tws]                   # window start of the single tile: tilegm row r <-> global row tws + r
        tws64 = tws.to(tla.Int64)
        # names (re)assigned inside the loops (DSL rule: initialise before a dynamic loop)
        used = tla.as_numeric(0)
        lo = tla.as_numeric(0)
        st64 = tla.Int64(0)
        tbl64 = tla.Int64(0)
        smod = tla.as_numeric(0)
        ob = tla.as_numeric(0)
        wa = tla.as_numeric(0)
        we = tla.as_numeric(0)
        g_tot = tla.as_numeric(0)
        hist_any = tla.as_numeric(0)
        wrp = tla.as_numeric(0)             # a cache write reading ubt is in flight
        nbo = tla.as_numeric(0)             # output rows buffered in ubo
        bt_orow = tla.as_numeric(0)         # output row of ubo row 0
        f0 = tla.as_numeric(0)
        ra = tla.as_numeric(0)
        rb = tla.as_numeric(0)
        nh = tla.as_numeric(0)
        ntok = tla.as_numeric(0)
        plain = tla.as_numeric(0)
        oa = tla.as_numeric(0)
        oe = tla.as_numeric(0)
        wr = tla.as_numeric(0)
        slot0 = tla.as_numeric(0)
        s0 = tla.as_numeric(0)
        n = tla.as_numeric(0)
        n1 = tla.as_numeric(0)
        te0 = tla.as_numeric(0)
        ta = tla.as_numeric(0)
        tn = tla.as_numeric(0)
        for j in tla.range(aid, B, NA):
            b = meta[o_sord + j]
            pos = (j - aid) // NA               # R33-04: position of this segment in the AIV's list (0 = its first segment)
            pre = 0                             # ... < PS: its first group's chunked history ran before the barrier (slot pos)
            sel = tla.as_numeric(0)             # running-state slot of this segment (later positions: slot 0, used sequentially)
            if pos < PS:
                pre = 1
                sel = pos
            used = meta[B + b]
            if used > 0:
                lo = meta[b]
                tbl64 = tbl[b].to(tla.Int64)
                st64 = meta[2 * B + b].to(tla.Int64)
                smod = (st64 % R64).to(tla.Int32)
                ob = meta[4 * B + b]
                n = used                             # cache rows of the segment: its last min(used, cs) rows
                if n > cs:
                    n = cs
                wa = lo + used - n
                we = lo + used
                g_tot = (smod + used) // R
                hist_any = 0
                nbo = 0
                # ---- complete groups of the segment (group 0 may be history-extended)
                for g in tla.range(0, g_tot):
                    f0 = lo + g * R - smod           # first row (precedes lo for a history-extended first group)
                    ra = f0
                    if ra < lo:
                        ra = lo
                    rb = f0 + R                      # <= lo + used (complete group)
                    nh = lo - f0                     # history rows
                    if nh < 0:
                        nh = 0
                    ntok = rb - ra
                    plain = 0
                    if nh <= HIST:
                        plain = 1
                    if nh > 0:
                        hist_any = 1
                    if tla.const_expr(PDBM != 0):      # R29: plain-path input double buffer (history + token rows fit one ubt half)
                        pdb = tla.as_numeric(0)          #   (PDBM == 0: no group qualifies, the R28 code below is traced unchanged)
                        if (plain == 1) and (ntok + nh <= 64):
                            pdb = 1
                        slot0 = tla.as_numeric(0)        # R29: first history slot of a double-buffered group
                        if (pdb == 1) and (nh > 0):
                            slot0 = ((st64 - nh.to(tla.Int64)) % cs64).to(tla.Int32)
                    for nt in tla.range_constexpr(NT):
                        ubs_nt = tla.make_tensor(ubs6_ptr + (nt + NT * sel) * STW, _lay(STW))   # R27/R28: running state of this N tile in the segment's slot
                        oa = ra                              # overlap of the group's rows with the cache write range
                        if oa < wa:
                            oa = wa
                        oe = rb
                        if oe > we:
                            oe = we
                        wr = 0
                        if oe > oa:
                            wr = 1
                        if tla.const_expr(PDBM == 0):   # R29: R > 64 -- no group is double-buffered: the R28 code, unchanged
                            if wrp == 1:
                                tla.wait_flag(f_m32_t)        # MTE2: the previous cache write has read ubt
                                wrp = 0
                            if nh > 0:
                                if nh <= HIST:
                                    tla.wait_flag(f_v2m_h)    # VECTOR: ubh free
                                    slot0 = ((st64 - nh.to(tla.Int64)) % cs64).to(tla.Int32)
                                    _hist_rows(ubh_ptr, state, tbl64 * cs64, slot0, nh, cs, nt)
                                    tla.set_flag(f_m2v_h)
                                else:
                                    if (pre == 0) or (g != 0):    # R27/R28/R33-04: the g == 0 history of the AIV's first PS segments ran before the barrier
                                        _long_hist(ubh_ptr, ubt_ptr, state, tbl64 * cs64, cs, st64, nh, cs64, nt, ubx, ubs_nt,
                                                   HIST, f_v2m_t, f_v2m_h, f_v2m_h2, f_m2v_h, f_m2v_h2, 1)
                            if (nh <= HIST) or ((g == 0) and (pre == 1)):   # R27/R28/R33-04: also the groups whose chunked history ran before the barrier (consume the token the prologue left)
                                tla.wait_flag(f_v2m_t)        # VECTOR: ubt free
                            src = tla.make_tensor(tilegm.ptr + tla.Int64(nt) * TB64 + (ra - tws).to(tla.Int64) * BN64v,
                                                  _lay2(ntok, BN, BN))
                            tla.copy(tla.make_tensor(ubt_ptr, _lay2(ntok, BN, BN)), src)
                            tla.set_flag(f_m2v_t)
                            if wr == 1:
                                tla.set_flag(f_m23_t)        # MTE2 -> MTE3: ubt holds the rows to be written
                            tla.wait_flag(f_m2v_t)            # VECTOR
                            if (nh > 0) and (nh <= HIST):
                                tla.wait_flag(f_m2v_h)        # VECTOR
                            if plain == 1:
                                for cb in tla.range_constexpr(2):
                                    _local_state(ubt_flat, ubh_flat, nh, 0, ntok, cb, ubx, 1)
                            else:
                                for cbf in tla.range_constexpr(2):
                                    _local_state(ubt_flat, ubh_flat, 0, 0, ntok, cbf, ubx, 0)
                                for cbm2 in tla.range_constexpr(2):
                                    _merge_state(ubx, ubs_nt, cbm2)
                            tla.set_flag(f_v2m_t)            # VECTOR -> MTE2: ubt may be reloaded
                            if (nh > 0) and (nh <= HIST):
                                tla.set_flag(f_v2m_h)        # VECTOR -> MTE2: ubh may be reloaded (plain path only: the
                                                             # chunked loop released ubh after its last _hist_state read)
                        else:
                            if wrp == 1:
                                tla.wait_flag(f_m32_t)        # MTE2: the previous cache write has read ubt (either half)
                                wrp = 0
                            tofs = tla.as_numeric(0)         # R29: word offset of this N tile's input half in ubt (0 = single buffer)
                            if tla.const_expr(nt % 2 == 0):  # R29 (trace-time): this N tile's half / the other half (half 0 = the base
                                f_v2m_c = f_v2m_t            #   pair every ubt rows [0, 64) user shares).  Explicit if/else naming each
                                f_m2v_c = f_m2v_t            #   flag once: v2 (7f33e08f) typed ``else f_v2m_t`` in the 4th ternary, so
                                f_v2m_o = f_v2m_t1           #   set f_m2v_o at nt = 1 set the V->MTE2 flag and the vector's wait f_m2v_c
                                f_m2v_o = f_m2v_t1           #   at nt = 2 never fired (aicore timeout 507014); compile_probe.py checks
                                                             #   the lowered event ids offline before any device run
                            else:
                                f_v2m_c = f_v2m_t1
                                f_m2v_c = f_m2v_t1
                                f_v2m_o = f_v2m_t
                                f_m2v_o = f_m2v_t
                            ld = tla.as_numeric(1)           # R29: this N tile's history + token tile are loaded in this iteration
                            if pdb == 1:
                                tofs = (nt % 2) * 64 * BN
                                ld = 0                          # (N tiles >= 1 were loaded by the previous iteration's prefetch)
                            if nt == 0:                        # trace-time: N tile 0 is always loaded here
                                ld = 1
                            if ld == 1:
                                if pdb == 1:
                                    tla.wait_flag(f_v2m_c)        # MTE2: this half free (pre-armed, or released by its previous user: N tile
                                                                 #   nt - 2, or for half 0 the tail rows / a non-double-buffered group)
                                    if nh > 0:
                                        _hist_rows(ubt_ptr + tofs + ntok * BN, state, tbl64 * cs64, slot0, nh, cs, nt)
                                else:
                                    if nh > 0:
                                        if nh <= HIST:
                                            tla.wait_flag(f_v2m_h)    # VECTOR: ubh free
                                            slot0 = ((st64 - nh.to(tla.Int64)) % cs64).to(tla.Int32)
                                            _hist_rows(ubh_ptr, state, tbl64 * cs64, slot0, nh, cs, nt)
                                            tla.set_flag(f_m2v_h)
                                        else:
                                            if (pre == 0) or (g != 0):    # R27/R28/R33-04: the g == 0 history of the AIV's first PS segments ran before the barrier
                                                _long_hist(ubh_ptr, ubt_ptr, state, tbl64 * cs64, cs, st64, nh, cs64, nt, ubx, ubs_nt,
                                                           HIST, f_v2m_t, f_v2m_h, f_v2m_h2, f_m2v_h, f_m2v_h2, 1)
                                    if (nh <= HIST) or ((g == 0) and (pre == 1)):   # R27/R28/R33-04: also the groups whose chunked history ran before the barrier (consume the token the prologue left)
                                        tla.wait_flag(f_v2m_t)        # VECTOR: ubt free
                                src = tla.make_tensor(tilegm.ptr + tla.Int64(nt) * TB64 + (ra - tws).to(tla.Int64) * BN64v,
                                                      _lay2(ntok, BN, BN))
                                tla.copy(tla.make_tensor(ubt_ptr + tofs, _lay2(ntok, BN, BN)), src)
                                if pdb == 1:
                                    tla.set_flag(f_m2v_c)          # MTE2 -> VECTOR
                                else:
                                    tla.set_flag(f_m2v_t)
                                if wr == 1:
                                    tla.set_flag(f_m23_t)        # MTE2 -> MTE3: ubt holds the rows to be written
                            if nt + 1 < NT:
                                if pdb == 1:                  # R29: prefetch N tile nt + 1 (history + token rows) into the other half,
                                    tla.wait_flag(f_v2m_o)        # MTE2: the other half free (pre-armed, or released by N tile nt - 1)
                                    if nh > 0:
                                        _hist_rows(ubt_ptr + (1 - nt % 2) * 64 * BN + ntok * BN, state, tbl64 * cs64, slot0, nh, cs, nt + 1)
                                    tla.copy(tla.make_tensor(ubt_ptr + (1 - nt % 2) * 64 * BN, _lay2(ntok, BN, BN)),
                                             tla.make_tensor(tilegm.ptr + tla.Int64(nt + 1) * TB64 + (ra - tws).to(tla.Int64) * BN64v,
                                                             _lay2(ntok, BN, BN)))
                                    tla.set_flag(f_m2v_o)        # MTE2 -> VECTOR: overlaps the vector passes of N tile nt
                                    if wr == 1:
                                        tla.set_flag(f_m23_t)        # MTE2 -> MTE3: N tile nt + 1's rows are in its half
                            if pdb == 1:
                                tla.wait_flag(f_m2v_c)          # VECTOR
                            else:
                                tla.wait_flag(f_m2v_t)            # VECTOR
                                if (nh > 0) and (nh <= HIST):
                                    tla.wait_flag(f_m2v_h)        # VECTOR
                            ubt_cur = tla.make_tensor(ubt_ptr + tofs, _lay(64 * BN))                   # R29: token rows of this half
                            ubh_cur = tla.make_tensor(ubt_ptr + tofs + ntok * BN, _lay(HIST * BN))      # R29: its history rows (double-buffered groups)
                            if plain == 1:
                                if pdb == 1:
                                    for cb in tla.range_constexpr(2):
                                        _local_state(ubt_cur, ubh_cur, nh, 0, ntok, cb, ubx, 1)
                                else:
                                    for cb in tla.range_constexpr(2):
                                        _local_state(ubt_flat, ubh_flat, nh, 0, ntok, cb, ubx, 1)
                            else:
                                for cbf in tla.range_constexpr(2):
                                    _local_state(ubt_flat, ubh_flat, 0, 0, ntok, cbf, ubx, 0)
                                for cbm2 in tla.range_constexpr(2):
                                    _merge_state(ubx, ubs_nt, cbm2)
                            if pdb == 1:
                                tla.set_flag(f_v2m_c)          # VECTOR -> MTE2: this half may be reloaded
                            else:
                                tla.set_flag(f_v2m_t)            # VECTOR -> MTE2: ubt may be reloaded
                                if (nh > 0) and (nh <= HIST):
                                    tla.set_flag(f_v2m_h)        # VECTOR -> MTE2: ubh may be reloaded (plain path only: the
                                                                 # chunked loop released ubh after its last _hist_state read)
                        for cb4 in tla.range_constexpr(2):
                            _finalize(ubx, cb4, ubp_flat, nt * 2 + cb4, 1 - plain)
                        if wr == 1:
                            # cache rows of this N tile (disjoint columns from the other N tiles) after the
                            # history read of this N tile (f_m23_t: MTE2 pipe order) and the SIMD reads (f_v23_t)
                            tla.set_flag(f_v23_t)        # VECTOR -> MTE3
                            tla.wait_flag(f_v23_t)       # MTE3
                            tla.wait_flag(f_m23_t)       # MTE3
                            s0 = ((st64 + (oa - lo).to(tla.Int64)) % cs64).to(tla.Int32)
                            n = oe - oa
                            n1 = n
                            if s0 + n > cs:
                                n1 = cs - s0
                            if tla.const_expr(PDBM == 0):
                                _cache_run(ubt_ptr, state, tla.Int64((oa - ra) * BN), tbl64 * cs64 + s0.to(tla.Int64), n1, nt)
                                if n1 < n:
                                    _cache_run(ubt_ptr, state, tla.Int64((oa - ra + n1) * BN), tbl64 * cs64, n - n1, nt)
                            else:                           # R29: the rows of a double-buffered group lie in its own half
                                _cache_run(ubt_ptr + tofs, state, tla.Int64((oa - ra) * BN), tbl64 * cs64 + s0.to(tla.Int64), n1, nt)
                                if n1 < n:
                                    _cache_run(ubt_ptr + tofs, state, tla.Int64((oa - ra + n1) * BN), tbl64 * cs64, n - n1, nt)
                            tla.set_flag(f_m32_t)        # MTE3 -> MTE2
                            wrp = 1
                    # pooled row (ubp chunks nt * 2 + cb == the half-parallel path's pchg row) -> RMSNorm -> ubo
                    if gam_done == 0:
                        tla.wait_flag(f_m2v_g)
                        gam_done = 1
                    if nbo == 0:
                        tla.wait_flag(f_m3v_o)          # VECTOR: ubo free
                        bt_orow = ob + (g + 1) * R - smod - 1     # V4.1: the group's last token row
                    _norm_row_at(ubp_flat, 0, ubg, ubo, nbo, eps)
                    nbo = nbo + 1
                    if nbo == 8:
                        tla.set_flag(f_v3_o)            # VECTOR
                        tla.wait_flag(f_v3_o)           # MTE3
                        tla.copy(tla.make_tensor(out.ptr + bt_orow.to(tla.Int64) * HEAD64, _lay2(8, HEAD, R * HEAD)),
                                 tla.make_tensor(ubo.ptr, _lay2(8, HEAD, HEAD)))
                        tla.set_flag(f_m3v_o)
                        nbo = 0
                if nbo > 0:
                    tla.set_flag(f_v3_o)
                    tla.wait_flag(f_v3_o)               # MTE3
                    tla.copy(tla.make_tensor(out.ptr + bt_orow.to(tla.Int64) * HEAD64, _lay2(nbo, HEAD, R * HEAD)),
                             tla.make_tensor(ubo.ptr, _lay2(nbo, HEAD, HEAD)))
                    tla.set_flag(f_m3v_o)
                    nbo = 0
                # ---- cache rows not covered by a complete group (the segment's tail rows)
                te0 = lo + g_tot * R - smod             # end of the last complete group (<= lo when g_tot == 0)
                ta = te0
                if ta < wa:
                    ta = wa
                tn = we - ta
                if tn > 0:
                    for nt2 in tla.range_constexpr(NT):
                        if wrp == 1:
                            tla.wait_flag(f_m32_t)      # MTE2
                            wrp = 0
                        tla.wait_flag(f_v2m_t)          # VECTOR: ubt free
                        if hist_any == 1:
                            tla.set_flag(f_m23_h)       # MTE2 -> MTE3 (once per N tile): after every history read
                        tla.copy(tla.make_tensor(ubt_ptr, _lay2(tn, BN, BN)),
                                 tla.make_tensor(tilegm.ptr + tla.Int64(nt2) * TB64 + (ta - tws).to(tla.Int64) * BN64v,
                                                 _lay2(tn, BN, BN)))
                        tla.set_flag(f_m23_t)
                        tla.wait_flag(f_m23_t)           # MTE3: the rows are loaded
                        if hist_any == 1:
                            tla.wait_flag(f_m23_h)       # MTE3: the history reads have completed
                        s0 = ((st64 + (ta - lo).to(tla.Int64)) % cs64).to(tla.Int32)
                        n = tn
                        n1 = n
                        if s0 + n > cs:
                            n1 = cs - s0
                        _cache_run(ubt_ptr, state, tla.Int64(0), tbl64 * cs64 + s0.to(tla.Int64), n1, nt2)
                        if n1 < n:
                            _cache_run(ubt_ptr, state, tla.Int64(n1 * BN), tbl64 * cs64, n - n1, nt2)
                        tla.set_flag(f_m32_t)            # MTE3 -> MTE2
                        wrp = 1
                        tla.set_flag(f_v2m_t)            # VECTOR -> MTE2 (the SIMD never reads these rows)
        # V4.1: the non-completed rows of this AIV's share of the output are written 0 (after every norm store)
        _zero_pass(out, ubo, meta, B, out_rows, aid, NA, R, R64, f_v3_o, f_m3v_o)
        tla.pipe_barrier(tla.pipes.ALL)


# host
# ---------------------------------------------------------------------------
def _key_bytes(v):
    """Little-endian int32 bytes of a host control list (metadata-cache key).  struct.pack is ~5x cheaper than the
    numpy round trip (np.asarray(..., int32).tobytes(): ~3 us per ~100-element list on this host, i.e. 6-9 us of
    the customer cases' ~12-15 us non-launch host time per call; R12, evidence/rounds/r12_hostcost.log)."""
    if v is None:
        return None
    return struct.pack(f"<{len(v)}i", *v)


_KEYSNAP = {}    # id(list) -> (owner, snapshot list, int32 key bytes); at most 64 entries (R22)


def _snap(v):
    """(snapshot list or None, int32 key bytes or None) of a host control list.  R22: for a plain list the snapshot is
    reused while the caller passes the same object and it still compares equal to the snapshot (list == is a C-level
    elementwise compare: ~0.2 us for 100 ints, vs ~1 us for the copy + struct.pack it replaces); a mutated, new or
    non-list object (ndarray / tensor) is normalised and packed as before.  The cache holds a strong reference to the
    owner, so its id stays valid while it is cached."""
    if v is None:
        return None, None
    if type(v) is list:
        ent = _KEYSNAP.get(id(v))
        if ent is not None and ent[0] is v and v == ent[1]:
            return ent[1], ent[2]
        lst = list(v)
        b = _key_bytes(lst)
        if len(_KEYSNAP) >= 64:
            _KEYSNAP.pop(next(iter(_KEYSNAP)))
        _KEYSNAP[id(v)] = (v, lst, b)
        return lst, b
    lst = _ints(v)
    return lst, _key_bytes(lst)


def _table_dev(state_block_table, B, device_index):
    """(device int32 table tensor or None, host list or None).  The block table is read by the kernel from GM, so
    a device tensor is never copied to the host (a synchronous D2H per call cost ~70 us on the customer-profile
    cases): an int32 device tensor is bound in place, an int64 one is cast on the device once per tensor
    identity; a host list / ndarray / CPU tensor is returned as a list and uploaded once per metadata key."""
    t = state_block_table
    if isinstance(t, torch.Tensor) and t.is_npu:
        if not t.is_contiguous():
            t = t.contiguous()
        if t.dtype == torch.int32:
            return t, None
        key = (t.data_ptr(), t._version, t.get_device())   # R22: device index, not str(device)
        c = _TBL32.get(key)
        if c is None or c.shape[0] < B:
            c = _TBL32[key] = t[:B].to(torch.int32)
        return c, None
    if t is None:
        return None, None
    return None, _snap(t)          # R22: (snapshot list, key bytes)


def _tile_table(T, base, seg_len, used, start, ratio, NB, clamp=True, bm=BM, ns=1, kg=1, unshift=False):
    """M tiles + N-tile-level work items.  Tile t covers the rows [ts, te) = [256 t, min(256 t + 256, T)); only
    the very last tile is short and its GEMM window is shifted back to [T - 256, T).  Work items (t, nt) = one
    N tile of one M tile are ordered like the CATLASS example's swizzle (groups of 3 M rows x 4 N columns,
    row-major inside a group -> item index 4 t + nt) and dealt round-robin to the blocks: the four N tiles of an
    M tile are four consecutive items, i.e. four different blocks compute them concurrently and share the A tile
    through L2 (the blocks running one N column share the B tile) -- the locality the block-contiguous M-tile
    schedule lost (tools/experiment_matmul_schedule.py).  The four blocks of a tile each RMSNorm the pooled rows
    i % 4 == nt of both halves (after polling the other three N tiles' pchg flags); the block computing
    (t, 0) also finalises the tile's cross-tile straddle row after the barrier.
    The plan is bound by the device's cube core count: the four N tiles of an M tile must sit on four
    distinct blocks, so NB is never below 4.  Returns per tile: tws, ts, te, the per-block
    work lists (ioff / it / int) and the first nominally-overlapping segment index per (tile, half).

    R40 K split (kg > 1, the core-starved fused path only): every N tile of every M tile becomes kg work items
    (t, nt, k slice), item index (4 t + nt) kg + kg_i, one per block (the caller passes NB = 4 MT kg); the
    slice index is returned as ``ikg`` and the pooled-row owners (kg_i == 0) get the vector-side work lists
    ``vioff / vit / vint`` (empty for the helper blocks)."""
    MT = (T + bm - 1) // bm
    if clamp:
        NB = max(4, min(NB, 4 * MT))
    else:
        NB = max(4, NB)
    ts = (np.arange(MT, dtype=np.int64) * bm).astype(np.int32)
    te = np.minimum(ts.astype(np.int64) + bm, T).astype(np.int32)
    tws = np.where(ts.astype(np.int64) + bm <= T, ts, T - bm).astype(np.int32)
    if unshift:
        # R41-B R5: the single short tile keeps its window at row 0 (the cube loads only x's valid rows; the
        # tile's pad rows are never consumed) instead of the staged, shifted window [T - bm, T)
        tws = ts.copy()
    if kg > 1:
        idx = np.arange(4 * MT * kg)              # item index = (4 t + nt) kg + k slice
        blk = idx % NB                            # one item per block
        order = np.lexsort((idx, blk))
        it = (idx[order] // (4 * kg)).astype(np.int32)
        int_ = ((idx[order] // kg) % 4).astype(np.int32)
        ikg = (idx[order] % kg).astype(np.int32)
        ioff = np.searchsorted(blk[order], np.arange(NB + 1)).astype(np.int32)
        own = ikg == 0                            # vector side: the kg == 0 block of every N tile owns the tile
        vblk = blk[order][own]
        vioff = np.searchsorted(vblk, np.arange(NB + 1)).astype(np.int32)
        vit, vint = it[own], int_[own]
    else:
        idx = np.arange(4 * MT * ns)                  # item index = ns (4 t + nt) + ins (swizzle order, see above;
                                                       # ins = N sub-tile of the segment-parallel N split, 0 when ns == 1)
        blk = idx % NB                                # round-robin deal
        order = np.lexsort((idx, blk))                # block-major, item order inside a block
        it = (idx[order] // (4 * ns)).astype(np.int32)
        int_ = ((idx[order] % (4 * ns)) // ns).astype(np.int32)
        ins = (idx[order] % ns).astype(np.int32)
        ioff = np.searchsorted(blk[order], np.arange(NB + 1)).astype(np.int32)
    ends = np.asarray(base, dtype=np.int64) + np.asarray(seg_len, dtype=np.int64)
    rs = ts.astype(np.int64)[:, None] + np.array([0, HPR])[None, :]   # effective half starts
    first = np.searchsorted(ends, rs.reshape(-1), side="right").astype(np.int32)
    tab = {"MT": MT, "NB": NB, "tws": tws, "ts": ts, "te": te, "ioff": ioff, "it": it, "int": int_,
           "first": first}
    if kg > 1:
        tab.update({"ikg": ikg, "vioff": vioff, "vit": vit, "vint": vint})
    else:
        tab["ins"] = ins
    return tab


def _sp_sord(base, used, start, ratio, NB, hist):
    """Segment-parallel deal (R33-07): sp_kernel's AIV ``aid`` (of 2 NB) pools the segments at the positions
    aid, aid + 2 NB, ... of this list.  Longest-processing-time-first: the segments are taken in descending
    cost -- an AIV-time proxy, the rows the AIV passes over: per complete group (on 4 N tiles) the history (one
    pass per chunk of ``hist`` rows) plus the tokens and a per-group latency term of 8 row-equivalents, plus
    the segment's cache rows -- and each goes to the least loaded AIV that still has a free position (its next
    position is the slot the kernel reads).  Every position is filled exactly once and the per-segment
    computation does not depend on the AIV or on the order inside an AIV, so the results do not depend on the
    deal."""
    import heapq
    base = np.asarray(base, dtype=np.int64)
    used = np.asarray(used, dtype=np.int64)
    smod = np.asarray(start, dtype=np.int64) % ratio
    Bn = len(base)
    g_tot = (smod + used) // ratio                       # complete groups per segment
    nh0 = smod * (g_tot > 0)                             # history rows of group 0 (the only group with history)
    rows = used + 8 * g_tot + np.where(nh0 <= hist, nh0, ((nh0 + hist - 1) // hist) * hist)
    cost = 4 * rows + used                               # 4 N tiles; the cache rows are written once per segment
    order = np.lexsort((base, -cost))                    # descending cost, segment index as the tie-break
    NA = 2 * NB
    load = [0] * NA
    slot = [0] * NA                                      # next free slot per AIV
    sord = np.empty(Bn, dtype=np.int32)
    heap = [(0, aid) for aid in range(NA)]
    for b in order:
        while slot[heap[0][1]] * NA + heap[0][1] >= Bn:
            heapq.heappop(heap)                          # this AIV has no free position any more
        _, aid = heapq.heappop(heap)
        sord[slot[aid] * NA + aid] = b
        load[aid] += int(cost[b])
        slot[aid] += 1
        if slot[aid] * NA + aid < Bn:
            heapq.heappush(heap, (load[aid], aid))
    return sord


def _owned_bound(ts, te, tws, base, lens, used, start, ratio):
    """Max over (M tile, AIV half) of the number of complete groups whose last row lies in the half's effective
    range [rs, re) -- an upper bound of the pooled rows one AIV finalises for one N tile (every group is
    finalised by the half holding its last row).  ``_buckets`` bounds this for a single segment per half; many
    one-token segments with a residual group each (decode-like one-token inputs) reach one row per token, i.e.
    up to HPR rows per half.  Segments are sorted by base."""
    R = ratio
    lo = np.asarray(base, dtype=np.int64)
    u = np.asarray(used, dtype=np.int64)
    smod = np.asarray(start, dtype=np.int64) % R
    g_tot = (smod + u) // R                     # complete groups per segment
    pend = lo + np.asarray(lens, dtype=np.int64)   # physical end of each segment (sorted)
    best = 0
    for t in range(len(ts)):
        off = min(max(int(ts[t]) - int(tws[t]), 0), HPR)
        hb = int(tws[t]) + off                  # effective row of ubt row 0 for k = 0 (the kernel's row0 rule)
        for k in range(2):
            rs = int(ts[t]) + k * HPR
            re = min(int(tws[t]) + k * HPR + HPR if k == 1 else hb + HPR, int(te[t]))
            if re <= rs:
                continue
            b0 = int(np.searchsorted(pend, rs, side="right"))    # first segment with physical end > rs
            b1 = int(np.searchsorted(lo, re, side="left"))       # segments with base < re
            if b1 <= b0:
                continue
            # group n (1-based) has its last row at lo + n R - smod - 1: rs <= last <= re - 1
            n_lo = -((-(rs - lo[b0:b1] + smod[b0:b1] + 1)) // R)
            n_hi = (re - lo[b0:b1] + smod[b0:b1]) // R
            cnt = np.clip(np.minimum(g_tot[b0:b1], n_hi) - n_lo + 1, 0, None)
            best = max(best, int(cnt.sum()))
    return best


def _copool_spans_fit(T, base, used, start, ratio, groups, MT, kg):
    """R41 co-pooling guard: an AIV loads the union of its cache-row range and the token rows of its groups
    into ubt (HPR = 128 rows); the per-AIV union span is computed here with the kernel's arithmetic
    (_copool_work) and co-pooling is used only when every span fits."""
    A = 2 * kg * MT
    a = np.arange(A, dtype=np.int64)
    G = int(np.sum(groups))
    ja = G * a // A
    jb = G * (a + 1) // A
    rlo = T * a // A
    rhi = T * (a + 1) // A
    j = 0
    for b in range(len(groups)):
        gb = int(groups[b])
        if gb > 0:
            lo = int(base[b])
            smod = int(start[b]) % ratio
            g0 = np.maximum(ja - j, 0)
            g1 = np.minimum(jb - j, gb)
            f_lo = np.maximum(lo + g0 * ratio - smod, lo)
            f_hi = np.minimum(lo + (g1 - 1) * ratio - smod + ratio, lo + int(used[b]))
            sel = g1 > g0
            rlo = np.where(sel, np.minimum(rlo, f_lo), rlo)
            rhi = np.where(sel, np.maximum(rhi, f_hi), rhi)
        j += gb
    return bool(np.all(rhi - rlo <= HPR))


def _host_plan(T, B, seg_row_base, seg_len, used_lens, start_list, ratio, slots, NB_req, allow_sp=False):
    """Metadata-derived launch plan (cached by _plan): tile table, output geometry, UB buckets, the
    pchg row count per half and the int32 ``meta`` vector the kernel reads (see fused_kernel for the layout).
    Output (V4.1, token-aligned, packed TH only): ``[T, HEAD]``; ``meta[4B + b]`` (obase) is the output row
    base of segment b, which is its input row base ``cu_seqlens[b]``."""
    base = np.asarray(seg_row_base, dtype=np.int32)
    used = np.asarray(used_lens, dtype=np.int32)
    start = np.asarray(start_list, dtype=np.int32)
    lens = np.asarray(seg_len, dtype=np.int32)
    groups = [(s + u) // ratio - s // ratio for s, u in zip(start_list, used_lens)]
    out_rows = T
    out_row_offsets = [int(v) for v in seg_row_base]
    shape = (out_rows, HEAD)
    MT = (T + BM - 1) // BM
    # segment-parallel mode (sp_kernel): one M tile and enough segments to feed the 2 NB AIVs (B >= NB_sp).  The
    # half-parallel kernel spreads the four N tiles of the tile over four blocks, so per AIV it handles B / 4
    # segments x 1 N tile; the segment-parallel kernel handles B / (2 NB) segments x 4 N tiles -- fewer N-tile units
    # iff NB > 8, but every unit of the half-parallel path costs a residual-flag round trip per segment plus a pchg
    # publish / poll per pooled row (the four N tiles of a row live on four blocks), so with B >> NB the
    # segment-parallel kernel also wins for NB <= 8 (R8: the small-core customer cases, T = 96, B = 96).
    NB_sp = max(4, min(NB_req, B))
    sp = bool(allow_sp and MT == 1 and B >= NB_sp)
    # SP cube M-tile height (see sp_kernel): the window [T - bmx, T) covers T with at most 31 pad rows
    bmx = min(BM, max(64, ((T + 31) // 32) * 32)) if sp else BM
    # N split of the segment-parallel cube segment (R14): with NB >= 8 every 256-wide N tile is cut into ns column
    # sub-tiles dealt round-robin over the blocks (per-block traffic A + BN / ns columns of W instead of A + BN)
    ns = (4 if NB_sp >= 16 else 2) if (sp and NB_sp >= 8) else 1
    # R40 K split: the fused path leaves 4 MT ns of the NB_req cube cores busy (B < NB_sp: one M tile is four
    # N-tile items), so its N tiles are cut into kg K slices dealt one per block -- kg = floor(NB_req / (4 MT ns)),
    # never rounded up (kg = 1 is the unchanged path).  The cube M tile then keeps only the rows the tile carries
    # (ceil32(T), at least 64: the partial [kg, T, 1024] of the task's bandwidth budget) for a single M tile.
    kg = 1
    if (not sp) and 4 * MT * ns < NB_req:
        kg = NB_req // (4 * MT * ns)
    # R41: the blocks of a K-split plan co-pool the launch (all 2 NB AIVs share the vector phase)
    copool = kg > 1 and _copool_spans_fit(T, base, used, start, ratio, groups, MT, kg)
    if kg > 1:
        if MT == 1:
            bmx = min(BM, max(64, ((T + 31) // 32) * 32))
        else:
            # R41-B R4b: balanced tile height for the multi-tile decode range -- every tile carries the same rows
            # (the short last tile is no longer padded to 256 rows), MT = ceil(T / h) tiles
            bmx = min(BM, ((T + MT - 1) // MT + 31) // 32 * 32)
            MT = (T + bmx - 1) // bmx
            kg = NB_req // (4 * MT * ns)       # re-derived from the balanced tile count
        tab = _tile_table(T, base, lens, used, start_list, ratio, 4 * MT * kg, clamp=False, bm=bmx, ns=1, kg=kg,
                         unshift=(copool and MT == 1 and T < bmx))
    else:
        tab = _tile_table(T, base, lens, used, start_list, ratio, NB_sp if sp else NB_req, clamp=not sp, bm=bmx, ns=ns)
    MT, NB = tab["MT"], tab["NB"]
    prow, hist = _buckets(ratio)
    prowg = max(prow, _owned_bound(tab["ts"], tab["te"], tab["tws"], base, lens, used, start, ratio))
    if copool:
        # R41: every pooled row of the tile keeps its own pchg row (the norm pass reads whole rows), and an
        # AIV's share of groups must fit one ubp chunk
        g_all = int(sum(groups))
        if (g_all + 2 * kg - 1) // (2 * kg) > prow:
            copool = False
        prowg = max(prowg, g_all)
    need_res = ((start % ratio) != 0) & (used >= ratio - start % ratio)
    meta = np.concatenate([base, used, start,
                           np.asarray(groups, dtype=np.int32), np.asarray(out_row_offsets, dtype=np.int32),
                           lens, need_res.astype(np.int32), tab["first"],
                           tab["tws"], tab["ts"], tab["te"], tab["ioff"], tab["it"], tab["int"]]
                          + ([tab["ins"], _sp_sord(base, used, start, ratio, NB, hist).astype(np.int32)] if sp else [])   # R33-07: LPT deal
                          + ([tab["ikg"], tab["vioff"], tab["vit"], tab["vint"]] if kg > 1 else []))   # R40: K-slice index, vector work lists
    return (MT, NB, prow, hist, prowg, meta, out_rows, shape, tab, sp, bmx, ns, kg, copool)


def _workspace(device_index, NB, MT, B, prowg, sp_only=False, kg=1, bmx=BM):
    ws = _WS_FUSED.get(device_index)
    if ws is None:
        ws = _WS_FUSED[device_index] = {}

    def grow(name, n, dtype, zero=False):
        cur = ws.get(name)
        if cur is None or cur[0] < n:
            buf = (torch.zeros if zero else torch.empty)(n, dtype=dtype, device=device_index)
            ws[name] = (n, buf)
            return buf
        return cur[1]
    # R40: the K split keeps one partial [bmx, BN] tile per (M tile, N tile, K slice): slot (t NT + nt) kg + kg_i;
    # kg == 1: the four shifted-tile slots nt.
    # Behind them (bf16 words of the same allocation) the [BM, HIDDEN] x staging scratch of the K-split kernel
    # (fused staging, no stage_x_kernel launch): zero rows [0, BM - T) written once here, x rows per launch.
    tilegm = grow("tilegm", (NT * kg * MT if kg > 1 else RING) * bmx * BN + (BM * HIDDEN // 2 if kg > 1 else 0),
                  torch.float32)
    if kg > 1 and ws.get("ks_zeroed") is not tilegm:
        tilegm[(NT * kg * MT) * bmx * BN:].zero_()      # the scratch's zero rows [0, BM - T): once per allocation
        ws["ks_zeroed"] = tilegm
    if sp_only:      # the segment-parallel kernel uses the tile slots only (R13)
        return tilegm, None, None, None, None
    flags = grow("flags", B * NT * FW, torch.int32, zero=True)
    pflg = grow("pflg", MT * NT * 2 * FW, torch.int32, zero=True)
    stg = grow("stg", (NB * 8 + MT * SLB) * STW, torch.float32)
    pchg = grow("pchg", MT * 2 * prowg * HEAD, torch.float32)     # pooled rows per (tile, half) = prowg
    return tilegm, flags, pflg, stg, pchg


# ===========================================================================
# host launch plan
# ===========================================================================
def _plan(x, state_cache, cmp_ratio, state_block_table, cu_seqlens, seqused,
          start_pos):
    """Metadata-derived launch plan, cached per metadata key.

    Everything computed here depends on shapes, segment lengths, start
    positions, the block table, the ratio, the cache geometry and the device's
    cube core count -- nothing on tensor data -- so repeated calls with the same
    metadata reuse the plan (and the int32 metadata upload it owns).
    """
    if _capturing():
        # Control values cannot be read back inside a capture: reuse the plan
        # prepare() built outside it for exactly these buffers.
        prepared = _PREPARED.get(_graph_key(x, state_cache, cmp_ratio, state_block_table,
                                             cu_seqlens, seqused, start_pos))
        if prepared is None:
            raise RuntimeError(
                "mega_compressor: graph capture requires prepare(...) with the same tensors "
                "and control values before the capture")
        return prepared
    if len(x.shape) != 2:
        raise ValueError("x requires [T, 5120]: the BSH layout is not supported")
    ratio = int(cmp_ratio)
    device_index = _device_index(x)
    cu_list, cu_key = _snap(cu_seqlens)
    if cu_list is None:
        raise ValueError("cu_seqlens is required for the packed [T, 5120] input")
    used_src, used_key = _snap(seqused)
    start_src, start_key = _snap(start_pos)
    B = len(cu_list) - 1
    T = int(x.shape[0])
    table_dev, table_ent = _table_dev(state_block_table, B, device_index)
    slots = int(state_cache.shape[1])
    cube_cores, _vec_cores = _core_nums(device_index)
    NB_req = cube_cores      # scheduling always uses the current device cube cores
    # The key holds the raw control lists (None = the implicit default) and
    # (T, B), which fix the segment geometry.
    key_meta = (device_index, T, B, ratio, slots,
                int(x.shape[-1]), int(state_cache.shape[0]),
                cu_key, used_key, start_key,
                b"D" if table_dev is not None else       # device table: read by the kernel
                (table_ent[1] if table_ent is not None else None))
    ent = _META_CACHE.get(key_meta)
    if ent is None:
        with _PLAN_LOCK:
            ent = _META_CACHE.get(key_meta)
            if ent is None:
                ent = _build_plan(key_meta, cu_list, used_src, start_src,
                                  T, B, ratio, slots, NB_req)
    return {"ent": ent, "key_meta": key_meta, "device_index": device_index,
            "table_dev": table_dev, "table_ent": table_ent, "T": T, "B": B,
            "slots": slots, "ratio": ratio}


def _build_plan(key_meta, cu_list, used_src, start_src, T, B,
                ratio, slots, NB_req):
    """Compute and cache the plan of one metadata key (see ``_plan``)."""
    seg_row_base = [cu_list[i] for i in range(B)]
    seg_len = [cu_list[i + 1] - cu_list[i] for i in range(B)]
    used_lens = used_src if used_src is not None else list(seg_len)
    start_list = start_src if start_src is not None else [0] * B
    (MT, NB, prow, hist, prowg, meta, out_rows, shape, tab,
     sp, bmx, ns, kg, copool) = _host_plan(
        T, B, seg_row_base, seg_len, used_lens, start_list, ratio, slots,
        NB_req, allow_sp=True)
    ent = [MT, NB, prow, hist, prowg, meta, out_rows, shape, tab,
           None, None, sp, bmx, ns, kg, copool]       # 9/10: meta_dev / table_dev upload slots
    _META_CACHE[key_meta] = ent
    while len(_META_CACHE) > 64:
        _META_CACHE.pop(next(iter(_META_CACHE)))
    return ent


def _weight_nz(w, name):
    """``True`` if ``w`` is a FRACTAL_NZ weight (torch_npu ACL_FORMAT_FRACTAL_NZ, ``NZ_FORMAT``): the logical 2-D
    [HEAD, HIDDEN] tensor, or its 4-D physical view ``NZ_SHAPE`` = (k1, h1, h0, k0) = [320, 32, 16, 16] with k0
    fastest -- the bytes the kernel reads as GM zN (``_w_nz_tile``).  ``False`` for the ND [HEAD, HIDDEN] row-major
    weight (format 0 / 2), whatever its shape as before the NZ support (the public schema pins the shape).  Shape and
    format tag only (host metadata, O(1), no device op).  Any other tensor is rejected: a 2-D NZ tensor of another
    matrix, or a 4-D [320, 32, 16, 16] tensor without the NZ tag, which is a row-major (h, k) buffer whose bytes are
    not (k1, h1, h0, k0)."""
    fmt = int(torch.ops.npu.get_npu_format(w))     # the raw dispatcher op (an int): 0.75 us vs 0.84 us of the enum wrapper
    shape = tuple(w.shape)
    if len(shape) == 2:
        if fmt == NZ_FORMAT:
            if shape == (HEAD, HIDDEN):
                return True
        elif fmt in (0, 2):
            return False
    elif len(shape) == 4 and shape == NZ_SHAPE and fmt == NZ_FORMAT:
        return True
    raise ValueError("%s: dim %d, shape %s, npu format %d is not a weight layout; a weight is the ND [512, 5120] "
                     "row-major tensor, or the same [512, 5120] tensor as FRACTAL_NZ (or its physical [320, 32, 16, 16] "
                     "view)" % (name, len(shape), shape, fmt))


_WEIGHT_FORMS = {(False, 2): "ND [512, 5120]", (True, 2): "FRACTAL_NZ [512, 5120]", (True, 4): "FRACTAL_NZ [320, 32, 16, 16]"}


def _weights_nz(w_kv, w_gate):
    """``W_NZ`` of a launch: both weights in one layout and one form (both ND, both the 2-D FRACTAL_NZ tensor, or
    both the 4-D physical view) -- mixed weights are rejected, like the public schema's capability cases do."""
    kv_nz, g_nz = _weight_nz(w_kv, "w_kv"), _weight_nz(w_gate, "w_gate")
    if kv_nz != g_nz or w_kv.dim() != w_gate.dim():
        raise ValueError("w_kv and w_gate must share one layout and form, got %s and %s: both the ND [512, 5120] "
                         "row-major tensors, both the [512, 5120] FRACTAL_NZ tensors, or both FRACTAL_NZ as the "
                         "physical [320, 32, 16, 16] view"
                         % (_WEIGHT_FORMS.get((kv_nz, w_kv.dim()), "?"), _WEIGHT_FORMS.get((g_nz, w_gate.dim()), "?")))
    return kv_nz


def _desc(x, w_kv, w_gate, state_cache, norm_weight_cmpkv, out, plan, eps=None):
    """Bind one launch: workspace, metadata/table uploads, tensor arguments and
    the exact pointers and int32 scalars the steady-state launcher patches.
    ``eps`` (V4.1): the RMSNorm eps, a runtime scalar of the kernel (``None`` keeps ``NORM_EPS``); it is
    not part of the metadata key or the compile key, so no eps value recompiles or specialises anything.
    The weight layout (ND or FRACTAL_NZ, auto-detected; ``w_nz`` of the result) is part of the compile key."""
    ent = plan["ent"]
    device_index = plan["device_index"]
    T, B = plan["T"], plan["B"]
    slots, ratio = plan["slots"], plan["ratio"]
    MT, NB, prow, hist, prowg, meta, out_rows, shape, tab = ent[:9]
    sp, bmx, ns = ent[11], ent[12], ent[13]
    eps_v = NORM_EPS if eps is None else float(eps)
    assert eps_v >= 0.0, "eps must be non-negative"
    # the kernel takes eps as a Float32 scalar; the launcher patches its 4-byte slot like the int32 scalars
    # (same bytes as the f32 the CATLASS packer writes for tla.Float32(eps_v))
    eps_bits = struct.unpack("<i", struct.pack("<f", eps_v))[0]
    kg = ent[14] if len(ent) > 14 else 1
    copool = ent[15] if len(ent) > 15 else False
    bx = bmx if kg > 1 else BM                 # R40: cube M-tile rows (trimmed only on the K-split path)
    kstaged = kg > 1 and T < bmx and not copool   # R40 staging (R41-B R5: a co-pooling single tile reads x directly)
    assert T >= 1, "empty input is handled by the caller"
    assert tuple(int(v) for v in out.shape) == tuple(shape), (
        "output shape %s differs from the launch plan %s"
        % (tuple(int(v) for v in out.shape), tuple(shape)))
    # The weights are read in place by the kernel through the data pointer (no repacked copy).
    # ND ([HEAD, HIDDEN] row-major): a non-contiguous weight is made contiguous.
    # FRACTAL_NZ (auto-detected by the format tag / shape, ``_weights_nz``; the 2-D tensor or its 4-D physical view):
    # the kernel reads it as GM zN.  It never goes through ``contiguous()``: the device has no internal-format
    # copy (it raises) and a copy would only undo the layout -- so it must already be dense.  w_nz is part of the
    # compile key (below), so the two layouts never share a binary or a launcher.
    w_nz = _weights_nz(w_kv, w_gate)
    if w_nz:
        if not (w_kv.is_contiguous() and w_gate.is_contiguous()):
            raise ValueError("FRACTAL_NZ w_kv / w_gate must be dense (contiguous): they are read in place, never copied")
    else:
        if not w_kv.is_contiguous():
            w_kv = w_kv.contiguous()
        if not w_gate.is_contiguous():
            w_gate = w_gate.contiguous()
    if not x.is_contiguous():
        x = x.contiguous()
    x_ptr = x.data_ptr()
    xr_ptr = None
    if T < bx and not kstaged:
        # One short M tile: its GEMM window [T - 256, T) lives in a scratch.
        # Segment-parallel mode copies x in inside the kernel (no second launch);
        # otherwise stage_x_kernel does it.  (R40: the K-split kernel stages x itself as well.)
        if sp and bmx > T:
            buf = _STAGE_WS.get(device_index)
            if buf is None:
                buf = _STAGE_WS[device_index] = torch.zeros(
                    (BM, HIDDEN), dtype=torch.bfloat16, device=device_index)
            x_ptr = buf.data_ptr() + (bmx - T) * HIDDEN * 2
            xr_ptr = x.data_ptr()
        elif not sp:
            x_ptr = _stage_small(x, T, device_index)
    if not state_cache.is_contiguous():
        # The cache is updated in place through its [blocks * slots, 1024] view: a
        # non-contiguous cache would be reshaped into a copy (update lost) or indexed
        # as if contiguous (writes into rows the caller does not own).
        raise ValueError("state_cache must be contiguous")
    gamma = _gamma_f32(norm_weight_cmpkv, device_index)
    meta_dev = ent[9]         # uploaded once per metadata key (it never changes for it)
    if meta_dev is None:
        meta_dev = ent[9] = _meta_upload(meta, x.device)
    table_dev = plan["table_dev"]
    if table_dev is None:     # host-list table of this key: uploaded once, like meta
        table_dev = ent[10]
        if table_dev is None:
            table_ent = plan["table_ent"]
            table_dev = ent[10] = torch.tensor(
                table_ent[0] if table_ent is not None else list(range(B)),
                dtype=torch.int32, device=x.device)
    tilegm, flags, pflg, stg, pchg = _workspace(device_index, NB, MT, B, prowg, sp, kg, bmx)
    _WS_FUSED[device_index]["tiles"] = tab
    if sp:
        seq = 0       # the segment-parallel kernel takes no sequence tag (mode 0/2 flags)
    elif _capturing():
        # A replay repeats the captured payload, so the sequence tag cannot advance.
        # Zero the GM flag slots inside the graph instead: every replay then starts
        # from the same state as a fresh eager launch with seq == 1.
        flags.zero_()
        pflg.zero_()
        seq = 1
    else:
        seq = _SEQ.get(device_index, 1)
        if seq > (1 << 30):
            flags.zero_()
            pflg.zero_()
            seq = 1
        _SEQ[device_index] = seq + 1
    staged = T < BM and (not sp or bmx > T)
    if sp:
        pdbm = 1 if ratio <= 32 else (2 if ratio <= 64 else 0)   # R29 plain-path double buffer
        ps = 4 if NB <= 8 else 2            # R33-04 prologue slots (12 / 6 segments per AIV)
        key = ("sp", NB, hist, staged, bmx, device_index, pdbm, 34, ps, w_nz)
        ptrs = (x_ptr, w_kv.data_ptr(), w_gate.data_ptr(), state_cache.data_ptr(),
                out.data_ptr(), tilegm.data_ptr(), table_dev.data_ptr(),
                meta_dev.data_ptr(), gamma.data_ptr(),
                xr_ptr if staged else x_ptr)
        scalars = (T, B, slots, out_rows, ratio, eps_bits)
        kernel_fn = sp_kernel
        consts = (NB, hist, staged, bmx, ns, pdbm, ps, w_nz)
    elif kg > 1:
        key = ("fused", NB, prow, hist, device_index, 5, kg, bmx, kstaged, copool, w_nz)   # R40 K split / R41 co-pool
        ptrs = (x_ptr, w_kv.data_ptr(), w_gate.data_ptr(), state_cache.data_ptr(),
                out.data_ptr(), tilegm.data_ptr(), flags.data_ptr(),
                pflg.data_ptr(), stg.data_ptr(), pchg.data_ptr(),
                meta_dev.data_ptr(), table_dev.data_ptr(), gamma.data_ptr())
        scalars = (T, MT, B, slots, out_rows, ratio, seq, prowg, eps_bits)
        kernel_fn = fused_kernel
        consts = (NB, prow, hist, kg, bmx, kstaged, copool, w_nz)
    else:
        key = ("fused", NB, prow, hist, device_index, 5, w_nz)   # 5: debug switches removed
        ptrs = (x_ptr, w_kv.data_ptr(), w_gate.data_ptr(), state_cache.data_ptr(),
                out.data_ptr(), tilegm.data_ptr(), flags.data_ptr(),
                pflg.data_ptr(), stg.data_ptr(), pchg.data_ptr(),
                meta_dev.data_ptr(), table_dev.data_ptr(), gamma.data_ptr())
        scalars = (T, MT, B, slots, out_rows, ratio, seq, prowg, eps_bits)
        kernel_fn = fused_kernel
        consts = (NB, prow, hist, 1, BM, False, False, w_nz)   # full arity: the defaults (KG=1, BMX, STAGED, COPOOL) spelled out so w_nz lands on W_NZ
    # The kernel reads every tensor argument through .ptr only (all GM layouts are
    # built in-kernel from the int32 scalars), so they are bound with fixed static
    # layouts: the ABI is then bare pointers (144 B payload) instead of dynamic
    # memref descriptors (1232 B), which is what keeps the acl launch in its fast path.
    x_t = _bind_ptr(x_ptr, torch.bfloat16, (BM, HIDDEN), (HIDDEN, 1), False, device_index)
    w_kv_t = _bind_ptr(w_kv.data_ptr(), torch.bfloat16, (HEAD, HIDDEN), (HIDDEN, 1), False, device_index)
    w_gate_t = _bind_ptr(w_gate.data_ptr(), torch.bfloat16, (HEAD, HIDDEN), (HIDDEN, 1), False, device_index)
    state_t = _bind_ptr(state_cache.data_ptr(), torch.float32, (1, ROW), (ROW, 1), False, device_index)
    out_t = _bind_ptr(out.data_ptr(), torch.bfloat16, (1, HEAD), (HEAD, 1), False, device_index)
    tilegm_t = _bind_ptr(tilegm.data_ptr(), torch.float32, (RING * BM, BN), (BN, 1), False, device_index)
    meta_t = _bind_ptr(meta_dev.data_ptr(), torch.int32, (1,), (1,), False, device_index)
    tbl_t = _bind_ptr(table_dev.data_ptr(), torch.int32, (1,), (1,), False, device_index)
    gamma_t = _bind_ptr(gamma.data_ptr(), torch.float32, (HEAD,), (1,), False, device_index)
    if sp:
        xr_t = _bind_ptr(xr_ptr if staged else x_ptr, torch.bfloat16, (T * HIDDEN,), (1,), False, device_index)
        args = (x_t, w_kv_t, w_gate_t, state_t, out_t, tilegm_t, tbl_t, meta_t,
                gamma_t, xr_t,
                tla.Int32(T), tla.Int32(B), tla.Int32(slots),
                tla.Int32(out_rows), tla.Int32(ratio), tla.Float32(eps_v))
    else:
        flags_t = _bind_ptr(flags.data_ptr(), torch.int32, (1,), (1,), False, device_index)
        pflg_t = _bind_ptr(pflg.data_ptr(), torch.int32, (1,), (1,), False, device_index)
        stg_t = _bind_ptr(stg.data_ptr(), torch.float32, (1,), (1,), False, device_index)
        pchg_t = _bind_ptr(pchg.data_ptr(), torch.float32, (1, HEAD), (HEAD, 1), False, device_index)
        args = (x_t, w_kv_t, w_gate_t, state_t, out_t, tilegm_t, flags_t, pflg_t,
                stg_t, pchg_t, meta_t, tbl_t, gamma_t,
                tla.Int32(T), tla.Int32(MT), tla.Int32(B), tla.Int32(slots), tla.Int32(out_rows),
                tla.Int32(ratio), tla.Int32(seq), tla.Int32(prowg), tla.Float32(eps_v))
    return {"kernel": kernel_fn, "consts": consts, "args": args, "ptrs": ptrs,
            "scalars": scalars, "NB": NB, "key": key, "w_nz": w_nz,
            "lkey": (key, plan["key_meta"]), "device_index": device_index}


def _launch(desc):
    """Compile once per plan key and launch on the calling stream.

    Steady state (same compiled key and same metadata key) patches the cached
    payload instead of rebuilding it: the payload layout is a property of the
    compiled function and every non-pointer field of it is a property of the
    metadata key, so only the tensor pointers and the int32 scalars change per
    call (~10 us of host time saved per call).  The first launch of every
    launcher is verified byte-equal to CATLASS's own payload, and any mismatch
    permanently falls back to the standard ``fn(*args, block_num=NB)`` path.
    """
    args, ptrs, scalars = desc["args"], desc["ptrs"], desc["scalars"]
    NB, key, lkey = desc["NB"], desc["key"], desc["lkey"]
    if _FAST_LAUNCH:
        launcher = _LAUNCHERS.get(lkey)
        if launcher is not None and launcher.ok and launcher.checked and not _FAST_LAUNCH_CHECK:
            launcher.launch(None, ptrs, scalars, NB)
            return
    fn = _compile(key, desc["kernel"], args + desc["consts"])
    if _FAST_LAUNCH:
        launcher = _LAUNCHERS.get(lkey)
        if launcher is None:
            launcher = _LAUNCHERS[lkey] = _Launcher(fn, args, desc["device_index"])
            if not launcher.ok:
                _LAUNCHERS.pop(lkey, None)
            else:
                _trim_launchers()
        if launcher.ok:
            launcher.launch(args, ptrs, scalars, NB)
            return
    fn(*args, block_num=NB)


def prepare(x, w_kv, w_gate, state_cache, norm_weight_cmpkv, cmp_ratio,
            state_block_table=None, cu_seqlens=None, seqused=None, start_pos=None,
            eps=None):
    """Build the plan and warm every cache a captured launch reads.

    Run once per graph, outside capture, with the exact buffers and control
    values the captured call will use (later changes to the control values need
    a new prepare + capture). The capture itself then only looks the plan up by
    buffer identity and issues the launches: no D2H, no allocation and no event
    synchronization run inside the capture. The captured call must pass a fixed
    output buffer (``out=``).
    """
    if _capturing():
        raise RuntimeError("mega_compressor.prepare must run outside graph capture")
    with torch.npu.device(x.device):
        plan = _plan(x, state_cache, cmp_ratio, state_block_table, cu_seqlens, seqused, start_pos)
        out = torch.empty(tuple(plan["ent"][7]), dtype=torch.bfloat16, device=x.device)
        # A private cache copy: preparing a plan must not mutate the caller's cache.
        warm_cache = torch.empty_like(state_cache)
        _launch(_desc(x, w_kv, w_gate, warm_cache, norm_weight_cmpkv, out, plan, eps=eps))
        torch.npu.synchronize()
        _PREPARED[_graph_key(x, state_cache, cmp_ratio, state_block_table,
                             cu_seqlens, seqused, start_pos)] = plan
        while len(_PREPARED) > _PREPARED_MAX:
            _PREPARED.pop(next(iter(_PREPARED)))
        return plan
