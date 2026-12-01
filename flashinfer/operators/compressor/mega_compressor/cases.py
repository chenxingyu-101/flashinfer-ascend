"""Independent CPU reference and cases for MegaCompressor.

The oracle is a direct transcription of the Triton reference math
(``references/triton_compressor.py``): BF16 projections accumulated in FP32,
a softmax over the ``cmp_ratio`` rows of every complete group, BF16 rounding of
the pooled row, RMSNorm with ``norm_w`` (eps ``1e-20`` unless the caller passes
``eps``) and the in-place ring update of ``state_cache``.  The output is
token-aligned (V4.1): ``[T, 512]`` packed / ``[B, S, 512]`` BSH, every complete
group at its last token's row, all other rows 0.  It runs on the CPU and never
imports the kernel.
"""

from .operator import HEAD, HIDDEN, ROW

RMSNORM_EPS = 1e-20
CACHE_TOLERANCE = (2e-5, 1e-5)


def initial_cache(torch, blocks, slots):
    """Deterministic non-zero cache: residual rows read from it are reproducible."""
    values = (torch.arange(blocks * slots * ROW, dtype=torch.float32) % 1024 - 512) * 1e-3
    return values.reshape(blocks, slots, ROW)


def _segments(x, cu_seqlens, batch):
    """(bases, lengths, packed) with the same layout rule as the reference."""
    if cu_seqlens is not None:
        cu = [int(v) for v in cu_seqlens]
        return cu[:batch], [cu[i + 1] - cu[i] for i in range(batch)], True
    if len(x.shape) == 2:
        return [i for i in range(batch)], [int(x.shape[0])] * batch, True
    return ([i * int(x.shape[1]) for i in range(batch)],
            [int(x.shape[1])] * batch, False)


def _project(torch, rows, wkv, wgate):
    """[n, 5120] BF16 -> ([n, 512] kv, [n, 512] score) FP32, exactly as the kernels do."""
    xs = rows.to(torch.float32)
    return (xs @ wkv.to(torch.float32).transpose(0, 1),
            xs @ wgate.to(torch.float32).transpose(0, 1))


def golden(torch, x, wkv, wgate, state_cache, cmp_ratio, norm_w,
           state_block_table=None, cu_seqlens=None, seqused=None, start_pos=None, eps=None):
    """Return ``(cmp_kv, cache_after)``; ``cache_after`` is a CPU FP32 copy.
    ``cmp_kv`` is token-aligned (V4.1): ``[T, 512]`` packed / ``[B, S, 512]`` BSH, the g-th complete group
    of segment b at row ``lo + (g + 1) ratio - start[b] % ratio - 1`` and 0 elsewhere."""
    ratio = int(cmp_ratio)
    cu = None if cu_seqlens is None else [int(v) for v in cu_seqlens]
    batch = len(cu) - 1 if cu is not None else int(x.shape[0])
    eps = RMSNORM_EPS if eps is None else float(eps)
    blocks, slots = int(state_cache.shape[0]), int(state_cache.shape[1])
    cache = state_cache.detach().to("cpu", torch.float32).clone()
    wkv_c, wgate_c = wkv.detach().to("cpu"), wgate.detach().to("cpu")
    norm_c = norm_w.detach().to("cpu", torch.float32)
    bases, lengths, packed = _segments(x.detach().to("cpu"), cu, batch)
    used = ([int(v) for v in seqused] if seqused is not None else list(lengths))
    start = ([int(v) for v in start_pos] if start_pos is not None else [0] * batch)
    table = ([int(v) for v in state_block_table] if state_block_table is not None
             else list(range(batch)))
    host = x.detach().to("cpu")
    out = (torch.zeros(int(host.shape[0]), HEAD, dtype=torch.bfloat16) if packed
           else torch.zeros(batch, int(host.shape[1]), HEAD, dtype=torch.bfloat16))
    for b in range(batch):
        rows = host[bases[b]:bases[b] + used[b]] if packed else host[b][:used[b]]
        kv, score = _project(torch, rows, wkv_c, wgate_c)
        first_group = start[b] // ratio
        residual = start[b] - first_group * ratio
        head = []
        for j in range(residual):
            slot = (first_group * ratio + j) % slots
            head.append(cache[table[b], slot])
        tokens = torch.cat([torch.stack(head) if head else torch.empty(0, ROW),
                            torch.cat([kv, score], dim=1)])
        groups = int(tokens.shape[0]) // ratio
        for g in range(groups):
            group = tokens[g * ratio:(g + 1) * ratio]
            prob = group[:, HEAD:].softmax(dim=0)
            pooled = (group[:, :HEAD] * prob).sum(dim=0).to(torch.bfloat16).float()
            var = pooled.square().mean()
            row = (pooled * torch.rsqrt(var + eps) * norm_c).to(torch.bfloat16)
            # the group's last token row (relative to the segment start), never before it
            position = (g + 1) * ratio - residual - 1
            if packed:
                out[bases[b] + position] = row
            else:
                out[b, position] = row
        for i in range(int(used[b])):
            slot = (start[b] + i) % slots
            cache[table[b], slot, :HEAD] = kv[i]
            cache[table[b], slot, HEAD:] = score[i]
    return out, cache


def sample(torch, torch_npu, *, t=96, ratio=16, batch=1, s=None, blocks=None,
           slots=64, cu=None, used=None, start=None, table=None,
           num_cores=None, eps=None, seed=0):
    """Deterministic inputs, the CPU oracle and the NPU tensors of one case.
    ``eps`` (V4.1) is passed through to the oracle and, when not ``None``, to the operator."""
    rng = torch.Generator().manual_seed(20261129 + seed + int(ratio))
    if s is not None:
        x = torch.randn((batch, s, HIDDEN), generator=rng).to(torch.bfloat16)
        lengths = [int(s)] * batch
        packed = False
    else:
        if cu is not None:
            cu = list(cu)
            lengths = [cu[i + 1] - cu[i] for i in range(len(cu) - 1)]
            batch = len(lengths)
        else:
            step = (int(t) + batch - 1) // batch
            lengths = [min(step, int(t) - i * step) for i in range(batch)]
            lengths = [max(0, v) for v in lengths]
            cu = [0]
            for value in lengths:
                cu.append(cu[-1] + value)
        x = torch.randn((int(t), HIDDEN), generator=rng).to(torch.bfloat16)
        packed = True
    wkv = (torch.randn((HEAD, HIDDEN), generator=rng) * 0.02).to(torch.bfloat16)
    wgate = (torch.randn((HEAD, HIDDEN), generator=rng) * 0.02).to(torch.bfloat16)
    norm_w = (torch.rand((HEAD,), generator=rng) * 0.5 + 0.75).to(torch.bfloat16)
    blocks = int(blocks if blocks is not None else batch)
    cache = initial_cache(torch, blocks, int(slots))
    used_l = list(used) if used is not None else list(lengths)
    start_l = list(start) if start is not None else [0] * batch
    table_l = list(table) if table is not None else list(range(batch))
    cu_t = torch.tensor(cu, dtype=torch.int32) if packed else None
    used_t = torch.tensor(used_l, dtype=torch.int32)
    start_t = torch.tensor(start_l, dtype=torch.int32)
    table_t = torch.tensor(table_l, dtype=torch.int32)
    expected, _ = golden(torch, x, wkv, wgate, cache, ratio, norm_w,
                         state_block_table=table_l, cu_seqlens=cu_t,
                         seqused=used_t, start_pos=start_t, eps=eps)
    args = (x.npu(), wkv.npu(), wgate.npu(), cache.npu(), int(ratio), norm_w.npu())
    options = {
        "state_block_table": table_t.npu(),
        "cu_seqlens": cu_t.npu() if cu_t is not None else None,
        "seqused": used_t.npu(),
        "start_pos": start_t.npu(),
    }
    if num_cores is not None:
        options["num_cores"] = int(num_cores)
    if eps is not None:
        options["eps"] = float(eps)
    # One declared output: the harness expects the bare Tensor, not a 1-tuple
    # (``_outputs`` wraps a single result itself for ``count == 1``), and the
    # oracle stays on the CPU (only the actual output is moved there).
    return args, options, expected


def verify_effect(torch, call, args, options, outputs):
    """Check the in-place cache update the fresh output cannot express."""
    x, wkv, wgate, cache, _ratio, _norm_w = args
    blocks, slots = int(cache.shape[0]), int(cache.shape[1])
    cu = (options.get("cu_seqlens").detach().to("cpu").tolist()
          if options.get("cu_seqlens") is not None else None)
    host = x.detach().to("cpu")
    batch = len(cu) - 1 if cu is not None else int(host.shape[0])
    bases, lengths, _ = _segments(host, cu, batch)
    used = (options["seqused"].detach().to("cpu").tolist()
            if options.get("seqused") is not None else list(lengths))
    start = (options["start_pos"].detach().to("cpu").tolist()
             if options.get("start_pos") is not None else [0] * batch)
    table = (options["state_block_table"].detach().to("cpu").tolist()
             if options.get("state_block_table") is not None else list(range(batch)))
    wkv_c, wgate_c = wkv.detach().to("cpu"), wgate.detach().to("cpu")
    atol, rtol = CACHE_TOLERANCE
    pristine = initial_cache(torch, blocks, slots)
    touched = set()
    for b in range(batch):
        rows = host[bases[b]:bases[b] + used[b]] if len(host.shape) == 2 else host[b][:used[b]]
        kv, score = _project(torch, rows, wkv_c, wgate_c)
        expected = {}
        for i in range(int(used[b])):
            expected[(start[b] + i) % slots] = i
        for slot, i in expected.items():
            touched.add((table[b], slot))
            actual = cache[table[b], slot].detach().to("cpu", torch.float32)
            target = torch.zeros(ROW, dtype=torch.float32)
            target[:HEAD] = kv[i].to(torch.float32)
            target[HEAD:] = score[i].to(torch.float32)
            torch.testing.assert_close(actual, target, atol=atol, rtol=rtol)
    for b in range(batch):
        for slot in range(slots):
            if (table[b], slot) in touched:
                continue
            actual = cache[table[b], slot].detach().to("cpu", torch.float32)
            torch.testing.assert_close(actual, pristine[table[b], slot],
                                       atol=atol, rtol=rtol)


CASE_PARAMETERS = (
    # group-size boundaries of the kernel's ratio ladder (2 / 32 / 33 / 64 / 65 / 128)
    dict(t=96, ratio=2),
    dict(t=64, ratio=32, seed=1),
    dict(t=64, ratio=33, seed=2),
    dict(t=96, ratio=64, seed=3),
    dict(t=96, ratio=65, seed=4),
    dict(t=96, ratio=128, seed=5),
    # partial group, non-zero start position (segment-head residual) and seqused
    dict(t=31, ratio=7, seed=6),
    dict(t=96, ratio=3, batch=3, start=[0, 5, 2], used=[30, 20, 32], seed=7),
    # ring wrap: fewer slots than written rows, permuted block table
    dict(t=96, ratio=16, blocks=8, slots=16, table=[3, 0, 7], batch=3, seed=8),
    # scheduling hint must not change the result
    dict(t=96, ratio=8, num_cores=8, seed=9),
    # BSH layout, with and without a residual group
    dict(batch=4, s=24, ratio=4, seed=10),
    dict(batch=2, s=8, ratio=32, start=[3, 1], seed=11),
    # multi-tile shapes of the fused path
    dict(t=256, ratio=4, batch=2, seed=12),
    dict(t=257, ratio=4, batch=1, seed=13),
    # V4.1 (token-aligned output, runtime eps): the spec examples at R = 2
    dict(t=6, ratio=2, start=[0], seed=14),
    dict(t=6, ratio=2, start=[1], seed=15),
    dict(t=1, ratio=2, start=[0], seed=16),
    dict(batch=1, s=6, ratio=2, start=[0], seed=17),
    dict(batch=1, s=6, ratio=2, start=[1], seed=18),
    # start parity on the fused path (B < 4: K-split / co-pool, single row holes at R = 2).
    # The harness calls every case twice on the same cache and expects the same output, so a
    # case with a residual group (start % ratio != 0) must leave the residual slots
    # (positions start - start % ratio .. start - 1) unwritten by the first call: used + start % ratio <= slots.
    dict(t=96, ratio=2, start=[0], seed=19),
    dict(t=96, ratio=2, start=[1], slots=128, seed=20),
    # start parity on the segment-parallel path (T < 256, B >= 4), odd / even starts mixed
    dict(t=96, ratio=2, batch=6, start=[1, 0, 1, 0, 1, 0], seed=21),
    # seqused < segment length on the segment-parallel path, starts 0..3 at R = 4 (start = R - 1 included)
    dict(t=128, ratio=4, batch=4, cu=[0, 40, 64, 100, 128], used=[30, 40, 20, 28], start=[1, 2, 3, 0], seed=22),
    # ring wrap with start > slots on the segment-parallel path (starts multiple of the ratio: a residual
    # group cannot survive a wrapping first call, so the residual + wrap combination is covered by the
    # differential regression only)
    dict(t=96, ratio=8, batch=4, slots=4, start=[8, 0, 16, 0], seed=23),
    # multi-request, multi-tile fused path: odd starts, seqused < segment length, start = R - 1
    dict(t=384, ratio=4, batch=3, slots=128, start=[1, 0, 3], used=[100, 128, 90], seed=24),
    dict(t=512, ratio=8, slots=512, start=[7], used=[400], seed=25),
    # BSH with both parities on both paths (B = 2 fused, B = 4 segment-parallel)
    dict(batch=2, s=12, ratio=2, start=[1, 0], seed=26),
    dict(batch=4, s=10, ratio=2, start=[1, 0, 1, 0], seed=27),
    # caller eps (runtime scalar) on both paths
    dict(t=96, ratio=4, eps=1e-6, start=[1], slots=128, seed=28),
    dict(t=96, ratio=2, batch=4, eps=1e-6, start=[1, 0, 1, 0], seed=29),
)
# BF16 output: the pooled row is BF16-rounded inside the kernel, so a value that
# sits on a rounding boundary may land one ulp away from the oracle (the project
# harness accepts that as an ambiguous rounding).  rtol 2**-6 is the BF16 policy
# used by the other BF16 operators in this repository.
TOLERANCES = ((1e-4, 2.0 ** -6),)
