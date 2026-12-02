"""MegaCompressor capture/replay acceptance on real Ascend950.

The captured launch reuses the plan and caches built by ``prepare()`` outside the
capture; the replay must reproduce the eager output and cache update bitwise,
including the fused kernel's in-graph flag reset on a second replay.
"""

import os

import pytest

pytestmark = [pytest.mark.real_compile, pytest.mark.requires_soc("Ascend950")]

HIDDEN = 5120
HEAD = 512
ROW = 1024
SLOTS = 64
RATIO = 2


@pytest.fixture(scope="module")
def npu():
    torch = pytest.importorskip("torch")
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires NPU")
    index = int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0"))
    torch.npu.set_device(index)
    if "950" not in torch.npu.get_device_name(index):
        pytest.skip("requires the verified Ascend950 MegaCompressor path")
    return torch.device("npu", index)


def _inputs(torch, npu, t, b):
    assert t % b == 0
    per_segment = t // b
    return dict(
        x=torch.randn((t, HIDDEN), dtype=torch.bfloat16, device=npu),
        w_kv=torch.randn((HEAD, HIDDEN), dtype=torch.bfloat16, device=npu) * 0.02,
        w_gate=torch.randn((HEAD, HIDDEN), dtype=torch.bfloat16, device=npu) * 0.02,
        state_cache=torch.randn((b, SLOTS, ROW), dtype=torch.float32, device=npu),
        norm_weight_cmpkv=torch.rand((HEAD,), dtype=torch.bfloat16, device=npu) + 0.5,
        state_block_table=torch.arange(b, dtype=torch.int32, device=npu),
        cu_seqlens=torch.arange(b + 1, dtype=torch.int32, device=npu) * per_segment,
        seqused=torch.full((b,), per_segment, dtype=torch.int32, device=npu),
        start_pos=torch.zeros((b,), dtype=torch.int32, device=npu),
    )


@pytest.mark.parametrize(("t", "b"), [(64, 8), (256, 1), (512, 1)])
def test_graph_capture_replay_matches_eager(npu, t, b):
    import torch

    from flashinfer.catlass_dsl.compressor.mega_compressor import prepare
    from flashinfer.operators.runtime import public_function
    from flashinfer.runtime import GraphCapability, get_global_registry

    descriptor = get_global_registry().get("catlass_dsl/compressor/mega_compressor/Ascend950")
    assert descriptor.graph_capability == GraphCapability.CAPTURE_SAFE

    args = _inputs(torch, npu, t, b)
    call = public_function("compressor.mega_compressor")
    shape = (t, HEAD)
    cache0 = args["state_cache"].clone()

    def run(cache, out):
        call(args["x"], args["w_kv"], args["w_gate"], cache, RATIO, args["norm_weight_cmpkv"],
             state_block_table=args["state_block_table"], cu_seqlens=args["cu_seqlens"],
             seqused=args["seqused"], start_pos=args["start_pos"], out=out)

    # Eager reference on a private cache copy.
    out_eager = torch.empty(shape, dtype=torch.bfloat16, device=npu)
    cache_eager = cache0.clone()
    run(cache_eager, out_eager)
    torch.npu.synchronize()

    # prepare() warms the plan and every cache on a throwaway cache copy; the
    # capture itself must not execute the kernel, so cache_graph stays at cache0.
    cache_graph = cache0.clone()
    out_graph = torch.empty(shape, dtype=torch.bfloat16, device=npu)
    prepare(args["x"], args["w_kv"], args["w_gate"], cache_graph,
            args["norm_weight_cmpkv"], RATIO,
            state_block_table=args["state_block_table"], cu_seqlens=args["cu_seqlens"],
            seqused=args["seqused"], start_pos=args["start_pos"])
    torch.npu.synchronize()
    assert torch.equal(cache_graph, cache0)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run(cache_graph, out_graph)
    assert torch.equal(cache_graph, cache0)

    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(out_graph, out_eager)
    assert torch.equal(cache_graph, cache_eager)

    # A second replay must be identical: the fused kernel reuses its captured
    # sequence tag, so this asserts the in-graph flag reset.
    out_ref, cache_ref = out_graph.clone(), cache_graph.clone()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(out_graph, out_ref)
    assert torch.equal(cache_graph, cache_ref)
