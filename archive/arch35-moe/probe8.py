"""Compare the SGLang gate entry and direct DeepGEMM calls with the new APIs."""

import inspect
import os
import torch
import torch.distributed as dist
import torch_npu
from deep_gemm.mega import inference
import deep_gemm
from sgl_kernel_npu.operators import moe
from tests.python.operators.moe.deepgemm_mega_moe_worker import projection
from legacy_gate import bf16_mega_gate as sgl_gate


def run():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    group = dist.group.WORLD
    assert group.size() == 8
    cores = deep_gemm.get_num_sms()
    assert cores == 28
    native = inspect.signature(inference.fp8_fp4_mega_moe).parameters
    api = inspect.signature(moe.deepgemm_mega_moe).parameters
    opts = {"shared_routed_post_scale", "num_ai_cores"}
    assert opts.issubset(native) and opts.isdisjoint(api)
    if rank == 0:
        print(
            "EP8 28 AI cores, direct launch names both optional arguments, wrapper uses **kwargs",
            flush=True,
        )
    h, m, e, k = 5120, 2304, 384, 6

    # Deterministic projection fixtures from the MegaMoE PR.
    def pack(shared):
        lead = () if shared else (48,)
        a = projection((*lead, 2 * m, h), shared)
        b = projection((*lead, h, m), shared)
        return moe.transform_weights_for_mega_moe(a, b)

    routed = pack(False)
    shared = pack(True)
    group._get_backend(torch.device("npu", rank)).get_hccl_comm_name(
        rank, init_comm=True
    )
    buf = moe.get_deepgemm_mega_moe_buffer(group, e, 512, k, h, m, num_shared_experts=1)
    try:
        w = torch.zeros((e, h), device="npu", dtype=torch.bfloat16)
        w[:, 0] = torch.linspace(-2, 2, e).bfloat16().npu()
        bias = torch.zeros(e)
        bias[::48] = torch.arange(8).float() + 2
        bias = bias.npu()
        for rows, mode in [(1, "decode"), (288, "mixed"), (17, "fixed")]:
            x = torch.ones((rows, h), dtype=torch.bfloat16, device="npu")
            valid = (torch.arange(rows, device="npu") < rows - 1) if rows > 1 else None
            image = (
                torch.arange(rows, device="npu") % 2 == 1 if mode == "mixed" else None
            )
            fixed = (
                (torch.arange(k, device="npu") * 48).repeat(rows, 1)
                if mode == "fixed"
                else None
            )
            mapping = (
                torch.arange(e, dtype=torch.int32, device="npu").flip(0).view(-1, 1)
                if mode == "fixed"
                else None
            )
            count = (
                torch.ones(e, dtype=torch.int32, device="npu")
                if mapping is not None
                else None
            )
            out = (buf.topk_idx[:rows], buf.topk_weights[:rows])
            for scale_in_topk in (False, True):
                kw = dict(
                    routed_scaling_factor=1.5 if scale_in_topk else 1.0,
                    ep_rank=rank,
                    bias=bias,
                    image_bias=bias.flip(0) if image is not None else None,
                    image_token_mask=image,
                    to_physical_map=mapping,
                    logical_count=count,
                    out=out,
                )
                opts = dict(
                    shared_l1_weights=shared[0],
                    shared_l2_weights=shared[1],
                    activation_clamp=None,
                    low_latency=False,
                    num_ai_cores=cores,
                )
                if not scale_in_topk:
                    opts["shared_routed_post_scale"] = 1.5
                buf.x[:rows].view(torch.uint8).fill_(0x38)
                buf.x_sf[:rows].fill_(0x7F7F)
                weights, ids = sgl_gate(
                    x,
                    w,
                    k,
                    valid_token_mask=valid,
                    hash_topk_ids=None if fixed is None else fixed.clone(),
                    **kw,
                )
                expected_ids, expected_weights = ids.clone(), weights.clone()
                y0 = torch.empty_like(x)
                inference.fp8_fp4_mega_moe(y0, *routed, buf, **opts)
                out[0].fill_(-1)
                out[1].zero_()
                new_ids, new_weights = moe.bf16_mega_gate(
                    x,
                    w,
                    k,
                    mask=valid,
                    fix_routing_mask=None
                    if fixed is None
                    else torch.ones(rows, dtype=torch.bool, device="npu"),
                    unmapped_topk_idx=None if fixed is None else fixed.clone(),
                    **kw,
                )
                assert (
                    new_ids.data_ptr() == out[0].data_ptr()
                    and new_weights.data_ptr() == out[1].data_ptr()
                )
                y1 = torch.empty_like(x)
                moe.deepgemm_mega_moe(y1, *routed, buf, **opts)
                for a, b in (
                    (expected_ids, new_ids),
                    (expected_weights, new_weights),
                    (y0, y1),
                ):
                    torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0)
                assert y0.cpu()[0, 0].item() > 0
                dist.barrier()
                if rank == 0:
                    print(
                        rows,
                        mode,
                        "topk" if scale_in_topk else "combine",
                        "IDs, weights, slot addresses, BF16 outputs exact",
                        flush=True,
                    )
        if rank == 0:
            print("PASS 6 cases across 8 ranks", flush=True)
    finally:
        torch.npu.synchronize()
        buf.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    run()
