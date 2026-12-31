"""Check the two launch modes with one eight-rank process group."""

import os

import deep_gemm
import torch
import torch.distributed as dist
import torch_npu
from deep_gemm.mega import inference
from sgl_kernel_npu.operators import moe
from tests.python.operators.moe.deepgemm_mega_moe_worker import projection


def check(group, routed, shared, counts, low_latency):
    rank = group.rank()
    n = counts[rank]
    cfg = dict(
        num_experts=384,
        num_topk=6,
        hidden=5120,
        intermediate_hidden=2304,
        num_max_tokens_per_rank=512 if low_latency is None else 4352,
        num_shared_experts=1,
    )
    buf = moe.get_deepgemm_mega_moe_buffer(group, **cfg)
    try:
        # The draft view borrows existing storage for the same process group.
        view = moe.get_deepgemm_mega_moe_buffer(group, base=buf, **cfg)
        assert view.x.data_ptr() == buf.x.data_ptr()
        ids = (torch.arange(n)[:, None] * 7 + torch.arange(6) + rank * 48) % 384
        weights = (torch.arange(6) + 1) / 32
        if n:
            view.x[:n].view(torch.uint8).fill_(0x38)
            view.x_sf[:n].fill_(0x7F7F)
            view.topk_idx[:n].copy_(ids)
            view.topk_weights[:n].copy_(weights.repeat(n, 1))
        kw = dict(
            shared_l1_weights=shared[0],
            shared_l2_weights=shared[1],
            shared_routed_post_scale=1.5,
            num_ai_cores=28,
            low_latency=low_latency,
        )
        reference = torch.empty((n, 5120), device="npu", dtype=torch.bfloat16)
        actual = torch.empty_like(reference)
        inference.fp8_fp4_mega_moe(reference, *routed, view, **kw)
        moe.deepgemm_mega_moe(actual, *routed, view, **kw)
        torch.testing.assert_close(actual.cpu(), reference.cpu(), rtol=0, atol=0)
        expected = torch.full(
            (n, 5120), 0.75 + 0.75 * (21 / 32) * 1.5, dtype=torch.bfloat16
        )
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        dist.barrier()
        if rank == 0:
            print(
                "EP8",
                counts,
                "low_latency",
                low_latency,
                "exact: direct, wrapper, BF16 reference",
                flush=True,
            )
    finally:
        torch.npu.synchronize()
        buf.destroy()


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    try:
        group = dist.group.WORLD
        assert group.size() == 8 and deep_gemm.get_num_sms() == 28
        group._get_backend(torch.device("npu", rank)).get_hccl_comm_name(
            rank, init_comm=True
        )
        routed = moe.transform_weights_for_mega_moe(
            projection((48, 4608, 5120), False), projection((48, 5120, 2304), False)
        )
        shared = moe.transform_weights_for_mega_moe(
            projection((4608, 5120), True), projection((5120, 2304), True)
        )
        check(group, routed, shared, [1] * 8, None)
        check(group, routed, shared, [4097, 4096, 1025, 1, 0, 33, 257, 2048], False)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
