"""Check the full wheel's shared expert output on one visible NPU.

Adapted from mega_moe_ep8_shared.py. This checks local MTE arithmetic only.
"""
import tempfile
from datetime import timedelta
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

import deep_gemm

FP8_ONE = 0x38  # E4M3
FP4_ONE = 0x02  # E2M1
UNIT_EXPONENT = 127  # E8M0


def make_weights(buffer, rank):
    """Single-column projections give each expert rank a distinct contribution."""
    local_experts = buffer.num_experts // buffer.group.size()
    hidden, mid = buffer.hidden, buffer.intermediate_hidden

    def projection(rows, cols, *, shared, exponent=0):
        # The first column is 2**exponent, all other entries are zero.
        # E2M1 packs two FP4 values per byte. E8M0 has exponent bias 127.
        batch = () if shared else (local_experts,)
        shape = (*batch, rows, cols if shared else cols // 2)
        data = torch.zeros(shape, dtype=torch.int8, device="npu")
        data[..., 0] = FP8_ONE if shared else FP4_ONE
        if shared:
            data = data.view(torch.float8_e4m3fn)
        scales = torch.full(
            (*batch, rows, cols // 32),
            UNIT_EXPONENT + exponent,
            dtype=torch.uint8,
            device="npu",
        )
        return data, scales.view(torch.int16)

    def weights(shared):
        return buffer.transform_weights(
            projection(2 * mid, hidden, shared=shared),
            projection(hidden, mid, shared=shared, exponent=0 if shared else -rank),
        )

    return weights(False), weights(True)


def fill_inputs(buffer, rows):
    # Cover empty, partial and full routing, keeping nonzero weights on ignored slots.
    slots = torch.arange(buffer.num_topk)
    masks = torch.tensor([0, 1, 3, 63])[:, None]
    assert masks.size(0) == rows
    active = (masks & (1 << slots)) != 0
    ranks = buffer.group.size()
    owners = (masks + slots) % ranks
    ids = slots.expand_as(active).masked_fill(~active, -1)
    route_weights = (1 + slots.float()) / 17
    buffer.x[:rows].view(torch.uint8).fill_(FP8_ONE)
    buffer.x_sf[:rows].view(torch.uint8).fill_(UNIT_EXPONENT)
    buffer.topk_idx[:rows].copy_(ids)
    buffer.topk_weights[:rows].copy_(route_weights.expand_as(ids).contiguous())

    return active, owners, route_weights


def reference(active, owners, route_weights, scale):
    # Both first projections produce 1. Each expert down projection scales by 2**(-rank).
    gate = torch.nn.functional.silu(torch.tensor(1.0))
    down = torch.exp2(-owners.float()).masked_fill(~active, 0)
    shared = gate.to(torch.float8_e4m3fn).float()
    if scale is None:
        weighted = (gate * route_weights).to(torch.float8_e4m3fn).float()
        routed = (down * weighted).sum(dim=1)
    else:
        # Round the routed sum once before scaling, even for scale=1.
        routed = (down * shared * route_weights).sum(dim=1).bfloat16().float() * scale
    return (shared + routed).bfloat16()


def check_local(group):
    group._get_backend(torch.device("npu", 0)).get_hccl_comm_name(0, init_comm=True)
    buffer = deep_gemm.SymmBuffer(
        group,
        hidden=5120,
        intermediate_hidden=2304,
        num_experts=8,
        num_topk=6,
        num_max_tokens_per_rank=4,
        num_shared_experts=1,
    )
    try:
        routed, shared = make_weights(buffer, rank=0)
        rows = 4
        inputs = fill_inputs(buffer, rows)
        y = torch.empty((rows, buffer.hidden), dtype=torch.bfloat16, device="npu")
        run = partial(
            deep_gemm.fp8_fp4_mega_moe,
            y,
            *routed,
            buffer,
            shared_l1_weights=shared[0],
            shared_l2_weights=shared[1],
            activation_clamp=10.0,
            low_latency=False,
        )
        for scale in (None, 0.0, 1.0, 1.5):
            print("START single-rank MTE shared_routed_post_scale", scale, flush=True)
            y.fill_(float("nan"))
            run(shared_routed_post_scale=scale)
            expected = reference(*inputs, scale)
            torch.testing.assert_close(
                y.cpu(), expected[:, None].expand(rows, buffer.hidden), rtol=0, atol=0
            )
            print("PASS single-rank MTE shared_routed_post_scale", scale, flush=True)
    finally:
        buffer.destroy()


def main():
    torch.npu.set_device(0)
    torch.npu.current_stream()
    assert torch.npu.device_count() == 1, "Select one device with ASCEND_RT_VISIBLE_DEVICES"
    assert torch.npu.mem_get_info()[0] > 2 * 1024**3
    print("DEVICE", deep_gemm.get_num_sms(), "wheel", deep_gemm.__version__, deep_gemm.__file__)
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group(
            "hccl", init_method=(Path(tmp) / "store").as_uri(),
            rank=0, world_size=1, timeout=timedelta(seconds=150),
        )
        try:
            check_local(dist.group.WORLD)
        finally:
            dist.destroy_process_group()
    print("DONE single-rank MTE", torch.npu.max_memory_allocated() // 2**20, "MiB peak")


if __name__ == "__main__":
    main()
