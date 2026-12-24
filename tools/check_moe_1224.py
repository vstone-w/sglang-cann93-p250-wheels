"""Single-rank MegaMoE mode consistency checks with a local HCCL rendezvous."""

import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

# Register the backend before importing the extension.
# isort: split
import deep_gemm

sys.path.insert(0, str(Path(os.environ["DG_TEST_SRC"]).resolve() / "tests"))
import test_mega_moe as t

torch.npu.set_device(0)
torch.npu.current_stream()
assert torch.npu.device_count() == 1
assert torch.npu.mem_get_info()[0] > 2 * 1024**3
print("device 0", deep_gemm.get_num_sms(), "AIC")
with tempfile.TemporaryDirectory() as tmp:
    dist.init_process_group(
        backend="hccl",
        rank=0,
        world_size=1,
        init_method=(Path(tmp) / "store").as_uri(),
        timeout=timedelta(seconds=90),
    )
    try:
        case = t.MegaMoECase(dist.group.WORLD, 5120, 512, 8, 6, 4, with_baseline=False)
        try:
            case.create_inputs(4)
            t.check_correctness(case, num_runs=1)
            torch.npu.synchronize()
            assert torch.isfinite(case.y).all()
            print(
                "PASS single-rank MegaMoE, 4 tokens, 8 experts, top-6, default / low-latency / regular"
            )
        finally:
            case.destroy()
    finally:
        dist.destroy_process_group()
print("DONE peak allocated MiB", torch.npu.max_memory_allocated() // 2**20)
