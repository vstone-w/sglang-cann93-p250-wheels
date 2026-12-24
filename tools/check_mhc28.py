"""Correctness probe for the 28-core MegaMHC build, based on DeepGEMM-Ascend's tests."""

import json
import os
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

# Register the backend before loading the extension.
# isort: split
import deep_gemm as dg

sys.path.insert(0, str(Path(os.environ["DG_TEST_SRC"]).resolve() / "tests"))
import test_mega_mhc as t


def test_case(m, h, seed, layout, bf16_only=False):
    inputs, dup = t.make_inputs(m, h, seed, device="npu")
    ref = t.mhc_reference(**inputs, sf_layout=layout)
    outputs = t.make_outputs(inputs, layout, "bf16" if bf16_only else "both")
    t.run_mega_mhc(inputs, outputs)
    torch.npu.synchronize()
    actual = t.logical_outputs(outputs)
    diffs = t.check_correctness(actual, {k: ref[k] for k in actual}, (m, h, layout))
    expected = {k: v.clone() for k, v in actual.items()}
    for _ in range(3):
        t.run_mega_mhc(inputs, outputs)
        t.assert_bitwise_equal(actual, expected, "repeat")
    for i in dup:
        t.assert_bitwise_equal(
            {k: v[i] for k, v in actual.items()},
            {k: v[0] for k, v in actual.items()},
            "duplicate",
        )
    result = {
        "m": m,
        "h": h,
        "layout": layout,
        "mode": "bf16" if bf16_only else "both",
        "diff": dict(zip(actual, diffs)),
    }
    print("PASS", m, h, layout, result["mode"], "maxdiff", max(diffs), flush=True)
    return result


if __name__ == "__main__":
    torch.npu.set_device(0)
    print("START", dg.__version__, dg.get_num_sms(), dg.MEGA_MHC_NUM_SMS, flush=True)
    assert (
        dg.get_num_sms()
        == dg.MEGA_MHC_NUM_SMS
        == torch.npu.get_device_properties(0).cube_core_num
        == 28
    )
    items = []
    cases = (
        1,
        5,
        16,
        31,
        32,
        64,
        80,
        81,
        96,
        97,
        111,
        112,
        113,
        127,
        128,
        129,
        160,
        191,
        192,
        193,
        223,
        224,
        225,
        449,
        1025,
        1791,
        1792,
        1793,
        3585,
    )
    for i, m in enumerate(cases):
        items.append(test_case(m, 5120, 2026 + i, "col", True))
    for i, m in enumerate((1, 65, 113, 225, 1793)):
        for layout in ("row", "col"):
            items.append(test_case(m, 5120, 4026 + i, layout))
    print("CHECK_GRAPH_API", flush=True)
    t.test_mega_mhc_api_contract()
    print("GRAPH_API_OK", flush=True)
    torch.npu.synchronize()
    print(json.dumps(items, separators=(",", ":")))
    print("UNIT_PASS", len(items), flush=True)
