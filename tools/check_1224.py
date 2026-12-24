"""Small, single-device correctness checks for the 1224 bundle. No server or profiler."""

import argparse
import gc
import os
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def sparse_prefill():
    import flash_mla

    for rows, heads, topk in [(3, 64, 64), (33, 64, 128), (17, 128, 128)]:
        gen = torch.Generator().manual_seed(20261224 + rows)
        q = torch.randn(rows, heads, 512, generator=gen, dtype=torch.bfloat16)
        kv = torch.randn(256, 1, 512, generator=gen, dtype=torch.bfloat16)
        indices = torch.stack([torch.randperm(256, generator=gen)[:topk] for _ in range(rows)]).int()
        scale = 512**-0.5
        out, mx, lse = flash_mla.flash_mla_sparse_fwd(
            q.npu(), kv.npu(), indices[:, None, :].contiguous().npu(), sm_scale=scale, d_v=512
        )
        torch.npu.synchronize()
        ref_kv = kv[:, 0].float()[indices.long()]
        logits = torch.bmm(q.float(), ref_kv.transpose(1, 2)) * scale
        ref = torch.bmm(logits.softmax(-1), ref_kv)
        actual = out.float().cpu()
        diff = float((actual - ref).square().sum() / (actual.square().sum() + ref.square().sum()))
        assert torch.isfinite(actual).all() and diff < 1e-5, diff
        torch.testing.assert_close(mx.float().cpu(), logits.amax(-1), rtol=2.01 / 65536, atol=1e-6)
        torch.testing.assert_close(
            lse.float().cpu(), torch.logsumexp(logits, -1), rtol=2.01 / 65536, atol=1e-6
        )
        print("PASS prefill", rows, heads, topk, "diff", diff, flush=True)


def flash_decode_and_cast(op):
    import flash_mla
    from flash_mla import fused_norm_rope_attn_rope_cast as fused

    for rows, heads in ((3, 64), (17, 128)):
        generator = torch.Generator().manual_seed(1329 + rows)
        q = torch.randn((rows, heads, 512), generator=generator, dtype=torch.bfloat16)
        x = torch.randn((256, 16, 32), generator=generator)
        exp = torch.ceil(torch.log2(x.abs().amax(-1) / 448))
        sf = torch.exp2(exp).unsqueeze(-1)
        data = (x / sf).to(torch.float8_e4m3fn)
        packed = torch.cat((data.view(torch.uint8).flatten(1), (exp + 127).byte()), dim=-1)
        cache = packed.view(2, 128, 1, 528)
        kv = (data.float() * sf).reshape(256, 1, 512).bfloat16()
        idx = torch.stack([torch.randperm(256, generator=generator)[:128] for _ in range(rows)]).int()
        scale, eps = 512**-0.5, 1e-4
        theta = torch.randn((rows, 32), generator=generator)
        table = torch.cat((theta.cos(), theta.sin()), -1)

        def rope(t, sign, theta=theta):
            y = t.float().clone()
            a, b = t.float()[..., -64::2], t.float()[..., -63::2]
            c, s = theta.cos()[:, None], sign * theta.sin()[:, None]
            y[..., -64::2], y[..., -63::2] = a * c - b * s, b * c + a * s
            return y

        is_fused = op != "decode"
        gathered = kv[:, 0].float()[idx.long()]
        query = rope(q, 1).bfloat16() if is_fused else q
        logits = torch.bmm(query.float(), gathered.transpose(1, 2)) * scale
        if is_fused:
            logits *= torch.rsqrt(q.float().square().mean(-1, keepdim=True) + eps)
        ref = torch.bmm(logits.softmax(-1), gathered)
        if is_fused:
            ref = rope(ref, -1)
            common = (
                True,
                eps,
                torch.arange(rows, dtype=torch.int32).npu(),
                False,
                64,
                table.npu(),
                heads // 8,
                32,
                True,
                True,
                True,
                q.npu(),
            )
            if op == "fused_prefill":
                out, out_sf, mx, lse = fused.prefill(*common, kv.npu(), idx[:, None, :].npu(), scale)
                torch.testing.assert_close(
                    mx.float().cpu(), logits.amax(-1), rtol=4.01 / 65536, atol=1e-5
                )
            else:
                out, out_sf, lse = fused.decode(*common, cache.npu(), idx.npu(), scale)
            unpacked = out_sf.cpu().contiguous().view(torch.uint8).reshape(rows, heads, 16, 1)
            actual = out.cpu().float().reshape(rows, heads, 16, 32) * torch.exp2(unpacked.float() - 127)
            actual = actual.flatten(2)
        else:
            meta, splits = flash_mla.get_mla_metadata()
            out, lse = flash_mla.flash_mla_with_kvcache(
                q[:, None].npu(),
                cache.npu(),
                None,
                None,
                512,
                meta,
                splits,
                softmax_scale=scale,
                indices=idx[:, None].npu(),
            )
            actual = out.cpu().float().reshape_as(ref)
        torch.npu.synchronize()
        diff = float((actual - ref).square().sum() / (actual.square().sum() + ref.square().sum()))
        assert torch.isfinite(actual).all() and diff < (1e-3 if is_fused else 5e-6), diff
        torch.testing.assert_close(
            lse.float().cpu().reshape(rows, heads),
            logits.logsumexp(-1),
            rtol=4.01 / 65536 if is_fused else 8.01 / 65536,
            atol=1e-5,
        )
        print("PASS", op, rows, heads, "diff", diff, flush=True)


def gate():
    sys.path.insert(0, str(Path(os.environ["DG_TEST_SRC"]).resolve() / "tests"))
    import test_mega_gate as t

    torch.manual_seed(0)
    for m in (1, 16):
        inputs = t.make_inputs(m, 5120, 384)
        outputs = t.make_outputs(inputs)
        logits = t.run_reference_gemm(inputs)
        t.run_mega_gate(inputs, outputs)
        diff = t.check_correctness(outputs, logits, inputs)
        print("PASS gate", m, "diff", diff, flush=True)


def projections(op, boundary=False):
    import deep_gemm as dg

    sys.path.insert(0, str(Path(os.environ["DG_TEST_SRC"]).resolve() / "tests" / "experimental"))
    import test_v41_flash as t

    check = t.assert_close

    def report(a, b):
        print("diff", tuple(a.shape), t.calc_diff(a, b), flush=True)
        check(a, b)

    t.assert_close = report
    shapes = [(4, 32768), (17, 36864)] if op == "qkv" else [(1, 5120), (17, 5120)]
    if boundary:
        # One 129-token prefill straddles the 128-row scheduling boundary.
        shapes = [(129, 36864 if op == "qkv" else 5120)]
    for m, n in shapes:
        print("START", op, m, n, flush=True)
        if op == "qkv":
            case = t.make_qkv_case(m, n)
            t.init_qkv_case(case)
            dg.experimental.v41f_qkv_lora(**case)
            torch.npu.synchronize()
            t.check_qkv_reference(case)
        else:
            case = t.make_o_proj_case(m)
            t.init_o_proj_case(case)
            dg.experimental.v41f_wv_o_proj(**case)
            torch.npu.synchronize()
            t.check_o_proj_reference(case)
        print("PASS", op, m, n, flush=True)
        del case
        gc.collect()
        torch.npu.empty_cache()


def mhc():
    from check_mhc28 import test_case

    for m, layout, bf16 in ((1, "col", True), (17, "row", False), (17, "col", False)):
        test_case(m, 5120, 2026 + m, layout, bf16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "op", choices=("prefill", "qkv", "wv", "mhc", "decode", "fused_prefill", "fused_decode", "gate")
    )
    parser.add_argument("--boundary", action="store_true", help="Check only a 129-token projection")
    args = parser.parse_args()
    if args.boundary and args.op not in ("qkv", "wv"):
        parser.error("--boundary requires qkv or wv")
    torch.npu.set_device(0)
    torch.npu.current_stream()
    cores = torch.npu.get_device_properties(0).cube_core_num
    free = torch.npu.mem_get_info()[0] // 2**20
    print("device 0", cores, "AIC", free, "MiB free", flush=True)
    assert cores in (28, 32)
    if free < 1536:
        raise RuntimeError("Less than 1.5 GiB free. Skipping the check.")
    if args.op in ("mhc", "qkv", "wv", "gate"):
        import deep_gemm

        assert deep_gemm.get_num_sms() == cores
    if args.op == "prefill":
        sparse_prefill()
    elif args.op in ("decode", "fused_prefill", "fused_decode"):
        flash_decode_and_cast(args.op)
    elif args.op == "gate":
        gate()
    elif args.op == "mhc":
        mhc()
    else:
        projections(args.op, args.boundary)
    torch.npu.synchronize()
    print("DONE", args.op, "peak allocated MiB", torch.npu.max_memory_allocated() // 2**20)
