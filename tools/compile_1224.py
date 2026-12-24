"""Compile and link both core schedules with Bisheng, without initializing any NPU."""

import argparse
import importlib.util
import os
import pathlib
import subprocess
import sys
import tempfile

P = pathlib.Path
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--site", type=P, help="Directory containing the installed deep_gemm package")
parser.add_argument("--output", type=P, help="New directory for compiler artifacts")
args = parser.parse_args()
if args.site is None:
    spec = importlib.util.find_spec("deep_gemm")
    if spec is None or not spec.origin:
        parser.error("Install deep_gemm or pass --site")
    include = P(spec.origin).parent / "include"
else:
    include = (args.site / "deep_gemm/include").resolve()
if not include.is_dir():
    parser.error(f"Missing headers at {include}")
if args.output:
    src = args.output
    src.mkdir(parents=True, exist_ok=False)
else:
    src = P(tempfile.mkdtemp(prefix="dg-1224-"))
print("Compiler output", src, flush=True)
home = P(os.environ["ASCEND_HOME_PATH"])


def comp(name, macro, header, target):
    code = f"{macro}\n#include <deep_gemm/{header}.hpp>\nstatic void __instantiate() {{ auto p = reinterpret_cast<void*>(&deep_gemm::{target}); }}\n"
    path = src / (name + ".asc")
    path.write_text(code)
    flags = [
        "bisheng",
        "-O2",
        "--npu-arch=dav-3510",
        "--cce-aicore-only",
        "-mllvm",
        "-enable-hiipu-vf-loop-unroll",
        "-mllvm",
        "-cce-aicore-dcpreload-args=false",
        "--cce-disable-vf-stack-reserved-ubuf",
        "-std=c++20",
        "-I" + str(include),
        "-I" + str(home / "aarch64-linux/asc/include/adv_api"),
    ]
    obj = path.with_suffix(".o")
    with path.with_suffix(".log").open("w") as log:
        rc = subprocess.call([*flags, str(path), "-o", str(obj)], stdout=log, stderr=log)
        if not rc:
            rc = subprocess.call(
                [
                    "ld.lld",
                    "-m",
                    "aicorelinux",
                    "-Ttext",
                    "0",
                    "--no-mmap-output-file",
                    str(obj),
                    "-o",
                    str(path.with_suffix(".bin")),
                ],
                stdout=log,
                stderr=log,
            )
    print("FAIL" if rc else "PASS", name, flush=True)
    return int(bool(rc))


errors = 0
for cores in (28, 32):
    for bm, single in ((16, True), (144, True), (256, False)):
        for n in (32768, 36864):
            errors += comp(
                f"q_{cores}_{bm}_{n}",
                f"#define DG_V41F_QKV_CORES {cores}",
                "experimental/v41f_qkv_lora",
                f"experimental::v41f_qkv_lora_kernel<{n}, {bm}, {str(single).lower()}>",
            )
        errors += comp(
            f"w_{cores}_{bm}",
            "",
            "experimental/v41f_wv_o_proj",
            f"experimental::v41f_wv_o_proj_kernel<{bm}, {str(single and cores == 32).lower()}, {cores}>",
        )
    for tag, params in [
        ("bf16", "20480,1024,1,false,true,false,8,true,32,false,false"),
        ("both", "20480,1024,1,true,true,true,8,true,32,true,false"),
        ("chunk", "20480,1280,8,false,true,false,16,false,32,false,false"),
    ]:
        errors += comp(
            f"mhc_{cores}_{tag}",
            f"#define DG_MHC_CORES {cores}",
            "mega_mhc",
            f"mega_mhc::mega_mhc_kernel<{params}>",
        )
print("compiled", 24 - errors, "of 24", flush=True)
sys.exit(int(errors != 0))
