# DeepGEMM-Ascend · sgl-kernel-npu #1283

本目录归档 [#1283](https://github.com/sgl-project/sgl-kernel-npu/pull/1283) 的两个完整预览包，版本为 `0.1.6+sgl.a86a44ca72e2.torch2.13.0.full`。它们与[首发文件](https://github.com/AkiYangDev/sgl-kernel-npu/releases/tag/deepgemm-1283-a86a44c-torch2.13.0-full) 的 SHA-256 一致。

**按主机 CPU 架构选包**，在容器内用 `uname -m` 查看。两个包都导入为 `deep_gemm`。两版都支持 MegaMoE 共享专家融合和可选的路由后置加权。需要在 28 核设备上运行 MegaMHC 或 V4.1 融合投影时，请用 [1224 分支](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/1224) 的 AArch64 默认包（[源码 `c9e670f`](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5)）。本目录的 `a86a44c` 支持 28 核单机 EP8 MegaMoE，[MegaMHC 仍要求 32 核](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/a86a44ca72e266bc5b4ad2605da2b48f22d038b8/csrc/jit_kernels/mega_mhc.hpp#L69-L71)。

| Linux 主机 | 下载 | 已验证 |
| --- | --- | --- |
| aarch64 | [ARM64 wheel](./sgl_deepgemm_ascend-0.1.6%2Bsgl.a86a44ca72e2.torch2.13.0.full-cp312-cp312-linux_aarch64.whl) | 原生编译、安装和导入 |
| x86_64 | [x86_64 wheel](./sgl_deepgemm_ascend-0.1.6%2Bsgl.a86a44ca72e2.torch2.13.0.full-cp312-cp312-linux_x86_64.whl) | GCC 13 交叉编译，安装后在 QEMU 下导入 |

## 离线安装

使用已配置 Ascend 950、CANN 9.3.0.P250、CPython 3.12、`torch 2.13.0+cpu`、`torch-npu 2.13.0.post1` 和 `tilelang 0.1.15` 的环境。x86_64 还需 glibc ≥ 2.34 和提供 `GLIBCXX_3.4.31` 的 libstdc++。本目录仅提供 DeepGEMM，使用独立安装目录可避免覆盖环境里的同名模块。

将对应的 wheel 和 [SHA256SUMS](SHA256SUMS) 放在同一目录，在该目录执行以下命令。

```bash
set -eo pipefail
wheel="sgl_deepgemm_ascend-0.1.6+sgl.a86a44ca72e2.torch2.13.0.full-cp312-cp312-linux_$(uname -m).whl"
grep -F "  $wheel" SHA256SUMS | sha256sum -c -
site=$(mktemp -d)
python3 -m pip install --no-index --no-deps --target "$site" "./$wheel"
export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
python3 - <<'PY'
import inspect
import deep_gemm as dg

print(dg.__version__, dg.__file__)
assert dg.__version__ == "0.1.6+sgl.a86a44ca72e2.torch2.13.0.full"
assert "shared_routed_post_scale" in inspect.signature(dg.fp8_fp4_mega_moe).parameters
assert callable(dg.bf16_mega_gate) and callable(dg.experimental.v41f_qkv_lora)
PY
```

上述命令对当前终端生效。[检查记录](https://github.com/AkiYangDev/sgl-kernel-npu/releases/download/deepgemm-1283-a86a44c-torch2.13.0-full/verification.txt) 覆盖包内容和接口。两份预览包尚未验证 NPU 实机计算和整模推理。

## 构建来源

- 算子源码为 [baimangmang3/DeepGEMM-Ascend-public · `a86a44ca72e266bc5b4ad2605da2b48f22d038b8`](https://github.com/baimangmang3/DeepGEMM-Ascend-public/commit/a86a44ca72e266bc5b4ad2605da2b48f22d038b8)，已包含 [#65](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/65) 的 28 核 EP8 MTE 调度和可选路由后置加权。
- 打包脚本来自 [sgl-kernel-npu · `322fe75`](https://github.com/sgl-project/sgl-kernel-npu/blob/322fe75de411fa19b074ae4fd0c0f753bfe5a736/.github/scripts/build_deepgemm.py)。发行名为 `sgl-deepgemm-ascend`。
