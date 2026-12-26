# DeepGEMM-Ascend · PyTorch 2.13

## CANN 9.2 / 9.3 共用包 · ARM64

**[下载共用 wheel](https://raw.githubusercontent.com/vstone-w/sglang-cann93-p250-wheels/1224/archive/deepgemm-1283/sgl_deepgemm_ascend-0.1.6%2Bsgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl)** · [SHA256SUMS](SHA256SUMS) · [源码 `e6f54c1`](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3) · [#1283 构建脚本](https://github.com/sgl-project/sgl-kernel-npu/blob/273453ca96750625a90fe17df45e3846b8bae4ff/.github/scripts/build_deepgemm.py)

文件名里的 `cann92.nosyrk` 表示使用 CANN 9.2 构建，省去了 `batched_syrk`。完整版在导入时需要加载 `aclnnGemmSyrk`，CANN 9.2 缺少这个符号。需要该算子时请使用下方的 9.3 完整版。

同一个文件在以下两套环境通过实卡验证。两边均为 Ascend 950、Linux aarch64、CPython 3.12、PyTorch 2.13.0、TileLang 0.1.15 和 apache-tvm-ffi 0.1.12。

| CANN | torch_npu | MegaGate | 共享专家 MegaMoE |
| --- | --- | --- | --- |
| 9.2.0 | 2.13.0 | Top-K ID 一致 | EP8 与 BF16 参考逐项一致 |
| 9.3.0.P250 | 2.13.0.post1 | Top-K ID 一致 | EP8 与 BF16 参考逐项一致 |

MegaGate 测试了 1、2、4、8、16 行，权重最大绝对误差小于 `1.35e-7`。[EP8 测试](https://github.com/sgl-project/sgl-kernel-npu/blob/273453ca96750625a90fe17df45e3846b8bae4ff/tests/python/operators/moe/deepgemm_mega_moe_ep8.py) 采用每卡 288 行、每行 1 至 6 条有效路由，后置加权系数为 0、1 和 1.5。测试机使用 `DG_EP8_NETWORK_LAYER_INDEX=0` 和 `TORCH_USE_RTLD_GLOBAL=1`。[PR #1283](https://github.com/sgl-project/sgl-kernel-npu/pull/1283) 记录了配套条件。以上精度结果仅覆盖共用版 DeepGEMM 的这两项算子。当前 [1224 安装脚本](../../install.sh) 默认安装此共用版和另外三个 [ARM64 wheel](../../wheels/README.md)。

### 安装共用包

将共用 wheel 和 `SHA256SUMS` 下载到同一个目录，进入该目录。在已有上述依赖的环境中执行以下命令。安装目录只在当前终端优先使用，不覆盖已有的 `deep_gemm`。

```bash
set -eo pipefail
wheel='sgl_deepgemm_ascend-0.1.6+sgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl'
grep -F "  $wheel" SHA256SUMS | sha256sum -c -
site=$(mktemp -d)
python3 -m pip install --no-index --no-deps --target "$site" "./$wheel"
export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
python3 - <<'PY'
import deep_gemm as dg

print(dg.__version__, dg.__file__)
assert dg.__version__ == "0.1.6+sgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk"
assert callable(dg.bf16_mega_gate) and callable(dg.fp8_fp4_mega_moe)
assert not hasattr(dg, "batched_syrk")
print("DeepGEMM import OK")
PY
```

## 1224 版完整包 · CANN 9.3.0.P250

以下两个历史完整包使用 [DeepGEMM 源码 `c9e670f`](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5)。先在容器中执行 `uname -m`，按 **CPU 架构** 下载。28 核和 32 核指 NPU 的 Cube 核数，同一 CPU 架构只需一个包。

| Linux 主机 | 下载 | 验证范围 |
| --- | --- | --- |
| aarch64 | [ARM64 wheel](./sgl_deepgemm_ascend-0.1.6%2Bsgl.c9e670fb7ff9.torch2.13.0.full-cp312-cp312-linux_aarch64.whl) | 包含 `batched_syrk`。原生安装和导入通过，[实卡记录](../../VALIDATION.md) |
| x86_64 | [x86_64 wheel](./sgl_deepgemm_ascend-0.1.6%2Bsgl.c9e670fb7ff9.torch2.13.0.full-cp312-cp312-linux_x86_64.whl) | GCC 13 交叉编译，QEMU 下安装目录导入和原生接口检查通过，未在 x86 主机上执行 NPU 计算 |

### 包含哪些融合算子

- [MegaMoE](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5/deep_gemm/mega/inference.py#L229-L285) 支持共享专家融合。设置 `shared_routed_post_scale` 时在 Combine 阶段应用路由权重。MegaGate 是独立的融合路由算子。
- MegaMHC、`experimental.v41f_qkv_lora` 和 `experimental.v41f_wv_o_proj` 可按 28 或 32 核调度。框架是否调用这些算子取决于[运行时条件](../../README.md#运行时调度)。
- FlashMLA、DeepSelect 和 TileKernels 独立安装。此处只提供 `deep_gemm`。使用完整版时，请将它装到独立目录，并让该目录在 `PYTHONPATH` 中排在共用版之前。

### 离线安装完整版

适用环境为 Ascend 950、CANN 9.3.0.P250、Linux、CPython 3.12、PyTorch 2.13.0 和 TileLang 0.1.15。ARM 实卡环境使用 `torch-npu 2.13.0.post1+dev20261216`，两架构导入检查使用 `2.13.0.post1`。x86_64 需 glibc ≥ 2.34 和提供 `GLIBCXX_3.4.31` 的 libstdc++。

将对应的 wheel 和 [SHA256SUMS](SHA256SUMS) 放在同一目录，在该目录执行以下命令。

```bash
set -eo pipefail
wheel="sgl_deepgemm_ascend-0.1.6+sgl.c9e670fb7ff9.torch2.13.0.full-cp312-cp312-linux_$(uname -m).whl"
grep -F "  $wheel" SHA256SUMS | sha256sum -c -
site=$(mktemp -d)
python3 -m pip install --no-index --no-deps --target "$site" "./$wheel"
export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
python3 - <<'PY'
import inspect
import deep_gemm as dg

print(dg.__version__, dg.__file__)
assert dg.__version__ == "0.1.6+sgl.c9e670fb7ff9.torch2.13.0.full"
assert "shared_routed_post_scale" in inspect.signature(dg.fp8_fp4_mega_moe).parameters
assert callable(dg.mega_mhc) and callable(dg.bf16_mega_gate)
assert callable(dg.experimental.v41f_qkv_lora) and callable(dg.experimental.v41f_wv_o_proj)
PY
```

### 完整版构建与校验

[上游 #65](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/65) 提供 28 核 EP8 MTE 和可选后置加权。[vstone-w 的提交](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5) 在此基础上补充 MegaMHC 和两项投影的双规格调度。[#1283 工作流](https://github.com/sgl-project/sgl-kernel-npu/blob/d8c01f099439b327ccf9fd8291f040ef0831d267/.github/workflows/build_and_release.yml#L128-L136) 当时固定了这个提交。这里的 PyTorch 2.13 包独立构建，发布流水线使用其镜像中的 PyTorch 版本。

两个 wheel 都校验了 RECORD、ELF 架构、13 个 Python 文件和 49 个 JIT 头文件。图中的适配层测试使用模拟设备。

![两个架构的包、导入和适配层检查](verification.png)
