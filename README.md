# SGLang 昇腾 950 离线 wheel

**[x86_64 下载](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/1229-kernel-ci/wheels/x86_64)** · **[ARM64 下载](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/1229-kernel-ci/wheels/aarch64)** · [版本与 SHA-256](https://github.com/vstone-w/sglang-cann93-p250-wheels/blob/1229-kernel-ci/wheels/README.md)

`1229-kernel-ci` 提供 DeepSelect、FlashMLA、DeepGEMM 和 TileKernels。安装脚本自动识别主机架构，28 核与 32 核共用同一套包。四个包均在 **CANN 9.3.0 P250** 构建，可安装在 9.2.0 和 9.3.0 P250。

```bash
git clone --depth 1 --branch 1229-kernel-ci https://github.com/vstone-w/sglang-cann93-p250-wheels.git
cd sglang-cann93-p250-wheels
python3 -m pip install --only-binary=:all: tilelang==0.1.16 apache-tvm-ffi==0.1.12
bash install.sh
```

## 编译环境

使用 Ubuntu 22.04、CPython 3.12、`torch==2.13.0+cpu` 和 C++20。下表镜像的共同前缀是 `swr.cn-southwest-2.myhuaweicloud.com/base_image/`。

| 主机架构 | GCC / G++ | torch-npu | P250 构建镜像 |
| --- | --- | --- | --- |
| x86_64 | 11.4.0 | `2.13.0.post1` | `ascend-ci/cann/cann:9.3.0.P250-950-ubuntu22.04-py3.12` |
| ARM64 | 13.4.0 | `2.13.0.post1+dev20261216` | `dockerhub/lmsysorg/sglang:cann9.3.0.P250-950-20261223` |

CANN 9.2.0 验证使用 `torch-npu==2.13.0`。两版均通过 x86_64 安装与无卡加载检查，ARM64 在 32 核实卡上各通过 35/35 项检查。[验证范围](https://github.com/vstone-w/sglang-cann93-p250-wheels/blob/1229-kernel-ci/README.md#验证范围)

## 源码

| 仓库 | 固定提交 | 用途 |
| --- | --- | --- |
| [vstone-w/DeepSelect](https://github.com/vstone-w/DeepSelect/tree/1229-kernel-ci) | [`aea8eca722`](https://github.com/vstone-w/DeepSelect/commit/aea8eca722c6e827af0c26b7afc9ea6f4b4f2eff) | Top-K 选择 |
| [vstone-w/FlashMLA](https://github.com/vstone-w/FlashMLA/tree/1229-kernel-ci) | [`d2b6d3f56a`](https://github.com/vstone-w/FlashMLA/commit/d2b6d3f56a2d1ce2749945600aba1a618bedfe02) | 稀疏注意力与融合解码 |
| [vstone-w/TileKernels](https://github.com/vstone-w/TileKernels/tree/1229-kernel-ci) | [`370fc7fcc0`](https://github.com/vstone-w/TileKernels/commit/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18) | Engram、mHC 等 TileLang 算子 |
| [vstone-w/DeepGEMM-Ascend](https://github.com/vstone-w/DeepGEMM-Ascend/tree/1229-kernel-ci) | [`ee7cdcca80`](https://github.com/vstone-w/DeepGEMM-Ascend/commit/ee7cdcca806ade7a64596f83b50eb84c81cde285) | MegaGate、MegaMHC、MegaMoE 和 V4.1 投影 |

[构建脚本](https://github.com/vstone-w/sgl-kernel-npu/blob/12563a3a05165e0a73307c1b1dea0128404d1532/scripts/install_deepinfer.sh) · [逐仓编译方法](https://github.com/sgl-project/sgl-kernel-npu/pull/1380)

DeepGEMM 的 `cann92.nosyrk` 版本兼容 CANN 9.2，省去该版本缺少的 `batched_syrk`。

## 历史版本

`main` 保留早期按核数分包的安装脚本。使用上方新版请检出 [1229-kernel-ci](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/1229-kernel-ci)。

<details>
<summary>1224 · ARM64 通用包和早期 DeepGEMM 独立包</summary>

## DeepGEMM 独立包 · CANN 9.2 / 9.3 共用

**[下载 ARM64 共用 wheel](https://raw.githubusercontent.com/vstone-w/sglang-cann93-p250-wheels/1224/wheels/sgl_deepgemm_ascend-0.1.6%2Bsgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl)** · [校验、安装与实测记录](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/1224/archive/deepgemm-1283)

适用于 Ascend 950、Linux aarch64、Python 3.12 和 PyTorch 2.13.0。同一个文件已在 CANN 9.2.0 和 9.3.0.P250 上通过 MegaGate 和八卡共享专家 MegaMoE 精度验证。共用包基于 [`e6f54c1`](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3)，仅省去 9.2 缺少的 `batched_syrk`。

跨版本验证仅覆盖这个独立包。下方的 `install.sh` 仍按 CANN 9.3.0.P250 安装整套依赖。

## [1224 版 · 28/32 核通用 wheel](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/1224)

使用 `1224` 分支可在 28 核和 32 核设备安装同一组文件。FlashMLA 和 DeepGEMM 根据当前设备自动调度。[完整环境与依赖](https://github.com/vstone-w/sglang-cann93-p250-wheels/blob/1224/README.md) · [服务及单算子验证记录](https://github.com/vstone-w/sglang-cann93-p250-wheels/blob/1224/VALIDATION.md)

```bash
git clone --depth 1 --branch 1224 https://github.com/vstone-w/sglang-cann93-p250-wheels.git
cd sglang-cann93-p250-wheels
bash install.sh
```

| 项目 | `1224` 配套版本 |
| --- | --- |
| 镜像 | `swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.3.0.P250-950-20261223` |
| 平台 | Ascend 950，CANN `9.3.0.P250`，Linux AArch64，CPython `3.12.16` |
| PyTorch | `torch 2.13.0+cpu`，`torch_npu 2.13.0.post1+dev20261216` |
| C++ | C++20，G++ `13.4.0`，Bisheng Clang `15.0.5`，`_GLIBCXX_USE_CXX11_ABI=1` |
| Triton | `triton 3.6.0`，`triton_ascend 3.6.0.post3`，`tilelang 0.1.15` |
| 源码 | FlashMLA [`d19c68a096`](https://github.com/vstone-w/FlashMLA/commit/d19c68a0968f0588c8b4740d3c3ae7edfd20a934)，[AkiYangDev/DeepGEMM-Ascend `c9e670fb7f`](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5) |
| 依赖 | DeepJIT [`18fe520b04`](https://github.com/deepseek-ai/DeepJIT/commit/18fe520b0473fc45d32d2f0e86923da707de19ab)，magic_enum [`b233b96e49`](https://github.com/Neargye/magic_enum/commit/b233b96e49d371bad00300f59b5ba581100b8745)，DeepSelect [`e90f113014`](https://github.com/deepseek-ai/DeepSelect/commit/e90f113014a2b8ad49082ecc4829c4511b1e9c13)，TileKernels 2.2.0 对照 [`370fc7fcc0`](https://github.com/deepseek-ai/TileKernels/commit/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18) |
| 框架参考 | randgun/sglang `dsv41-perf-1202` [`fd5cd0a24d`](https://github.com/randgun/sglang/commit/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769)，`sgl_kernel_npu 2026.11.0.post4` |
| 完整包 | `sgl-deepgemm-ascend 0.1.6+sgl.c9e670fb7ff9.torch2.13.0.full`，导入名 `deep_gemm` |
| 上游与构建 | [DeepGEMM #65 `a86a44c`](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/65)、[sgl-kernel-npu #1283 `d8c01f0`](https://github.com/sgl-project/sgl-kernel-npu/blob/d8c01f099439b327ccf9fd8291f040ef0831d267/.github/workflows/build_and_release.yml#L128-L136) |
| DeepGEMM 融合算子 | MegaMoE 共享专家融合（支持可选后置加权）、MegaGate、MegaMHC、V4.1 QKV LoRA 和 WV/O 投影。实际调用取决于框架配置。 |
| 验证范围 | 28 核八卡 DSpark 服务通过两条 curl 检查。32 核实卡通过 29 项单卡检查。EP8 共享专家建链未完成，未启动 32 核模型服务。 |

**需要 1224 版完整 DeepGEMM** 时，按 `uname -m` 选择 [aarch64 或 x86_64 独立 wheel](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/1224/archive/deepgemm-1283)。两者与上方整套依赖使用同一份源码 `c9e670f`。x86_64 已通过 QEMU 导入检查，尚未验证实机计算。

旧版 `deep-gemm` 和新包共享导入名。升级时请在干净环境中安装，或用 `bash install.sh --target "$PWD/site-1224"` 并将新目录放到 `PYTHONPATH` 最前面。

</details>

<details>
<summary>main · ARM64 分核版本安装和历史补丁</summary>

## main 分支的分核版本

以下安装步骤和补丁仅适用于 `main` 分支。

适用于 Ascend 950、Linux AArch64、CPython 3.12 和 CANN 9.3.0.P250。构建环境为 20261223 版镜像，使用 PyTorch 2.13.0 和 torch_npu 2.13.0.post1+dev20261216。容器需已有对应的 PyTorch、torch_npu、TileLang 和 SGLang 运行环境。

## 安装

在已映射 NPU 的容器中执行。私有仓库需要 GitHub 读取权限。也可将完整仓库复制到离线环境，进入目录执行最后一行。

```bash
git clone https://github.com/vstone-w/sglang-cann93-p250-wheels.git
cd sglang-cann93-p250-wheels
bash install.sh
```

脚本读取每张可见 NPU 的 `torch.npu.get_device_properties(i).cube_core_num`。所有卡均为 28 核时选择 `aic28`，均为 32 核时选择 `aic32`。设备不可见、核数不支持或混用不同规格时，脚本会在安装前退出。混合机型可先用 `ASCEND_RT_VISIBLE_DEVICES` 选择同规格的卡，并为每种规格准备独立 Python 环境。

脚本按 [SHA256SUMS](wheels/SHA256SUMS) 校验选中的 4 个算子包。两个 FlashMLA 文件的版本号、文件名相同，内容不同，因此默认强制重装这 4 个包。pip 只读取本地 wheel，关闭索引和依赖解析。SGLang 分支所需的其他 Python 依赖由运行环境提供。

| 选择条件 | 包 |
| --- | --- |
| 通用 | DeepSelect 1.1.0+e90f113.20261222.63804、TileKernels 2.2.0 |
| [28 核](wheels/aic28) | FlashMLA 1.0.0+98cea92、DeepGEMM 0.1.6+aic28.1b1409a.mhc1 |
| [32 核](wheels/aic32) | FlashMLA 1.0.0+98cea92、DeepGEMM 0.1.6+aic32.fd5d22d |

## 在 28 核设备启用 MegaMHC

**验证状态**　新版已通过 39 组单卡精度检查和上游 API、图回放、多流测试。使用新版的 8 卡服务尚未完成 curl 验证和性能对比。

安装脚本只安装算子。原版 [dsv41-perf-1202](https://github.com/randgun/sglang/tree/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769) 的 SGLang 代码只为 32 核调度 MegaMHC。在 28 核设备使用该提交时，需要给实际运行的 SGLang 源码应用一次[调度补丁](patches/sglang-aic28.patch)。在本仓库根目录执行以下命令，将变量改为本机路径。

```bash
SGLANG_DIR=/path/to/sglang
git -C "$SGLANG_DIR" apply --check "$PWD/patches/sglang-aic28.patch" &&
git -C "$SGLANG_DIR" apply "$PWD/patches/sglang-aic28.patch"
export PYTHONPATH="$SGLANG_DIR/python${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_USE_RTLD_GLOBAL=1
export SGLANG_NPU_MEGA_MHC_AIC28=1
```

在同一终端启动服务，日志中的 `MegaMHC: dispatched on NPU` 表示融合调用已经返回。调度补丁检查 28 核能力标记，旧 wheel 会保留原路径。将 `SGLANG_NPU_MEGA_MHC_AIC28=0` 后重启即可关闭 28 核融合。32 核调度条件、DSpark 草稿模型开关保持原样。

详见[源码、精度结果与性能复测方法](MEGAMHC.md)。

## 预览与隔离安装

```bash
# 检测当前设备并校验文件，不安装
bash install.sh --dry-run

# 指定解释器
PYTHON=/path/to/venv/bin/python bash install.sh --dry-run

# 安装到新目录，无需替换现有 Python 环境的包
bash install.sh --target "$PWD/.deps"
export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
```

无 NPU 的机器可用 Python 3.12 离线检查两套文件。`--cores` 仅在预览时可用。

```bash
python3 install.py --dry-run --cores 28
python3 install.py --dry-run --cores 32
python3 -m unittest discover -s tests -v
```

## 使用说明

- 这批 wheel 用于 SGLang 的 DeepSeek V4.1 运行环境。若已有脚本将旧版 `deep_gemm` 所在目录放在 `PYTHONPATH` 前面，请先调整导入顺序。
- 对应镜像中加载 `sgl_kernel_npu` 前，在**服务启动终端**执行 `export TORCH_USE_RTLD_GLOBAL=1`。使用 [dsv41-perf-1202 的 fd5cd0a2](https://github.com/randgun/sglang/tree/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769) 和 A5 FlashMLA 预填充时，启动参数带上 `--enable-encoder-swa-bounded-replay`。
- 两个 DeepGEMM 构建均适配了 P250 的 `aclnnGemmSyrkGetWorkspaceSize` 接口。28 核构建将运行时核数上限和调度参数设为 28，保留 32 核专用算子的检查。其低延迟 MegaMoE 路径默认使用 20 核。
- 28 核 MegaMHC 的调度补丁只适用于上面列出的 SGLang 提交。32 核 wheel 本次未改动。

</details>
