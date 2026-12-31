# SGLang 昇腾 950 离线 wheel · 1229-kernel-ci

**[x86_64 下载](wheels/x86_64/)** · **[ARM64 下载](wheels/aarch64/)** · [文件与 SHA-256](wheels/README.md)

[MegaGate 和 MegaMoE 的 sgl-kernel-npu 补丁、安装与真机验证](archive/arch35-moe/README.md)（可选，复用现有 DeepGEMM wheel）

## 安装

进入已配置 CANN、PyTorch 和 torch-npu 的 Python 3.12 环境后执行。已装好以下两项依赖时可跳过 pip 命令。

```bash
git clone --depth 1 --branch 1229-kernel-ci https://github.com/vstone-w/sglang-cann93-p250-wheels.git
cd sglang-cann93-p250-wheels
python3 -m pip install --only-binary=:all: tilelang==0.1.16 apache-tvm-ffi==0.1.12
bash install.sh
```

安装脚本按主机架构选择目录，校验 SHA-256 后通过 `--no-index --no-deps --force-reinstall --require-hashes` 安装四个包。使用 `bash install.sh --dry-run --cores 28` 可离线预览。已有旧版 `deep-gemm` 时，建议在新环境安装，或用 `bash install.sh --target "$PWD/site-1229"` 安装到空目录并将它放在 `PYTHONPATH` 最前面。

## 构建环境

两个架构均使用 **CANN 9.3.0 P250**、Ubuntu 22.04、CPython 3.12、`torch==2.13.0+cpu` 和 C++20。每个架构的 28 核、32 核设备共用四个文件。

| 主机架构 | GCC / G++ | 构建时的 torch-npu | 构建镜像 |
| --- | --- | --- | --- |
| x86_64 | 11.4.0 | `2.13.0.post1` | `ascend-ci/cann/cann:9.3.0.P250-950-ubuntu22.04-py3.12` |
| aarch64 | 13.4.0 | `2.13.0.post1+dev20261216` | `dockerhub/lmsysorg/sglang:cann9.3.0.P250-950-20261223` |

镜像统一前缀为 `swr.cn-southwest-2.myhuaweicloud.com/base_image/`。运行时配套 `tilelang==0.1.16` 和 `apache-tvm-ffi==0.1.12`。CANN 9.2.0 的验证环境使用 `torch-npu==2.13.0`。

## 源码

| 仓库 | 固定提交 | 用途 |
| --- | --- | --- |
| [vstone-w/DeepSelect](https://github.com/vstone-w/DeepSelect/tree/1229-kernel-ci) | [`aea8eca722`](https://github.com/vstone-w/DeepSelect/commit/aea8eca722c6e827af0c26b7afc9ea6f4b4f2eff) | Top-K 选择 |
| [vstone-w/FlashMLA](https://github.com/vstone-w/FlashMLA/tree/1229-kernel-ci) | [`d2b6d3f56a`](https://github.com/vstone-w/FlashMLA/commit/d2b6d3f56a2d1ce2749945600aba1a618bedfe02) | 稀疏注意力与融合解码 |
| [vstone-w/TileKernels](https://github.com/vstone-w/TileKernels/tree/1229-kernel-ci) | [`370fc7fcc0`](https://github.com/vstone-w/TileKernels/commit/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18) | Engram、mHC 等 TileLang 算子 |
| [vstone-w/DeepGEMM-Ascend](https://github.com/vstone-w/DeepGEMM-Ascend/tree/1229-kernel-ci) | [`ee7cdcca80`](https://github.com/vstone-w/DeepGEMM-Ascend/commit/ee7cdcca806ade7a64596f83b50eb84c81cde285) | MegaGate、MegaMHC、MegaMoE 和 V4.1 投影 |

[构建脚本](https://github.com/vstone-w/sgl-kernel-npu/blob/12563a3a05165e0a73307c1b1dea0128404d1532/scripts/install_deepinfer.sh) · [逐仓编译方法](https://github.com/sgl-project/sgl-kernel-npu/pull/1380)

DeepGEMM 的 `cann92.nosyrk` 标记表示为兼容 CANN 9.2 省去了 `batched_syrk`。GCC 11 构建使用 PyTorch 提供的 fmt 头文件。若设置了 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`，先导入 `torch_npu` 再导入 `deep_gemm`。

## 验证范围

| 架构 | CANN 9.2.0 | CANN 9.3.0 P250 |
| --- | --- | --- |
| ARM64 | 32 核单卡 35/35 | 32 核单卡 35/35 |
| x86_64 | 四包安装及无卡加载通过 | 四包安装及无卡加载通过 |

同一架构两列使用同一套 P250 wheel。两种架构在两版 SDK 上均通过 28/32 核离线编译和链接检查，每组 30/30。x86_64 主机无 NPU，DeepSelect 直接加载 NPU 扩展。28 核实卡精度和 x86_64 实卡精度尚未在这批产物上验证。

历史的整机、性能及补丁记录见 [1224 分支](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/1224)。
