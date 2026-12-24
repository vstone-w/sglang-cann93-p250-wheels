# SGLang 昇腾离线 wheel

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
