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

每次安装 5 个包，先按 [SHA256SUMS](wheels/SHA256SUMS) 校验。pip 使用本地 wheel，关闭索引和依赖解析。两个 FlashMLA 文件的版本号、文件名相同，内容不同，因此默认强制重装选中的 5 个包。不会安装或升级 PyTorch、torch_npu、CANN 和 SGLang。

| 选择条件 | 包 |
| --- | --- |
| 通用 | DeepSelect 1.1.0+e90f113.20261222.63804、TileKernels 2.2.0、orjson 3.11.4 |
| [28 核](wheels/aic28) | FlashMLA 1.0.0+98cea92、DeepGEMM 0.1.6+aic28.1b1409a |
| [32 核](wheels/aic32) | FlashMLA 1.0.0+98cea92、DeepGEMM 0.1.6+aic32.fd5d22d |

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
- 两套包已在构建环境完成离线安装、模型和算子导入、主机端核数逻辑及毕昇头文件编译检查。未用重编译后的两个 DeepGEMM wheel 验证端到端推理。
