# SGLang 昇腾离线 wheel · 1224

## DeepGEMM 独立包 · CANN 9.2 / 9.3 共用

**[下载 ARM64 共用 wheel](https://raw.githubusercontent.com/vstone-w/sglang-cann93-p250-wheels/1224/archive/deepgemm-1283/sgl_deepgemm_ascend-0.1.6%2Bsgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl)** · [校验、安装与实测记录](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/1224/archive/deepgemm-1283)

适用于 Ascend 950、Linux aarch64、Python 3.12 和 PyTorch 2.13.0。同一个文件已在 CANN 9.2.0 和 9.3.0.P250 上通过 MegaGate 和八卡共享专家 MegaMoE 精度验证。共用包基于 [`e6f54c1`](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3)，仅省去 9.2 缺少的 `batched_syrk`。

跨版本验证仅覆盖这个独立包。下方的 `install.sh` 仍按 CANN 9.3.0.P250 安装整套依赖。

## 1224 版整套依赖 · CANN 9.3.0.P250

本分支使用 [sgl-kernel-npu #1283](https://github.com/sgl-project/sgl-kernel-npu/pull/1283) 的完整 DeepGEMM 打包方式，包含 [MegaMoE 共享专家融合](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5/deep_gemm/mega/inference.py#L229-L285)，支持可选的路由后置加权（`shared_routed_post_scale`）和核数配置（`num_ai_cores`）。

**Ascend 950 的 28 核和 32 核设备共用同一套 wheel。** FlashMLA 和 DeepGEMM 在算子内部读取当前设备的 Cube 核数。调用方使用相同的 API，无需按核数选择包或传入核数。

`install.sh` 默认安装 AArch64 整套依赖。需要单独安装 1224 完整版 DeepGEMM 时可按 CPU 架构下载 [aarch64 或 x86_64 独立包](archive/deepgemm-1283/)，两者和默认包都使用 `c9e670f`。

## 安装

在已映射 NPU 和驱动的配套容器里执行。私有仓库需要 GitHub 读取权限。离线环境可以复制此分支的完整目录。

```bash
git clone --depth 1 --branch 1224 https://github.com/vstone-w/sglang-cann93-p250-wheels.git
cd sglang-cann93-p250-wheels
bash install.sh
```

脚本检测可见设备的 `cube_core_num`，核对 [SHA-256 清单](wheels/SHA256SUMS)，再用当前 Python 的 pip 安装以下四个包。使用 `--no-index --no-deps --force-reinstall --require-hashes`，会替换同名包，保留镜像已有的 PyTorch、CANN 和其他依赖。无可见 NPU 或可见设备规格不一致时，请先检查映射或设置 `ASCEND_RT_VISIBLE_DEVICES`。可通过 `PYTHON=/path/to/python3.12 bash install.sh` 指定解释器。

| 包 | wheel 版本 | 来源 |
| --- | --- | --- |
| FlashMLA | `1.0.0+d19c68a` | 本次构建，稀疏注意力和融合路径按实际核数分配任务 |
| sgl-deepgemm-ascend | `0.1.6+sgl.c9e670fb7ff9.torch2.13.0.full` | 完整 DeepGEMM，支持 FP4、FP8 和双量化输出 |
| DeepSelect | `1.1.0+e90f113.20261222.63804` | 沿用已校验的通用包 |
| TileKernels | `2.2.0` | 沿用已校验的通用包 |

```bash
# 无需访问 NPU 即可分别检查两个规格的文件和哈希
bash install.sh --dry-run --cores 28
bash install.sh --dry-run --cores 32

# 也可以装到新的独立目录
bash install.sh --target "$PWD/site-1224"
export PYTHONPATH="$PWD/site-1224${PYTHONPATH:+:$PYTHONPATH}"
```

### 升级和依赖

新版发行包名为 `sgl-deepgemm-ascend`，导入仍用 `import deep_gemm`。早期的 `deep-gemm` 也提供同名模块。请在全新环境中运行 `bash install.sh`，或用上方的 `--target` 方式安装到空目录并优先加载。检测到旧发行包时，脚本会阻止直接覆盖。`--force-reinstall` 只负责重装同名发行包。

这四个 wheel 不包含 SGLang 和 Web 框架依赖。`dsv41-perf-1202` 的 HTTP 模块会导入 `orjson`，需由框架环境提供。本次服务使用 `orjson 3.11.4`，安装脚本不会安装它。

## 配套镜像和编译环境

```text
swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.3.0.P250-950-20261223
```

| 项目 | 构建及测试环境 |
| --- | --- |
| 平台 | Linux AArch64，Ascend 950，`dav-3510`，CANN `9.3.0.P250` |
| 镜像 ID | `sha256:c9d4a63d298face8151d6dfd20f5b23a3ee7443c23edbb109289ea8d5125207f`，本地 Docker Image ID |
| 驱动与系统库 | 驱动 `25.6.rc3.1`，glibc `2.35`，镜像内 libstdc++ 最高提供 `GLIBCXX_3.4.35` |
| Python | CPython `3.12.16` |
| PyTorch | `torch==2.13.0+cpu`，`torch_npu==2.13.0.post1+dev20261216` |
| C++ | C++20，GCC/G++ `13.4.0`，`_GLIBCXX_USE_CXX11_ABI=1` |
| NPU 编译器 | Bisheng Clang `15.0.5`，`clang-5c68a1cb1231` |
| Triton | `triton==3.6.0`，`triton_ascend==3.6.0.post3` |
| 其余运行环境 | `tilelang==0.1.15`，`sgl_kernel_npu==2026.11.0.post4` |
| 构建工具 | `pybind11==3.1.0`，`ninja==1.13.2`，`setuptools==84.2.1`，`wheel==0.45.1` |

`install.sh` 设置的环境变量只在安装进程生效。在该镜像中调用 `sgl_kernel_npu` 时，在启动进程的终端中先执行 `export TORCH_USE_RTLD_GLOBAL=1`。DeepGEMM 首次调用会 JIT 编译，请保留镜像内的 Bisheng、CANN 头文件和可写缓存目录。

## 源码与提交

`sglang/p250-1224` 保存了 [vstone-w 的原始提交](https://github.com/vstone-w/DeepGEMM-Ascend-full/commit/c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5)，提交号和源码均相同。该提交在 [DeepGEMM #65](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/65) 的 `a86a44c` 上为 MegaMHC、`v41f_qkv_lora` 和 `v41f_wv_o_proj` 增加了 28/32 核调度。

| 仓库 | 固定提交 | 用途 |
| --- | --- | --- |
| [vstone-w/FlashMLA](https://github.com/vstone-w/FlashMLA/tree/1224) | [`d19c68a0968f0588c8b4740d3c3ae7edfd20a934`](https://github.com/vstone-w/FlashMLA/commit/d19c68a0968f0588c8b4740d3c3ae7edfd20a934) | `1224` 构建源码，基于 `98cea92` |
| [AkiYangDev/DeepGEMM-Ascend](https://github.com/AkiYangDev/DeepGEMM-Ascend/tree/sglang/p250-1224) | [`c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5`](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5) | 运行时识别 28 或 32 核，完整发行包 `sgl-deepgemm-ascend` |
| [baimangmang3/DeepGEMM-Ascend-public #65](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/65) | [`a86a44ca72e266bc5b4ad2605da2b48f22d038b8`](https://github.com/baimangmang3/DeepGEMM-Ascend-public/commit/a86a44ca72e266bc5b4ad2605da2b48f22d038b8) | 上游基线，含 28 核单机 EP8 MTE 和共享专家缩放 |
| [sgl-project/sgl-kernel-npu #1283](https://github.com/sgl-project/sgl-kernel-npu/pull/1283) | [`d8c01f099439b327ccf9fd8291f040ef0831d267`](https://github.com/sgl-project/sgl-kernel-npu/tree/d8c01f099439b327ccf9fd8291f040ef0831d267/.github/scripts) | 流水线固定 `c9e670f`。完整包构建和验证脚本与初次出包的 `19614cb` 相同 |
| deepseek-ai/DeepJIT | [`18fe520b0473fc45d32d2f0e86923da707de19ab`](https://github.com/deepseek-ai/DeepJIT/commit/18fe520b0473fc45d32d2f0e86923da707de19ab) | DeepGEMM 子模块 `third-party/deep-jit` |
| Neargye/magic_enum | [`b233b96e49d371bad00300f59b5ba581100b8745`](https://github.com/Neargye/magic_enum/commit/b233b96e49d371bad00300f59b5ba581100b8745) | DeepGEMM 子模块 `third-party/magic_enum` |
| deepseek-ai/DeepSelect | [`e90f113014a2b8ad49082ecc4829c4511b1e9c13`](https://github.com/deepseek-ai/DeepSelect/commit/e90f113014a2b8ad49082ecc4829c4511b1e9c13) | wheel 版本内的 `e90f113` 与 [DeepInfer 子模块记录](https://github.com/deepseek-ai/DeepInfer/tree/cdd32f0ce5827ccdb817745d961d27c5353ec61e/vendor) 对应 |
| deepseek-ai/TileKernels | [`370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18`](https://github.com/deepseek-ai/TileKernels/commit/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18) | `2.2.0` 对照提交。wheel 未写入 commit，除自动生成的 `_version.py` 外，144 个 Python 文件逐一与该提交一致 |
| [randgun/sglang](https://github.com/randgun/sglang/tree/dsv41-perf-1202) | [`fd5cd0a24dfc2b2a0323b6e0840e617220bb4769`](https://github.com/randgun/sglang/commit/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769) | `dsv41-perf-1202` 服务验证。安装脚本不修改 SGLang |

## 运行时调度

| 算子 | 28 核 | 32 核 |
| --- | --- | --- |
| FlashMLA 稀疏 prefill、decode 及融合算子 | 按 28 核计算步长，覆盖跨轮尾块 | 按 32 核计算步长 |
| `v41f_qkv_lora` | QKV-A 允许一核执行多个任务，Q-B 按完整列块循环分配 | 保留原 32 核排布 |
| `v41f_wv_o_proj` | 28 个物理核覆盖 32 个逻辑分片，前 4 核各多处理一片 | 每个物理核负责一片 |
| MegaMHC | 4 组 × 7 核，HC 每 16 行交错存放 | 8 组 × 4 核，HC 每 64 行交错存放 |
| MegaGate | 读取设备核数 | 读取设备核数 |
| MegaMoE | 单机 EP8 MTE 常规模式 28 核，低延迟默认 20 核 | 默认 32 核，支持 URMA 和 POD 同步 |

单机 EP8 要求每个 rank 的设备核数一致。28 核的 MegaMoE 使用 MTE。URMA 和 POD 同步仍要求 32 核。

算子支持两种核数，框架决定是否调用对应算子。性能分支 `fd5cd0a` 的 [QKV、WV/O](https://github.com/randgun/sglang/blob/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769/python/sglang/srt/models/deepseek_v4.py#L1908) 和 [MegaMHC](https://github.com/randgun/sglang/blob/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769/python/sglang/srt/models/deepseek_v4_mhc.py#L956) 仍有 32 核条件。28 核融合内核由单算子直接调用验证。`patches/` 和 `MEGAMHC.md` 记录旧版实验，请勿应用到本版本。

## 验证范围

28 核 Ascend 950DT 9572 八卡 DSpark 服务通过两条 curl 检查。32 核 Ascend 950DT 9582 使用分发包，通过 29 项单卡检查。EP8 共享专家测试停在建链阶段，尚无精度结论。32 核仅做算子测试，未启动模型服务。 [实测记录与复现命令](VALIDATION.md)
