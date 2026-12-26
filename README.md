# SGLang 昇腾离线 wheel · 1224

## Ascend 950 · ARM64 四个算子包

**[下载四个 wheel 并查看 SHA-256](wheels/README.md)** · [DeepGEMM 独立包和实测记录](archive/deepgemm-1283/README.md)

`bash install.sh` 安装 DeepSelect、FlashMLA、TileKernels 和 DeepGEMM。默认 DeepGEMM 使用 [`e6f54c1`](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3) 的 `cann92.nosyrk` 构建，适用于 CANN 9.2.0 和 9.3.0.P250。CANN 9.2 缺少 `aclnnGemmSyrk`，共用包省去了 `batched_syrk`。需要该接口的 CANN 9.3 用户请使用[归档完整版](archive/deepgemm-1283/README.md)，同一环境只安装一个 DeepGEMM 包。

DeepGEMM 支持 [MegaMoE 共享专家融合](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3/deep_gemm/mega/inference.py)，可通过 `shared_routed_post_scale` 配置路由后置加权。

**Ascend 950 的 28 核和 32 核设备共用同一套 wheel。** FlashMLA 和 DeepGEMM 在算子内部读取当前设备的 Cube 核数。调用方使用相同的 API，无需按核数选择包或传入核数。

## 安装

在已映射 NPU 和驱动的 Linux AArch64 容器中执行。需要 CPython 3.12、PyTorch 2.13.0 和配套的 torch_npu 2.13。请先准备 `apache-tvm-ffi==0.1.12` 和 `tilelang==0.1.15`，见[依赖安装与检查](wheels/README.md#安装与检查)。离线环境可以复制此分支的完整目录。

```bash
git clone --depth 1 --branch 1224 https://github.com/vstone-w/sglang-cann93-p250-wheels.git
cd sglang-cann93-p250-wheels
bash install.sh
```

脚本检测可见设备的 `cube_core_num`，核对 [SHA-256 清单](wheels/README.md#sha-256)，再用当前 Python 的 pip 安装以下四个包。使用 `--no-index --no-deps --force-reinstall --require-hashes`，会替换同名包，保留镜像已有的 PyTorch、CANN 和其他依赖。无可见 NPU 或可见设备规格不一致时，请先检查映射或设置 `ASCEND_RT_VISIBLE_DEVICES`。可通过 `PYTHON=/path/to/python3.12 bash install.sh` 指定解释器。

| 包 | wheel 版本 | 来源 |
| --- | --- | --- |
| FlashMLA | `1.0.0+d19c68a` | 本次构建，稀疏注意力和融合路径按实际核数分配任务 |
| sgl-deepgemm-ascend | `0.1.6+sgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk` | CANN 9.2 / 9.3 共用，含 MegaGate、MegaMHC 和 MegaMoE |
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

这四个 wheel 不包含 SGLang 和 Web 框架依赖。`dsv41-perf-1202` 的 HTTP 模块会导入 `orjson`，需由框架环境提供。历史 P250 服务验证使用 `orjson 3.11.4`，安装脚本不会安装它。

## 配套镜像和编译环境

共用版 DeepGEMM 的测试环境见[跨版本验证记录](archive/deepgemm-1283/README.md)。下表记录 1224 版原有 P250 构建环境。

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

默认 DeepGEMM 继承了 [`c9e670f`](https://github.com/vstone-w/DeepGEMM-Ascend-full/commit/c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5) 的 MegaMHC、`v41f_qkv_lora` 和 `v41f_wv_o_proj` 双规格调度，并更新了单机 EP8 通信选择。

| 仓库 | 固定提交 | 用途 |
| --- | --- | --- |
| [vstone-w/FlashMLA](https://github.com/vstone-w/FlashMLA/tree/1224) | [`d19c68a0968f0588c8b4740d3c3ae7edfd20a934`](https://github.com/vstone-w/FlashMLA/commit/d19c68a0968f0588c8b4740d3c3ae7edfd20a934) | `1224` 构建源码，基于 `98cea92` |
| [AkiYangDev/DeepGEMM-Ascend](https://github.com/AkiYangDev/DeepGEMM-Ascend/tree/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3) | [`e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3`](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3) | `sgl-deepgemm-ascend` 共用版源码 |
| [baimangmang3/DeepGEMM-Ascend-public #65](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/65) | [`a86a44ca72e266bc5b4ad2605da2b48f22d038b8`](https://github.com/baimangmang3/DeepGEMM-Ascend-public/commit/a86a44ca72e266bc5b4ad2605da2b48f22d038b8) | 上游基线，含 28 核单机 EP8 MTE 和共享专家缩放 |
| [sgl-project/sgl-kernel-npu #1283](https://github.com/sgl-project/sgl-kernel-npu/pull/1283) | [`273453ca96750625a90fe17df45e3846b8bae4ff`](https://github.com/sgl-project/sgl-kernel-npu/blob/273453ca96750625a90fe17df45e3846b8bae4ff/.github/scripts/build_deepgemm.py) | 共用版构建脚本 |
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

单机 EP8 要求每个 rank 的设备核数一致。28 核使用 MTE。32 核的单层 HCCL 网络在自动模式下使用 MTE，显式请求低延迟模式时需要 URMA。

算子支持两种核数，框架决定是否调用对应算子。性能分支 `fd5cd0a` 的 [QKV、WV/O](https://github.com/randgun/sglang/blob/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769/python/sglang/srt/models/deepseek_v4.py#L1908) 和 [MegaMHC](https://github.com/randgun/sglang/blob/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769/python/sglang/srt/models/deepseek_v4_mhc.py#L956) 仍有 32 核条件。28 核融合内核由单算子直接调用验证。`patches/` 和 `MEGAMHC.md` 记录旧版实验，请勿应用到本版本。

## 验证范围

默认共用版 `e6f54c1` 的 [MegaGate 和 EP8 共享专家 MegaMoE 精度记录](archive/deepgemm-1283/README.md)覆盖 CANN 9.2 和 9.3。此前 28 核 DSpark 服务和 32 核单卡算子使用 `c9e670f` 完整版，见[历史验证记录](VALIDATION.md)。
