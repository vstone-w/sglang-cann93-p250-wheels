# SGLang 昇腾离线 wheel · 1224

**Ascend 950 的 28 核和 32 核设备共用同一套 wheel。** FlashMLA 和 DeepGEMM 在算子内部读取当前设备的 Cube 核数。调用方使用相同的 API，无需按核数选择包或传入核数。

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
| DeepGEMM | `0.1.6+e58ce71` | 本次构建，JIT 区分 28 核和 32 核调度 |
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

| 仓库 | 固定提交 | 用途 |
| --- | --- | --- |
| [vstone-w/FlashMLA](https://github.com/vstone-w/FlashMLA/tree/1224) | [`d19c68a0968f0588c8b4740d3c3ae7edfd20a934`](https://github.com/vstone-w/FlashMLA/commit/d19c68a0968f0588c8b4740d3c3ae7edfd20a934) | `1224` 构建源码，基于 `98cea92` |
| [vstone-w/DeepGEMM-Ascend](https://github.com/vstone-w/DeepGEMM-Ascend/tree/1224) | [`e58ce71a5ef11345d2b57fc756f2f8aa60371284`](https://github.com/vstone-w/DeepGEMM-Ascend/commit/e58ce71a5ef11345d2b57fc756f2f8aa60371284) | `1224` 构建源码，包含 [`1b1409ad`](https://github.com/vstone-w/DeepGEMM-Ascend/commit/1b1409addfbec74221f8a5ee9892df48b5b3be38) 的 MegaMoE 调度 |
| deepseek-ai/DeepJIT | [`18fe520b0473fc45d32d2f0e86923da707de19ab`](https://github.com/deepseek-ai/DeepJIT/commit/18fe520b0473fc45d32d2f0e86923da707de19ab) | DeepGEMM 子模块 `third-party/deep-jit` |
| Neargye/magic_enum | [`b233b96e49d371bad00300f59b5ba581100b8745`](https://github.com/Neargye/magic_enum/commit/b233b96e49d371bad00300f59b5ba581100b8745) | DeepGEMM 子模块 `third-party/magic_enum` |
| deepseek-ai/DeepSelect | [`e90f113014a2b8ad49082ecc4829c4511b1e9c13`](https://github.com/deepseek-ai/DeepSelect/commit/e90f113014a2b8ad49082ecc4829c4511b1e9c13) | wheel 版本内的 `e90f113` 与 [DeepInfer 子模块记录](https://github.com/deepseek-ai/DeepInfer/tree/cdd32f0ce5827ccdb817745d961d27c5353ec61e/vendor) 对应 |
| deepseek-ai/TileKernels | [`370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18`](https://github.com/deepseek-ai/TileKernels/commit/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18) | `2.2.0` 对照提交。wheel 未写入 commit，除自动生成的 `_version.py` 外，144 个 Python 文件逐一与该提交一致 |
| [randgun/sglang](https://github.com/randgun/sglang/tree/dsv41-perf-1202) | [`fd5cd0a24dfc2b2a0323b6e0840e617220bb4769`](https://github.com/randgun/sglang/commit/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769) | `dsv41-perf-1202` 接口参考。安装脚本不修改 SGLang |

## 运行时调度

| 算子 | 28 核 | 32 核 |
| --- | --- | --- |
| FlashMLA 稀疏 prefill、decode 及融合算子 | 按 28 核计算步长，覆盖跨轮尾块 | 按 32 核计算步长 |
| `v41f_qkv_lora` | QKV-A 允许一核执行多个任务，Q-B 按完整列块循环分配 | 保留原 32 核排布 |
| `v41f_wv_o_proj` | 28 个物理核覆盖 32 个逻辑分片，前 4 核各多处理一片 | 每个物理核负责一片 |
| MegaMHC | 4 组 × 7 核，HC 每 16 行交错存放 | 8 组 × 4 核，HC 每 64 行交错存放 |
| MegaMoE | 常规模式使用 28 核，低延迟模式默认使用 20 核 | 默认使用 32 核 |

两种规格都直接运行投影融合内核。框架是否调用某个算子仍由框架的功能开关和调度逻辑决定。旧版本的 `patches/` 仅保留作历史参考，安装本分支无需应用这些补丁。

## 验证范围

[单算子结果与复现步骤](VALIDATION.md) 包含各用例的输入规模、参考结果和编译检查。28 核使用 Ascend 950DT 9572 实卡。32 核已做调度覆盖测试和 DeepGEMM 离线编译、链接检查，尚未做 32 核实卡精度或性能测试。本次未启动 SGLang 整机服务，也未验证 curl 和多卡通信。
