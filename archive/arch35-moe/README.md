# Ascend 950 · DeepGEMM 路由和专家算子

这两份补丁为 `sgl_kernel_npu.operators.moe` 增加 Python 接口，共用本分支已有的 [DeepGEMM-Ascend wheel](../../wheels/README.md)。它们不改变 CANN 默认实现，也不会自动切换 SGLang 的调用路径。

| 补丁 | PR 与固定提交 | 接口 |
| --- | --- | --- |
| [mega-gate.patch](mega-gate.patch) | [#1403](https://github.com/sgl-project/sgl-kernel-npu/pull/1403) · [b1688f7](https://github.com/AkiYangDev/sgl-kernel-npu/commit/b1688f7934cbc9e5d94b4429d46987a8de435840) | `bf16_mega_gate` 返回专家 ID、权重，支持图像偏置、固定路由、物理专家映射及输出直写 |
| [mega-moe.patch](mega-moe.patch) | [#1404](https://github.com/sgl-project/sgl-kernel-npu/pull/1404) · [5762dc3](https://github.com/AkiYangDev/sgl-kernel-npu/commit/5762dc343c75afcb40adbdc956ba364e99a1a8ef) | `transform_weights_for_mega_moe` 打包权重，`get_deepgemm_mega_moe_buffer` 分配工作区，`deepgemm_mega_moe` 原地写入输出 |

[单机八卡 EP8 结果与复现](#ep8) · [单卡验证](#单卡验证)

## 安装和验证

以下命令适用于 Linux、CPython 3.12、PyTorch 2.13.0 及配套的 torch-npu。先加载 CANN 开发环境。请使用空目录和独立的 Python 环境。验证只需本分支的 DeepGEMM 包，完整四包安装见[仓库说明](../../README.md)。

最后一条 pytest 命令在八卡环境会自动运行 EP8。若默认 HCCL 层没有 UBMEM 链路，请先按 [EP8](#ep8) 一节确认网络层，再为该命令指定 `DG_EP8_NETWORK_LAYER_INDEX`。

```bash
set -e
git clone --depth 1 -b 1229-kernel-ci https://github.com/vstone-w/sglang-cann93-p250-wheels.git wheels-1229
W="$PWD/wheels-1229"
P="$W/archive/arch35-moe"
(cd "$P" && sha256sum -c SHA256SUMS)
ARCH=$(uname -m)
(cd "$W/wheels" && grep -E "^[0-9a-f]{64}  $ARCH/sgl_deepgemm_ascend-" README.md | sha256sum -c -)
python3 -m pip install --no-index --no-deps --target "$PWD/dg-site" "$W/wheels/$ARCH"/sgl_deepgemm_ascend-*.whl
export PYTHONPATH="$PWD/dg-site:${PYTHONPATH:-}"

git clone --filter=blob:none https://github.com/sgl-project/sgl-kernel-npu.git kernel
cd kernel
git checkout --detach ec403c1acd4684c88c619376c04c4b120034b5bc
git apply --index -C1 "$P/mega-gate.patch"
git apply --index -C1 "$P/mega-moe.patch"
test "$(git write-tree)" = f15be8d8e9b1830fb7ba2cb3c7dc7066c9f4172b

python3 setup.py --arch-version 3510 --ops transfer_mamba_state --without-third-party -j 4
python3 -m pip install --no-index --no-deps --target "$PWD/kernel-site" output/sgl_kernel_npu-*.whl
export PYTHONPATH="$PWD/kernel-site:$PYTHONPATH"
export TORCH_USE_RTLD_GLOBAL=1
python3 -m pytest -q -s --enable-perf=false \
  tests/python/operators/moe/test_bf16_mega_gate.py \
  tests/python/operators/moe/test_deepgemm_mega_moe.py
```

两份补丁可单独应用。若只用一份，跳过另一条 `git apply`、合并树校验和相应的测试文件。两份都用时，顺序可互换。`-C1` 允许两个补丁在同一导出文件的相邻位置添加接口，最后用 `git write-tree` 校验整个合并结果。

上面的 `--ops` 只选一个宿主侧原生算子来构建最小验证包。两个 Python 接口随包安装，实际计算使用外部 DeepGEMM。这个最小包只用于上述用例。需要完整 SGLang 算子集时，按[仓库构建指南](https://github.com/sgl-project/sgl-kernel-npu/blob/ec403c1acd4684c88c619376c04c4b120034b5bc/docs/build_zh.md)在干净源码目录构建完整 wheel。

## EP8

**单机 8 张 950DT，每卡 28 个 AI Core。** Linux aarch64，CPython 3.12，CANN 9.3.0.P250，torch 2.13.0+cpu，torch-npu 2.13.0.post1，DeepGEMM `ee7cdcca806a`。使用 PR 对应的 Python 源码和镜像预装的 `sgl_kernel_npu` 原生库。以下都是算子测试，未启动 SGLang 服务。

这台机器默认选中的 HCCL layer 2 没有 UBMEM 链路，首次分配工作区时报告 `No UBMEM link`。按 [DeepGEMM 的 EP8 选层逻辑](https://github.com/vstone-w/DeepGEMM-Ascend/blob/ee7cdcca806ade7a64596f83b50eb84c81cde285/csrc/backends/hccl.hpp#L133-L142)，本次指定第一个网络层。其他拓扑请先确认链路。该设置仅用于下列验证命令。

### MegaMoE 独立测试

在上述 kernel 源码根目录执行。已应用 #1404 即可运行此用例。若八卡机器直接运行前面的合并测试，且遇到相同的链路选择问题，可同样设置该环境变量。

```bash
DG_EP8_NETWORK_LAYER_INDEX=0 python3 -m pytest -q -s --disable-warnings --tb=short -rs \
  tests/python/operators/moe/test_deepgemm_mega_moe.py -k 8
```

**1 passed, 1 deselected**。`-k 8` 只选择 EP8。384 个路由专家，每 rank 48 个，1 个共享专家，Top-6，H=5120，I=2304。`low_latency=False`，缩放 0 和 1.5 时，各 rank 的 BF16 输出与独立参考逐元素一致。

| 每 rank 输入行数 | rank 0 同步调用中位数 |
| ---: | ---: |
| 1 | 77.64 µs |
| 288 | 238.86 µs |

预热 5 次，每次调用后同步设备，报告 rank 0 的 21 次主机计时中位数。计时使用缩放 1.5，排除权重打包、分配和输入准备。[原始日志](ep8.log)和下文截图均来自该次测试，截图在测试结束后用控制台回看日志时采集。

![EP8 终端输出](ep8.png)

### 新旧调用对照

同时应用两个补丁后，从 kernel 源码根目录执行。`P` 沿用上面的归档目录。两个脚本仅在 28 核 EP8 上运行。

```bash
D=$(mktemp -d)
curl -fsSL https://raw.githubusercontent.com/sgl-project/sglang/542ee85290a11bedebc226588ec96f9aa3975d40/python/sglang/kernels/ops/moe/mega_gate.py -o "$D/legacy_gate.py"
echo "e57fe66a9638a464060e657338f3d6301ffc88644756331612952ca1b04ade21  $D/legacy_gate.py" | sha256sum -c -
(
  export PYTHONPATH="$PWD:$D:$PYTHONPATH"
  export DG_EP8_NETWORK_LAYER_INDEX=0
  torchrun --standalone --nproc-per-node=8 "$P/probe8.py"
  torchrun --standalone --nproc-per-node=8 "$P/boundaries.py"
)
```

- [路由对照脚本](probe8.py)使用 #61681 的 `542ee852` 算子入口和 DeepGEMM 的原生 MegaMoE 调用作基线。1 行 Decode、288 行混合图像掩码和 17 行固定路由加物理映射分别在 Top-K 和 Combine 阶段缩放。共 6 组，8 个 rank 的 ID、权重和 BF16 输出完全相同，验证了输出缓冲区直写。[完整输出](parity8.log)
- [边界脚本](boundaries.py)在共享底层存储的工作区视图上验证两种模式。各 rank 均为 1 行时使用 `low_latency=None`。行数为 `[4097, 4096, 1025, 1, 0, 33, 257, 2048]` 时使用 `low_latency=False`，含一个空 rank。两组原生调用、封装调用和 BF16 参考结果均一致。[完整输出](bound8.log)

![回看路由与工作区边界对照](ep8-parity.png)

## 单卡验证

2026-12-31，Linux aarch64，Ascend 950DT，32 AI cores，CANN 9.3.0.P250，torch 2.13.0+cpu，torch-npu 2.13.0.post1。DeepGEMM 为本分支 `ee7cdcca806a` 的 `cann92.nosyrk` 包，ARM64 文件的 SHA-256 为 `9f42e785cbdf63f46ad30a7d9ab896088536ca1f1e9b46c8fe39001ffa55cc24`。八卡数据见 [EP8](#ep8)。

| 验证方式 | 结果 | 输出 |
| --- | --- | --- |
| MegaGate 独立源码，使用镜像已有原生库 | 4 项通过，比较 Torch 参考并验证直写地址 | [控制台输出](gate.log) · [性能 CSV](gate.csv) |
| MegaMoE 独立源码，使用镜像已有原生库 | EP1 通过，缩放 0 和 1.5 的 BF16 输出与解析参考逐元素一致 | [控制台输出](moe.log) |
| 两补丁合并构建并安装最小 wheel | 延迟导入通过，5 项通过，1 项因单卡环境跳过 | [构建末段](build.txt) · [安装后测试](combined.log) |

单卡运行时跳过 EP8。测试包含计算和路由验证，未运行整模型精度或服务吞吐。下方为运行结束后在 Windows 终端读取原始日志的截图。

### MegaGate

H=5120、384 个专家、Top-6。1 行无偏置为 5.060 µs，128 行带 FP32 偏置为 7.302 µs。按仓库工具的统计口径，预热 5 次，采集 5 次，取 NPU 任务平均耗时之和。采集器提示 ACL 到 NPU 的关联事件缺失，因此这里仅引用设备任务数据。

```bash
python3 -m pytest -q -s tests/python/operators/moe/test_bf16_mega_gate.py --prof-dir=prof --csv-path=gate.csv
```

![回看 MegaGate 原始输出](gate.png)

### MegaMoE

EP1，每 rank 48 个专家，H=5120、I=2304、Top-6，1 个共享专家，使用通用路径。权重打包和输入准备在计时区间外。独立测试预热 5 次，每次调用后同步 NPU，21 次的主机计时中位数分别为 72.71 µs（1 行）和 202.42 µs（288 行）。与上面的设备任务口径不同。

![回看 MegaMoE 原始输出](moe.png)
