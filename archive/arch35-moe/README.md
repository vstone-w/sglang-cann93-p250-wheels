# Ascend 950 · DeepGEMM 路由和专家算子

这两份补丁为 `sgl_kernel_npu.operators.moe` 增加 Python 接口，共用本分支已有的 [DeepGEMM-Ascend wheel](../../wheels/README.md)。它们不改变 CANN 默认实现，也不会自动切换 SGLang 的调用路径。

| 补丁 | PR 与固定提交 | 接口 |
| --- | --- | --- |
| [mega-gate.patch](mega-gate.patch) | [#1403](https://github.com/sgl-project/sgl-kernel-npu/pull/1403) · [9b29eb9](https://github.com/AkiYangDev/sgl-kernel-npu/commit/9b29eb99e8b628d60909f3d2323e31997892ba98) | `bf16_mega_gate` 返回专家 ID、权重，支持图像偏置、固定路由、物理专家映射及输出直写 |
| [mega-moe.patch](mega-moe.patch) | [#1404](https://github.com/sgl-project/sgl-kernel-npu/pull/1404) · [665a790](https://github.com/AkiYangDev/sgl-kernel-npu/commit/665a790c6d9b3c73b12598e425919e47da9c8fbd) | `transform_weights_for_mega_moe` 打包权重，`get_deepgemm_mega_moe_buffer` 分配工作区，`deepgemm_mega_moe` 原地写入输出 |

[单机八卡 EP8 结果与复现](#ep8) · [单卡验证](#单卡验证)

## 安装和验证

以下命令适用于 Linux、CPython 3.12、PyTorch 2.13.0 及配套的 torch-npu。先加载 CANN 开发环境。请使用空目录和独立的 Python 环境。验证只需本分支的 DeepGEMM 包，完整四包安装见[仓库说明](../../README.md)。

默认测试只运行单卡用例。EP8 和异常输入用例都标为 `extra_checks`，下文给出单独运行的命令。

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
git checkout --detach de23d88db4f1ee0b50fca1d81fd4691070e10102
git apply --index -C1 "$P/mega-gate.patch"
git apply --index -C1 "$P/mega-moe.patch"
test "$(git write-tree)" = fbba71b7ca35edc1eeff5d28708da2bef17bdd48

python3 setup.py --arch-version 3510 --ops transfer_mamba_state --without-third-party -j 4
python3 -m pip install --no-index --no-deps --target "$PWD/kernel-site" output/sgl_kernel_npu-*.whl
export PYTHONPATH="$PWD/kernel-site:$PYTHONPATH"
export TORCH_USE_RTLD_GLOBAL=1
python3 -m pytest -q -s --impl=deep_gemm --enable-perf=false \
  tests/python/operators/moe/test_bf16_mega_gate.py \
  tests/python/operators/moe/test_deepgemm_mega_moe.py
```

两份补丁可单独应用。若只用一份，跳过另一条 `git apply`、合并树校验和相应的测试文件。两份都用时，顺序可互换。`-C1` 允许两个补丁在同一导出文件的相邻位置添加接口，最后用 `git write-tree` 校验整个合并结果。

上面的 `--ops` 只选一个宿主侧原生算子来构建最小验证包。两个 Python 接口随包安装，实际计算使用外部 DeepGEMM。这个最小包只用于上述用例。需要完整 SGLang 算子集时，按[仓库构建指南](https://github.com/sgl-project/sgl-kernel-npu/blob/de23d88db4f1ee0b50fca1d81fd4691070e10102/docs/build_zh.md)在干净源码目录构建完整 wheel。

## EP8

**单机 8 张 950DT，每卡 28 个 AI Core。** Linux aarch64，CPython 3.12，CANN 9.3.0.P250，torch 2.13.0+cpu，torch-npu 2.13.0.post1，DeepGEMM `ee7cdcca806a`。独立测试使用各自 PR 的 Python 源码和镜像预装的 `sgl_kernel_npu` 原生库。新旧调用对照使用上面两个补丁合并构建的最小 wheel。以下都是算子测试，未启动 SGLang 服务。

这台机器默认选中的 HCCL layer 2 没有 UBMEM 链路，首次分配工作区时报告 `No UBMEM link`。按 [DeepGEMM 的 EP8 选层逻辑](https://github.com/vstone-w/DeepGEMM-Ascend/blob/ee7cdcca806ade7a64596f83b50eb84c81cde285/csrc/backends/hccl.hpp#L133-L142)，本次指定第一个网络层。其他拓扑请先确认链路。该设置仅用于下列验证命令。

### MegaMoE 独立测试

在 kernel 源码根目录执行。只应用 #1404 也可运行。以下命令同时选择 EP1 和 EP8，单独跑 EP8 时将 `-m 'extra_checks or not extra_checks'` 换成 `-m extra_checks -k ep8`。

```bash
DG_EP8_NETWORK_LAYER_INDEX=0 python3 -m pytest -q -s --tb=short --disable-warnings \
  tests/python/operators/moe/test_deepgemm_mega_moe.py -m 'extra_checks or not extra_checks'
```

**2 passed**。每 rank 48 个路由专家，1 个共享专家，Top-6，H=5120，I=2304，`low_latency=False`。共享专家向每列贡献 0.75，路由专家 i 只向第 i 列贡献 `0.75 × 权重 × 缩放`，可检出专家错位。无效槽位保留非零权重。缩放 0 和 1.5 下所有 BF16 输出与独立参考逐元素一致。EP8 还覆盖 rank 0 为 0 行、其余各为 7 行的情况。

| 每 rank 输入行数 | EP1 同步调用中位数 | EP8 rank 0 同步调用中位数 |
| ---: | ---: | ---: |
| 1 | 70.30 µs | 79.13 µs |
| 288 | 214.40 µs | 238.20 µs |

预热 5 次，每次调用后同步设备，报告 rank 0 的 21 次主机计时中位数。计时使用缩放 1.5，排除权重打包、分配和输入准备。[原始日志](moe.log)包含 EP1 和 EP8。下方截图均为测试结束后通过 Windows 控制台回看原始日志时采集。

![回看 MegaMoE 单卡和八卡输出](moe.png)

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

2026-12-31，设备和运行环境同 [EP8](#ep8)。本分支 DeepGEMM ARM64 wheel 的 SHA-256 为 `9f42e785cbdf63f46ad30a7d9ab896088536ca1f1e9b46c8fe39001ffa55cc24`。

| 验证方式 | 结果 | 输出 |
| --- | --- | --- |
| MegaGate 独立源码 | 4 个主用例通过，图像参数不成对、输出 ID 与逻辑 ID 部分重叠的 2 个异常用例通过 | [原始日志](gate.log) · [性能 CSV](gate.csv) |
| MegaMoE 独立源码 | EP1 与独立参考逐元素一致 | [原始日志](moe.log) |
| 两补丁合并构建并安装最小 wheel | 导入 moe 未提前加载 DeepGEMM，显式选择 `deep_gemm` 后 5 项通过，3 项额外测试未选中 | [构建末段](build.txt) · [安装后测试](combined.log) |

最小环境缺少注意力和索引 DSL 算子使用的 `cannbot-dsl`，导入时有提示。以上用例不涉及这些算子。未运行整模型精度或服务吞吐。

### MegaGate

H=5120、384 个专家、Top-6。1 行无偏置为 5.048 µs，128 行带 FP32 偏置为 8.576 µs。按仓库工具的统计口径，预热 5 次，采集 5 次，取 NPU 任务平均耗时之和。采集器提示 ACL 到 NPU 的关联事件缺失，因此这里只引用设备任务数据。

```bash
G=tests/python/operators/moe/test_bf16_mega_gate.py
python3 -m pytest -q -s --tb=short --disable-warnings "$G" --prof-dir=prof --csv-path=gate.csv
python3 -m pytest -q -s --tb=short --disable-warnings "$G" -m extra_checks --enable-perf=false
```

![回看 MegaGate 原始输出](gate.png)

历史文件 `ep8.log` 和 `ep8.png` 对应 [早期提交的独立验证](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/751d5e07a99de3cc7e15dc1653dcfcf7072119bf/archive/arch35-moe)。本次结果以 `moe.log` 和 `moe.png` 为准。
