# Ascend 950 · DeepGEMM 路由和专家算子

这两份补丁为 `sgl_kernel_npu.operators.moe` 增加 Python 接口，共用本分支已有的 [DeepGEMM-Ascend wheel](../../wheels/README.md)。它们不改变 CANN 默认实现，也不会自动切换 SGLang 的调用路径。

| 补丁 | PR 与固定提交 | 接口 |
| --- | --- | --- |
| [mega-gate.patch](mega-gate.patch) | [#1403](https://github.com/sgl-project/sgl-kernel-npu/pull/1403) · [b1688f7](https://github.com/AkiYangDev/sgl-kernel-npu/commit/b1688f7934cbc9e5d94b4429d46987a8de435840) | `bf16_mega_gate` 返回专家 ID、权重，支持图像偏置、固定路由、物理专家映射及输出直写 |
| [mega-moe.patch](mega-moe.patch) | [#1404](https://github.com/sgl-project/sgl-kernel-npu/pull/1404) · [5762dc3](https://github.com/AkiYangDev/sgl-kernel-npu/commit/5762dc343c75afcb40adbdc956ba364e99a1a8ef) | `transform_weights_for_mega_moe` 打包权重，`get_deepgemm_mega_moe_buffer` 分配工作区，`deepgemm_mega_moe` 原地写入输出 |

## 安装和验证

以下命令适用于 Linux、CPython 3.12、PyTorch 2.13.0 及配套的 torch-npu。先加载 CANN 开发环境。请使用空目录和独立的 Python 环境。验证只需本分支的 DeepGEMM 包，完整四包安装见[仓库说明](../../README.md)。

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

## 真机结果

2026-12-31，Linux aarch64，Ascend 950DT，32 AI cores，CANN 9.3.0.P250，torch 2.13.0+cpu，torch-npu 2.13.0.post1。DeepGEMM 为本分支 `ee7cdcca806a` 的 `cann92.nosyrk` 包，ARM64 文件的 SHA-256 为 `9f42e785cbdf63f46ad30a7d9ab896088536ca1f1e9b46c8fe39001ffa55cc24`。本次未重新验证 x86_64、28 核或 CANN 9.2。

| 验证方式 | 结果 | 输出 |
| --- | --- | --- |
| MegaGate 独立源码，使用镜像已有原生库 | 4 项通过，比较 Torch 参考并验证直写地址 | [控制台输出](gate.log) · [性能 CSV](gate.csv) |
| MegaMoE 独立源码，使用镜像已有原生库 | EP1 通过，缩放 0 和 1.5 的 BF16 输出与解析参考逐元素一致 | [控制台输出](moe.log) |
| 两补丁合并构建并安装最小 wheel | 延迟导入通过，5 项通过，1 项因单卡环境跳过 | [构建末段](build.txt) · [安装后测试](combined.log) |

单卡环境跳过了 EP8，以上结果不覆盖跨卡通信。测试包含计算和路由验证，未运行整模型精度或服务吞吐。下方为运行结束后在 Windows 终端读取原始日志的截图。

### MegaGate

H=5120、384 个专家、Top-6。1 行无偏置为 5.060 µs，128 行带 FP32 偏置为 7.302 µs。按仓库工具的统计口径，预热 5 次，采集 5 次，取 NPU 任务平均耗时之和。采集器提示 ACL 到 NPU 的关联事件缺失，因此这里仅引用设备任务数据。

```bash
python3 -m pytest -q -s tests/python/operators/moe/test_bf16_mega_gate.py --prof-dir=prof --csv-path=gate.csv
```

![回看 MegaGate 原始输出](gate.png)

### MegaMoE

EP1，每 rank 48 个专家，H=5120、I=2304、Top-6，1 个共享专家，使用通用路径。权重打包和输入准备在计时区间外。独立测试预热 5 次，每次调用后同步 NPU，21 次的主机计时中位数分别为 72.71 µs（1 行）和 202.42 µs（288 行）。与上面的设备任务口径不同。

![回看 MegaMoE 原始输出](moe.png)
