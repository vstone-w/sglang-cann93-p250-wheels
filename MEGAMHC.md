> 本页存档的是 main 分支的旧版分核方案。1224 版请按 [README](README.md) 安装，并参考[单算子验证](VALIDATION.md)。请勿将下文的旧补丁应用到 1224 版。

# 在 Ascend 950 上验证 28 核 MegaMHC

此版本将 MegaMHC 的 28 核内核和 SGLang 的调度改动分开交付。安装与启用见 [README](README.md)。调度补丁适用于 [randgun/sglang 的 fd5cd0a2](https://github.com/randgun/sglang/tree/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769)，保留 4 路 mHC、隐藏维度 5120、非 CP Prefill、非 batch invariant 和可融合层间边界的检查。

## 实现

- [DeepGEMM 补丁](patches/deepgemm-aic28.patch)基于 [DeepGEMM-Ascend 1b1409a](https://github.com/deepseek-ai/DeepGEMM-Ascend/commit/1b1409addfbec74221f8a5ee9892df48b5b3be38)，包含原 28 核构建的 P250 接口、运行时核数及调度改动。仅改变 MegaMHC 自身的核数常量。4 个 K 分片各用 7 个 AIC，每个 AIC 对应 2 个 AIV。
- 同一 AIV 的相邻 HC 统计写入相隔 112 或 224 行。HC 以 16 行为组交错存放各分片的结果，读写都使用同一布局，预归一化矩阵保留 64 行分组。单块覆盖 1792 个 token。
- [SGLang 补丁](patches/sglang-aic28.patch)检查运行时核数和 `deep_gemm.MEGA_MHC_NUM_SMS`。旧版 28 核包缺少标记，自动回到原有实现。新版本支持通过 `SGLANG_NPU_MEGA_MHC_AIC28=0` 关闭 28 核融合，需重启服务并重新捕获图。

## 算子验证

在 CANN 9.3.0.P250 20261223、PyTorch 2.13.0、torch_npu 2.13.0.post1+dev20261216 上，使用[上游测试代码](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/1b1409addfbec74221f8a5ee9892df48b5b3be38/tests/test_mega_mhc.py)的 PyTorch 参考实现和阈值。29 个 BF16 输出用例及 10 个 BF16 和 FP8 联合输出用例全部通过。覆盖 1 到 3585 行、尾块、跨块、两种缩放因子布局、相同输入重复执行和重复行。所有测量项的最大 `calc_diff` 为 1.1921e-7。FP8 输出阈值为 2e-4，其余为 5e-5。该差异值按张量整体计算，不能解释为逐元素最大绝对误差。上游接口、输入保护、图回放与多流检查通过。

## 服务验证

**新版 28 核 wheel 已通过单卡算子验证，8 卡 SGLang 端到端验证尚未完成。** 使用新包的服务在开始发送聊天请求前已停止，尚无可报告的新版 curl 结果或性能增益。

原版 28 核基线在 `fd5cd0a2` 上通过 9 条聊天请求，压测预热期间中断。此结果仅适用于基线。

复测脚本覆盖 256 输入 / 64 输出（并发 1 和 8）与 1024 输入 / 1 输出（并发 8）。每组先预热，再运行 3 轮。比较脚本核对两组请求摘要和实际 token 数。比较结果时还需检查缓存命中量和投机验证次数。

## 复现

在本仓库根目录，按下列步骤获取原版源码并应用补丁。生成的 wheel 与本仓库的 28 核包采用相同的源码版本和构建选项。临时构建路径和打包时间可能不同。

```bash
export DG_TEST_SRC="$PWD/DeepGEMM-Ascend"
git clone https://github.com/deepseek-ai/DeepGEMM-Ascend.git "$DG_TEST_SRC"
git -C "$DG_TEST_SRC" fetch --no-tags origin 1b1409addfbec74221f8a5ee9892df48b5b3be38
git -C "$DG_TEST_SRC" checkout 1b1409addfbec74221f8a5ee9892df48b5b3be38
git -C "$DG_TEST_SRC" submodule update --init third-party/deep-jit third-party/magic_enum
git -C "$DG_TEST_SRC" apply "$PWD/patches/deepgemm-aic28.patch"
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
driver=/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH="$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH"
(
  cd "$DG_TEST_SRC"
  unset DG_JIT_CACHE_DIR DG_JIT_DEBUG DG_JIT_DUMP_ASM DG_JIT_KERNEL_DEBUG_INFO
  unset DG_JIT_LAUNCH_TIMEOUT DG_JIT_PRINT_COMPILER_COMMAND DG_JIT_PRINT_LOAD_TIME
  CC=gcc-13 CXX=g++-13 MAX_JOBS=1 DG_USE_LOCAL_VERSION=0 DG_SKIP_BUILD=0 python3 setup.py bdist_wheel
)
```

已安装本仓库新版 28 核 wheel 后，从本仓库根目录运行以下命令。测试从 `DG_TEST_SRC/tests` 导入上游参考函数，请保持该变量指向上一步的源码目录。

```bash
export TORCH_USE_RTLD_GLOBAL=1
ASCEND_RT_VISIBLE_DEVICES=0 python3 tools/check_mhc28.py
```

服务性能复测使用本机 `127.0.0.1:36010/generate` 的流式接口。在两次启动间保持模型、服务参数、预热和输入不变，分别创建新结果目录。测试运行时会保存计时、计数与哈希。

```bash
# 基线服务就绪后
python3 tools/bench_mhc28.py baseline
# 切换到新 wheel 和打好补丁的服务并等待就绪后
python3 tools/bench_mhc28.py candidate
python3 tools/compare_mhc28.py baseline candidate
```

上游许可随补丁一同提供。[DeepGEMM-Ascend](patches/DeepGEMM-LICENSE) 和 [SGLang](patches/SGLang-LICENSE) 分别保留原项目许可。
