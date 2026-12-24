# 1224 完整版验证

## SGLang 性能分支

28 核 Ascend 950DT 9572 八卡服务已通过两条 curl 检查。32 核通过离线编译、链接检查，服务结果待确认。本轮只做服务冒烟和算子精度检查，未跑性能压测。

- [`randgun/sglang@fd5cd0a`](https://github.com/randgun/sglang/commit/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769)，分支 `dsv41-perf-1202`，干净检出，未修改框架。使用 `DeepSeek-V4.1-Flash-1017`，模型别名 `dsv4`。
- P250 的 `20261223` 镜像，TP8、Attention DP8、EP8、DSpark 5 个草稿 token、块大小 4、Encoder SWA bounded replay。主模型与草稿模型均捕获 `1,2,4,6,8,10,12,16` 八档图。
- 28 核启动沿用 `ascend_ops`，prefill 走 `alltoallv`，decode 走 `low_latency`。日志记录 `fused_op_provider='cann'` 和 `target_shared_expert=False`。实际进程从本次安装目录加载了 `deep_gemm/_C`。本次 28 核 curl 不覆盖 MegaMoE 共享专家融合，也不代表框架触发了每个 28 核融合算子。
- `POST /v1/chat/completions`，`temperature=0`、`stream=false`。校验最终 `message.content` 和停止原因。第一题沿用默认思考配置，第二题传入 `chat_template_kwargs.thinking=false`。

| 问题 | HTTP | 最终回复 | finish_reason |
| --- | --- | --- | --- |
| 请计算 36 除以 4。只输出结果数字。 | 200 | `9` | `stop` |
| 中国的首都是哪座城市？只输出城市名，不要解释。 | 200 | `北京` | `stop` |

```bash
curl --fail --noproxy '*' http://127.0.0.1:36053/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4","messages":[{"role":"user","content":"请计算 36 除以 4。只输出结果数字。"}],"temperature":0,"max_tokens":1024,"stream":false}'
curl --fail --noproxy '*' http://127.0.0.1:36053/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4","messages":[{"role":"user","content":"中国的首都是哪座城市？只输出城市名，不要解释。"}],"chat_template_kwargs":{"thinking":false},"temperature":0,"max_tokens":120,"stream":false}'
```

## 核验范围

测试源码 [`c9e670fb7ff9`](https://github.com/vstone-w/DeepGEMM-Ascend-full/commit/c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5) 与分发包源码一致。28 核实机使用首轮构建，SHA-256 为 `96b4d3ca110f0f9b01512651e388b97da20394d4102823428af808973463707d`。为去除编译器记录的本机绝对路径，在同一镜像的通用目录重新构建。两个包的 Python 文件和全部 49 个 DeepGEMM JIT 头文件逐字节相同，原生扩展及其 RECORD 不同。分发包 SHA-256 为 `e6a273cb5985dcd45c62934fad6ff2f948cb013d8768a2a4ab6c151db4131b5a`。重编包已通过独立安装、导入、原生接口及头文件校验。

| 位置 | 内容 | 检查结果 |
| --- | --- | --- |
| 28 核单卡 | MegaMHC，H=5120，M=1、17、65、113。BF16、FP4、FP8、双量化、行和列布局 | 8/8，最大报告差异 1.371e-6，旧 FP8 参数逐位相同 |
| 28 核单卡 | MegaGate，M=1、16 | 2/2，最大差异 1.377e-14 |
| 28 核单卡 | `v41f_qkv_lora`，M=4、17、129，N=32768 或 36864 | 3/3，报告差异为 0 |
| 28 核单卡 | `v41f_wv_o_proj`，M=4、17、129 | 3/3，最大差异 2.877e-10 |
| 28 核单 rank | MegaMoE，4 token、8 个路由专家、top-6、1 个共享专家，`shared_routed_post_scale` 依次为 `None, 0, 1, 1.5` | 4/4，与 CPU BF16 参考值完全相同，仅覆盖本地 MTE 算术 |
| 28 和 32 核离线 | 每种核数编译及链接 6 组 QKV、3 组 WV/O、6 组 MegaMHC，目标 `dav-3510` | 30/30 |

各差异按照上游各算子的检查函数报告，不同算子数值不直接比较。单 rank 结果不覆盖跨卡通信。对照[上一版的验证记录](https://github.com/vstone-w/sglang-cann93-p250-wheels/blob/79aead514795fee7852bb52e43c175c507a97aa4/VALIDATION.md)可查未更换的 FlashMLA 测试。

## 复现算子检查

先按 [README](README.md) 安装。在 wheel 仓库根目录执行以下命令，`ASCEND_RT_VISIBLE_DEVICES` 选择一张空闲卡。运行时从已安装的包导入 `deep_gemm`。

```bash
set -e
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export TORCH_USE_RTLD_GLOBAL=1 ASCEND_RT_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:$LD_LIBRARY_PATH"
git clone https://github.com/vstone-w/DeepGEMM-Ascend-full.git build-dg
git -C build-dg checkout --detach c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5
for op in mhc gate qkv wv; do python3 build-dg/tests/check_full_ascend.py "$op"; done
HCCL_SOCKET_IFNAME=lo python3 tools/check_moe_1224.py
python3 tools/compile_1224.py
```

## 从源码构建完整 DeepGEMM

在上方 `build-dg` 检出目录内执行。上游 `setup.py` 另有 POD 包构建逻辑，完整发行版请使用以下两个脚本。

```bash
cd build-dg
git submodule update --init third-party/deep-jit third-party/magic_enum
export CC=gcc-13 CXX=g++-13 MAX_JOBS=1
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 scripts/sglang_full/build_deepgemm.py . dist
TORCH_DEVICE_BACKEND_AUTOLOAD=1 python3 scripts/sglang_full/verify_deepgemm.py . dist/sgl_deepgemm_ascend-*.whl
```
