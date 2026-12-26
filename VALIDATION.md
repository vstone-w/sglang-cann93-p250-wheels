# 1224 历史验证 · CANN 9.3.0.P250 完整版

本文记录 DeepGEMM `c9e670f` 完整版的测试。当前 `install.sh` 使用 `e6f54c1` 共用版，其验证范围见[共用版记录](archive/deepgemm-1283/README.md)。

## SGLang 性能分支

28 核 Ascend 950DT 9572 八卡 DSpark 服务通过两条 curl 检查。32 核 Ascend 950DT 9582 使用分发包，通过 29 项单卡检查。EP8 共享专家测试停在建链阶段，尚无精度结论。32 核仅做算子测试，未启动模型服务。本轮只做服务冒烟和算子精度检查，未跑性能压测。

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

### MegaGate 开关

这个版本的完整版 wheel 导出 `deep_gemm.bf16_mega_gate`。28、32 核均直接运行了 M=1 和 16 的算子检查。上面的 28 核服务没有设置 `SGLANG_OPT_DEEPGEMM_MEGA_GATE`，采用[框架默认值 False](https://github.com/randgun/sglang/blob/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769/python/sglang/srt/environ.py#L1771-L1777)，curl 结果只代表该配置。

复现分支的 [DSpark 解码压测](https://github.com/randgun/sglang/blob/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769/scripts/sglang_cann93_benchmark/dsv41_decode_offline.sh#L82) 时，可在启动进程前设置 `export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1`。运行时还会检查[路由层、输入布局与行数](https://github.com/randgun/sglang/blob/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769/python/sglang/srt/layers/moe/mega_gate.py#L49-L114)。符合条件时调用融合路由，有可用的 DeepGEMM MegaMoE 缓冲区时还可直接写入专家编号和权重。这个开关与 [Decode 共享专家融合](https://github.com/randgun/sglang/blob/fd5cd0a24dfc2b2a0323b6e0840e617220bb4769/3rdparty/ascend/deepgemm/README.md#L38-L48) 分开控制。此处未测开启后的整机性能。

## 28 核单算子与双规格离线验证

测试源码 [`c9e670fb7ff9`](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5) 与分发包源码一致。28 核实机使用首轮构建，SHA-256 为 `96b4d3ca110f0f9b01512651e388b97da20394d4102823428af808973463707d`。为去除编译器记录的本机绝对路径，在同一镜像的通用目录重新构建。两个包的 Python 文件和全部 49 个 DeepGEMM JIT 头文件逐字节相同，原生扩展及其 RECORD 不同。分发包 SHA-256 为 `e6a273cb5985dcd45c62934fad6ff2f948cb013d8768a2a4ab6c151db4131b5a`。重编包已通过独立安装、导入、原生接口及头文件校验。

| 位置 | 内容 | 检查结果 |
| --- | --- | --- |
| 28 核单卡 | MegaMHC，H=5120，M=1、17、65、113。BF16、FP4、FP8、双量化、行和列布局 | 8/8，最大报告差异 1.371e-6，旧 FP8 参数逐位相同 |
| 28 核单卡 | MegaGate，M=1、16 | 2/2，最大差异 1.377e-14 |
| 28 核单卡 | `v41f_qkv_lora`，M=4、17、129，N=32768 或 36864 | 3/3，报告差异为 0 |
| 28 核单卡 | `v41f_wv_o_proj`，M=4、17、129 | 3/3，最大差异 2.877e-10 |
| 28 核单 rank | MegaMoE，4 token、8 个路由专家、top-6、1 个共享专家，`shared_routed_post_scale` 依次为 `None, 0, 1, 1.5` | 4/4，与 CPU BF16 参考值完全相同，仅覆盖本地 MTE 算术 |
| 28 和 32 核离线 | 每种核数编译及链接 6 组 QKV、3 组 WV/O、6 组 MegaMHC，目标 `dav-3510` | 30/30 |

各差异按照上游各算子的检查函数报告，不同算子数值不直接比较。单 rank 结果不覆盖跨卡通信。对照[上一版的验证记录](https://github.com/vstone-w/sglang-cann93-p250-wheels/blob/79aead514795fee7852bb52e43c175c507a97aa4/VALIDATION.md)可查未更换的 FlashMLA 测试。

## 32 核实卡验证

Ascend 950DT 9582 使用 [当时的 1224 分发包](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/27e75ff0cee37f7ae7a20aead55d13f15c1b0f33/wheels)。`bash install.sh --target` 自动识别 8 张卡均为 32 个 Cube 核，4 个发行包通过校验并加载到独立目录。`deep_gemm.get_num_sms()` 和 `torch.npu.get_device_properties(0).cube_core_num` 均为 32。此次只运行算子，未加载模型、启动 SGLang 或做压测。可查看[逐项结果](validation-32.txt)。

| 算子 | 输入和执行路径 | 通过数 | 最大报告差异 |
| --- | --- | ---: | ---: |
| MegaMHC | BF16、FP8、FP4、双量化及旧 FP8 参数，M=1、17、65、113 | 8/8 | 1.371e-06 |
| MegaGate | M=1、16 | 2/2 | 1.377e-14 |
| `v41f_qkv_lora` | M=4、17、129，两种输出宽度 | 3/3 | 0 |
| `v41f_wv_o_proj` | M=4、17、129 | 3/3 | 2.877e-10 |
| FlashMLA | 稀疏 prefill，3、33、17 行 | 3/3 | 2.403e-06 |
| FlashMLA | FP8 KV decode，3、17 行 | 2/2 | 2.438e-06 |
| FlashMLA | 融合 Q Norm、RoPE、稀疏 prefill、逆 RoPE、FP8 转换 | 2/2 | 0.0003537 |
| FlashMLA | 对应的融合 decode | 2/2 | 0.0003537 |
| MegaMoE | 单 rank MTE，4 个 token，8 个路由专家和 1 个共享专家 | 4/4 | BF16 逐元素相等 |

单卡用例包含 4 组共享专家缩放值 `None`、`0.0`、`1.0` 和 `1.5`，均与 CPU BF16 参考逐元素相等。DeepSelect 和 TileKernels 在本轮只检查安装与导入。

### EP8 共享专家测试未完成

同机 8 卡，384 个路由专家、1 个共享专家、top-6。计划在每个 rank 上分别使用 1 行和 64 行输入。默认 UBMEM 层在 [HcclChannelAcquire](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5/csrc/backends/hccl.hpp#L132-L156) 返回错误码 9（超时）。使用 `DG_EP8_NETWORK_LAYER_INDEX=0` 和 `HCCL_CONNECT_TIMEOUT=120` 复测时，日志显示每个 rank 的 32 条 AIV 通道仍在连接。测试结束前没有得到可比对的 EP8 输出。这些尝试不计入上面的 29 项。该设备上的结果不能推断其他 32 核机器的网络拓扑或精度。

## 复现算子检查

要复现上述结果，请先检出 [原始四包版本](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/27e75ff0cee37f7ae7a20aead55d13f15c1b0f33)，在该版本中执行 `bash install.sh`。在 wheel 仓库根目录执行以下命令，`ASCEND_RT_VISIBLE_DEVICES` 选择一张空闲卡。运行时从已安装的包导入 `deep_gemm`。

```bash
set -e
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export TORCH_USE_RTLD_GLOBAL=1 ASCEND_RT_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:$LD_LIBRARY_PATH"
git clone --branch sglang/p250-1224 https://github.com/AkiYangDev/DeepGEMM-Ascend.git build-dg
git -C build-dg checkout --detach c9e670fb7ff92e1be6aaf1075f301b6ae701d6e5
for op in mhc gate qkv wv; do python3 build-dg/tests/check_full_ascend.py "$op"; done
for op in prefill decode fused_prefill fused_decode; do python3 tools/check_1224.py "$op"; done
HCCL_SOCKET_IFNAME=lo python3 tools/check_moe_1224.py
python3 tools/compile_1224.py
```

### 复现 EP8 共享专家检查

仅在同一台机器 8 张卡均空闲时运行。下列命令沿用上方环境和源码目录。将上游 EP8 测试文件的 POD 包导入改为 `import deep_gemm`，其余计算、参考值和断言均保持原样。

```bash
sed 's/^import deep_gemm_pod as deep_gemm$/import deep_gemm/' \
  build-dg/tests/mega_moe_ep8_shared.py > build-dg/tests/check_full_ep8.py
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_BUFFSIZE=256
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=180
python3 -m torch.distributed.run --standalone --nproc-per-node=8 \
  build-dg/tests/check_full_ep8.py --rows 1 64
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
