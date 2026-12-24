# 1224 单算子验证

## 范围和结果

Ascend 950DT 9572，28 个 Cube 核，56 个 Vector 核，单卡。镜像、版本和源码见 [README](README.md)。在 P250 容器内通过了独立目录安装和全新虚拟环境中的 `bash install.sh`，确认四个模块均从新环境加载。两种核数安装相同的 [4 个 wheel](wheels/SHA256SUMS)。

共通过 **20 个精度用例和 1 个单卡 MegaMoE 模式一致性用例**。可查看[安装、逐项差异和编译输出摘录](validation-1224.txt)。所有上卡测试均串行执行。未运行性能压测、整机推理、curl、跨卡通信或 32 核实卡测试。

| 算子 | 输入覆盖 | 通过数 | 最大观测差异 |
| --- | --- | ---: | ---: |
| FlashMLA 稀疏预填充 | `(行数, 头数, topk)` 为 `(3,64,64)`、`(33,64,128)`、`(17,128,128)` | 3 | 2.403e-6 |
| FlashMLA FP8 KV 解码 | 3 行 64 头、17 行 128 头，topk 128 | 2 | 2.438e-6 |
| 融合 Q Norm、RoPE、稀疏预填充、逆 RoPE 和 FP8 转换 | 同上 | 2 | 3.537e-4 |
| 融合解码 | 同上，528 字节 KV 槽 | 2 | 3.537e-4 |
| `v41f_qkv_lora` | `(M,N)` 为 `(4,32768)`、`(17,36864)`、`(129,36864)` | 3 | Q 和解码后的 KV 均为 0 |
| `v41f_wv_o_proj` | `M=1,17,129`，`N=5120` | 3 | 2.877e-10 |
| MegaMHC | `H=5120`，1 行 BF16，17 行 BF16 + FP8 含行、列布局 | 3 | 1.192e-7 |
| MegaGate | `M=1,16`，`H=5120`，384 个专家，top-6 | 2 | 1.377e-14 |
| FP8×FP4 MegaMoE | 单进程 HCCL，4 个 token、8 个专家、top-6，`H=5120`，中间维度 512 | 1 | 默认、低延迟、常规调度输出逐位一致，路由计数通过 |

### 差异与判据

- FlashMLA 按 CPU FP32 参考计算，普通和融合路径均检查输出及 LSE，预填充另检查最大 logits。输出差异为 `sum((x-y)^2) / (sum(x^2)+sum(y^2))`，预填充阈值 `1e-5`，解码阈值 `5e-6`，融合输出反量化后阈值 `1e-3`。
- QKV 和 WV/O 直接调用 `deep_gemm.experimental` 融合算子，使用 [DeepGEMM 参考实现](https://github.com/vstone-w/DeepGEMM-Ascend/blob/e58ce71a5ef11345d2b57fc756f2f8aa60371284/tests/experimental/test_v41_flash.py) 对照。归一化平方差阈值 `1e-4`。QKV 同时验证未写入的 KV 槽保持原值。单条 129-token 预填充覆盖超过 128 行后切换调度的边界。
- MegaMHC 和 MegaGate 沿用对应源码的检查函数。MegaMHC 同时校验重复执行和相同输入行，MegaGate 对照 aclnn GEMM 和参考路由。表中的不同算子使用各自的度量，数值不能直接横向比较。
- MegaMoE 在单卡内对照不同调度模式。未运行多卡 DeepEP 对照，结果仅说明单卡不同调度模式一致。

### 32 核证据

Bisheng `dav-3510` 对两种核数各编译、链接 12 个实例，合计 **24/24**。每种规格覆盖 QKV 的 2 种宽度 × 3 种行块、WV/O 的 3 种行块、MegaMHC 的 BF16、双输出和跨块配置。FlashMLA 在运行时读取设备核数，CPU 测试检查两种规格的任务覆盖。上述结果不能替代 32 核实卡精度。

## 复现

在配套镜像内，从此仓的 `1224` 分支根目录执行。预先选定单张可用卡。示例使用物理卡 0。DeepGEMM 测试依赖其源码仓中的 `tests/`，已安装 wheel 时无需再从源码编译 Python 扩展。

```bash
set -e
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
driver=/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH="$driver/driver:$driver/common:$driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ASCEND_RT_VISIBLE_DEVICES=0 TORCH_USE_RTLD_GLOBAL=1 ASCEND_LAUNCH_BLOCKING=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
bash install.sh
python3 -m unittest discover -s tests

git clone --branch 1224 https://github.com/vstone-w/DeepGEMM-Ascend.git ../DeepGEMM-1224
git -C ../DeepGEMM-1224 checkout --detach e58ce71a5ef11345d2b57fc756f2f8aa60371284
export DG_TEST_SRC="$(cd ../DeepGEMM-1224 && pwd)"
for op in prefill decode fused_prefill fused_decode qkv wv mhc gate
do
    python3 tools/check_1224.py "$op"
done
python3 tools/check_1224.py qkv --boundary
python3 tools/check_1224.py wv --boundary
HCCL_SOCKET_IFNAME=lo python3 tools/check_moe_1224.py

# 只做设备代码的离线编译和链接
python3 tools/compile_1224.py
```

## 从指定提交构建

在干净的配套容器中执行，使用新的检出目录。两个仓库各生成一个 wheel。通过 `python3 -m pip show deep-gemm flash-mla` 查看已安装的发行版号和 Git 后缀。

```bash
set -e
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export TORCH_USE_RTLD_GLOBAL=1
git clone --branch 1224 https://github.com/vstone-w/FlashMLA.git build-mla
(
    cd build-mla
    git checkout --detach d19c68a0968f0588c8b4740d3c3ae7edfd20a934
    FLASH_MLA_BUILD_TARGET_PLATFORM=ASCEND ASCEND_NPU_ARCH=dav-3510 MAX_JOBS=10 python3 setup.py bdist_wheel
)
git clone --branch 1224 https://github.com/vstone-w/DeepGEMM-Ascend.git build-dg
(
    cd build-dg
    git checkout --detach e58ce71a5ef11345d2b57fc756f2f8aa60371284
    git submodule update --init third-party/deep-jit third-party/magic_enum
    CC=gcc-13 CXX=g++-13 MAX_JOBS=1 DG_USE_LOCAL_VERSION=1 DG_SKIP_BUILD=0 python3 setup.py bdist_wheel
)
```
