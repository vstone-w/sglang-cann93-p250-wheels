# Ascend 950 · 1224 ARM64 算子包

28 核和 32 核设备共用以下四个 wheel。适用环境为 Linux aarch64、CPython 3.12、PyTorch 2.13.0 和配套的 torch_npu 2.13。

| 下载 | 版本 | 用途 |
| --- | --- | --- |
| [DeepSelect](./deep_select-1.1.0%2Be90f113.20261222.63804-cp312-cp312-linux_aarch64.whl) | `1.1.0+e90f113.20261222.63804` | 稀疏注意力的 Top-K 选择 |
| [FlashMLA](./flash_mla-1.0.0%2Bd19c68a-cp310-abi3-linux_aarch64.whl) | `1.0.0+d19c68a` | 稀疏注意力 prefill、decode 和融合算子 |
| [DeepGEMM](./sgl_deepgemm_ascend-0.1.6%2Bsgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl) | `0.1.6+sgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk` | MegaGate、MegaMHC、MegaMoE 和 V4.1 融合投影 |
| [TileKernels](./tile_kernels-2.2.0-py3-none-any.whl) | `2.2.0` | Engram 和 mHC 算子 |

**DeepGEMM 默认使用 CANN 9.2.0 和 9.3.0.P250 共用的 [`e6f54c1`](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3)。** CANN 9.2 缺少 `aclnnGemmSyrk`，因此共用包不提供 `batched_syrk`。需要该接口的 CANN 9.3 用户可单独选择[归档完整版](../archive/deepgemm-1283/README.md)。两版都提供 `deep_gemm`，同一环境只安装一版。

## 安装与检查

在仓库根目录执行。先在服务所用的 Python 环境准备 `apache-tvm-ffi==0.1.12` 和 `tilelang==0.1.15`。依赖已齐全时跳过第一条命令。[安装脚本](../install.sh) 只安装上表四个包，使用 `--no-deps`，不会调整镜像里的 FFI 或 TileLang。

```bash
python3 -m pip install 'apache-tvm-ffi==0.1.12' 'tilelang==0.1.15'
bash install.sh
export TORCH_USE_RTLD_GLOBAL=1
python3 - <<'PY'
import deep_gemm as dg
import deep_select, flash_mla, tile_kernels

assert dg.__version__.endswith("e6f54c1d3b4e.torch2.13.0.cann92.nosyrk")
assert all(callable(getattr(dg, name)) for name in ("bf16_mega_gate", "mega_mhc", "fp8_fp4_mega_moe"))
print(dg.__version__, dg.__file__)
PY
```

如已有旧版 `deep-gemm`，可按[独立目录安装说明](../README.md#安装)使用 `--target`。共用版的[实卡验证记录](../archive/deepgemm-1283/README.md)覆盖 MegaGate 和 EP8 共享专家 MegaMoE。历史完整版的整机验证见 [VALIDATION.md](../VALIDATION.md)。

## SHA-256

`install.py` 直接读取下面的 `sha256` 代码块。更新 wheel 时请同步修改对应行，校验值和文件名之间保留两个空格。只校验文件、不安装时，可在仓库根目录执行 `bash install.sh --dry-run --cores 28` 或 `bash install.sh --dry-run --cores 32`。

```sha256
98f8fb4210f845513f6e39c909de4a6768b0f9df38b574b8ebc87266d137b3c2  deep_select-1.1.0+e90f113.20261222.63804-cp312-cp312-linux_aarch64.whl
99be34162ab41f46173a456eb400c69986311f0bb36e3ef79b71c60a814038cc  flash_mla-1.0.0+d19c68a-cp310-abi3-linux_aarch64.whl
91cbc405654ab7006d403316d201742b356e98d7d83e711bbc725745ef945e88  sgl_deepgemm_ascend-0.1.6+sgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl
a4461154cf211797541842365b5847c3aaedc420211e169a5135e5a51a49adda  tile_kernels-2.2.0-py3-none-any.whl
```
