# 1224 · ARM64 wheel 选择

Linux aarch64、CPython 3.12、PyTorch 2.13.0。两个 DeepGEMM 包都提供 `deep_gemm`，请按用途二选一，避免执行 `pip install wheels/*.whl`。

| 用途 | DeepGEMM | 校验清单 |
| --- | --- | --- |
| 在 CANN 9.2.0 和 9.3.0.P250 共用同一份 DeepGEMM | [下载共用版](https://raw.githubusercontent.com/vstone-w/sglang-cann93-p250-wheels/1224/wheels/sgl_deepgemm_ascend-0.1.6%2Bsgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl) · `e6f54c1`，不含 `batched_syrk` | [SHA256SUMS.nosyrk](SHA256SUMS.nosyrk) |
| 在 CANN 9.3.0.P250 安装整套依赖 | `c9e670f` 完整版，包含 `batched_syrk`，由 [install.sh](../install.sh) 安装 | [SHA256SUMS](SHA256SUMS) |

## 单独安装共用版

在仓库根目录执行，安装到独立目录，当前终端优先使用该目录。

```bash
(cd wheels && sha256sum -c SHA256SUMS.nosyrk) &&
site=$(mktemp -d) &&
python3 -m pip install --no-index --no-deps --target "$site" 'wheels/sgl_deepgemm_ascend-0.1.6+sgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl' &&
export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}" &&
python3 -c 'import deep_gemm as dg; print(dg.__version__, dg.__file__)'
```

版本应以 `cann92.nosyrk` 结尾。详见[源码、环境与实卡验证](../archive/deepgemm-1283/README.md)。
