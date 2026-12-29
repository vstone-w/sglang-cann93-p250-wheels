# Ascend 950 · 1229-kernel-ci

按 `uname -m` 选择一列，下载该列全部四个包。每列同时适用于 28/32 核和 CANN 9.2.0、9.3.0 P250。需要 Linux、CPython 3.12 和 PyTorch 2.13.0。

| 算子包 | [x86_64](x86_64/) | [ARM64](aarch64/) |
| --- | --- | --- |
| DeepSelect | [`1.1.0+aea8eca.20261229.83103`](./x86_64/deep_select-1.1.0%2Baea8eca.20261229.83103-cp312-cp312-linux_x86_64.whl) | [`1.1.0+aea8eca.20261229.75856`](./aarch64/deep_select-1.1.0%2Baea8eca.20261229.75856-cp312-cp312-linux_aarch64.whl) |
| FlashMLA | [`1.0.0+d2b6d3f`](./x86_64/flash_mla-1.0.0%2Bd2b6d3f-cp310-abi3-linux_x86_64.whl) | [`1.0.0+d2b6d3f`](./aarch64/flash_mla-1.0.0%2Bd2b6d3f-cp310-abi3-linux_aarch64.whl) |
| DeepGEMM-Ascend | [`0.1.6+sgl.ee7cdcca806a.torch2.13.0.cann92.nosyrk`](./x86_64/sgl_deepgemm_ascend-0.1.6%2Bsgl.ee7cdcca806a.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_x86_64.whl) | [`0.1.6+sgl.ee7cdcca806a.torch2.13.0.cann92.nosyrk`](./aarch64/sgl_deepgemm_ascend-0.1.6%2Bsgl.ee7cdcca806a.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl) |
| TileKernels | [`2.2.0`](./x86_64/tile_kernels-2.2.0-py3-none-any.whl) | [`2.2.0`](./aarch64/tile_kernels-2.2.0-py3-none-any.whl) |

[安装与依赖](../README.md#安装) · [编译环境](../README.md#构建环境) · [源码提交](../README.md#源码) · [验证范围](../README.md#验证范围)

在仓库根目录运行 `bash install.sh` 自动选包。手动安装时请先准备 `tilelang==0.1.16` 和 `apache-tvm-ffi==0.1.12`，在所选架构的子目录执行 `python3 -m pip install --no-deps --force-reinstall ./*.whl`。

## SHA-256

[安装脚本](../install.py) 读取下表并按主机架构校验。TileKernels 为纯 Python wheel，两个架构分别打包，文件同名，校验值按所在目录区分。

```sha256
37f1601cae9e875a013c576a784e30d68eba630e61644ea87dc89218aea57db3  x86_64/deep_select-1.1.0+aea8eca.20261229.83103-cp312-cp312-linux_x86_64.whl
92c5448b9e65c8269b7928c524a037eb867c0173b08bb81dfe143a79ce0b282b  x86_64/flash_mla-1.0.0+d2b6d3f-cp310-abi3-linux_x86_64.whl
2d9a76be8f4bbb8ea2d64c2591f92647593a7f244e08eb3901627bc3a4d4809a  x86_64/sgl_deepgemm_ascend-0.1.6+sgl.ee7cdcca806a.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_x86_64.whl
0e7c367a4e00cad6a9855c5b4811035bfce9e8c18d60004e1f4f7bf1034e3934  x86_64/tile_kernels-2.2.0-py3-none-any.whl
93f6ed56ac7e32bdec56f3f67a525979ccde33ee9687c91b0559fa3e179f40bf  aarch64/deep_select-1.1.0+aea8eca.20261229.75856-cp312-cp312-linux_aarch64.whl
75562b4fdcb9dc29a419235b8a2c691ed1b450674296beba2a619ced352a8006  aarch64/flash_mla-1.0.0+d2b6d3f-cp310-abi3-linux_aarch64.whl
9f42e785cbdf63f46ad30a7d9ab896088536ca1f1e9b46c8fe39001ffa55cc24  aarch64/sgl_deepgemm_ascend-0.1.6+sgl.ee7cdcca806a.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl
5ad40483877bbf39c194534e8e36f26419043de68563449f1012e4369a21bb47  aarch64/tile_kernels-2.2.0-py3-none-any.whl
```
