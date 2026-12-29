"""Install the matching offline CANN wheel bundle from this checkout."""
import argparse
import hashlib
from importlib import metadata
from pathlib import Path
import platform
import re
import subprocess
import sys

WHEELS = Path(__file__).resolve().parent / "wheels"
PROFILES = (28, 32)
PACKAGES = ("deep_select", "tile_kernels", "flash_mla", "sgl_deepgemm_ascend")


def host_arch():
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        return "x86_64"
    if machine in ("aarch64", "arm64"):
        return "aarch64"
    raise RuntimeError(f"不支持的主机架构 {machine}，仅提供 x86_64 和 aarch64。")


def detect_cores(npu):
    count = npu.device_count()
    if count < 1:
        raise RuntimeError("未发现可见 NPU，请检查容器设备映射、驱动和 CANN 环境。")
    cores = []
    for i in range(count):
        props = npu.get_device_properties(i)
        value = getattr(props, "cube_core_num", None)
        if value not in PROFILES:
            raise RuntimeError(f"可见设备 {i} 的 cube_core_num={value!r}，仅支持 28 或 32。")
        cores.append(int(value))
    if len(set(cores)) != 1:
        raise RuntimeError(
            f"可见设备的 Cube 核数不一致 {cores}。请用 ASCEND_RT_VISIBLE_DEVICES "
            "选择同一规格的设备。"
        )
    print(f"检测到 {count} 张可见 NPU，每张 {cores[0]} 个 Cube 核。")
    return cores[0]


def current_machine():
    if (sys.platform != "linux" or sys.implementation.name != "cpython"
            or sys.version_info[:2] != (3, 12)):
        raise RuntimeError("需要 Linux 和 CPython 3.12。请在目标 Ascend 容器中执行。")
    import torch
    import torch_npu  # Registers torch.npu.

    print(f"Python {sys.executable} / torch {torch.__version__} / torch_npu {torch_npu.__version__}")
    if torch.__version__.split("+", 1)[0] != "2.13.0" or not torch_npu.__version__.startswith("2.13."):
        raise RuntimeError("这组 wheel 需要 torch 2.13.0 和 torch_npu 2.13，请核对配套镜像。")
    if not Path("/dev/davinci_manager").exists():
        print("未映射 NPU，按主机架构安装 28/32 核通用包。")
        return None
    return detect_cores(torch.npu)


def check_legacy_provider(target):
    """A different distribution can own the same deep_gemm package files."""
    if target is not None:
        return
    try:
        legacy = metadata.distribution("deep-gemm")
    except metadata.PackageNotFoundError:
        return
    raise RuntimeError(
        f"检测到旧发行包 deep-gemm {legacy.version}，它也提供 deep_gemm。"
        "请在干净的环境中安装，或使用 bash install.sh --target 新目录，"
        "再将该目录加入服务 PYTHONPATH 的最前面。"
    )


def checksum_lines(root):
    """Read the single sha256 code block shared by the installer and users."""
    lines = (root / "README.md").read_text(encoding="utf-8").splitlines()
    fence = "```sha256"
    if lines.count(fence) != 1:
        raise ValueError("wheels/README.md 必须包含且仅包含一个 sha256 代码块。")
    start = lines.index(fence) + 1
    try:
        end = lines.index("```", start)
    except ValueError:
        raise ValueError("wheels/README.md 的 sha256 代码块未闭合。") from None
    return lines[start:end]


def select_wheels(root, cores):
    """Accept exactly the expected distributions, all pinned by the manifest."""
    if cores is not None and cores not in PROFILES:
        raise ValueError("仅支持 28 核和 32 核。")
    arch = host_arch()
    selected = {}
    for line in checksum_lines(root):
        match = re.fullmatch(r"([0-9a-f]{64})  (x86_64|aarch64)/([a-zA-Z0-9_+.-]+\.whl)", line)
        if not match:
            raise ValueError("wheels/README.md 校验行格式错误，应使用 SHA-256、两个空格和架构目录下的文件名。")
        digest, directory, name = match.groups()
        if directory != arch:
            continue
        dist = name.split("-", 1)[0]
        if dist not in PACKAGES or dist in selected:
            raise ValueError(f"清单包含错误或重复的包 {name}")
        suffix = "-py3-none-any.whl" if dist == "tile_kernels" else f"-linux_{arch}.whl"
        if not name.endswith(suffix):
            raise ValueError(f"wheel 平台与 {arch} 不匹配 {name}")
        path = root / directory / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 校验失败 {name}")
        selected[dist] = (path, digest)
    missing = set(PACKAGES) - selected.keys()
    if missing:
        raise ValueError(f"清单缺少 {', '.join(sorted(missing))}")
    return [selected[k] for k in PACKAGES]


def pip_command(files, target=None):
    cmd = [sys.executable, "-m", "pip", "--isolated", "install", "--no-index",
           "--no-deps", "--no-cache-dir", "--disable-pip-version-check",
           "--only-binary=:all:", "--force-reinstall", "--require-hashes"]
    if target:
        cmd += ["--target", str(target)]
    return cmd + [f"{path.as_uri()}#sha256={digest}" for path, digest in files]


def main():
    parser = argparse.ArgumentParser(description="检测 Ascend 设备并安装 28/32 核通用 wheel")
    parser.add_argument("--dry-run", action="store_true", help="校验并列出选定文件，不安装")
    parser.add_argument("--cores", choices=PROFILES, type=int, help="仅供 --dry-run 离线预览")
    parser.add_argument("--target", type=Path, help="可选的空目录，避免改动当前 Python 环境")
    args = parser.parse_args()
    if args.cores and not args.dry_run:
        parser.error("--cores 仅用于 --dry-run。实际安装将自动检测。")
    arch = host_arch()
    cores = args.cores or current_machine()
    files = select_wheels(WHEELS, cores)
    profile = f"{arch} AIC{cores}" if cores else f"{arch} AIC28/32"
    print(f"{profile} 选中 {len(files)} 个包，SHA-256 全部通过。")
    for path, _ in files:
        print("  ", path.relative_to(WHEELS))
    if args.dry_run:
        return
    target = args.target.resolve() if args.target else None
    if target and target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise RuntimeError("--target 请指定空目录或新目录。")
    check_legacy_provider(target)
    sys.stdout.flush()
    subprocess.run(pip_command(files, target), check=True)
    print(f"{profile} 安装完成，目标为 {target or sys.executable}。")
    if target:
        print("请把该目录放在服务进程 PYTHONPATH 的最前面。")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(e.returncode)
    except (OSError, ImportError, RuntimeError, AttributeError, ValueError) as e:
        sys.exit(f"安装中止，{e}")
