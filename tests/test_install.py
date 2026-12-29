import contextlib
import hashlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import install


class Devices:
    def __init__(self, *counts):
        self.counts = counts

    def device_count(self):
        return len(self.counts)

    def get_device_properties(self, index):
        return SimpleNamespace(cube_core_num=self.counts[index], vector_core_num=64)


class InstallTests(unittest.TestCase):
    def test_detect_visible_cube_cores(self):
        for n in install.PROFILES:
            with self.subTest(cores=n):
                self.assertEqual(install.detect_cores(Devices(*([n] * 8))), n)

    def test_unsafe_selection_stops(self):
        for counts in [(), (16,), (28, 32), (32, None)]:
            with self.subTest(counts=counts), self.assertRaises(RuntimeError):
                install.detect_cores(Devices(*counts))

    def test_profile_contents(self):
        for machine, arch in (("aarch64", "aarch64"), ("arm64", "aarch64"),
                              ("x86_64", "x86_64"), ("AMD64", "x86_64")):
            with self.subTest(machine=machine), mock.patch.object(install.platform, "machine", return_value=machine):
                common = install.select_wheels(install.WHEELS, None)
                self.assertEqual([p.name.split("-")[0] for p, _ in common], list(install.PACKAGES))
                self.assertEqual({p for p, _ in common}, set((install.WHEELS / arch).glob("*.whl")))
                for n in install.PROFILES:
                    self.assertEqual(install.select_wheels(install.WHEELS, n), common)

    def test_unsupported_machine(self):
        with mock.patch.object(install.platform, "machine", return_value="riscv64"):
            with self.assertRaisesRegex(RuntimeError, "riscv64"):
                install.host_arch()

    def test_mismatched_wheel_tag_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arch = install.host_arch()
            other = "aarch64" if arch == "x86_64" else "x86_64"
            entry = "0" * 64 + f"  {arch}/deep_select-1-cp312-cp312-linux_{other}.whl"
            (root / "README.md").write_text(f"```sha256\n{entry}\n```\n")
            with self.assertRaisesRegex(ValueError, arch):
                install.select_wheels(root, 28)

    def test_readme_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            line = "a" * 64 + "  pkg-1+abc.whl"
            block = f"```sha256\n{line}\n```\n"
            doc = root / "README.md"
            doc.write_text(f"# Wheels\n\n```bash\nls\n```\n\n{block}\nMore text\n")
            self.assertEqual(install.checksum_lines(root), [line])
            for invalid in ("# Wheels", block + block, block.removesuffix("```\n")):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    doc.write_text(invalid)
                    install.checksum_lines(root)

    def test_missing_or_duplicate_entry_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arch = install.host_arch()
            (root / arch).mkdir()
            (root / arch / "tile_kernels-1-py3-none-any.whl").write_bytes(b"data")
            line = hashlib.sha256(b"data").hexdigest() + f"  {arch}/tile_kernels-1-py3-none-any.whl\n"
            for count in (1, 2):
                with self.subTest(count=count), self.assertRaises(ValueError):
                    (root / "README.md").write_text(f"```sha256\n{line * count}```\n")
                    install.select_wheels(root, 28)

    def test_old_profile_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text(
                "```sha256\n" + "0" * 64 + "  aic28/deep_gemm-1.whl\n```\n"
            )
            with self.assertRaises(ValueError):
                install.select_wheels(root, 28)

    def test_corrupt_file_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            arch = install.host_arch()
            (root / arch).mkdir()
            digest = hashlib.sha256(b"original").hexdigest()
            (root / "README.md").write_text(
                f"```sha256\n{digest}  {arch}/tile_kernels-1-py3-none-any.whl\n```\n"
            )
            (root / arch / "tile_kernels-1-py3-none-any.whl").write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                install.select_wheels(root, 32)

    def test_legacy_install_requires_isolation(self):
        with mock.patch.object(install.metadata, "distribution", return_value=SimpleNamespace(version="0.1.6")):
            with self.assertRaisesRegex(RuntimeError, "deep-gemm"):
                install.check_legacy_provider(None)
            install.check_legacy_provider(Path("new-directory"))

    @mock.patch.object(install.metadata, "distribution", side_effect=install.metadata.PackageNotFoundError)
    def test_automatic_install_selects_common_bundle(self, _dist):
        for arch, n in (("aarch64", 28), ("x86_64", 32), ("x86_64", None)):
            with self.subTest(arch=arch, cores=n), mock.patch("sys.argv", ["install.py"]), \
                    mock.patch.object(install.platform, "machine", return_value=arch), \
                    mock.patch.object(install, "current_machine", return_value=n), \
                    mock.patch("subprocess.run") as run, contextlib.redirect_stdout(io.StringIO()):
                install.main()
                cmd = run.call_args.args[0]
                self.assertTrue(run.call_args.kwargs["check"])
                self.assertTrue({"--no-index", "--no-deps", "--require-hashes",
                                 "--force-reinstall"}.issubset(cmd))
                urls = [x for x in cmd if x.startswith("file:")]
                self.assertEqual(len(urls), 4)
                self.assertTrue(all("#sha256=" in u for u in urls))
                self.assertTrue(all(f"/{arch}/" in u for u in urls))

    def test_no_override_on_install(self):
        with mock.patch("sys.argv", ["install.py", "--cores", "28"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            install.main()
        self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
