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
        selected = {}
        for n in install.PROFILES:
            items = install.select_wheels(install.WHEELS, n)
            selected[n] = {f.name.split("-")[0]: (f, sha) for f, sha in items}
            self.assertEqual(
                set(selected[n]), {"deep_select", "tile_kernels", "flash_mla", "deep_gemm"}
            )
            for name in install.PER_DEVICE:
                self.assertEqual(selected[n][name][0].parent.name, f"aic{n}")
            for name in install.COMMON:
                self.assertEqual(selected[n][name][0].parent, install.WHEELS)
        for name in install.COMMON:
            self.assertEqual(selected[28][name], selected[32][name])
        for name in install.PER_DEVICE:
            self.assertNotEqual(selected[28][name][1], selected[32][name][1])

    def test_corrupt_file_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            digest = hashlib.sha256(b"original").hexdigest()
            (root / "SHA256SUMS").write_text(digest + "  tile_kernels-1.whl\n")
            (root / "tile_kernels-1.whl").write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                install.select_wheels(root, 32)

    def test_automatic_install_selects_one_profile(self):
        for n in install.PROFILES:
            with self.subTest(cores=n), mock.patch("sys.argv", ["install.py"]), \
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
                self.assertEqual(sum(f"/aic{n}/" in u for u in urls), 2)
                self.assertTrue(all(f"/aic{60-n}/" not in u for u in urls))

    def test_no_override_on_install(self):
        with mock.patch("sys.argv", ["install.py", "--cores", "28"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            install.main()
        self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
