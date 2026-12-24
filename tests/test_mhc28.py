"""Check wheel selection and the 28-core MegaMHC workspace without an NPU."""

import unittest
import zipfile

import install


class MegaMHC28(unittest.TestCase):
    def wheel_sources(self, cores):
        dst, _ = next(
            (p, h)
            for p, h in install.select_wheels(install.WHEELS, cores)
            if p.name.startswith("sgl_deepgemm_ascend-")
        )
        with zipfile.ZipFile(dst) as archive:
            return tuple(
                archive.read("deep_gemm/" + file).decode()
                for file in (
                    "__init__.py",
                    "include/deep_gemm/layout/mega_mhc.hpp",
                    "include/deep_gemm/common.hpp",
                )
            )

    def test_build_capability_and_scope(self):
        mod, layout, common = self.wheel_sources(28)
        self.assertNotIn("MEGA_MHC_NUM_SMS = 28", mod)
        self.assertIn("kNumAICores = DG_MHC_CORES;", layout)
        self.assertIn("cores == 28 ? 4u : 8u", layout)
        self.assertIn("kNumKSplits == 4 ? 16 : kWorkspaceBlockM", layout)
        self.assertIn("kNumAICores = 32;", common)
        self.assertEqual((mod, layout, common), self.wheel_sources(32))

    def test_hc_store_strides_and_padding(self):
        for cores, splits, pack in ((28, 4, 16), (32, 8, 64)):
            with self.subTest(cores=cores):
                self.check_hc_layout(cores, splits, pack, 64)

    def check_hc_layout(self, cores, splits, pack, group):
        per_split = cores // splits

        def idx(m, s):
            return (m // pack * splits + s) * pack + m % pack

        for tile in (16, 32):
            # An AIV stores half a tile per iteration with one strided DMA.
            stride = tile * per_split
            for size in (1, 31, 64, 113, 225, 1791, 1792, 1793, 3585):
                seen = set()
                for split in range(splits):
                    for offset in range(0, stride, tile // 2):
                        for row in range(offset, size, stride):
                            address = idx(offset, split) + (row - offset) * splits
                            for j in range(tile // 2):
                                self.assertEqual(address + j, idx(row + j, split))
                                self.assertNotIn(address + j, seen)
                                seen.add(address + j)
                self.assertLess(max(seen), (size + group - 1) // group * group * splits)
                for mix_tile in (8, 16):
                    for row in range(0, size, mix_tile):
                        for split in range(splits):
                            base = idx(row, 0) + split * pack
                            for j in range(min(mix_tile, size - row)):
                                self.assertEqual(base + j, idx(row + j, split))
                                self.assertIn(base + j, seen)


if __name__ == "__main__":
    unittest.main()
