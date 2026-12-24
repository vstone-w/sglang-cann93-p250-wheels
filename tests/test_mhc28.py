"""Check wheel selection and the 28-core MegaMHC workspace without an NPU."""

import re
import unittest
import zipfile

import install


class MegaMHC28(unittest.TestCase):
    def wheel_sources(self, cores):
        dst, _ = next(
            (p, h)
            for p, h in install.select_wheels(install.WHEELS, cores)
            if p.name.startswith("deep_gemm-")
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
        self.assertIn("MEGA_MHC_NUM_SMS = 28", mod)
        self.assertIn("kNumAICores = 28;", layout)
        self.assertIn("kNumAICores = 32;", common)
        other_mod, other_layout, other_common = self.wheel_sources(32)
        self.assertNotIn("MEGA_MHC_NUM_SMS = 28", other_mod)
        self.assertIn("kNumKSplits = 8;", other_layout)
        self.assertIn("kNumAICores = 32;", other_common)

    def test_hc_store_strides_and_padding(self):
        _, layout, _ = self.wheel_sources(28)

        def const(name):
            return int(re.search(r"\b" + name + r" = (\d+);", layout).group(1))

        splits = const("kNumKSplits")
        cores = const("kNumAICores")
        pack = const("kHCBlockM")
        group = const("kWorkspaceBlockM")
        self.assertEqual((cores, splits, pack, group), (28, 4, 16, 64))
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
