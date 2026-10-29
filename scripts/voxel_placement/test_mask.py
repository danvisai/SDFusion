"""Checks for the contact-ablation prefix masks (#186). Run: ./venv/bin/python scripts/voxel_placement/test_mask.py"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import validator as V  # noqa: E402

CAND = np.array([8, 0, 8, 8], np.int16)
PREFIX = np.array([
    [0, 0, 8, 8],      # left face neighbour
    [16, 0, 8, 8],     # right face neighbour
    [8, 0, 0, 8],      # back face neighbour
    [8, 8, 8, 8],      # above (shares the top face)
    [0, 0, 0, 8],      # corner/edge neighbour (touches only along an edge)
    [20, 0, 20, 8],    # 4 voxels from the corner: inside the near margin only
    [40, 0, 40, 8],    # far away
], np.int16)


class MaskTest(unittest.TestCase):
    def kept(self, mode):
        return {tuple(int(v) for v in r) for r in V.mask_prefix(PREFIX, CAND, mode)}

    def test_none_keeps_everything(self):
        self.assertEqual(len(V.mask_prefix(PREFIX, CAND, "none")), len(PREFIX))

    def test_face_removes_only_positive_area_face_contacts(self):
        kept = self.kept("face")
        for gone in ([0, 0, 8, 8], [16, 0, 8, 8], [8, 0, 0, 8], [8, 8, 8, 8]):
            self.assertNotIn(tuple(gone), kept)
        for stay in ([0, 0, 0, 8], [20, 0, 20, 8], [40, 0, 40, 8]):      # edge-only and far blocks stay
            self.assertIn(tuple(stay), kept)

    def test_near_removes_everything_within_one_coarse_cell(self):
        kept = self.kept("near")
        self.assertEqual(kept, {(40, 0, 40, 8)})

    def test_empty_prefix_and_bad_mode(self):
        self.assertEqual(len(V.mask_prefix(PREFIX[:0], CAND, "near")), 0)
        with self.assertRaises(ValueError):
            V.mask_prefix(PREFIX, CAND, "bogus")


if __name__ == "__main__":
    unittest.main()
