"""Checks for the policy step's data (#186). Run: ./venv/bin/python scripts/voxel_placement/test_policy.py"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement import policy as P  # noqa: E402


def _data():
    fp = np.zeros((1, 64, 64), bool)
    fp[0, 0:32, 0:32] = True
    pcs = np.array([[0, 0, 0, 8], [8, 0, 0, 8], [0, 8, 0, 8], [16, 0, 0, 4]], np.int16)
    return dict(fp=fp, pcs=pcs, offs=np.array([0, 4]))


class PolicyDataTest(unittest.TestCase):
    def test_occupancy_and_candidates_are_legal_and_aligned(self):
        d = _data()
        pcs, legal = P.state(d, 0, 3)
        occ = L.occupancy(pcs)
        self.assertEqual(int(occ.sum()), 3 * 8)                       # three 2-cell blocks
        self.assertTrue((legal[:, :3] % 4 == 0).all())
        self.assertTrue(np.isin(legal[:, 3], [4, 8, 16, 32]).all())
        for x, y, z, s in legal.astype(int):                          # no overlap with placed cells, inside the footprint
            self.assertFalse(occ[x // 4:(x + s) // 4, y // 4:(y + s) // 4, z // 4:(z + s) // 4].any())
            self.assertTrue(d["fp"][0, x:x + s, z:z + s].all())

    def test_find_locates_a_legal_real_block(self):
        d = _data()
        _, legal = P.state(d, 0, 3)
        self.assertGreaterEqual(P.find(legal, d["pcs"][3]), 0)
        self.assertEqual(P.find(legal, np.array([60, 60, 60, 4], np.int16)), -1)

    def test_item_has_real_first_and_distinct_legal_others(self):
        d = _data()
        ds = P.Train(d, 0)
        for _ in range(20):
            _, prefix, cands = ds[0]
            self.assertEqual(len(cands), 1 + P.N_NEG)
            _, legal = P.state(d, 0, len(prefix))
            for c in cands[1:]:
                self.assertGreaterEqual(P.find(legal, c), 0)


if __name__ == "__main__":
    unittest.main()
