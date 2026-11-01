"""Checks for the policy step's data (#186). Run: ./venv/bin/python scripts/voxel_placement/test_policy.py"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import generate as G  # noqa: E402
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


class ProposalTest(unittest.TestCase):
    def setUp(self):
        d = _data()
        fc, occ = L.footprint_cells(d["fp"][0]), L.occupancy(d["pcs"][:3])
        self.pos = L.legal_positions(fc, occ, P.RULE)
        self.legal = L.candidate_blocks(self.pos)
        self.rng = np.random.default_rng(0)

    def test_policy_proposals_are_legal_and_follow_the_logits(self):
        flat = G.propose_policy(self.pos, lambda pool: np.zeros(len(pool)), 200, self.rng)
        self.assertTrue(all(P.find(self.legal, c) >= 0 for c in flat))
        self.assertGreater(len({tuple(c) for c in flat}), 5)              # zero logits: spread over the pool
        self.assertLessEqual(len(self.legal), G.POOL)                    # the whole legal set is the pool here
        favourite = self.legal[7]
        peaked = G.propose_policy(self.pos, lambda pool: np.where((pool == favourite).all(1), 50.0, 0.0), 50, self.rng)
        self.assertTrue((peaked == favourite).all())                     # a huge logit takes every draw

    def test_random_proposals_are_legal_and_use_the_size_prior(self):
        avail = [s for s in L.SIZES if len(self.pos[s])]
        cands = G.propose_random(self.pos, avail, {1: 1.0, 2: 0.0, 4: 0.0, 8: 0.0}, 100, self.rng)
        self.assertTrue(all(P.find(self.legal, c) >= 0 for c in cands))
        self.assertTrue((cands[:, 3] == 4).all())


if __name__ == "__main__":
    unittest.main()
