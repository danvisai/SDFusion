"""Checks for the tournament loop's pure parts (#186). Run: ./venv_tournament/bin/python -m unittest scripts.voxel_placement.test_tournament_rl"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import tournament_rl as T  # noqa: E402


def _groups(rs):
    return {g: [{"R": r, "group": g} for r in rr] for g, rr in enumerate(rs)}


class AdvantageTest(unittest.TestCase):
    def test_group_advantage_is_standardised_within_each_group(self):
        g = _groups([[0.2, 0.4, 0.6, 0.8], [0.9, 0.9, 0.95, 1.0]])
        T.advantages(g, "group")
        for es in g.values():
            a = np.array([e["A"] for e in es])
            self.assertAlmostEqual(a.mean(), 0, places=6)
            self.assertAlmostEqual(a.std(), 1, places=3)
        self.assertGreater(g[0][3]["A"], g[0][0]["A"])                      # the closer building wins

    def test_a_group_where_everyone_ties_gets_zero_advantage(self):
        g = _groups([[0.5, 0.5, 0.5]])
        T.advantages(g, "group")
        self.assertTrue(all(e["A"] == 0 for e in g[0]))

    def test_batch_advantage_mixes_groups(self):
        g = _groups([[0.1, 0.2], [0.8, 0.9]])
        T.advantages(g, "batch")
        self.assertLess(g[0][1]["A"], 0)                                    # a bad group's best agent is still below the batch mean
        self.assertGreater(g[1][0]["A"], 0)

    def test_budget_is_the_cell_volume_of_the_pieces(self):
        self.assertEqual(T.budget_of(np.array([[0, 0, 0, 8], [8, 0, 0, 4]], np.int16)), 8 + 1)


if __name__ == "__main__":
    unittest.main()
