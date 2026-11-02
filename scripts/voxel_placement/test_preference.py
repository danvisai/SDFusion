import unittest

import numpy as np

from scripts.voxel_placement import preference_model as M


def synthetic(n_groups=30, seed=0):
    rng = np.random.default_rng(seed)
    theta = np.zeros(len(M.FEATURES))
    theta[0] = -1.0
    out = []
    for g in range(n_groups):
        a, b = rng.normal(size=len(M.FEATURES)), rng.normal(size=len(M.FEATURES))
        w, l = (a, b) if a @ theta > b @ theta else (b, a)
        out.append((w, l, ("s", g)))
    return out


class PreferenceTests(unittest.TestCase):
    def test_wilson_bounds(self):
        lo, hi = M.wilson(30, 30)
        self.assertGreater(lo, 0.85)
        self.assertEqual(M.wilson(0, 0), (0.0, 1.0))

    def test_recovers_planted_preference(self):
        pairs = synthetic()
        cv = M.cross_validate(pairs, folds=5)
        self.assertGreater(M.summarise(cv["learned"])["accuracy"], 0.85)

    def test_random_labels_do_not_pass(self):
        rng = np.random.default_rng(1)
        pairs = [(rng.normal(size=9), rng.normal(size=9), ("s", g)) for g in range(40)]
        gates, v = M.verdict(M.cross_validate(pairs, folds=5))
        self.assertFalse(gates["E0"])
        self.assertEqual(v, "PREFERENCES NOT LEARNABLE FROM THESE LABELS")

    def test_groups_held_out_together(self):
        pairs = synthetic(10)
        pairs += [(w, l, g) for w, l, g in pairs]
        cv = M.cross_validate(pairs, folds=5)
        self.assertEqual(len(cv["learned"]), len(pairs))


if __name__ == "__main__":
    unittest.main()
