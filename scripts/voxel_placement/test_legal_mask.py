"""legal_mask must agree with geometry.legal (the pre-registered check: >= 1,000 queries over >= 20 states).
Run: ./venv/bin/python scripts/voxel_placement/test_legal_mask.py
"""
import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import geometry as G  # noqa: E402
from scripts.voxel_placement import legal_mask as L  # noqa: E402


def random_footprint(rng):
    fp = np.zeros((64, 64), bool)
    for _ in range(rng.randint(1, 4)):
        x, z = rng.randint(0, 40), rng.randint(0, 40)
        fp[x:x + rng.randint(5, 40), z:z + rng.randint(5, 40)] = True      # not 4-aligned on purpose
    return fp


def random_state(rng, fp, steps):
    """Fill a state using geometry.legal only (not the mask), so the comparison is not circular."""
    occ = np.zeros((64, 64, 64), bool)
    for _ in range(steps):
        s = rng.choice((4, 8, 16, 32))
        x, y, z = (rng.randrange(0, 64 - s + 1, s) for _ in range(3))
        if G.legal(fp, occ, (x, y, z, s))[0]:
            occ[x:x + s, y:y + s, z:z + s] = True
    return occ


class MaskTest(unittest.TestCase):
    def test_mask_agrees_with_geometry_legal(self):
        rng = random.Random(0)
        queries = disagreements = 0
        legal_seen = 0
        for state in range(40):
            fp = random_footprint(rng)
            occ = random_state(rng, fp, rng.choice((0, 30, 300, 3000)))
            cells = occ.reshape(16, 4, 16, 4, 16, 4).any(axis=(1, 3, 5))          # [x, y, z] cells
            pos = L.legal_positions(L.footprint_cells(fp), cells)
            legal_set = {(s, *map(int, p)) for s, ps in pos.items() for p in ps}
            for s in L.SIZES:
                n = 16 // s
                for i in range(n):
                    for j in range(n):
                        for k in range(n):
                            ref, _ = G.legal(fp, occ, (i * s * 4, j * s * 4, k * s * 4, s * 4))
                            got = (s, i * s, j * s, k * s) in legal_set
                            queries += 1
                            legal_seen += ref
                            disagreements += ref != got
        self.assertEqual(disagreements, 0, f"{disagreements} of {queries} queries disagree")
        self.assertGreater(queries, 1000)
        self.assertGreater(legal_seen, 200)            # the test exercises legal answers, not only illegal ones
        print(f"{queries} queries, {legal_seen} legal, 0 disagreements")


if __name__ == "__main__":
    unittest.main()
