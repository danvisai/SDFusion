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


def legal_area_reference(fp, occ, piece):
    """Independent voxel-level implementation of the support-area rule (not sharing code with legal_mask)."""
    x, y, z, s = piece
    if min(x, y, z) < 0 or max(x, y, z) + s > 64 or not fp[x:x + s, z:z + s].all() or occ[x:x + s, y:y + s, z:z + s].any():
        return False
    if y == 0:
        return True
    return 2 * int(occ[x:x + s, y - 1, z:z + s].sum()) >= s * s


def random_state_area(rng, fp, steps):
    occ = np.zeros((64, 64, 64), bool)
    for _ in range(steps):
        s = rng.choice((4, 8, 16, 32))
        x, y, z = (rng.randrange(0, 64 - s + 1, s) for _ in range(3))
        if legal_area_reference(fp, occ, (x, y, z, s)):
            occ[x:x + s, y:y + s, z:z + s] = True
    return occ


class MaskTest(unittest.TestCase):
    def test_area_rule_agrees_with_independent_reference(self):
        rng = random.Random(1)
        queries = disagreements = legal_seen = 0
        for _ in range(40):
            fp = random_footprint(rng)
            occ = random_state_area(rng, fp, rng.choice((0, 30, 300, 3000)))
            cells = occ.reshape(16, 4, 16, 4, 16, 4).any(axis=(1, 3, 5))
            pos = L.legal_positions(L.footprint_cells(fp), cells, rule="area")
            legal_set = {(s, *map(int, p)) for s, ps in pos.items() for p in ps}
            for s in L.SIZES:
                n = 16 // s
                for i in range(n):
                    for j in range(n):
                        for k in range(n):
                            ref = legal_area_reference(fp, occ, (i * s * 4, j * s * 4, k * s * 4, s * 4))
                            queries += 1
                            legal_seen += ref
                            disagreements += ref != ((s, i * s, j * s, k * s) in legal_set)
        self.assertEqual(disagreements, 0, f"{disagreements} of {queries} queries disagree")
        self.assertGreater(legal_seen, 200)
        print(f"area rule: {queries} queries, {legal_seen} legal, 0 disagreements")

    def test_area_rule_forbids_a_cantilever_that_the_pilot_rule_allows(self):
        fp = np.ones((64, 64), bool)
        occ = np.zeros((16, 16, 16), bool)
        occ[0, 0:4, 0] = True                       # a one-cell column, 4 cells high
        pilot = {tuple(p) for p in L.legal_positions(L.footprint_cells(fp), occ, "pilot")[1]}
        area = {tuple(p) for p in L.legal_positions(L.footprint_cells(fp), occ, "area")[1]}
        self.assertIn((1, 3, 0), pilot)             # beside the column's top: laterally supported
        self.assertNotIn((1, 3, 0), area)           # nothing below it
        self.assertIn((0, 4, 0), area)              # on top of the column: fully supported below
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
