"""Correctness checks for the validator pilot's piece geometry (#186). Synthetic, fast, no torch.

Run: ./venv/bin/python scripts/voxel_placement/test_geometry.py
"""
import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import geometry as G  # noqa: E402


def _tower_with_wing():
    occ = np.zeros((64, 64, 64), bool)
    occ[0:16, 0:24, 0:16] = True      # tower
    occ[16:28, 0:8, 0:12] = True      # low wing, beside the tower
    return occ


class GeometryTest(unittest.TestCase):
    def test_anchor_moves_bbox_to_origin(self):
        occ = np.zeros((64, 64, 64), bool)
        occ[10:20, 5:9, 30:40] = True
        a = G.anchor(occ)
        self.assertTrue(a[0:10, 0:4, 0:10].all())
        self.assertEqual(a.sum(), occ.sum())

    def test_pieces_tile_the_building_exactly_once(self):
        occ = _tower_with_wing()
        pieces = G.octree_pieces(occ)
        self.assertTrue(all(s >= G.MIN_SIZE for *_, s in pieces))
        painted = np.zeros_like(occ)
        for x, y, z, s in pieces:
            self.assertFalse(painted[x:x + s, y:y + s, z:z + s].any())
            painted[x:x + s, y:y + s, z:z + s] = True
        self.assertTrue((painted == occ).all())   # every voxel of this fixture is 4-aligned

    def test_random_order_is_legal_at_every_step_and_replays_the_building(self):
        occ = _tower_with_wing()
        footprint = occ.any(axis=1)
        pieces = G.octree_pieces(occ)
        order = G.random_legal_order(pieces, random.Random(3))
        self.assertEqual(sorted(order), list(range(len(pieces))))
        placed = np.zeros_like(occ)
        for i in order:
            ok, why = G.legal(footprint, placed, pieces[i])
            self.assertTrue(ok, why)
            x, y, z, s = pieces[i]
            placed[x:x + s, y:y + s, z:z + s] = True
        self.assertTrue((placed == occ).all())

    def test_orders_differ_between_seeds(self):
        pieces = G.octree_pieces(_tower_with_wing())
        self.assertNotEqual(G.random_legal_order(pieces, random.Random(0)),
                            G.random_legal_order(pieces, random.Random(1)))

    def test_floating_mass_is_never_placed(self):
        occ = np.zeros((64, 64, 64), bool)
        occ[0:8, 0:8, 0:8] = True
        occ[40:48, 24:32, 40:48] = True     # nothing below or beside it
        pieces = G.octree_pieces(occ)
        self.assertEqual(len(G.random_legal_order(pieces, random.Random(0))), len(pieces) - 1)

    def test_legal_rejects_each_hard_rule(self):
        footprint = _tower_with_wing().any(axis=1)
        placed = G.paint([(0, 0, 0, 8)])
        self.assertEqual(G.legal(footprint, placed, (0, 0, 0, 8))[1], "overlap")
        self.assertEqual(G.legal(footprint, placed, (40, 0, 40, 8))[1], "outside_footprint")
        self.assertEqual(G.legal(footprint, placed, (0, 16, 0, 8))[1], "floating")
        self.assertEqual(G.legal(footprint, placed, (0, 8, 0, 8)), (True, "support"))   # block below
        self.assertEqual(G.legal(footprint, placed, (8, 0, 0, 8)), (True, "support"))   # ground
        self.assertTrue(G.legal(footprint, placed, (0, 4, 8, 4))[0])                    # lateral neighbour
        self.assertEqual(G.legal(footprint, placed, (60, 0, 60, 8))[1], "outside_grid")


if __name__ == "__main__":
    unittest.main()
