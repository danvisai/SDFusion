import unittest

import numpy as np
import torch

from scripts.voxel_placement import closeness as C
from scripts.voxel_placement import height_regressor as H
from scripts.voxel_placement.analyze_tournament import extrude_grid
from scripts.voxel_placement.corpus_lookup import symmetries


def fake_pieces(seed=0, n=40):
    """n buildings of non-overlapping aligned blocks (voxels), each as a column stack so blocks never overlap."""
    rng = np.random.default_rng(seed)
    pcs, offs = [], [0]
    for _ in range(n):
        used = np.zeros((16, 16, 16), bool)
        for _ in range(int(rng.integers(1, 8))):
            s = int(rng.choice([1, 2, 4]))
            x, y, z = (int(rng.integers(0, 16 // s)) * s for _ in range(3))
            if used[x:x + s, y:y + s, z:z + s].any():
                continue
            used[x:x + s, y:y + s, z:z + s] = True
            pcs.append((x * 4, y * 4, z * 4, s * 4))
        if offs[-1] == len(pcs):                                  # never leave a building empty
            pcs.append((0, 0, 0, 4))
        offs.append(len(pcs))
    return np.array(pcs, np.int16), np.array(offs, np.int64)


class DataTests(unittest.TestCase):
    def test_column_heights_match_painted_grids(self):
        pcs, offs = fake_pieces()
        h, budget = H.column_heights(pcs, offs)
        for b in range(len(offs) - 1):
            p = pcs[offs[b]:offs[b + 1]]
            g = C.grid_of(p).reshape(16, 16, 16)
            np.testing.assert_array_equal(h[b], g.sum(1))
            self.assertEqual(budget[b], g.sum())

    def test_group_mapping_by_name_and_missing_name(self):
        src, dst = ["b", "c", "a"], ["a", "b", "c", "d"]
        np.testing.assert_array_equal(H.map_groups([0, 1, 2], src, dst), [1, 2, 0])
        with self.assertRaises(KeyError):
            H.map_groups([0], ["zzz"], dst)

    def test_real_eval_groups_resolve_in_the_train_list(self):
        import json
        m = json.loads((H.VP / "pilot_v2/meta.json").read_text())["train"]["groups"]
        e = json.loads((H.VP / "pilot/meta.json").read_text())["eval"]["groups"]
        ids = H.map_groups(range(len(e)), e, m)
        self.assertEqual([m[i] for i in ids], e)


class PredictionTests(unittest.TestCase):
    def test_box_equals_extrude_grid_columns(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            fp = np.kron(rng.random((16, 16)) < 0.6, np.ones((4, 4), bool))
            budget = int(rng.integers(5, 800))
            fc = L_fc(fp)
            want = extrude_grid(fp, budget).reshape(16, 16, 16).sum(1)
            got = H.box_height(np.array([budget], float), fc[None])[0] * fc
            np.testing.assert_array_equal(got, want)

    def test_finalize_spends_the_budget_and_respects_the_cap(self):
        fc = np.ones((1, 16, 16))
        h = H.finalize(np.full((1, 16, 16), 3.0), fc, np.array([512.0]))
        self.assertTrue((h == 2).all())                           # 512 cells over 256 columns
        capped = H.finalize(np.full((1, 16, 16), 3.0), fc, np.array([4096.0 * 3]))
        self.assertTrue((capped == 16).all())
        part = np.zeros((1, 16, 16)); part[0, :4, :4] = 1
        out = H.finalize(np.full((1, 16, 16), 5.0), part, np.array([64.0]))
        self.assertEqual(float(out.sum()), 16 * 4)                # only footprint columns carry height
        self.assertTrue((out[0, 4:] == 0).all() and (out[0, :, 4:] == 0).all())

    def test_finalize_never_negative_sum(self):
        h = H.finalize(np.full((1, 16, 16), -3.0), np.ones((1, 16, 16)), np.array([256.0]))
        self.assertTrue((h == 1).all())

    def test_symmetry_matches_3d_symmetry(self):
        rng = np.random.default_rng(2)
        g = rng.random((16, 16, 16)) < 0.2
        want = [s.sum(1) for s in symmetries(g)]
        h = torch.from_numpy(g.sum(1).astype(np.float32))
        for j in range(8):
            np.testing.assert_array_equal(H.sym2d(h, j).numpy(), want[j])

    def test_metrics_on_a_hand_made_case(self):
        fc = np.zeros((1, 16, 16)); fc[0, :2, :2] = 1
        h_real = np.zeros((1, 16, 16)); h_real[0, :2, :2] = [[3, 3], [3, 1]]
        te = dict(mask=(fc * (h_real > 0)).astype(bool), h=h_real)
        pred = np.zeros((1, 16, 16)); pred[0, :2, :2] = 2
        self.assertAlmostEqual(float(H.height_error(pred, te, np.array([0]))[0]), (1 + 1 + 1 + 1) / 4)
        grids = np.zeros((1, 16, 16, 16), bool)
        for x in range(2):
            for z in range(2):
                grids[0, x, :int(h_real[0, x, z]), z] = True
        self.assertAlmostEqual(float(H.own_iou(h_real, fc, grids.reshape(1, -1))[0]), 1.0)
        self.assertAlmostEqual(float(H.own_iou(pred, fc, grids.reshape(1, -1))[0]), 7 / 11)   # shared cells 2+2+2+1 = 7, union 10 + 8 - 7 = 11

    def test_bootstrap_mean_and_gate(self):
        rng = np.random.default_rng(0)
        d = np.full(500, 0.2)
        g = H.gate(d, 0.1, rng)
        self.assertTrue(g["passed"])
        self.assertAlmostEqual(g["mean"], 0.2)
        self.assertFalse(H.gate(np.zeros(500), 0.1, rng)["passed"])

    def test_model_shapes_and_zero_correction_is_the_box(self):
        n = 4
        fc = torch.ones(n, 16, 16); dist = torch.zeros(n, 16, 16); budget = torch.full((n,), 512.0); group = torch.zeros(n, dtype=torch.long)
        x, bh = H.make_input(fc, dist, budget, group)
        self.assertEqual(tuple(x.shape), (n, 5 + H.N_GROUPS, 16, 16))
        self.assertTrue((bh == 2).all())
        net = H.HeightNet()
        with torch.no_grad():
            net.out[-1].weight.zero_(); net.out[-1].bias.zero_()
            out = net(x, fc * bh.view(n, 1, 1))
        self.assertTrue(torch.allclose(out, fc * 2))


def L_fc(fp):
    from scripts.voxel_placement import legal_mask as L
    return L.footprint_cells(fp).astype(float)


if __name__ == "__main__":
    unittest.main()
