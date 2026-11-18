import unittest

import numpy as np
import torch

from scripts.voxel_placement import closeness as C
from scripts.voxel_placement.corpus_lookup import G, symmetries

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def fake_train(n=60, seed=0):
    """n random buildings of 1 to 6 aligned blocks, each with the footprint its ground pieces cover."""
    rng = np.random.default_rng(seed)
    pcs, offs, fps = [], [0], []
    for _ in range(n):
        m = int(rng.integers(1, 7))
        rows = []
        for _ in range(m):
            s = int(rng.choice([1, 2, 4]))
            x, y, z = (int(rng.integers(0, G // s)) * s for _ in range(3))
            rows.append((x * 4, y * 4, z * 4, s * 4))
        rows.append((int(rng.integers(0, G - 2)) * 4, 0, int(rng.integers(0, G - 2)) * 4, 8))     # a ground piece
        pcs += rows
        offs.append(len(pcs))
        g = C.grid_of(np.array(rows)).reshape(G, G, G).any(1)
        fps.append(np.kron(g, np.ones((4, 4), bool)))
    return dict(pcs=np.array(pcs, np.int16), offs=np.array(offs, np.int64), fp=np.stack(fps))


class ClosenessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = fake_train()
        cls.corpus = C.Corpus(cls.train, DEV)

    def test_identical_building_has_r_one(self):
        g = self.corpus.grids[3].astype(np.float32)
        r, _ = self.corpus.closeness(g[None], torch.from_numpy(g[None]).to(DEV))
        self.assertAlmostEqual(float(r[0]), 1.0)

    def test_iou_values(self):
        a = torch.tensor([[1.0, 1, 0, 0]])
        b = torch.tensor([[1.0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
        np.testing.assert_allclose(C.iou_matrix(a, b).numpy(), [[1 / 3, 0, 0]], atol=1e-6)
        self.assertEqual(float(C.iou_matrix(torch.zeros(1, 4), torch.zeros(1, 4))[0, 0]), 0.0)

    def test_footprint_symmetry_matches_grid_symmetry(self):
        rng = np.random.default_rng(1)
        g = rng.random((G, G, G)) < 0.1
        want = [s.any(1).reshape(-1) for s in symmetries(g)]
        got = C.fp_variants(g.any(1)[None])[0]
        for j in range(8):
            np.testing.assert_array_equal(got[j].astype(bool), want[j])

    def test_exclusion_removes_exactly_the_own_building(self):
        hits = 0
        for b in range(10):
            fp = self.train["fp"][b]
            with_own, _ = self.corpus.targets(fp, k=10)
            without, _ = self.corpus.targets(fp, exclude=b, k=10)
            self.assertNotIn(b, without)
            self.assertEqual(len(without), 10)
            hits += b in with_own
        self.assertGreaterEqual(hits, 9)                        # ties with identical footprints can push one out of the top 10

    def test_targets_are_aligned_to_the_footprint(self):
        b = 5
        fp = self.train["fp"][b]
        idx, sym = self.corpus.targets(fp, k=5)
        tgt = self.corpus.target_grids(idx, sym).cpu().numpy().reshape(-1, G, G, G)
        f16 = C.footprint16(fp[None])[0]
        for t in tgt:                                           # an aligned target's footprint overlaps the query footprint
            self.assertGreater((t.any(1) & f16).sum(), 0)

    def test_near_copy_finds_a_train_building_under_symmetry(self):
        g = symmetries(self.corpus.grids[7].reshape(G, G, G))[6].reshape(-1)
        self.assertAlmostEqual(float(self.corpus.near_copy(g[None].astype(np.float32))[0]), 1.0, places=5)

    def test_pairwise_diversity(self):
        a = np.zeros((2, 8), np.float32)
        a[0, :4], a[1, 4:] = 1, 1
        self.assertAlmostEqual(C.pairwise_diversity(a), 1.0)
        self.assertAlmostEqual(C.pairwise_diversity(np.stack([a[0], a[0]])), 0.0)


def cube(x, y, z, n):
    g = torch.zeros(G, G, G, device=DEV)
    g[x:x + n, y:y + n, z:z + n] = 1
    return g.reshape(1, -1)


class PrismTests(unittest.TestCase):
    def test_prism_definition(self):
        self.assertTrue(C.is_prism(cube(2, 0, 3, 4).cpu().numpy()))
        step = cube(2, 0, 3, 4)[0].reshape(G, G, G)
        step[2:4, 4:7, 3:5] = 1                                  # a taller wing on top of a block: columns of two heights
        self.assertFalse(C.is_prism(step.reshape(-1).cpu().numpy()))
        self.assertFalse(C.is_prism(cube(2, 3, 3, 4).cpu().numpy()))      # floats above the ground
        self.assertFalse(C.is_prism(np.zeros(G ** 3, bool)))


class AmendedMetricTests(unittest.TestCase):
    def test_identical_is_one_for_every_metric(self):
        g = cube(3, 0, 4, 5)
        for m in C.METRICS:
            self.assertAlmostEqual(float(C.metric_matrix(m, g, g)[0, 0]), 1.0, places=5, msg=m)

    def test_empty_is_zero_for_every_metric(self):
        e, g = torch.zeros(1, G ** 3, device=DEV), cube(0, 0, 0, 3)
        for m in C.METRICS:
            self.assertEqual(float(C.metric_matrix(m, e, g)[0, 0]), 0.0, msg=m)
            self.assertEqual(float(C.metric_matrix(m, e, e)[0, 0]), 0.0, msg=m)

    def test_surface_cell_counts(self):
        self.assertEqual(int(C.surface_cells(cube(5, 5, 5, 3)).sum()), 26)        # floating 3^3: all but the centre
        self.assertEqual(int(C.surface_cells(cube(5, 0, 5, 3)).sum()), 25)        # on the ground: the bottom-centre cell is interior too
        self.assertEqual(int(C.surface_cells(cube(0, 0, 0, 16)).sum()), 4096 - 14 ** 3 - 14 * 14)   # full grid: every face but the ground

    def test_surface_tolerance_is_one_cell(self):
        self.assertAlmostEqual(float(C.surface_f1(cube(5, 5, 5, 1), cube(6, 5, 5, 1))[0, 0]), 1.0)
        self.assertEqual(float(C.surface_f1(cube(5, 5, 5, 1), cube(7, 5, 5, 1))[0, 0]), 0.0)

    def test_silhouette_scales_with_height(self):
        a, b = cube(2, 0, 2, 4), torch.zeros(G, G, G, device=DEV)
        b[2:6, 0:8, 2:6] = 1                                                      # same footprint, twice as tall
        self.assertAlmostEqual(float(C.silhouette_iou(a, b.reshape(1, -1))[0, 0]), 0.5, places=5)

    def test_height_profile_values(self):
        a, b = cube(2, 0, 2, 4), torch.zeros(G, G, G, device=DEV)
        b[2:6, 0:8, 2:6] = 1                                                      # 16 columns, heights 4 vs 8
        self.assertAlmostEqual(float(C.height_profile(a, b.reshape(1, -1))[0, 0]), 1 - (4 / 16), places=5)
        far = cube(10, 0, 10, 4)                                                  # disjoint footprints, equal height: 32 columns, |dh| = 4 each
        self.assertAlmostEqual(float(C.height_profile(a, far)[0, 0]), 1 - (4 / 16), places=5)

    def test_closeness_metric_argument_and_shapes(self):
        g = self.corpus_g()
        tgt = torch.cat([cube(0, 0, 0, 2), cube(4, 0, 4, 6)])
        for m in C.METRICS:
            r, j = self.corpus.closeness(g, tgt, m)
            self.assertEqual(r.shape, (1,))
            self.assertEqual(int(j[0]), 1)

    @classmethod
    def setUpClass(cls):
        cls.corpus = C.Corpus(fake_train(), DEV)

    @staticmethod
    def corpus_g():
        return cube(4, 0, 4, 6).cpu().numpy()


if __name__ == "__main__":
    unittest.main()
