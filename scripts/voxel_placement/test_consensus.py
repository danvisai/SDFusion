"""Tests for the consensus helpers (#186 consensus step): pools, masked distributions, product of experts, KL, merging."""
import unittest

import numpy as np
import torch

from scripts.voxel_placement import consensus as C


class PoolTest(unittest.TestCase):
    def test_pool_is_a_subset_of_legal_and_padded(self):
        legal = np.arange(40, dtype=np.int16).reshape(10, 4)
        cands, mask = C.make_pool(legal, np.random.default_rng(0), size=16)
        self.assertEqual(cands.shape, (16, 4))
        self.assertEqual(int(mask.sum()), 10)
        rows = {tuple(r) for r in legal.astype(np.float32)}
        self.assertTrue(all(tuple(r) in rows for r in cands))

    def test_large_legal_set_is_capped_without_repeats(self):
        legal = np.arange(4000, dtype=np.int16).reshape(1000, 4)
        cands, mask = C.make_pool(legal, np.random.default_rng(0), size=64)
        self.assertTrue(mask.all())
        self.assertEqual(len({tuple(r) for r in cands}), 64)


class DistributionTest(unittest.TestCase):
    def test_masked_logp_ignores_padding(self):
        z = torch.tensor([[1.0, 2.0, 100.0]])
        mask = torch.tensor([[True, True, False]])
        p = C.masked_logp(z, mask).exp()
        self.assertAlmostEqual(float(p.sum()), 1.0, places=5)
        self.assertLess(float(p[0, 2]), 1e-12)

    def test_single_weight_recovers_that_teacher(self):
        mask = torch.ones(1, 5, dtype=torch.bool)
        lp = {n: C.masked_logp(torch.randn(1, 5), mask) for n in C.TEACHERS}
        c = C.consensus_logp(lp, (1, 0, 0), mask)
        self.assertTrue(torch.allclose(c, lp["P1"], atol=1e-5))

    def test_product_of_experts_prefers_the_shared_favourite(self):
        mask = torch.ones(1, 3, dtype=torch.bool)
        a = C.masked_logp(torch.tensor([[3.0, 2.0, 0.0]]), mask)
        b = C.masked_logp(torch.tensor([[0.0, 2.0, 3.0]]), mask)
        c = C.consensus_logp({"P1": a, "RL": b, "V": a}, (1, 1, 0), mask)
        self.assertEqual(int(c.argmax()), 1)

    def test_kl_zero_for_equal_and_positive_otherwise(self):
        mask = torch.ones(2, 4, dtype=torch.bool)
        p = C.masked_logp(torch.randn(2, 4), mask)
        q = C.masked_logp(torch.randn(2, 4), mask)
        self.assertTrue(torch.allclose(C.kl(p, p, mask), torch.zeros(2), atol=1e-6))
        self.assertTrue((C.kl(p, q, mask) > 0).all())


class MergeTest(unittest.TestCase):
    def test_average_is_the_weighted_mean(self):
        a, b = {"w": torch.tensor([1.0, 3.0])}, {"w": torch.tensor([3.0, 5.0])}
        self.assertTrue(torch.allclose(C.average([a, b], [0.5, 0.5])["w"], torch.tensor([2.0, 4.0])))


if __name__ == "__main__":
    unittest.main()
