import unittest

from scripts.voxel_placement import analyze_tournament_rl as A


class T0(unittest.TestCase):
    def rows(self, last):
        return [dict(iter=-1, mean_group_R=0.78)] + [dict(iter=i, mean_group_R=0.0) for i in range(3)] + [dict(iter=10 + i, mean_group_R=v) for i, v in enumerate(last)]

    def test_needs_the_baseline_plus_0_02_on_the_last_five(self):
        self.assertTrue(A.t0(self.rows([0.80] * 5))["passed"])
        self.assertFalse(A.t0(self.rows([0.79] * 5))["passed"])

    def test_only_the_last_five_count(self):
        self.assertTrue(A.t0(self.rows([0.0, 0.0, 0.0] + [0.81] * 5))["passed"])


class Verdict(unittest.TestCase):
    ok = dict(a=True, b=True, c=True)

    def test_order(self):
        self.assertEqual(A.verdict(False, True, True, self.ok), "NOT TRAINED")
        self.assertEqual(A.verdict(True, False, True, self.ok), "DOES NOT WIN")
        self.assertEqual(A.verdict(True, True, False, self.ok), "WINS ONLY AS WELL AS A BOX")
        self.assertTrue(A.verdict(True, True, True, dict(a=True, c=False)).startswith("WINS BY COPYING OR COLLAPSE (c"))
        self.assertTrue(A.verdict(True, True, True, self.ok).startswith("WINS"))


class Findings(unittest.TestCase):
    def gates(self, **passed):
        base = dict(T0=True, W1=True, W1b=True, W3a=True, W3b=True, W3c=True, coverage=True)
        base.update(passed)
        return [dict(name=k, value=0.1, bar=0.2, passed=v, waived=False) for k, v in base.items()]

    def test_a_collapse_is_named_even_when_the_box_gate_decides_the_label(self):
        gates = self.gates(W1b=False, W3b=False)
        self.assertEqual(A.verdict(True, True, False, dict(a=True, b=False, c=True)), "WINS ONLY AS WELL AS A BOX")
        lines = A.findings(gates)
        self.assertEqual([x.split()[0] for x in lines], ["W1b", "W3b"])
        self.assertIn("needs >= 0.200", lines[1])

    def test_nothing_to_report_when_all_pass(self):
        self.assertEqual(A.findings(self.gates()), [])

    def test_a_waived_failure_is_still_listed_and_marked(self):
        g = self.gates(T0=False)
        g[0]["waived"] = True
        self.assertIn("waived", A.findings(g)[0])


class W2(unittest.TestCase):
    ks = lambda self, s1, s7: {"S1_max_height": s1, "S7_ground_contact_share": s7}

    def test_rises_are_measured_against_p1_and_the_score_against_twice_real(self):
        g = {x["name"]: x for x in A.w2_gates(self.ks(0.5, 0.3), self.ks(0.4, 0.2), 7.0, 3.86, 1.0)}
        self.assertTrue(g["W2 S1 rise"]["passed"] and g["W2 S7 rise"]["passed"] and g["W2 score"]["passed"] and g["W2 coverage"]["passed"])
        g = {x["name"]: x for x in A.w2_gates(self.ks(0.7, 0.3), self.ks(0.4, 0.2), 8.0, 3.86, 0.7)}
        self.assertEqual([k for k, v in g.items() if not v["passed"]], ["W2 S1 rise", "W2 score", "W2 coverage"])
        self.assertAlmostEqual(g["W2 score"]["bar"], 7.72)


if __name__ == "__main__":
    unittest.main()
