import unittest

from scripts.voxel_placement import pair_audit as P


def cards(spec):
    """spec: {comparison: [(side A arm is first?, answer)]} -> key, answers"""
    key, ans = [], {}
    for c, items in spec.items():
        x, y = P.COMPARISONS[c]
        for first_is_a, a in items:
            ci = len(key)
            key.append(dict(card=ci, building=ci, comparison=c, A=x if first_is_a else y, B=y if first_is_a else x))
            ans[f"p{ci}"] = a
    return key, ans


class PairAuditTests(unittest.TestCase):
    def test_binom_tail(self):
        self.assertAlmostEqual(P.binom_p_ge(0, 5), 1.0)
        self.assertAlmostEqual(P.binom_p_ge(5, 5), 1 / 32)
        self.assertEqual(P.binom_p_ge(1, 0), 1.0)

    def test_tally_resolves_sides(self):
        key, ans = cards({"I": [(True, "A"), (False, "A"), (True, "none")]})
        t = P.tally(key, ans)["I"]
        self.assertEqual((t["first"], t["second"], t["none"]), (1, 1, 1))

    def test_non_discriminating_when_real_not_picked(self):
        key, ans = cards({"I": [(True, "A")] * 5 + [(True, "B")] * 7, "P1": [(True, "A")] * 12})
        self.assertEqual(P.verdict(P.tally(key, ans))[1], "NON-DISCRIMINATING")

    def test_taper_preferred(self):
        key, ans = cards({"I": [(True, "A")] * 12, "P1": [(True, "A")] * 11 + [(True, "B")]})
        self.assertEqual(P.verdict(P.tally(key, ans))[1], "TAPER PREFERRED")

    def test_cover_preferred(self):
        key, ans = cards({"I": [(True, "A")] * 12, "P1": [(True, "B")] * 11 + [(True, "A")]})
        self.assertEqual(P.verdict(P.tally(key, ans))[1], "COVER PREFERRED")

    def test_no_difference_and_inconclusive(self):
        key, ans = cards({"I": [(True, "A")] * 12, "P1": [(True, "A")] * 6 + [(True, "B")] * 6})
        self.assertEqual(P.verdict(P.tally(key, ans))[1], "NO DETECTABLE DIFFERENCE")
        key, ans = cards({"I": [(True, "A")] * 12, "P1": [(True, "A")] * 3 + [(True, "none")] * 12})
        self.assertEqual(P.verdict(P.tally(key, ans))[1], "INCONCLUSIVE")


if __name__ == "__main__":
    unittest.main()
