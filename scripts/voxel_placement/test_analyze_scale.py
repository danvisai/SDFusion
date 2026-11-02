"""The scale-up verdict mapping (pre-registered in scale-preregistration.md)."""
import unittest

from scripts.voxel_placement.analyze_scale import verdict


class VerdictTest(unittest.TestCase):
    def test_broken_wins_over_everything(self):
        self.assertEqual(verdict(False, True, True), "SCALE-UP BROKEN")

    def test_d1_pass_is_a_fix(self):
        self.assertEqual(verdict(True, True, False), "SCALE FIXES THE EXPLOIT")

    def test_partial_and_none(self):
        self.assertEqual(verdict(True, False, True), "SCALE HELPS BUT DOES NOT FIX IT")
        self.assertEqual(verdict(True, False, False), "SCALE DOES NOT HELP")


if __name__ == "__main__":
    unittest.main()
