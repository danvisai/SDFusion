import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.voxel_placement import closeness as C
from scripts.voxel_placement import legal_mask as L
from scripts.voxel_placement.render import step_log as S


class PackBits(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(0)
        for n in (1, 7, 8, 4096, 50 * 4096):
            a = rng.random(n) < 0.3
            self.assertTrue((S.unpack_bits(S.pack_bits(a), n) == a).all())

    def test_packed_size_is_an_eighth(self):
        self.assertLessEqual(len(S.pack_bits(np.ones(4096, bool))), 4096 // 8 * 4 // 3 + 4)


class OccupancyMatchesGridOf(unittest.TestCase):
    """The live scorer reads each agent's running occupancy; it must be the same grid the final scorer builds from the block list."""

    def test_painted_occ_equals_grid_of(self):
        rng = np.random.default_rng(1)
        occ, blocks = np.zeros((L.GC,) * 3, bool), []
        for _ in range(40):
            s = int(rng.choice([1, 2, 4]))
            b = [int(rng.integers(0, L.GC // s)) * s * 4 for _ in range(3)] + [s * 4]
            L.paint(occ, b)
            blocks.append(b)
        self.assertTrue((occ.reshape(-1) == C.grid_of(np.array(blocks))).all())


class Log(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "steps.ndjson"
        self.logs = []

    def tearDown(self):
        for log in self.logs:
            log.close()
        self.dir.cleanup()

    def mk(self):
        self.logs.append(S.StepLog(self.path))
        return self.logs[-1]

    def lines(self):
        return [json.loads(x) for x in self.path.read_text().splitlines()]

    def test_events_are_one_json_object_per_line_and_flushed(self):
        log = self.mk()
        log.begin_iter(3, [dict(g=0, watch=False, building=5, budget=10, cells=np.ones((16, 16), bool), box=np.zeros(4096, bool), box_r=0.6,
                                targets=np.zeros((50, 4096), bool), real=None, agents=[0, 1])])
        log.steps(3, 0, [0, 1], [[0, 0, 0, 4], [4, 0, 0, 4]])
        ev = self.lines()                                   # read before close: every event must already be on disk
        self.assertEqual([e["k"] for e in ev], ["iter", "s"])
        self.assertEqual(ev[1]["a"], [0, 1])
        self.assertEqual(ev[1]["b"], [[0, 0, 0, 4], [4, 0, 0, 4]])
        self.assertNotIn("r", ev[1])

    def test_live_scores_ride_on_the_step(self):
        log = self.mk()
        log.steps(0, 8, [2, 5], [[0, 0, 0, 4], [0, 0, 0, 4]], r=[0.5, 0.25], k=[3, 7])
        e = self.lines()[0]
        self.assertEqual((e["r"], e["tk"], e["k"]), ([0.5, 0.25], [3, 7], "s"))

    def test_iter_event_carries_targets_packed(self):
        log = self.mk()
        tg = np.random.default_rng(2).random((50, 4096)) < 0.2
        log.begin_iter(0, [dict(g=0, watch=True, building=1, budget=9, cells=np.zeros((16, 16), bool), box=tg[0], box_r=0.7, targets=tg, real=tg[1], agents=[0])])
        g = self.lines()[0]["groups"][0]
        self.assertTrue((S.unpack_bits(g["targets"], 50 * 4096).reshape(50, 4096) == tg).all())
        self.assertTrue((S.unpack_bits(g["real"], 4096) == tg[1]).all())
        self.assertTrue(g["watch"])

    def test_appends_across_instances(self):
        self.mk().phase(0, "update")
        self.mk().phase(1, "collect")
        self.assertEqual([e["name"] for e in self.lines()], ["update", "collect"])


if __name__ == "__main__":
    unittest.main()
