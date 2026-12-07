import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.voxel_placement import closeness as C
from scripts.voxel_placement import legal_mask as L
from scripts.voxel_placement.render import samples_log as SL
from scripts.voxel_placement.render import step_log as S
from scripts.voxel_placement.test_closeness import DEV, fake_train


class SamplesLog(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "s.ndjson"
        self.d = fake_train(80)
        self.corpus = C.Corpus(self.d, dev=DEV)
        self.real = lambda b: self.d["pcs"][int(self.d["offs"][b]):int(self.d["offs"][b + 1])]
        self.ev = dict(fp=self.d["fp"])

    def tearDown(self):
        self.dir.cleanup()

    def build(self, n=2):
        """Two buildings, n copies of each: the first n are the real building's own pieces, the rest are its first half."""
        out = {}
        for b in (3, 7):
            real = self.real(b)
            out[b] = [real] * (n - 1) + [real[:max(1, len(real) // 2)]]
        SL.write_samples_log(self.path, self.corpus, self.ev, out, self.real)
        return out, [json.loads(x) for x in self.path.read_text().splitlines()]

    def test_one_generation_one_group_per_building_one_agent_per_sample(self):
        out, ev = self.build()
        it = next(e for e in ev if e["k"] == "iter")
        self.assertEqual([g["building"] for g in it["groups"]], [3, 7])
        self.assertEqual([g["agents"] for g in it["groups"]], [[0, 1], [2, 3]])
        self.assertTrue(all(g["watch"] and g["real"] is not None for g in it["groups"]))
        self.assertEqual([e["k"] for e in ev if e["k"] != "s"], ["phase", "iter", "end"])

    def test_replaying_the_steps_rebuilds_each_sample_and_the_final_R_matches_the_scorer(self):
        out, ev = self.build()
        got = {}
        for e in ev:
            if e["k"] == "s":
                for a, b in zip(e["a"], e["b"]):
                    got.setdefault(a, []).append(b)
        flat = [s for v in out.values() for s in v]
        for i, s in enumerate(flat):
            self.assertEqual(got[i], np.asarray(s).tolist())
        end = next(e for e in ev if e["k"] == "end")["agents"]
        for i, b in enumerate([3, 3, 7, 7]):
            tg = self.corpus.target_grids(*self.corpus.targets(self.ev["fp"][b]))
            want = float(np.asarray(self.corpus.closeness(C.grid_of(np.asarray(flat[i]))[None], tg)[0])[0])
            self.assertAlmostEqual(end[str(i)]["R"], want, places=5)

    def test_running_R_is_sampled_on_the_registered_cadence(self):
        _, ev = self.build()
        steps = [e for e in ev if e["k"] == "s"]
        self.assertTrue(all(("r" in e) == (e["t"] % S.SAMPLE_EVERY == 0) for e in steps))


if __name__ == "__main__":
    unittest.main()
