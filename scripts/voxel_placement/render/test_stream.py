import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.voxel_placement import closeness as C
from scripts.voxel_placement import legal_mask as L
from scripts.voxel_placement import tournament_rl as T
from scripts.voxel_placement.policy import RULE
from scripts.voxel_placement.render import step_log as S
from scripts.voxel_placement.render import stream as ST
from scripts.voxel_placement.test_closeness import DEV, fake_train


def place_random(e, rng):
    """One lockstep step without a policy: a random legal block, as collect() would place it."""
    pool = L.candidate_blocks(L.legal_positions(e["fcells"], e["occ"], RULE))
    blk = pool[rng.integers(len(pool))]
    L.paint(e["occ"], blk)
    e["blocks"][e["t"]] = blk
    e["t"] += 1


class StreamEvents(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "s.ndjson"
        self.d = fake_train(80)
        self.corpus = C.Corpus(self.d, dev=DEV)
        self.slog = S.StepLog(self.path)
        self.stream = ST.Stream(self.slog, self.corpus, lambda e: self.d["pcs"][int(self.d["offs"][e["b"]]):int(self.d["offs"][e["b"] + 1])])

    def tearDown(self):
        self.slog.close()
        self.dir.cleanup()

    def envs(self):
        a = T.group_envs(self.d, self.corpus, 3, 0, 4)
        w = T.group_envs(self.d, self.corpus, 7, 1000, 2, watch=True, exclude=False)
        return a + w

    def events(self):
        return [json.loads(x) for x in self.path.read_text().splitlines()]

    def test_iter_groups_are_dense_and_carry_targets_box_and_real(self):
        envs = self.envs()
        self.stream.begin(5, envs)
        ev = self.events()[0]
        self.assertEqual([g["g"] for g in ev["groups"]], [0, 1])
        self.assertEqual([g["watch"] for g in ev["groups"]], [False, True])
        self.assertEqual([len(g["agents"]) for g in ev["groups"]], [4, 2])
        self.assertEqual(S.unpack_bits(ev["groups"][0]["targets"], 50 * 4096).size, 50 * 4096)
        self.assertIsNone(ev["groups"][0]["real"])
        real = S.unpack_bits(ev["groups"][1]["real"], 4096)
        self.assertTrue((real == C.grid_of(self.stream.real_of(envs[-1]))).all())

    def test_running_score_is_sampled_and_equals_the_final_scorer(self):
        envs, rng = self.envs(), np.random.default_rng(0)
        self.stream.begin(0, envs)
        for _ in range(S.SAMPLE_EVERY + 1):
            for e in envs:
                place_random(e, rng)
            self.stream.on_step(envs)
        steps = [e for e in self.events() if e["k"] == "s"]
        self.assertEqual([("r" in s) for s in steps], [True] + [False] * (S.SAMPLE_EVERY - 1) + [True])
        s = steps[S.SAMPLE_EVERY]
        for i, aid in enumerate(s["a"]):                                   # recompute R from the block list: it must match the streamed one
            e = envs[aid]
            R, k = self.corpus.closeness(C.grid_of(e["blocks"][:e["t"]])[None], e["targets"], "iou")
            self.assertAlmostEqual(s["r"][i], float(R[0]), places=3)
            self.assertEqual(s["tk"][i], int(k[0]))
        self.assertEqual(s["t"], S.SAMPLE_EVERY)
        self.assertEqual(s["b"][0], [int(v) for v in envs[s["a"][0]]["blocks"][S.SAMPLE_EVERY]])

    def test_iter_carries_the_boxes_r_against_the_groups_targets(self):
        envs = self.envs()
        self.stream.begin(0, envs)
        for g in self.events()[0]["groups"]:
            R, _ = self.corpus.closeness(S.unpack_bits(g["box"], 4096)[None], envs[g["agents"][0]]["targets"], "iou")
            self.assertAlmostEqual(g["box_r"], float(R[0]), places=3)

    def test_end_reports_every_agent(self):
        envs, rng = self.envs(), np.random.default_rng(1)
        self.stream.begin(0, envs)
        for _ in range(3):
            for e in envs:
                place_random(e, rng)
        for i, e in enumerate(envs):
            e["R"], e["complete"] = 0.5 + 0.01 * i, False
        self.stream.end(envs)
        end = self.events()[-1]
        self.assertEqual(sorted(end["agents"], key=int), [str(i) for i in range(6)])
        self.assertEqual(end["agents"]["2"]["n"], 3)
        self.assertIsNone(end["agents"]["0"]["A"])


if __name__ == "__main__":
    unittest.main()
