"""The batched scorer in generate.py must match the training-path scorer (V.collate).

Needs a GPU, the pilot data and a validator checkpoint; skipped otherwise. Set VP_DATA (dir with eval.npz) and VP_MODEL
(validator model.pt), e.g. VP_DATA=<vp_data>/pilot VP_MODEL=<vp_data>/runs/A/model.pt, then:
    ./venv/bin/python -m unittest scripts.voxel_placement.test_generate
"""
import os
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.voxel_placement import generate as Gn
from scripts.voxel_placement import validator as V

DATA, MODEL = os.environ.get("VP_DATA"), os.environ.get("VP_MODEL")


@unittest.skipUnless(torch.cuda.is_available() and DATA and MODEL and Path(DATA, "eval.npz").exists() and Path(MODEL).exists(),
                     "needs a GPU, VP_DATA (dir with eval.npz) and VP_MODEL (validator model.pt)")
class ScorerMatchesCollateTest(unittest.TestCase):
    def test_fast_scorer_matches_training_path(self):
        ev = V.Examples(Path(DATA) / "eval.npz")
        model = V.Validator().cuda().eval()
        model.load_state_dict(torch.load(MODEL, map_location="cuda"))
        rng = np.random.default_rng(0)
        worst = 0.0
        for i in rng.choice(len(ev), 40, replace=False):
            fp, prefix, cand, _ = ev[int(i)]
            others = np.stack([ev[int(j)][2] for j in rng.choice(len(ev), 5, replace=False)])       # arbitrary candidates
            cands = np.vstack([cand[None], others]).astype(np.int16)
            fast = Gn.score(model, fp, prefix, cands, amp=False)
            with torch.no_grad():
                fp_, blocks, pad, is_cand, _ = V.collate([(fp, prefix, c, 0) for c in cands])
                ref = model(fp_.cuda(), blocks.cuda(), pad.cuda(), is_cand.cuda()).float().cpu().numpy()
            worst = max(worst, float(np.abs(fast - ref).max()))
        self.assertLess(worst, 1e-2, f"max abs logit difference over 40 prefixes x 6 candidates: {worst}")


if __name__ == "__main__":
    unittest.main()
