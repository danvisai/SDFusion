"""The batched scorer in generate.py must match the training-path scorer (V.collate). Needs a GPU and the pilot data.
Run: ./venv/bin/python scripts/voxel_placement/test_generate.py --data <dir> --model <model.pt>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import generate as Gn  # noqa: E402
from scripts.voxel_placement import validator as V  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--model", required=True)
a = ap.parse_args()
ev = V.Examples(Path(a.data) / "eval.npz")
model = V.Validator().cuda().eval()
model.load_state_dict(torch.load(a.model, map_location="cuda"))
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
print("max abs logit difference over 40 prefixes x 6 candidates:", worst)
assert worst < 1e-2, worst
print("OK")
