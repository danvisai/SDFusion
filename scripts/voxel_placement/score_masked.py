"""Test-time-only contact ablation (#186): score a trained validator on mask-ablated eval states, no retraining.

Run: ./venv/bin/python scripts/voxel_placement/score_masked.py --data <dir> --model <model.pt> --mask near --out <json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import validator as V  # noqa: E402
from scripts.voxel_placement.metrics import pilot_metrics  # noqa: E402
from scripts.voxel_placement.train_validator import score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mask", required=True, choices=["face", "near"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ev = V.Examples(Path(a.data) / "eval.npz", mask=a.mask)
    model = V.Validator().cuda()
    model.load_state_dict(torch.load(a.model, map_location="cuda"))
    m = pilot_metrics(ev.pid, ev.label, score(model, ev, "cuda"))
    Path(a.out).write_text(json.dumps(m, indent=1))
    print({k: m[k] for k in ("M1_auc", "M2_paired_acc", "M3_top1_of_8")})


if __name__ == "__main__":
    main()
