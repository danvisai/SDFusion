"""CPU baselines for the contact ablation (#186): B1 without the touch count, and B0 plus the touch count only.
Pre-registration: docs/wayfinding/voxel-placement/contact-ablation-preregistration.md

Run: ./venv/bin/python scripts/voxel_placement/contact_baselines.py --data <dir> --out <json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement.baselines import features  # noqa: E402
from scripts.voxel_placement.metrics import pilot_metrics  # noqa: E402

TOUCH = 10          # column of the touch fraction in B1's feature matrix (7 B0 columns, then k, top, coverage, touch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-train", type=int, default=300_000)
    a = ap.parse_args()
    tr, ev = np.load(Path(a.data) / "train.npz"), np.load(Path(a.data) / "eval.npz")
    _, tr1, ytr, _, _ = features(tr, a.max_train)
    _, ev1, yev, pid_ev, _ = features(ev)
    cols = {"B1_no_touch": [c for c in range(11) if c != TOUCH], "B0_plus_touch": list(range(7)) + [TOUCH]}
    res = {}
    for name, c in cols.items():
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(tr1[:, c], ytr)
        res[name] = pilot_metrics(pid_ev, yev, clf.predict_proba(ev1[:, c])[:, 1])
        print(name, {k: res[name][k] for k in ("M1_auc", "M2_paired_acc", "M3_top1_of_8")}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
