"""The browser demo must feed the network what the server feeds it, and read it back the same way.

Run: env -u LD_PRELOAD -u LD_LIBRARY_PATH PYTHONPATH=. ./sdfusion/bin/python scripts/site/test_demo_parity.py
Needs `node`. Exit status is the number of mismatching cases.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.foundations import train_height_map_generator as hm
from scripts.server import town_generate_service as town

HERE = Path(__file__).resolve().parent
SHAPES = {
    "rect": [[0, 0], [14, 0], [14, 18], [0, 18]],
    "L": [[0, 0], [18, 0], [18, 8], [8, 8], [8, 16], [0, 16]],
    "T": [[0, 0], [21, 0], [21, 7], [14, 7], [14, 19], [7, 19], [7, 7], [0, 7]],
    "U": [[0, 0], [20, 0], [20, 17], [14, 17], [14, 6], [6, 6], [6, 17], [0, 17]],
    "tilted": [[0, 6], [12, 0], [20, 14], [8, 20]],
    "triangle": [[0, 0], [23.7, 3.1], [9.2, 17.9]],
    "tall": [[0, 0], [7, 0], [7, 9], [0, 9]],
}


def main() -> int:
    rng = np.random.default_rng(0)
    ck = hm.load_checkpoint(HERE.parents[1] / "weights/massing-heightmap/heightmap_ce.pt")
    net = hm.build_model(hm.head_channels(ck["objective"]), width=ck["width"])
    net.load_state_dict(ck["state"])
    net.eval()
    cases, want = [], []
    for name, pts in SHAPES.items():
        height = 30.0 if name == "tall" else float(np.round(rng.uniform(4, 16), 1))
        region = int(rng.integers(0, 3))
        p = np.asarray(pts, np.float64)
        s, cx, cz = town._footprint_normalization(p, height)
        fp = town._rasterize_footprint(p, s, cx, cz).astype(bool)
        y0, y1 = town._height_voxel_range(height, s)
        x = hm.condition_channels(fp, y1 - y0 + 1, height, region)
        with torch.no_grad():
            logits = net(torch.from_numpy(x)[None])[0].numpy()
        cases.append(dict(name=name, points=pts, height=height, region=region, logits=logits.ravel().tolist()))
        want.append(dict(y0=y0, y1=y1, mask=fp.astype(int).ravel(), x=x.ravel(),
                         mode=hm.decode_logits(logits, fp, y1 - y0 + 1).ravel(),
                         median=hm.decode_logits(logits, fp, y1 - y0 + 1, quantile=0.5).ravel()))
    got = json.loads(subprocess.run(["node", str(HERE / "parity.mjs")], input=json.dumps(cases),
                                    capture_output=True, text=True, check=True).stdout)
    bad = 0
    for case, w, g in zip(cases, want, got):
        diffs = {k: int((np.abs(np.asarray(g[k], np.float64) - np.asarray(w[k], np.float64)) > 1e-5).sum())
                 for k in ("y0", "y1", "mask", "x", "mode", "median")}
        ok = not any(diffs.values())
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {case['name']:9s} {'' if ok else diffs}")
    return bad


if __name__ == "__main__":
    sys.exit(main())
