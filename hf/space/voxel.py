"""Voxel placement on a drawn footprint: add blocks one at a time, each the validator's favourite of N legal proposals."""
import time
from pathlib import Path

import numpy as np
import torch

from scripts.server import town_generate_service as town
from scripts.voxel_placement import generate as G
from scripts.voxel_placement import legal_mask as L
from scripts.voxel_placement import validator as V

ROOT = Path(town.__file__).resolve().parents[2]
CKPT = next((p for p in (ROOT / "voxel-placement" / "runs/A/model.pt", ROOT.parent / "vp_data/runs/A/model.pt")
             if p.exists()), None)
# Share of each block size (in 4-voxel cells) among real pieces in the training set (vp_data/pilot/train.npz).
SIZE_SHARE = {1: 0.854709, 2: 0.137104, 4: 0.008174, 8: 0.000013}
_state = {}


def load(device: str) -> None:
    model = V.Validator().to(device)
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    _state.update(model=model.eval(), device=device)


def build(points, height: float, fill: float = 0.85, proposals: int = 64, rule: str = "taper", seed: int = 0) -> dict:
    """Metre footprint and height -> the placed blocks, in order, as metre cubes [x, y, z, edge].

    `fill` sets the volume budget as a share of the extruded block. Rules are those of legal_mask.legal_positions."""
    pts = np.asarray(points, np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or height <= 0:
        raise town.HTTPException(400, "need at least 3 footprint points and a positive height")
    if rule not in ("pilot", "area", "cover", "taper"):
        raise town.HTTPException(400, f"unknown rule {rule!r}")
    s, cx, cz = town._footprint_normalization(pts, height)
    fp = town._rasterize_footprint(pts, s, cx, cz).astype(np.float32)
    y0, y1 = town._height_voxel_range(height, s)
    levels = max(1, round((y1 - y0 + 1) / 4))
    cells = L.footprint_cells(fp > 0)
    if not cells.any():
        raise town.HTTPException(400, "the footprint is too thin for 4-voxel blocks; draw it larger or lower the height")
    budget = round(int(cells.sum()) * levels * float(np.clip(fill, 0.1, 1.0)))
    t0 = time.time()
    blocks, scores, reached, _ = G.generate(_state["model"], fp, budget, SIZE_SHARE, int(np.clip(proposals, 1, 256)),
                                            np.random.default_rng(seed), rule=rule)
    cell = s * town.SPACING
    # Block coordinates follow the footprint array, which is [z, x]: the first one runs along world z.
    world = [[float((c * town.SPACING - 1) * s + cx - cell / 2), float(b * cell),
              float((a * town.SPACING - 1) * s + cz - cell / 2), float(n * cell)] for a, b, c, n in blocks.tolist()]
    return dict(blocks=world, scores=[round(float(v), 3) for v in scores], reached=bool(reached),
                seconds=round(time.time() - t0, 1))
