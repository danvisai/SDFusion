"""The Space demo must feed the network what the server feeds it, and read it back the same way.

Run: env -u LD_PRELOAD -u LD_LIBRARY_PATH PYTHONPATH=. ./sdfusion/bin/python scripts/site/test_space_parity.py
Exit status is the number of mismatching cases.
"""
import sys
from pathlib import Path

import numpy as np

from scripts.foundations import train_height_map_generator as hm
from scripts.server import town_generate_service as town
from scripts.site.test_demo_parity import SHAPES

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hf/space"))
import geometry as geo  # noqa: E402


def main() -> int:
    rng = np.random.default_rng(0)
    bad = 0
    for name, pts in SHAPES.items():
        height = 30.0 if name == "tall" else float(np.round(rng.uniform(4, 16), 1))
        region = int(rng.integers(0, 3))
        p = np.asarray(pts, np.float64)
        s, cx, cz = town._footprint_normalization(p, height)
        fp = town._rasterize_footprint(p, s, cx, cz).astype(bool)
        y0, y1 = town._height_voxel_range(height, s)
        mask, extent, cell = geo.footprint_grid(p, height)
        logits = rng.normal(size=(hm.RES, *fp.shape))
        ok = (np.array_equal(mask, fp) and extent == y1 - y0 + 1 and abs(cell - s * town.SPACING) < 1e-12
              and np.array_equal(geo.condition_channels(mask, extent, height, region),
                                 hm.condition_channels(fp, extent, height, region))
              and np.array_equal(geo.decode(logits, mask, extent, "mode"), hm.decode_logits(logits, fp, extent))
              and np.array_equal(geo.decode(logits, mask, extent, "median"),
                                 hm.decode_logits(logits, fp, extent, quantile=0.5)))
        # The mesh must be closed and wound outwards: its signed volume is the number of filled voxels.
        h = geo.decode(logits, mask, extent, "median")
        tri = geo.to_mesh(h, cell).triangles
        signed = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
        ok = ok and np.isclose(signed, h.sum() * cell ** 3, rtol=1e-6)
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return bad


if __name__ == "__main__":
    sys.exit(main())
