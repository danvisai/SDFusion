"""Side-by-side renders for the cover-rule and preference-search results (#186). Labelled, no scores hidden: this is for looking, not an audit.

Run: ./venv/bin/python scripts/voxel_placement/render_constraint.py --data <pilot> --root <vp_data> --out <html> [--n 6]
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement.analyze_mitigation import load  # noqa: E402
from scripts.voxel_placement.whole_building_audit import building_png  # noqa: E402


def bbox_for(fcells, sets):
    xs, zs = np.nonzero(fcells)
    top = max(int(((v[:, 1] + v[:, 3]) // 4).max()) for v in sets if len(v)) + 1
    return np.array([xs.min(), zs.min()]), np.array([xs.max() + 1, zs.max() + 1, top])


def table(ev, b, cols, note):
    fc = L.footprint_cells(ev["fp"][b])
    bb = bbox_for(fc, [blk for _, blk, _ in cols])
    cells = "".join(f'<td><div class="lab">{name}</div><img src="data:image/png;base64,{building_png(ev, b, blk, bb)}"><div class="sc">{sc}</div></td>'
                    for name, blk, sc in cols)
    return f'<h3>Footprint {b} <span class="n">{note}</span></h3><table><tr>{cells}</tr></table>'


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "root", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    root = Path(a.root)
    real = load(root / "gen/gen_N0.pkl")
    area = {n: load(root / "pol" / f"gen_P_N{n}.pkl") for n in (1, 512)}
    cover = {n: load(root / "cover" / f"gen_P_N{n}.pkl") for n in (1, 512)}
    pools = {r["building"]: r for p in sorted((root / "preference").glob("pool_*.pkl")) for r in pickle.load(open(p, "rb"))}
    from scripts.voxel_placement import preference_model as M
    model = dict(np.load(root / "preference/preference_model.npz"))
    ids = sorted(b for b in pools if b in area[1] and b in cover[512])
    ids = [ids[i] for i in np.random.default_rng(5).choice(len(ids), a.n, replace=False)]
    s = lambda r, k: f"validator {np.mean(r[k]):.2f}/placement"
    html = ["<h2>Cover rule: area rule vs cover rule, best of N proposals per step</h2>"]
    for b in ids:
        html.append(table(ev, b, [("real", real[b]["real"], s(real[b], "scores")),
                                  ("area, N=1", area[1][b]["blocks"], s(area[1][b], "scores")),
                                  ("area, N=512", area[512][b]["blocks"], s(area[512][b], "scores")),
                                  ("cover, N=1", cover[1][b]["blocks"], s(cover[1][b], "scores")),
                                  ("cover, N=512", cover[512][b]["blocks"], s(cover[512][b], "scores"))], ""))
    html.append("<h2>Whole-building pick from 64 P1 samples: random vs learned reward vs validator</h2>")
    fcs = {b: L.footprint_cells(ev["fp"][b]) for b in ids}
    for b in ids:
        c = pools[b]["cands"]
        rw = [M.reward(model, M.features_from(fcs[b], x["blocks"], x["scores"])) for x in c]
        vs = [x["scores"].mean() for x in c]
        ir, iv = int(np.argmax(rw)), int(np.argmax(vs))
        html.append(table(ev, b, [("real", pools[b]["real"], ""), ("random (first)", c[0]["blocks"], f"reward {rw[0]:.2f}"),
                                  ("learned reward pick", c[ir]["blocks"], f"reward {rw[ir]:.2f}"),
                                  ("validator pick", c[iv]["blocks"], f"reward {rw[iv]:.2f}, validator {vs[iv]:.2f}")], ""))
    css = ("body{font-family:sans-serif;margin:16px;background:#fff;color:#111}table{border-collapse:collapse}td{padding:4px;text-align:center;vertical-align:top}"
           "img{width:330px}.lab{font-weight:600}.sc{font-size:12px;color:#555}h3{margin:18px 0 4px}")
    Path(a.out).write_text(f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'><title>Cover and preference renders</title><style>{css}</style>{''.join(html)}")
    print("wrote", a.out, "footprints", ids)


if __name__ == "__main__":
    main()
