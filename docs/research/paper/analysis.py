"""Recompute every number in the paper's result tables from the JSON files in data/.
Usage (repo root): ./sdfusion/bin/python docs/research/paper/analysis.py
data/table1_perbuilding.json is the --out of train_height_map_generator.py --median_decode --fit_decode;
both it and the recovery records are cut down to the fields read here."""
import json, pathlib
import h5py
import numpy as np

HERE = pathlib.Path(__file__).parent
REPO = HERE.parents[2]
A = json.load(open(HERE / "data/table1_perbuilding.json"))["per_building"]
ARMS = ["blockout", "mean_roof", "nn_retrieval", "heightmap_ce", "heightmap_ce_median", "heightmap_ce_median_fit"]
carve = np.array([r["blockout_extra"] >= 0.02 for r in A["blockout"]])
ids = np.array([r["id"] for r in A["blockout"]])
rng = np.random.default_rng(0)
boot = rng.integers(0, carve.sum(), (5000, carve.sum()))


def col(arm, key):
    assert [r["id"] for r in A[arm]] == list(ids)
    return np.array([r[key] for r in A[arm]])[carve]


def ci(v, f=np.median):
    lo, hi = np.percentile(f(v[boot], axis=1), [2.5, 97.5])
    return f(v), lo, hi


print("carve-needing n =", carve.sum(), " flat n =", (~carve).sum())
for a in ARMS:
    e, m, iou = col(a, "extra"), col(a, "missing"), col(a, "vol_iou")
    deg = (m >= 0.15).astype(float)
    print(f"{a:26s} missing {np.median(m):.4f} extra %.4f [%.4f, %.4f]" % ci(e),
          "iou %.4f [%.4f, %.4f]" % ci(iou), "degen %.4f [%.4f, %.4f]" % ci(deg, np.mean))

print("\npaired, per building, against 1-NN retrieval")
for a in ["heightmap_ce_median", "heightmap_ce_median_fit"]:
    for key, better in (("extra", -1), ("vol_iou", 1), ("missing", -1)):
        d = (col(a, key) - col("nn_retrieval", key)) * better
        print(f"  {a:26s} {key:8s} wins {np.mean(d > 0):.3f} ties {np.mean(d == 0):.3f} losses {np.mean(d < 0):.3f}")

with h5py.File(REPO / "data/real_massing_v1/real.h5") as f:
    region = np.array([int(f["source_id"][int(i)]) for i in ids])[carve]
print("\nby region (median extra / median IoU / degeneration)")
for r, name in enumerate(["NL", "DE", "JP"]):
    s = region == r
    if not s.any():
        print(f"  {name} n=  0 (no Japanese building needs carving)")
        continue
    for a in ["blockout", "nn_retrieval", "heightmap_ce_median", "heightmap_ce_median_fit"]:
        print(f"  {name} n={s.sum():3d} {a:26s} {np.median(col(a,'extra')[s]):.4f} "
              f"{np.median(col(a,'vol_iou')[s]):.4f} {np.mean(col(a,'missing')[s] >= 0.15):.4f}")

print("\nrecovery (carve-needing)")
keep = {int(i) for i in ids[carve]}
for f in sorted((HERE / "data").glob("recovery_*.json"), key=lambda p: (p.stem.split("_k")[0], int(p.stem.split("_k")[1]))):
    pb = json.load(open(f))["per_building"]
    rows = [v for k, v in pb.items() if int(k) in keep]
    if len(rows) != len(keep):
        print(f"  {f.stem}: matched {len(rows)} of {len(keep)}")
        continue
    e, iou = np.array([r["extra"] for r in rows]), np.array([r["vol_iou"] for r in rows])
    print(f"  {f.stem:22s} extra med {np.median(e):.4f} mean {e.mean():.4f}  iou med {np.median(iou):.4f} "
          f"mean {iou.mean():.4f}  under0.02 {np.mean(e <= 0.02):.3f}  exact {np.mean(e == 0):.3f}")
