"""Human audit of the validator pilot (#186, #192): build a blind labelling page, then score the answers.

  round 1 (yes/no):        build | score
  round 2 (forced choice): build-pairs | score-pairs
  python human_audit.py <mode> --data <dir> --scores <npy> --out <dir> [--answers <json>]

Pre-registration: docs/wayfinding/voxel-placement/human-audit-preregistration.md
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sklearn.metrics import roc_auc_score  # noqa: E402

CELL, G16, MIN_PREFIX, PER = 4, 16, 6, 20
PREFIX_RGBA = (0.55, 0.60, 0.70, 0.55)
CAND_RGBA = (0.85, 0.20, 0.55, 1.0)
PAIR_PREFIX_RGBA = (0.55, 0.60, 0.70, 0.22)       # round 1 used PREFIX_RGBA
FOOT_RGBA = (0.93, 0.88, 0.75, 1.0)


def cells(p):
    x, y, z, s = (int(v) // CELL for v in p)
    return x, y, z, s


def draw(ax, fp16, prefix, cand, bbox, azim, prefix_rgba=PREFIX_RGBA):
    filled = np.zeros((G16, G16, G16 + 1), bool)              # plot axes (x, z, height + 1); layer 0 = footprint
    color = np.zeros(filled.shape + (4,))
    filled[:, :, 0] = fp16
    color[:, :, 0] = FOOT_RGBA
    for p, rgba in [*[(q, prefix_rgba) for q in prefix], (cand, CAND_RGBA)]:
        x, y, z, s = cells(p)
        filled[x:x + s, z:z + s, y + 1:y + 1 + s] = True
        color[x:x + s, z:z + s, y + 1:y + 1 + s] = rgba
    ax.voxels(filled, facecolors=color, edgecolor=(0, 0, 0, 0.18), linewidth=0.3)
    lo, hi = bbox
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(0, hi[2])
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], hi[2]))
    ax.view_init(elev=24, azim=azim)
    ax.set_axis_off()


def crop(fp16, allp):
    xs, zs = np.nonzero(fp16)
    lo = np.array([min(xs.min(), allp[:, 0].min() // CELL), min(zs.min(), allp[:, 2].min() // CELL)])
    hi = np.array([max(xs.max() + 1, -(-(allp[:, 0] + allp[:, 3]).max() // CELL)),
                   max(zs.max() + 1, -(-(allp[:, 2] + allp[:, 3]).max() // CELL))])
    top = int(-(-(allp[:, 1] + allp[:, 3]).max() // CELL)) + 1
    return lo, np.array([hi[0], hi[1], top])


def prefix_of(z, i):
    b, k = int(z["b"][i]), int(z["k"][i])
    start = int(z["offs"][b])
    return z["pcs"][start:start + k], z["fp"][b].reshape(G16, CELL, G16, CELL).any(axis=(1, 3))


def to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def case_png(z, i):
    prefix, fp16 = prefix_of(z, i)
    cand = z["cand"][i]
    bbox = crop(fp16, np.vstack([prefix, cand[None]]))
    fig = plt.figure(figsize=(9, 4.2), dpi=80)
    for c, azim in enumerate((235, 145)):
        draw(fig.add_subplot(1, 2, c + 1, projection="3d"), fp16, prefix, cand, bbox, azim)
    fig.tight_layout(pad=0.2)
    return to_b64(fig)


def pair_png(z, first, second):
    """Same prefix, two candidates (rows), two camera views (columns), one shared crop."""
    prefix, fp16 = prefix_of(z, first)
    cands = [z["cand"][first], z["cand"][second]]
    bbox = crop(fp16, np.vstack([prefix, *cands]))
    fig = plt.figure(figsize=(9, 8.2), dpi=80)
    for r, cand in enumerate(cands):
        for c, azim in enumerate((235, 145)):
            ax = fig.add_subplot(2, 2, r * 2 + c + 1, projection="3d")
            draw(ax, fp16, prefix, cand, bbox, azim, PAIR_PREFIX_RGBA)   # fainter, so the pink block shows through
            if c == 0:
                ax.set_title("Option " + "AB"[r], fontsize=14, loc="left")
    fig.tight_layout(pad=0.3)
    return to_b64(fig)


def build(a):
    z = dict(np.load(Path(a.data) / "eval.npz"))
    score = np.load(a.scores)
    rng = np.random.default_rng(0)
    ok = z["k"] >= MIN_PREFIX
    real = np.nonzero((z["label"] == 1) & ok)[0]
    swap = np.nonzero((z["label"] == 0) & ok)[0]
    q25, q75 = np.quantile(score[swap], [0.25, 0.75])
    pools = {"real": real, "swap_high": swap[score[swap] >= q75], "swap_low": swap[score[swap] <= q25]}
    used, picks = set(), []
    for name, pool in pools.items():
        order = rng.permutation(pool)
        n = 0
        for i in order:
            if int(z["b"][i]) in used:
                continue
            used.add(int(z["b"][i]))
            picks.append((name, int(i)))
            n += 1
            if n == PER:
                break
    rng.shuffle(picks)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = [dict(case=n, stratum=s, index=i, building=int(z["b"][i]), score=float(score[i]))
           for n, (s, i) in enumerate(picks)]
    (out / "audit_key.json").write_text(json.dumps(key, indent=1))     # not shown to the rater
    cards = "".join(
        f'<section class="card" id="c{n}"><h2>Case {n + 1} of {len(picks)}</h2>'
        f'<img src="data:image/png;base64,{case_png(z, i)}" alt="case {n + 1}">'
        f'<div class="btns" data-case="{n}"><button data-v="yes">Yes</button><button data-v="unsure">Unsure</button>'
        f'<button data-v="no">No</button></div></section>' for n, (s, i) in enumerate(picks))
    (out / "audit.html").write_text(fill_page(cards, len(picks), "Could this still become a building?", INTRO_1,
                                              "vp-audit-1"))
    print("wrote", out / "audit.html", len(picks), "cases;", {k: int((np.array([s for s, _ in picks]) == k).sum()) for k in pools})


def score_answers(a):
    out = Path(a.out)
    key = json.loads((out / "audit_key.json").read_text())
    ans = json.loads(Path(a.answers).read_text())
    rows = [(k, ans.get(str(k["case"]))) for k in key]
    missing = [k["case"] for k, v in rows if v is None]
    if missing:
        sys.exit(f"unanswered cases: {missing}")
    stratum = np.array([k["stratum"] for k, _ in rows])
    sc = np.array([k["score"] for k, _ in rows])
    v = np.array([x for _, x in rows])
    rng = np.random.default_rng(0)

    def stats(idx):
        yes = (v[idx] == "yes")
        known = v[idx] != "unsure"
        h1 = roc_auc_score(yes[known].astype(int), sc[idx][known]) if 0 < yes[known].sum() < known.sum() else float("nan")
        r, hi, lo = (idx & (stratum == s) for s in ("real", "swap_high", "swap_low"))
        rate = lambda m: float((v[m] == "yes").mean())
        return h1, rate(r), rate(hi) - rate(lo)

    all_idx = np.ones(len(v), bool)
    h1, h2, h3 = stats(all_idx)
    boots = np.array([stats(np.isin(np.arange(len(v)), rng.integers(0, len(v), len(v))))
                      for _ in range(2000)])
    ci = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    verdict = "FAIL" if h1 < 0.55 else "PASS" if (h1 >= 0.65 and h3 >= 0.20 and h2 >= 0.70) else "INCONCLUSIVE"
    res = dict(H1_auc=h1, H2_real_yes_rate=h2, H3_high_minus_low=h3, ci95=dict(H1=ci[:, 0].tolist(), H2=ci[:, 1].tolist(),
               H3=ci[:, 2].tolist()), unsure_share=float((v == "unsure").mean()), verdict=verdict,
               yes_rate_by_stratum={s: float((v[stratum == s] == "yes").mean()) for s in ("real", "swap_high", "swap_low")})
    (out / "audit_result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def build_pairs(a):
    z = dict(np.load(Path(a.data) / "eval.npz"))          # load once: NpzFile re-reads an array on every access
    score = np.load(a.scores)
    out = Path(a.out)
    round1 = {k["building"] for k in json.loads((out / "audit_key.json").read_text())}
    rng = np.random.default_rng(1)
    by_pid = {}
    for i in np.argsort(z["pid"], kind="stable"):
        by_pid.setdefault(int(z["pid"][i]), []).append(int(i))
    cand = []
    for idx in by_pid.values():
        real = [i for i in idx if z["label"][i] == 1]
        swaps = [i for i in idx if z["label"][i] == 0]
        if len(real) == 1 and swaps and z["k"][real[0]] >= MIN_PREFIX and int(z["b"][real[0]]) not in round1:
            cand.append((real[0], swaps[0]))              # first swap, as in the pilot's M2
    picks, used = [], set()
    for j in rng.permutation(len(cand)):
        real, swap = cand[j]
        if int(z["b"][real]) in used:
            continue
        used.add(int(z["b"][real]))
        picks.append((real, swap, bool(rng.integers(2))))
        if len(picks) == 60:
            break
    key = [dict(case=n, real_is="B" if real_second else "A", building=int(z["b"][r]), real_score=float(score[r]),
                swap_score=float(score[s_])) for n, (r, s_, real_second) in enumerate(picks)]
    (out / "pairs_key.json").write_text(json.dumps(key, indent=1))
    cards = "".join(
        f'<section class="card"><h2>Pair {n + 1} of {len(picks)}</h2>'
        f'<img src="data:image/png;base64,{pair_png(z, *( (s_, r) if sec else (r, s_) ))}" alt="pair {n + 1}">'
        f'<div class="btns" data-case="{n}"><button data-v="A">A</button><button data-v="tie">Can&#39;t tell</button>'
        f'<button data-v="B">B</button></div></section>' for n, (r, s_, sec) in enumerate(picks))
    (out / "pairs.html").write_text(fill_page(cards, len(picks), "Which one is the real next block?", INTRO_2,
                                              "vp-audit-pairs-1"))
    print("wrote", out / "pairs.html", len(picks), "pairs")


def score_pairs(a):
    out = Path(a.out)
    key = json.loads((out / "pairs_key.json").read_text())
    ans = json.loads(Path(a.answers).read_text())
    missing = [k["case"] for k in key if str(k["case"]) not in ans]
    if missing:
        sys.exit(f"unanswered pairs: {missing}")
    v = np.array([ans[str(k["case"])] for k in key])
    real_is = np.array([k["real_is"] for k in key])
    model_pick = np.where(np.array([k["real_score"] > k["swap_score"] for k in key]), real_is,
                          np.where(real_is == "A", "B", "A"))
    rng = np.random.default_rng(0)

    def stats(idx):
        h, r, m = v[idx], real_is[idx], model_pick[idx]
        human = np.where(h == "tie", 0.5, (h == r).astype(float)).mean()
        model = (m == r).mean()
        decided = h != "tie"
        agree = (h[decided] == m[decided]).mean() if decided.any() else float("nan")
        return human, model, agree

    h1, h2, h3 = stats(np.ones(len(v), bool))
    boots = np.array([stats(rng.integers(0, len(v), len(v))) for _ in range(2000)])
    ci = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    verdict = "FAIL" if h1 < 0.55 else "PASS" if (h1 >= 0.63 and h2 >= 0.70 and h3 >= 0.70) else "INCONCLUSIVE"
    res = dict(H1_human_accuracy=float(h1), H2_model_accuracy_same_pairs=float(h2), H3_human_model_agreement=float(h3),
               ci95=dict(H1=ci[:, 0].tolist(), H2=ci[:, 1].tolist(), H3=ci[:, 2].tolist()),
               cant_tell_share=float((v == "tie").mean()), n=len(v), verdict=verdict)
    (out / "pairs_result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def fill_page(cards, n, head, intro, key):
    return (PAGE.replace("@@CARDS@@", cards).replace("@@N@@", str(n)).replace("@@HEAD@@", head)
            .replace("@@INTRO@@", intro).replace("@@KEY@@", key))


INTRO_1 = """Each picture shows a partly built building. Tan is the footprint on the ground, grey is what is already
placed, <b style="color:#d9348c">pink</b> is the one new block just added. Judge only the pink block in context:
could the building still be finished into something plausible with it there? Answer by gut feeling, one case at a
time. Answers are saved in this browser as you go."""
INTRO_2 = """Each case shows the same partly built building twice. Tan is the footprint, grey is what is already placed,
<b style="color:#d9348c">pink</b> is one new block. In one option the pink block is the building's actual next piece;
in the other it is a block taken from a different building. Pick the one you think is the actual next piece, or
"Can't tell". Answers are saved in this browser as you go."""


PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Building audit</title>
<style>:root{--bg:#fff;--fg:#111827;--mute:#6b7280;--card:#f3f4f6;--acc:#2563eb}
@media(prefers-color-scheme:dark){:root{--bg:#0f172a;--fg:#e5e7eb;--mute:#94a3b8;--card:#1e293b}}
body{background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif;margin:0 auto;padding:16px;max-width:760px}
.card{background:var(--card);border-radius:10px;padding:12px;margin:14px 0}h2{font-size:15px;margin:0 0 6px}
img{width:100%;border-radius:6px;background:#fff}.btns{display:flex;gap:8px;margin-top:8px}
button{flex:1;padding:12px;font-size:16px;border:2px solid var(--mute);border-radius:8px;background:transparent;color:var(--fg);cursor:pointer}
button.on{background:var(--acc);border-color:var(--acc);color:#fff}
.bar{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--mute);z-index:2}
.note{color:var(--mute);font-size:14px}#out{width:100%;height:120px;font:12px monospace}</style>
<div class="bar"><b id="n">0</b> / @@N@@ answered</div>
<h1>@@HEAD@@</h1>
<p class="note">@@INTRO@@</p>
@@CARDS@@
<div class="card"><h2>Finished</h2><p class="note">When all are answered, copy this text and send it back (or save it as a file).</p>
<textarea id="out" readonly></textarea></div>
<script>
const KEY="@@KEY@@";let A={};try{A=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
function paint(){document.querySelectorAll(".btns").forEach(b=>{const v=A[b.dataset.case];b.querySelectorAll("button").forEach(x=>x.classList.toggle("on",x.dataset.v===v))});
document.getElementById("n").textContent=Object.keys(A).length;document.getElementById("out").value=JSON.stringify(A)}
document.querySelectorAll(".btns").forEach(b=>b.addEventListener("click",e=>{if(e.target.tagName!=="BUTTON")return;
A[b.dataset.case]=e.target.dataset.v;try{localStorage.setItem(KEY,JSON.stringify(A))}catch(x){}paint()}));paint();
</script>"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "score", "build-pairs", "score-pairs"])
    ap.add_argument("--data"); ap.add_argument("--scores"); ap.add_argument("--out", required=True); ap.add_argument("--answers")
    args = ap.parse_args()
    {"build": build, "score": score_answers, "build-pairs": build_pairs, "score-pairs": score_pairs}[args.mode](args)
