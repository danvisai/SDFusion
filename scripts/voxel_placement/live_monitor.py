"""Live monitor for the validator pilot (#186): scores each new epoch checkpoint on the eval set and redraws a
chart of eval AUC against the pre-registered reference lines.

MONITORING ONLY. These peeks are not the pre-registered scoring (that is the single final score in
train_validator.py) and must not be used to pick a checkpoint or change a run. Peeks go to peeks.jsonl and
are labelled as such.

Run: ./venv/bin/python scripts/voxel_placement/live_monitor.py --data <dir> --runs <dir> --html <file>
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import validator as V  # noqa: E402
from scripts.voxel_placement.metrics import pilot_metrics  # noqa: E402
from scripts.voxel_placement.train_validator import score  # noqa: E402

ARMS = "ABCD"
COLORS = {"A": "#2563eb", "B": "#d97706", "C": "#059669", "D": "#9ca3af"}
EPOCHS = 6


def losses(runs: Path, arm: str):
    pts = []
    for line in (runs / f"{arm}.log").read_text().splitlines():
        m = re.match(rf"\[{arm}\] epoch (\d+) step (\d+)/(\d+) loss ([0-9.]+)", line)
        if m:
            pts.append((int(m[2]) / int(m[3]), float(m[4])))
    return pts


def chart(series, lines, ylo, yhi, w=640, h=300, xlab="", xs_max=1.0):
    L, R, T, B = 52, 150, 12, 34
    px = lambda x: L + (w - L - R) * x / xs_max
    py = lambda y: T + (h - T - B) * (1 - (y - ylo) / (yhi - ylo))
    o = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">']
    for i in range(5):
        y = ylo + (yhi - ylo) * i / 4
        o.append(f'<line x1="{L}" x2="{w - R}" y1="{py(y):.1f}" y2="{py(y):.1f}" stroke="var(--grid)"/>'
                 f'<text x="{L - 6}" y="{py(y) + 4:.1f}" text-anchor="end" font-size="11" fill="var(--mute)">{y:.2f}</text>')
    for name, y, col, dash in lines:
        if ylo <= y <= yhi:
            o.append(f'<line x1="{L}" x2="{w - R}" y1="{py(y):.1f}" y2="{py(y):.1f}" stroke="{col}" '
                     f'stroke-dasharray="{dash}"/><text x="{w - R + 6}" y="{py(y) + 4:.1f}" font-size="11" '
                     f'fill="{col}">{name} {y:.3f}</text>')
    for arm, pts in series.items():
        if pts:
            d = " ".join(f"{px(x):.1f},{py(min(max(y, ylo), yhi)):.1f}" for x, y in pts)
            o.append(f'<polyline points="{d}" fill="none" stroke="{COLORS[arm]}" stroke-width="2.2"/>')
            for x, y in pts:
                o.append(f'<circle cx="{px(x):.1f}" cy="{py(min(max(y, ylo), yhi)):.1f}" r="3.5" fill="{COLORS[arm]}"/>')
            x, y = pts[-1]
            o.append(f'<text x="{px(x) + 7:.1f}" y="{py(min(max(y, ylo), yhi)) - 6:.1f}" font-size="12" '
                     f'font-weight="600" fill="{COLORS[arm]}">{arm} {y:.3f}</text>')
    o.append(f'<text x="{L}" y="{h - 8}" font-size="11" fill="var(--mute)">{xlab}</text></svg>')
    return "".join(o)


def render(runs: Path, peeks: list, baselines: dict, html: Path):
    ref = baselines[baselines["reference"]]["M1_auc"]
    ref_lines = [("chance", 0.5, "#6b7280", "2 4"), ("B0", baselines["B0"]["M1_auc"], "#9ca3af", "4 3"),
                 (f'{baselines["reference"]} (reference)', ref, "#111827", "0"),
                 ("KILL below", ref + 0.02, "#dc2626", "6 3"), ("PASS at", ref + 0.05, "#16a34a", "6 3")]
    auc = {a: [(p["epoch"] + 1, p["M1_auc"]) for p in peeks if p["arm"] == a] for a in ARMS}
    top3 = {a: [(p["epoch"] + 1, p["M3_top1_of_8"]) for p in peeks if p["arm"] == a] for a in ARMS}
    m3ref = baselines[baselines["reference"]]["M3_top1_of_8"]
    loss = {a: losses(runs, a) for a in ARMS}
    prog = {a: (loss[a][-1][0] if loss[a] else 0) for a in ARMS}
    rows = "".join(f'<tr><td style="color:{COLORS[a]}">Arm {a}</td><td>{prog[a]:.0%}</td>'
                   f'<td>{loss[a][-1][1]:.3f}</td></tr>' for a in ARMS if loss[a])
    page = f'''<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="30">
<title>Validator pilot live</title>
<style>:root{{--bg:#fff;--fg:#111827;--mute:#6b7280;--grid:#e5e7eb;--card:#f9fafb}}
@media(prefers-color-scheme:dark){{:root{{--bg:#0f172a;--fg:#e5e7eb;--mute:#94a3b8;--grid:#334155;--card:#1e293b}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0;padding:16px;max-width:900px;margin:auto}}
h1{{font-size:20px;margin:0 0 4px}}h2{{font-size:15px;margin:22px 0 4px}}.card{{background:var(--card);border-radius:8px;padding:12px}}
.note{{color:var(--mute);font-size:13px}}table{{border-collapse:collapse}}td{{padding:2px 14px 2px 0}}</style>
<h1>Voxel-placement validator pilot - live</h1>
<p class="note">Updated {time.strftime("%H:%M:%S")} (page refreshes every 30s). Eval points are
<b>monitoring peeks</b> at each epoch end on the held-out eval buildings, not the pre-registered scoring.
They must not be used to choose a checkpoint or change a run.</p>
<h2>Eval AUC (M1, real next piece vs swapped piece) by epoch</h2>
<div class="card">{chart(auc, ref_lines, 0.45, 0.95, xlab="epoch (of %d)" % EPOCHS, xs_max=EPOCHS)}</div>
<p class="note">Above the green line is the PASS bar for arm A, below the red line is KILL. Arm D (shuffled labels) should
sit on chance (0.48 to 0.52).</p>
<h2>Eval top-1 of 8 (M3) by epoch</h2>
<div class="card">{chart(top3, [("chance", 0.125, "#6b7280", "2 4"), ("reference", m3ref, "#111827", "0"),
 ("P2 floor", 0.25, "#16a34a", "6 3")], 0.0, 0.8, xlab="epoch (of %d)" % EPOCHS, xs_max=EPOCHS)}</div>
<h2>Training loss (not comparable across PU and BCE arms)</h2>
<div class="card">{chart(loss, [], 0.3, 0.72, xlab="fraction of training", xs_max=1.0)}</div>
<h2>Progress</h2><div class="card"><table>{rows}</table></div>'''
    html.write_text(page)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--html", required=True)
    a = ap.parse_args()
    runs, html = Path(a.runs), Path(a.html)
    baselines = json.loads((runs / "baselines.json").read_text())
    ev = V.Examples(Path(a.data) / "eval.npz")
    peeks_path = runs / "peeks.jsonl"
    peeks = [json.loads(l) for l in peeks_path.read_text().splitlines()] if peeks_path.exists() else []
    done = {(p["arm"], p["epoch"]) for p in peeks}
    seen_mtime = {}
    model = V.Validator().cuda()
    render(runs, peeks, baselines, html)
    while True:
        for arm in ARMS:
            ck = runs / arm / "model.pt"
            if not ck.exists() or ck.stat().st_mtime == seen_mtime.get(arm):
                continue
            seen_mtime[arm] = ck.stat().st_mtime
            time.sleep(90)                                  # let the writer finish and the log show the next epoch
            snap = runs / arm / "peek.pt"
            shutil.copy(ck, snap)
            if (runs / arm / "result.json").exists():
                epoch = EPOCHS - 1
            else:                                           # the checkpoint is the last finished epoch
                epoch = max(int(m[1]) for m in re.finditer(rf"\[{arm}\] epoch (\d+) ", (runs / f"{arm}.log").read_text())) - 1
            if (arm, epoch) in done:
                continue
            model.load_state_dict(torch.load(snap, map_location="cuda"))
            s = score(model, ev, "cuda")
            m = pilot_metrics(ev.pid, ev.label, s)
            rec = dict(arm=arm, epoch=epoch, peek=True, M1_auc=m["M1_auc"], M2_paired_acc=m["M2_paired_acc"],
                       M3_top1_of_8=m["M3_top1_of_8"], t=time.time())
            peeks.append(rec)
            done.add((arm, epoch))
            with open(peeks_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            render(runs, peeks, baselines, html)
        render(runs, peeks, baselines, html)
        if all((runs / a_ / "result.json").exists() for a_ in ARMS) and \
                all(sum(1 for p in peeks if p["arm"] == a_) >= EPOCHS for a_ in ARMS):
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
