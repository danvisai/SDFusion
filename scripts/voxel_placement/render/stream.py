"""Glue between the tournament trainer and the step log (#186): turns the trainer's envs into log events without touching its maths.

    s = Stream(slog, corpus, real_of)
    s.begin(it, envs)          # before collect: one `iter` event
    collect(..., on_step=s.on_step)   # one `s` event per lockstep step, running R every SAMPLE_EVERY steps
    s.end(envs)                # after scoring: one `end` event

Costs next to a policy forward pass: one json line per step, and one batched IoU against the 50 targets of each group every SAMPLE_EVERY steps.
"""
from __future__ import annotations

import numpy as np

from scripts.voxel_placement import legal_mask as L
from scripts.voxel_placement.analyze_tournament import extrude_grid
from scripts.voxel_placement.render.step_log import SAMPLE_EVERY


class Stream:
    def __init__(self, slog, corpus, real_of):
        """real_of(env) -> [n, 4] block array of the real building for a watch env, or None."""
        self.slog, self.corpus, self.real_of = slog, corpus, real_of
        self.it, self.envs, self.id, self.gid, self.targets, self.box = None, [], {}, {}, {}, {}

    def begin(self, it, envs):
        self.it, self.envs = it, envs
        self.id = {id(e): i for i, e in enumerate(envs)}
        order = list(dict.fromkeys(e["group"] for e in envs))              # dense, stable group numbers 0..n-1
        self.gid = {g: n for n, g in enumerate(order)}
        groups = []
        for g in order:
            es = [e for e in envs if e["group"] == g]
            e0, n = es[0], self.gid[g]
            box = extrude_grid(e0["fp"], e0["budget"])
            self.targets[n], self.box[n] = e0["targets"], box
            real = self.real_of(e0) if e0["watch"] else None
            groups.append(dict(g=n, watch=e0["watch"], building=e0["b"], budget=e0["budget"], cells=e0["fcells"], box=box,
                               box_r=float(self.corpus.closeness(box[None], e0["targets"], "iou")[0][0]),
                               targets=e0["targets"].cpu().numpy() > 0.5, agents=[self.id[id(e)] for e in es],
                               real=None if real is None else _grid(real)))
        self.slog.begin_iter(it, groups)

    def on_step(self, active):
        t = active[0]["t"] - 1                                              # lockstep: every active env is at the same step
        blocks = [e["blocks"][t] for e in active]
        r = tk = None
        if t % SAMPLE_EVERY == 0:
            r, tk = np.zeros(len(active)), np.zeros(len(active), int)
            for g in {e["group"] for e in active}:
                idx = [i for i, e in enumerate(active) if e["group"] == g]
                rr, kk = self.corpus.closeness(np.stack([active[i]["occ"].reshape(-1) for i in idx]), self.targets[self.gid[g]], "iou")
                r[idx], tk[idx] = np.asarray(rr), np.asarray(kk)
        self.slog.steps(self.it, t, [self.id[id(e)] for e in active], blocks, r, tk)

    def end(self, envs):
        agents = {self.id[id(e)]: dict(R=e["R"], A=e.get("A"), n=int(e["t"]), complete=bool(e["complete"])) for e in envs}
        self.slog.end_iter(self.it, agents)


def _grid(pieces):
    from scripts.voxel_placement import closeness as C
    return C.grid_of(pieces)
