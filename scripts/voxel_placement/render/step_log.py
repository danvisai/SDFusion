"""Append-only step log of a tournament run (#186): the one source of truth for the render engine.

The trainer writes one JSON object per line and flushes every line; `render_server.py` tails the file and streams it to the browser, and the
same file replays any past generation. Events:

    iter   a generation starts: per footprint group the cells, volume budget, extruded box and its R, the 50 aligned targets and (watch groups) the real building
    s      one lockstep step: the agents that placed a block this step and the block each placed; every SAMPLE_EVERY steps also their running
           closeness R (r) and the index of the target that gives it (tk)
    end    the generation's finished buildings: R, advantage, completion per agent
    phase  what the trainer is doing now (collect / update)
    train  the per-generation training record (what train_log.jsonl holds)

Agent ids are the index of the agent in the generation's env list; blocks are [x, y, z, size] in voxels (multiples of 4).
"""
from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import numpy as np

SAMPLE_EVERY = 8        # a running R is scored every this many lockstep steps (and on a step that ends an episode)


def pack_bits(a):
    return base64.b64encode(np.packbits(np.asarray(a, bool).reshape(-1)).tobytes()).decode()


def unpack_bits(s, n):
    return np.unpackbits(np.frombuffer(base64.b64decode(s), np.uint8))[:n].astype(bool)


class StepLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a", buffering=1)

    def _w(self, obj):
        self.f.write(json.dumps(obj, separators=(",", ":")) + "\n")
        self.f.flush()

    def begin_iter(self, it, groups):
        out = []
        for g in groups:
            out.append(dict(g=g["g"], watch=bool(g["watch"]), building=int(g["building"]), budget=int(g["budget"]),
                            cells=pack_bits(g["cells"]), box=pack_bits(g["box"]), box_r=float(g["box_r"]), targets=pack_bits(g["targets"]),
                            real=None if g["real"] is None else pack_bits(g["real"]), agents=[int(x) for x in g["agents"]]))
        self._w(dict(k="iter", it=int(it), time=time.time(), groups=out))

    def steps(self, it, t, agents, blocks, r=None, k=None):
        e = dict(k="s", it=int(it), t=int(t), a=[int(x) for x in agents], b=[[int(v) for v in blk] for blk in blocks])
        if r is not None:
            e["r"] = [round(float(x), 4) for x in r]
            e["tk"] = [int(x) for x in k]
        self._w(e)

    def end_iter(self, it, agents):
        self._w(dict(k="end", it=int(it), agents={str(i): a for i, a in agents.items()}))

    def phase(self, it, name):
        self._w(dict(k="phase", it=int(it), name=name, time=time.time()))

    def train(self, it, rec):
        self._w(dict(k="train", it=int(it), rec=rec))

    def close(self):
        self.f.close()
