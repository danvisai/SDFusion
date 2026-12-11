# Tournament render engine (#186)

A live and replayable view of the tournament RL trainer: every agent's block placements stream to the browser as they happen.

```
trainer (tournament_rl.py --steplog steps.ndjson)  ->  steps.ndjson  ->  render_server.py (SSE)  ->  viewer.html (WebGL2)
```

- `step_log.py`: the append-only NDJSON log, one JSON event per line, flushed per line. It is the only thing the trainer and the viewer share, and it doubles as a recording.
- `stream.py`: turns the trainer's envs into log events (`iter`, one `s` per lockstep step, `end`). The running closeness R is scored every 8 steps.
- `render_server.py`: serves the viewer and `/events`, the log as Server-Sent Events. Each message id is the byte offset after its line, so a reconnect resumes exactly (`Last-Event-ID`), and `?from=0` replays the whole run.
- `viewer.html`: one WebGL2 canvas for all panels (instanced voxel cubes, pop-in animation, one camera per footprint group), a playback head that follows the trainer, a replay scrubber, and the training curves. Needs no network or build step.

## Run

```
# trainer: add --steplog to the usual command
./venv_tournament/bin/python scripts/voxel_placement/tournament_rl.py ... --steplog vp_data/tournament_rl/TA/steps.ndjson

# viewer (any time, before or after; the log is tailed)
./venv_tournament/bin/python scripts/voxel_placement/render/render_server.py --log vp_data/tournament_rl/TA/steps.ndjson --port 8766
# on a cluster node: ssh -L 8766:<node>:8766 <login host>, then open http://localhost:8766/
```

## Using the page

- **Live** follows the trainer as it places blocks, and replays the last generation while the policy updates. **Replay** scrubs any recorded generation.
- Space pauses (switches to Replay), left/right arrows step one block (shift for ten). Drag any panel to turn all of them, double-click resets, Spin toggles the auto-rotation.
- Side column: the real target closest to the current leader, the extruded box, and (watch footprints) the real building. The caption gives the leader's R against the box's R.

## Tests

```
env -u LD_PRELOAD ./venv_tournament/bin/python -m unittest scripts.voxel_placement.render.test_step_log scripts.voxel_placement.render.test_stream scripts.voxel_placement.render.test_render_server
```

## Cost

Measured on the baseline collection (2 groups x 8 agents + 3 watch groups of 6, 3,573 steps): 69.1 s with the stream, 68.8 s without; identical results. The log grows about 0.4 MB per small iteration and roughly 0.5 to 1 MB per full iteration (82 agents).
