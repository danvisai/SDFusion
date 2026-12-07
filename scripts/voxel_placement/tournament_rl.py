"""Tournament RL (#186): G agents get one footprint and volume budget, build in parallel, and the FINISHED buildings are ranked by closeness to
real buildings of a similar footprint. Group-relative advantage (no value function), PPO-clipped, terminal reward only.
Pre-registration: docs/wayfinding/voxel-placement/tournament-preregistration.md (+ Amendment 3, tournament-rl-run-preregistration.md).

Every iteration also writes live data for the arena page: a no-gradient "watch" group plays fixed held-out footprints so the same building can be
followed across generations (watch agents never produce training steps).

Run: ./venv_tournament/bin/python scripts/voxel_placement/tournament_rl.py --data <pilot> --policy <P1 model.pt> --out <dir> --live <arena dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import closeness as C  # noqa: E402
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement import validator as V  # noqa: E402
from scripts.voxel_placement.analyze_tournament import extrude_grid  # noqa: E402
from scripts.voxel_placement.policy import RULE, logits  # noqa: E402
from scripts.voxel_placement.rl_policy import batch_tensors, load_model, masked_logp  # noqa: E402

POOL, MAX_STEPS, MINIBATCH, MICRO, PASSES, CLIP = 64, 800, 256, 8, 2, 0.2
GROUPS, G_AGENTS, ITERS, WATCH_AGENTS, N_WATCH = 4, 16, 60, 6, 3


def budget_of(pcs):
    return int(((np.asarray(pcs)[:, 3] // 4).astype(np.int64) ** 3).sum())


def make_env(fp, budget, targets, group, agent, b=-1, watch=False):
    return dict(fp=fp, fcells=L.footprint_cells(fp), occ=np.zeros((L.GC,) * 3, bool), blocks=np.zeros((MAX_STEPS, 4), np.int16), t=0, vol=0,
                budget=budget, done=False, complete=False, targets=targets, group=group, agent=agent, b=b, watch=watch)


def group_envs(d, corpus, b, group, n, watch=False, exclude=True):
    """n agents on one footprint: the building's own budget, its 50 aligned footprint-matched targets (own building removed for train footprints)."""
    pcs = d["pcs"][int(d["offs"][b]):int(d["offs"][b + 1])]
    idx, sym = corpus.targets(d["fp"][b], exclude=b if exclude else None)
    tgt = corpus.target_grids(idx, sym)
    return [make_env(d["fp"][b], budget_of(pcs), tgt, group, a, int(b), watch) for a in range(n)]


@torch.no_grad()
def collect(envs, policy, ref, rng, gen, dev, on_step=None):
    """Step every env in lockstep to the end. Returns the step records of the non-watch envs.
    on_step(active): called after every lockstep step with the envs that just placed a block (the render engine's feed)."""
    steps = []
    while True:
        active, pools, masks = [], [], []
        for e in envs:
            if e["done"]:
                continue
            if e["vol"] >= e["budget"] or e["t"] >= MAX_STEPS:
                e["done"], e["complete"] = True, e["vol"] >= e["budget"]
                continue
            pool = L.candidate_blocks(L.legal_positions(e["fcells"], e["occ"], RULE))
            if len(pool) == 0:
                e["done"] = True
                continue
            if len(pool) > POOL:
                pool = pool[rng.choice(len(pool), POOL, replace=False)]
            mask = np.zeros(POOL, bool)
            mask[:len(pool)] = True
            pools.append(np.concatenate([pool, np.repeat(pool[:1], POOL - len(pool), axis=0)]))
            masks.append(mask)
            active.append(e)
        if not active:
            return steps
        prefixes = [e["blocks"][max(0, e["t"] - V.MAX_PREFIX):e["t"]] for e in active]
        fp, prefix, pad, cands = batch_tensors([e["fp"] for e in active], prefixes, pools, dev)
        mask_t = torch.from_numpy(np.stack(masks)).to(dev)
        logp = masked_logp(logits(policy, fp, prefix, pad, cands), mask_t)
        act = torch.multinomial(logp.exp(), 1, generator=gen)[:, 0]
        ref_logp = masked_logp(logits(ref, fp, prefix, pad, cands), mask_t)
        ar = torch.arange(len(active))
        act_np = act.cpu().numpy()
        lp_old, kl = logp[ar, act].cpu().numpy(), (logp[ar, act] - ref_logp[ar, act]).cpu().numpy()
        for i, e in enumerate(active):
            blk = pools[i][act_np[i]]
            L.paint(e["occ"], blk)
            e["blocks"][e["t"]] = blk
            e["t"] += 1
            e["vol"] += (int(blk[3]) // 4) ** 3
            if not e["watch"]:
                steps.append(dict(env=e, t=e["t"] - 1, prefix=prefixes[i].copy(), pool=pools[i], mask=masks[i], act=int(act_np[i]),
                                  logp_old=float(lp_old[i]), kl=float(kl[i]), size=int(blk[3]) // 4))
        if on_step:
            on_step(active)


def finished_grid(e):
    return C.grid_of(e["blocks"][:e["t"]]) if e["t"] else np.zeros(C.G ** 3, bool)


def score_groups(corpus, envs):
    """R (max IoU over the group's targets) of every env, set as e['R']; returns {group: [envs]}."""
    groups = {}
    for e in envs:
        groups.setdefault(e["group"], []).append(e)
    for g, es in groups.items():
        R, _ = corpus.closeness(np.stack([finished_grid(e) for e in es]), es[0]["targets"], "iou")
        for e, r in zip(es, R):
            e["R"] = float(r)
    return groups


def advantages(groups, mode):
    """Per-env advantage. group: (R - mean) / (std + 1e-6) within the footprint's group. batch: the same across all envs of the batch."""
    if mode == "batch":
        allr = np.array([e["R"] for es in groups.values() for e in es])
        mu, sd = allr.mean(), allr.std()
        for es in groups.values():
            for e in es:
                e["A"] = (e["R"] - mu) / (sd + 1e-6)
        return
    for es in groups.values():
        r = np.array([e["R"] for e in es])
        for e, a in zip(es, (r - r.mean()) / (r.std() + 1e-6)):
            e["A"] = float(a)


def update(steps, policy, ref, beta, opt, dev, rng):
    adv = np.array([s["env"]["A"] for s in steps], np.float32)
    order = np.concatenate([rng.permutation(len(steps)) for _ in range(PASSES)])
    policy.train()
    losses = []
    for start in range(0, len(order) - MINIBATCH + 1, MINIBATCH):
        opt.zero_grad(set_to_none=True)
        mb, total = order[start:start + MINIBATCH], 0.0
        for m0 in range(0, MINIBATCH, MICRO):
            idx = mb[m0:m0 + MICRO]
            fp, prefix, pad, cands = batch_tensors([steps[i]["env"]["fp"] for i in idx], [steps[i]["prefix"] for i in idx], [steps[i]["pool"] for i in idx], dev)
            mask = torch.from_numpy(np.stack([steps[i]["mask"] for i in idx])).to(dev)
            act = torch.tensor([steps[i]["act"] for i in idx], device=dev)
            ar = torch.arange(len(idx), device=dev)
            lp = masked_logp(logits(policy, fp, prefix, pad, cands), mask)[ar, act]
            old = torch.tensor([steps[i]["logp_old"] for i in idx], device=dev)
            a = torch.tensor(adv[idx], device=dev)
            ratio = torch.exp(lp - old)
            loss = -torch.minimum(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a)
            if beta:
                with torch.no_grad():
                    rlp = masked_logp(logits(ref, fp, prefix, pad, cands), mask)[ar, act]
                loss = loss + beta * (lp - rlp)
            loss = loss.sum() / MINIBATCH
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        losses.append(total)
    policy.eval()
    return float(np.mean(losses))


def summarize(groups, steps):
    gm = [float(np.mean([e["R"] for e in es])) for es in groups.values()]
    gs = [float(np.std([e["R"] for e in es])) for es in groups.values()]
    envs = [e for es in groups.values() for e in es]
    heights = [int(np.where(e["occ"].any(axis=(0, 2)))[0].max()) + 1 if e["t"] else 0 for e in envs]
    out = dict(mean_group_R=float(np.mean(gm)), mean_group_std_R=float(np.mean(gs)), complete=float(np.mean([e["complete"] for e in envs])),
               height=float(np.mean(heights)), blocks=float(np.mean([e["t"] for e in envs])))
    if steps:
        out.update(mean_kl=float(np.mean([s["kl"] for s in steps])), mean_size_cells=float(np.mean([s["size"] for s in steps])), steps=len(steps))
    return out


def watch_payload(ev, corpus, watch_ids, envs, it):
    """Live-view record of the watch group: per footprint the real building, the agents' blocks and their R (rank order is by R)."""
    out = []
    for g, b in enumerate(watch_ids):
        es = sorted([e for e in envs if e["group"] == g], key=lambda e: -e["R"])
        real = ev["pcs"][int(ev["offs"][b]):int(ev["offs"][b + 1])]
        gr = C.grid_of(real)
        box = extrude_grid(ev["fp"][b], budget_of(real))
        out.append(dict(building=int(b), budget=budget_of(real), cells=L.footprint_cells(ev["fp"][b]).astype(int).tolist(), real=real.astype(int).tolist(),
                        box_R=float(corpus.closeness(box[None], es[0]["targets"], "iou")[0][0]),
                        agents=[dict(blocks=e["blocks"][:e["t"]].astype(int).tolist(), R=e["R"], own_iou=float((finished_grid(e) & gr).sum() / max(1, (finished_grid(e) | gr).sum())),
                                    complete=bool(e["complete"])) for e in es]))
    return out


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--live", default="", help="arena directory: rl_live.json / rl_gens.json are written here every iteration")
    ap.add_argument("--steplog", default="", help="append every placement to this NDJSON file for render/render_server.py (live view and replay)")
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--adv", choices=["group", "batch"], default="group")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--iters", type=int, default=ITERS)
    ap.add_argument("--groups", type=int, default=GROUPS)
    ap.add_argument("--agents", type=int, default=G_AGENTS)
    ap.add_argument("--max-seconds", type=float, default=8 * 3600)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    live = Path(a.live) if a.live else None
    d = dict(np.load(Path(a.data) / "train.npz"))
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    from scripts.voxel_placement import policy_diagnosis as PD
    watch_ids = PD.population(ev)[:N_WATCH]                           # the arena's held-out footprints (never trained on)
    buildings = np.nonzero(np.diff(d["offs"]) > 0)[0]
    corpus = C.Corpus(d)
    torch.manual_seed(a.seed)
    rng, gen = np.random.default_rng(a.seed), torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    policy, ref = load_model(a.policy, dev), load_model(a.policy, dev)
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.eval()
    policy.eval()
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=0.01)
    meta = dict(beta=a.beta, adv=a.adv, lr=a.lr, groups=a.groups, agents=a.agents, iters=a.iters, policy=a.policy)
    history, gens, t0 = [], [], time.time()
    slog = stream = None
    if a.steplog:
        from scripts.voxel_placement.render.step_log import StepLog
        from scripts.voxel_placement.render.stream import Stream
        slog = StepLog(a.steplog)
        stream = Stream(slog, corpus, lambda e: ev["pcs"][int(ev["offs"][e["b"]]):int(ev["offs"][e["b"] + 1])])

    def play(it, train):
        """One batch: `groups` fresh train footprints x `agents` agents (+ the watch group, no gradient)."""
        envs = []
        for g, b in enumerate(rng.choice(buildings, a.groups, replace=False)):
            envs += group_envs(d, corpus, b, g, a.agents)
        n_train = len(envs)
        for g, b in enumerate(watch_ids):
            envs += group_envs(ev, corpus, b, 1000 + g, WATCH_AGENTS, watch=True, exclude=False)
        if stream:
            slog.phase(it, "collect")
            stream.begin(it, envs)
        steps = collect(envs, policy, ref, rng, gen, dev, stream.on_step if stream else None)
        tr = [e for e in envs[:n_train]]
        groups = score_groups(corpus, envs)
        advantages({g: es for g, es in groups.items() if g < 1000}, a.adv)
        if stream:
            stream.end(envs)
        wg = [e for e in envs[n_train:]]
        for e in wg:
            e["group"] -= 1000
        return envs, steps, groups, wg

    def log_iter(it, rec, wenvs):
        history.append(rec)
        print(json.dumps(rec), flush=True)
        with open(out / "train_log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if slog:
            slog.train(it, rec)
        if live:
            w = watch_payload(ev, corpus, watch_ids, wenvs, it)
            write_json(live / "rl_live.json", dict(updated=time.time(), meta=meta, iter=it, history=history, watch=w))
            gens.append(dict(iter=it, footprints=[dict(building=f["building"], best=f["agents"][0]["blocks"], best_R=f["agents"][0]["R"],
                                                          mean_R=float(np.mean([x["R"] for x in f["agents"]]))) for f in w]))
            write_json(live / "rl_gens.json", dict(meta=meta, gens=gens))

    # baseline: the untouched policy on fresh train footprints, before the first update (gate T0's reference)
    envs, steps, groups, wg = play(-1, False)
    base = dict(iter=-1, seconds=time.time() - t0, **summarize({g: es for g, es in groups.items() if g < 1000}, steps))
    log_iter(-1, base, wg)
    for it in range(a.iters):
        if time.time() - t0 > a.max_seconds:
            print("wall-clock cap reached", flush=True)
            break
        envs, steps, groups, wg = play(it, True)
        tgroups = {g: es for g, es in groups.items() if g < 1000}
        if slog:
            slog.phase(it, "update")
        loss = update(steps, policy, ref, a.beta, opt, dev, rng)
        rec = dict(iter=it, loss=loss, seconds=time.time() - t0, watch_mean_R=float(np.mean([e["R"] for e in wg])), **summarize(tgroups, steps))
        log_iter(it, rec, wg)
        torch.save(policy.state_dict(), out / "model.pt")
    torch.save(policy.state_dict(), out / "model.pt")
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
