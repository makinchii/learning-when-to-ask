"""Train the turn-lane world model on the logged data and report how well it predicts.

Usage: python scripts/train_lane_wm.py [seed] [updates] [friendly]   -> runs/lane[_friendly]_wm/model{seed}.pt
       python scripts/train_lane_wm.py [seed] [updates] man          -> runs/lane_man_wm/ (the model the planner
       drives with: its action is a manoeuvre, no discount, endings unweighted, the return fitted to its average)
       python scripts/train_lane_wm.py [seed] [updates] plan         -> runs/lane_plan_wm/ (the stopped pedal planner)
"""

import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, ".")
from lwta.lane_wm import EVENTS, GAMMA, R_SCALE, LaneWorldModel, encode_action  # noqa: E402

CHUNK, BATCH = 64, 256
TAG = "_" + sys.argv[3] if len(sys.argv) > 3 else ""      # "friendly": the friendly-or-not queue
MAN = TAG == "_man"                                       # the action is a manoeuvre, not a pedal
PLAN = TAG in ("_plan", "_man")
N_DRIVE = 2 + 9 if MAN else 4
if PLAN:
    GAMMA = 1.0                                           # the planner compares whole episodes: a slow one must look slow


def load():
    """Episodes as dicts of arrays, with the event at each step and the return still to come."""
    eps = []
    for f in sorted(glob.glob(f"runs/lane{TAG}_data/shard_*.npz")):
        d = dict(np.load(f))                          # read each array once
        ends = list(d["ends"])
        stops = np.flatnonzero(d["done"])
        start = 0
        for k, stop in enumerate(stops):
            sl = slice(start, stop + 1)
            r = d["reward"][sl].astype(np.float32)
            if MAN:
                r = r + d["paid"][sl].astype(np.float32)   # the driving score: what questions cost is the learner's business
            event = np.zeros(len(r), np.int64)
            event[-1] = {"arrive": 1, "crash": 2}.get(str(ends[k]), 3)
            last = {1: 1.0, 2: -100.0}.get(int(event[-1]))
            cost = r.copy()
            if last is not None:
                cost[-1] -= last                      # what is left is the running cost of that step
            else:
                cost[-1] = -0.01                      # a missed turn: the detour is carried by the event
            ret = np.zeros(len(r), np.float32)
            acc = 0.0
            for t in range(len(r) - 1, -1, -1):
                acc = r[t] + GAMMA * acc
                ret[t] = acc
            nxt = np.concatenate([d["obs"][sl][1:], d["obs"][sl][-1:]])
            keep = slice(0, int((d["obs"][sl][:, 5] > 0.5).sum()) + CHUNK)     # chunks start before it is in the lane
            eps.append({"obs": d["obs"][sl][keep].astype(np.float32), "next": nxt[keep].astype(np.float32),
                        "drive": d["man" if MAN else "drive"][sl][keep], "request": d["request"][sl][keep], "cost": (cost * R_SCALE)[keep],
                        "event": event[keep], "ret": (ret * R_SCALE)[keep], "truth": d["truth"][sl][keep],
                        "seed": int(d["seed"][start]), "clean": d["clean"][sl][keep].astype(np.float32)})
            start = stop + 1
    return eps


def batch(eps, rng, size=BATCH):
    """Chunks that start while the car is still deciding (before it is in the lane) or at the episode start."""
    out = {k: [] for k in ("obs", "next", "drive", "request", "cost", "event", "ret", "truth", "clean", "mask")}
    for _ in range(size):
        e = eps[rng.integers(len(eps))]
        n = len(e["cost"])
        left = int((e["obs"][:, 5] > 0.5).sum())
        t0 = int(rng.integers(0, max(min(left, n - 1), 1)))
        sl = slice(t0, t0 + CHUNK)
        pad = CHUNK - len(e["cost"][sl])
        for k in out:
            if k == "mask":
                out[k].append(np.concatenate([np.ones(CHUNK - pad, np.float32), np.zeros(pad, np.float32)]))
            else:
                x = e[k][sl]
                out[k].append(np.concatenate([x, np.zeros((pad,) + x.shape[1:], x.dtype)]) if pad else x)
    return {k: torch.from_numpy(np.stack(v)) for k, v in out.items()}


def losses(model, b):
    p, _ = model(b["obs"], encode_action(b["drive"], b["request"], N_DRIVE))
    m = b["mask"]
    going = m * (b["event"] == 0).float()             # the next observation only exists if the episode goes on
    known = (b["truth"] >= 0).float() * m[..., None]
    ev_w = torch.ones(4) if PLAN else torch.tensor([1.0, 20.0, 20.0, 20.0])     # unweighted: the planner needs real chances
    return {
        "obs": (((p["next_obs"] - b["next"]) ** 2).mean(-1) * going).sum() / going.sum(),
        "cost": (nn.functional.huber_loss(p["cost"], b["cost"], reduction="none", delta=0.01) * m).sum() / m.sum() * 100,
        "event": (nn.functional.cross_entropy(p["event"].flatten(0, 1), b["event"].flatten(), weight=ev_w,
                                              reduction="none") * m.flatten()).sum() / m.sum(),
        "value": (nn.functional.huber_loss(p["value"], b["ret"], reduction="none", delta=100.0 if PLAN else 0.2) * m * b["clean"]).sum()
        / (m * b["clean"]).sum().clamp(min=1) * 5,   # only episodes driven sensibly say what the return is
        "willing": (nn.functional.binary_cross_entropy_with_logits(
            p["willing"], b["truth"].clamp(min=0).float(), reduction="none") * known).sum() / known.sum().clamp(min=1),
    }, p


def evaluate(model, eps, rng):
    """Held-out episodes: how good is each prediction, next to the obvious baseline."""
    model.eval()
    out = collections_sum = None
    stats = {k: [] for k in ("obs", "obs_copy", "cost", "cost_mean", "event_hit", "crash_p_crash", "crash_p_other",
                             "miss_p_miss", "arrive_p_arrive", "willing_acc", "willing_base", "value", "value_mean")}
    with torch.no_grad():
        for _ in range(40):
            b = batch(eps, rng)
            _, p = losses(model, b)
            m = b["mask"].bool()
            going = m & (b["event"] == 0)
            stats["obs"].append(float(((p["next_obs"] - b["next"]) ** 2).mean(-1)[going].mean()))
            stats["obs_copy"].append(float(((b["obs"] - b["next"]) ** 2).mean(-1)[going].mean()))
            stats["cost"].append(float((p["cost"] - b["cost"]).abs()[m].mean() / 0.1))
            stats["cost_mean"].append(float((b["cost"][m].median() - b["cost"]).abs()[m].mean() / 0.1))
            prob = p["event"].softmax(-1)
            stats["event_hit"].append(float((prob.argmax(-1) == b["event"])[m & (b["event"] > 0)].float().mean()))
            for name, idx in (("crash", 2), ("miss", 3), ("arrive", 1)):
                sel = m & (b["event"] == idx)
                if sel.any():
                    stats[f"{name}_p_{name}"].append(float(prob[..., idx][sel].mean()))
            stats["crash_p_other"].append(float(prob[..., 2][m & (b["event"] != 2)].mean()))
            known = (b["truth"] >= 0) & m[..., None]
            guess = p["willing"] > 0
            stats["willing_acc"].append(float((guess == (b["truth"] > 0))[known].float().mean()))
            stats["willing_base"].append(float(1 - (b["truth"] > 0)[known].float().mean()))
            c = m & (b["clean"] > 0.5)
            stats["value"].append(float((p["value"] - b["ret"]).abs()[c].mean() / 0.1))
            stats["value_mean"].append(float((b["ret"][c].median() - b["ret"]).abs()[c].mean() / 0.1))
    model.train()
    return {k: float(np.mean(v)) for k, v in stats.items() if v}


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    updates = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    torch.manual_seed(seed)
    torch.set_num_threads(8)
    rng = np.random.default_rng(seed)
    eps = load()
    held = [e for e in eps if e["seed"] % 10 == 9]
    train = [e for e in eps if e["seed"] % 10 != 9]
    print(f"episodes: {len(train)} to train on, {len(held)} held out", flush=True)
    model = LaneWorldModel(N_DRIVE + 10)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(updates):
        ls, _ = losses(model, batch(train, rng))
        loss = ls["obs"] * 10 + ls["cost"] + ls["event"] + ls["value"] * 0.5 + ls["willing"]
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 500 == 0 or step == updates - 1:
            print(f"update {step}: " + " ".join(f"{k} {float(v):.4f}" for k, v in ls.items()), flush=True)
    os.makedirs(f"runs/lane{TAG}_wm", exist_ok=True)
    torch.save(model.state_dict(), f"runs/lane{TAG}_wm/model{seed}.pt")
    stats = evaluate(model, held, np.random.default_rng(1000 + seed))
    json.dump(stats, open(f"runs/lane{TAG}_wm/eval{seed}.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
