"""Scout only: learned world model for the blocked lane (lwta/scout_closing_wm.py).

    python scripts/scout_closing_wm.py collect <first seed> <episodes> <round> [mix] # logged driving
    python scripts/scout_closing_wm.py train <round>                               # fits on rounds 0..round
    python scripts/scout_closing_wm.py check <round> <first seed> <episodes>       # how far off 5 s of imagination is
    python scripts/scout_closing_wm.py eval <first seed> <episodes> <told,told> <round> [tag]

Round 0 data (and any round given "mix"): hand-written rules with random pedal stretches, and
all-random pedals. Other rounds: the planner with the previous round's model drives, with some
random stretches. SCOUT_CONFIG (JSON) sets the road, e.g. {"n_cars": 24}.
Everything goes to runs/scout_closing/.
"""

import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lwta.scout_closing import ClosingLane, Driver, run_episode  # noqa: E402
from lwta.scout_closing_plan import run_planner  # noqa: E402
from lwta.scout_closing_wm import (SUB, LearnedPlanner, ModelLane, Nets, collect_episode,  # noqa: E402
                                   training_rows, usual_gap)
from lwta.scout_pool import imap  # noqa: E402

OUT = "runs/scout_closing"
WORKERS = int(os.environ.get("SCOUT_WORKERS", "8"))
_nets = {}


def nets(rnd):
    if rnd not in _nets:
        _nets[rnd] = Nets(f"{OUT}/wm_r{rnd}.npz")
    return _nets[rnd]


def collect_work(args):
    seed, rnd, mix = args
    config = json.loads(os.environ.get("SCOUT_CONFIG", "null"))      # e.g. {"n_cars": 24}
    if mix:
        return seed, collect_episode(seed, config=config)
    planner = LearnedPlanner(nets(rnd - 1), "all" if seed % 2 else "none")
    return seed, collect_episode(seed, policy=planner.decide, config=config)


def collect(first, n, rnd, mix):
    eps = [e for _, e in sorted(imap(collect_work, [(s, rnd, mix) for s in range(first, first + n)]), key=lambda r: r[0])]
    with open(f"{OUT}/wm_data_r{rnd}.pkl", "wb") as f:
        pickle.dump(eps, f)
    steps = sum(len(e["acts"]) for e in eps)
    print(f"round {rnd}: {n} episodes, {steps} steps, {sum(e['crashed'] for e in eps)} crashes")


def load_rows(rnd):
    parts = []
    for r in range(rnd + 1):
        with open(f"{OUT}/wm_data_r{r}.pkl", "rb") as f:
            eps = pickle.load(f)
        parts += [rows for rows in map(training_rows, eps) if rows is not None]
    return [np.concatenate([p[i] for p in parts]).astype(np.float32) for i in range(4)]


def train(rnd, epochs=12):
    import torch
    import torch.nn as nn
    from lwta.scout_pool import _low_priority
    _low_priority()                                       # other programs on the machine come first
    torch.set_num_threads(WORKERS)
    torch.manual_seed(rnd)
    ci, co, ei, eo = load_rows(rnd)
    print(f"{len(ci)} car steps, {len(ei)} ego steps")
    out = {}
    for name, xin, y in (("car", ci, co), ("ego", ei, eo)):
        n_reg = 3
        mi, si = xin.mean(0), np.maximum(xin.std(0), 0.05)
        mo, so = y[:, :n_reg].mean(0), y[:, :n_reg].std(0) + 1e-6
        X = torch.tensor((xin - mi) / si)
        Y = torch.tensor((y[:, :n_reg] - mo) / so)
        n_out = n_reg + (1 if name == "ego" else 0)
        net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, n_out))
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        cut = int(0.95 * len(X))
        perm = torch.randperm(len(X))
        tr, te = perm[:cut], perm[cut:]
        if name == "ego":
            S, M = torch.tensor(y[:, 3]), torch.tensor(y[:, 4])
        for ep in range(epochs):
            order = tr[torch.randperm(len(tr))]
            for i in range(0, len(order), 1024):
                b = order[i:i + 1024]
                pred = net(X[b])
                loss = nn.functional.smooth_l1_loss(pred[:, :n_reg], Y[b], beta=0.1)
                if name == "ego":
                    bce = nn.functional.binary_cross_entropy_with_logits(pred[:, 3], S[b], reduction="none")
                    loss = loss + (bce * M[b]).sum() / M[b].sum().clamp(min=1.0)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        with torch.no_grad():
            pred = net(X[te])
            err = ((pred[:, :n_reg] - Y[te]) * torch.tensor(so)).abs().mean(0).numpy()
            msg = f"{name}: held-out mean error per 0.5 s step: along {err[0]:.3f} m, speed {err[1]:.3f} m/s, sideways {err[2]:.3f} m"
            if name == "ego":
                m = M[te] > 0
                acc = ((pred[:, 3][m] > 0) == (S[te][m] > 0.5)).float().mean().item()
                msg += (f"; whether pressing move-over takes effect: {100 * acc:.1f}% right "
                        f"({int(m.sum())} presses, {100 * S[te][m].mean().item():.0f}% took effect)")
            print(msg)
        for i, p in enumerate(net.parameters()):
            w = p.detach().numpy()
            out[f"{name}_{i}"] = w.T.copy() if w.ndim == 2 else w.copy()
        out[f"{name}_in"], out[f"{name}_out"] = np.stack([mi, si]), np.stack([mo, so])
    np.savez(f"{OUT}/wm_r{rnd}.npz", **out)


def check_work(args):
    """Imagine 5 s ahead from points along real episodes of the hand-written driver; compare with what happened."""
    seed, rnd = args
    env = ClosingLane(seed, json.loads(os.environ.get("SCOUT_CONFIG", "null")))
    driver = Driver("all" if seed % 2 else "none", "back")
    flow, usual = float(env.v[0]), usual_gap(env.x, float(env.v[0]))
    known = np.ones(env.n, bool)                       # judge the model with the plans known, as it was trained
    pending, rows = [], []
    k = 0
    action = driver.act(env)
    while not env.done and env.t < 30.0:
        if k % SUB == 0:
            action = driver.act(env)
            for p in pending:
                p["acts"].append(action)
            if k % (4 * SUB) == 0 and not env.moving_over:
                pending.append(dict(im=ModelLane(env, known, nets(rnd), flow, usual), acts=[action], t0=env.t))
        env.step(*action)
        k += 1
        for p in list(pending):
            if abs(env.t - p["t0"] - 5.0) < 1e-6:
                im = p["im"]
                for a in p["acts"][:10]:
                    im.step(*a)
                near = np.argsort(np.abs(env.x - env.xe))[:4]
                both = [i for i in near if env.y[i] > -3.0 and im.y[i] > -3.0]
                rows.append(dict(ego_x=abs(im.xe - env.xe), ego_v=abs(im.ve - env.ve), mo_same=bool(im.moving_over == env.moving_over),
                                 mo_real=bool(env.moving_over), car_x=float(np.mean(np.abs(im.x[both] - env.x[both]))) if both else 0.0,
                                 line_same=bool(np.array_equal(im.y > -3.0, env.y > -3.0))))
                pending.remove(p)
    return rows


def check(rnd, first, n):
    rows = sum(imap(check_work, [(s, rnd) for s in range(first, first + n)]), [])
    m = lambda k: float(np.mean([r[k] for r in rows]))
    q = lambda k: float(np.quantile([r[k] for r in rows], 0.9))
    print(f"round {rnd}, {len(rows)} five-second imaginations from {n} real episodes:")
    print(f"  ego position off by {m('ego_x'):.2f} m on average (9 in 10 within {q('ego_x'):.2f} m), speed by {m('ego_v'):.2f} m/s")
    print(f"  nearest four line cars off by {m('car_x'):.2f} m (9 in 10 within {q('car_x'):.2f} m)")
    print(f"  in the line or not after 5 s: right in {100 * m('mo_same'):.1f}% (really in: {100 * m('mo_real'):.0f}%); "
          f"who has left the line: right in {100 * m('line_same'):.1f}%")


def eval_work(args):
    seed, told, rnd = args
    t0 = time.time()
    config = json.loads(os.environ.get("SCOUT_CONFIG", "null"))      # e.g. {"n_cars": 24}: a road the model was not trained on
    row = {f"hand_{t}": run_episode(seed, Driver(t, "back"), config) for t in told}
    row.update({f"plan_{t}": run_planner(seed, LearnedPlanner(nets(rnd), t), config) for t in told})
    row["wall"] = time.time() - t0
    return seed, row


def evaluate(first, n, told, rnd, tag):
    from scout_closing_plan import report
    path = f"{OUT}/wm_eval_{tag}_r{rnd}_{first}_{n}.jsonl"
    rows = {}
    if os.path.exists(path):
        for line in open(path):
            s, row = json.loads(line)
            rows[s] = row
    todo = [(s, told, rnd) for s in range(first, first + n) if s not in rows]
    with open(path, "a") as f:
        for s, row in imap(eval_work, todo):
            rows[s] = row
            f.write(json.dumps([s, row]) + "\n")
            f.flush()
    report(rows, told)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "collect":
        rnd = int(sys.argv[4])
        collect(int(sys.argv[2]), int(sys.argv[3]), rnd, rnd == 0 or sys.argv[5:] == ["mix"])
    elif cmd == "train":
        train(int(sys.argv[2]))
    elif cmd == "check":
        check(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "eval":
        evaluate(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(","), int(sys.argv[5]), sys.argv[6] if len(sys.argv) > 6 else "test")
