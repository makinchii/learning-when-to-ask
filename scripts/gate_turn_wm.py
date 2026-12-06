"""Gate for a world model on blind-turn scene A7 (docs/DECISIONS.md, Dec 5): can it tell a safe go from an unsafe one?

Careful-driver episodes with mixed asking rules. At steps where the car is at the line and has not
gone yet, the episode is copied and the copy is made to go: whether it crashes is the truth. The
model's crash risk for "go now" (its imagined 8 s of going, as the planner scores it) is compared
with that truth.

Usage: python scripts/gate_turn_wm.py run <episodes> <seed0> <out.json> [workers]
       python scripts/gate_turn_wm.py report <out.json>
"""

import glob
import json
import multiprocessing as mp
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from collect_turn import HORIZON, fork_go, scene_config  # noqa: E402
from lwta.planner import Planner  # noqa: E402
from lwta.policies import GO, LineDriver  # noqa: E402
from lwta.turn import TurnEnv  # noqa: E402
from lwta.turn_policies import make  # noqa: E402
from lwta.world_model import N_ACT  # noqa: E402

# a7b: retrained with go-now labels (the one judged once it exists); a7 and nov19 are reported only
MODELS = {"a7b": "runs/wm_a7b/wm_*.pt", "a7": "runs/wm_a7/wm_*.pt", "nov19": "runs/wm/wm_*.pt"}
RULES = ("never", "everyone", "truck_then_lane", "random")
P_SAMPLE = 0.1
SAFE = 0.05         # "the model calls it safe": predicted crash risk under this


@torch.no_grad()
def go_risk(planner: Planner, worst: bool = False) -> float:
    """Chance of a crash within the horizon if the car goes now and keeps going: the ensemble's average,
    or with ``worst`` its most worried member."""
    act = torch.zeros(1, N_ACT)
    act[0, GO], act[0, 3] = 1.0, 1.0
    out = []
    for m, h in zip(planner.models, planner.h):
        z, alive, pc = h, 1.0, 0.0
        for _ in range(HORIZON):
            z = m.imagine(z, act)
            p = m.event(z).softmax(-1)[0]
            pc += alive * float(p[1])
            alive *= float(p[0])
        out.append(pc)
    return float(np.max(out) if worst else np.mean(out))


def truth(env) -> bool:
    """Copy the episode and go: does it crash within the horizon?"""
    return fork_go(env)[0] == 1


def run(seeds):
    torch.set_num_threads(1)
    planners = {k: Planner(g) for k, g in MODELS.items() if glob.glob(g)}
    env, rows = TurnEnv(scene_config()), []
    for seed in seeds:
        rng = np.random.default_rng([seed, 3])
        rule = make(RULES[seed % len(RULES)], 0.1, LineDriver)
        env.reset(seed=seed)
        rule.reset(env, seed)
        for p in planners.values():
            p.reset()
        done, went = False, False
        while not done:
            for p in planners.values():
                p.observe(env.last_obs, plan=False)
            d = rule.driver
            before = d.committed        # the go from the line sets it inside act
            a = rule.act(env)
            at_line = not before and env.ego_progress() > -8.0
            goes = a[0] == GO           # the careful driver itself goes at this step
            if at_line and not went and (goes or rng.uniform() < P_SAMPLE):
                went = goes         # one row for the careful driver's own go, none after it
                msgs = [m for m in env.messages.values() if m is not None and m["age"] <= d.FRESH]
                rows.append({"seed": seed, "step": env.steps, "rule": RULES[seed % len(RULES)], "driver_goes": bool(goes),
                             "threat": bool(d.threat), "sees_lane": bool(d.lane_clear(env)), "fresh_answers": len(msgs),
                             "crash": truth(env), **{f"risk_{k}": go_risk(p) for k, p in planners.items()}})
            _, _, term, trunc, _ = env.step(a)
            for p in planners.values():
                p.record(a)
            done = term or trunc
            if d.committed:
                break
    return rows


def auc(score, label) -> float:
    score, label = np.asarray(score), np.asarray(label, bool)
    if label.all() or not label.any():
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    return float((ranks[label].sum() - label.sum() * (label.sum() + 1) / 2) / (label.sum() * (~label).sum()))


def report(path):
    rows = json.load(open(path))
    y = np.array([r["crash"] for r in rows])
    goes = np.array([r["driver_goes"] for r in rows])
    hidden = np.array([not r["threat"] and not r["sees_lane"] for r in rows])     # only an answer can tell
    print(f"{len(rows)} sampled steps from {len({r['seed'] for r in rows})} episodes; going crashes on {y.mean():.1%} of them")
    print(f"the careful driver goes at {goes.sum()} of them and crashes on {y[goes].mean():.1%}; "
          f"{hidden.sum()} steps have the lane hidden and no car in view (going crashes on {y[hidden].mean():.1%})")
    for k in MODELS:
        if f"risk_{k}" not in rows[0]:
            continue
        s = np.array([r[f"risk_{k}"] for r in rows])
        safe = s < SAFE
        good = goes & ~y
        print(f"\nmodel {k}")
        print(f"  1. ranking, all steps: AUC {auc(s, y):.3f}")
        print(f"  2. steps it calls safe (risk under {SAFE:.0%}): {safe.sum()} ({safe.mean():.1%}); truly crash "
              f"{y[safe].mean() if safe.any() else float('nan'):.1%}; its mean risk there {s[safe].mean() if safe.any() else float('nan'):.1%}")
        print(f"  3. of the {good.sum()} steps where the careful driver goes safely, it calls safe {safe[good].mean():.1%}")
        print(f"  4. ranking, lane hidden and no car in view: AUC {auc(s[hidden], y[hidden]):.3f}")
        print(f"  mean risk where going crashes {s[y].mean():.1%}, where it does not {s[~y].mean():.1%}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        n, seed0, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        k = int(sys.argv[5]) if len(sys.argv) > 5 else 12
        with mp.Pool(k) as pool:
            rows = [r for c in pool.map(run, [list(range(seed0 + i, seed0 + n, k)) for i in range(k)], chunksize=1) for r in c]
        json.dump(rows, open(out, "w"))
        report(out)
    else:
        report(sys.argv[2])
