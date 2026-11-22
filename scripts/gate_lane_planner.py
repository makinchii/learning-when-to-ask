"""Gate for the world-model planner on the turn lane: does it drive about as well as the best
hand-written never-ask rule? Both never ask. Seeds 440,000+, used for nothing else.

Usage: python scripts/gate_lane_planner.py [episodes]   -> runs/lane_wm/gate.json
"""

import json
import multiprocessing as mp
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from lwta.lane import LaneEnv  # noqa: E402
from lwta.lane_planner import Planner  # noqa: E402
from lwta.lane_policies import make  # noqa: E402

SEED0, WORKERS = 440_000, 16
RULES = ("planner", "window_hint", "back")


def run(args):
    name, seeds = args
    torch.set_num_threads(1)
    env = LaneEnv({"cost": 0.0})
    out = []
    for s in seeds:
        rule = Planner() if name == "planner" else make(name)
        env.reset(seed=s)
        rule.reset(env, s)
        ret, done = 0.0, False
        while not done:
            _, r, term, trunc, info = env.step(rule.act(env))
            ret += r
            done = term or trunc
        out.append({"rule": name, "seed": s, "return": ret, "reason": info["reason"], "time": info["time"],
                    "caused": info["caused"], "entered": info["entered"], "cars": info["cars"]})
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    jobs = [(name, list(range(SEED0 + w, SEED0 + n, WORKERS))) for name in RULES for w in range(WORKERS)]
    with mp.Pool(WORKERS) as pool:
        recs = [r for chunk in pool.map(run, jobs, chunksize=1) for r in chunk]
    json.dump(recs, open("runs/lane_wm/gate.json", "w"))
    by = {k: sorted([r for r in recs if r["rule"] == k], key=lambda r: r["seed"]) for k in RULES}
    for k, rs in by.items():
        ret = np.array([r["return"] for r in rs])
        reasons = [r["reason"] for r in rs]
        print(f"{k:12s} return {ret.mean():7.2f} +- {1.96 * ret.std() / np.sqrt(len(ret)):.2f}  made the turn "
              f"{reasons.count('arrive') / len(rs):4.0%}  crash {reasons.count('crash') / len(rs):4.0%}  missed "
              f"{(reasons.count('missed') + reasons.count('timeout')) / len(rs):4.0%}  time {np.mean([r['time'] for r in rs]):4.0f}s  "
              f"delay caused {np.mean([r['caused'] for r in rs]):3.0f}s  early {np.mean([r['entered'] == 'early' for r in rs]):4.0%}")
    d = np.array([r["return"] for r in by["planner"]]) - np.array([r["return"] for r in by["window_hint"]])
    print(f"planner minus best hand-written never-ask rule: {d.mean():+.2f} +- {1.96 * d.std() / np.sqrt(len(d)):.2f}")
