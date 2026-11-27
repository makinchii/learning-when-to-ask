"""Gate for the world-model planner on the busy turn lane: does it drive as well as the
hand-written driver, without crashing, and does it use answers? Questions are free here.
Pass/fail: docs/DECISIONS.md, "The manoeuvre planner, and its gate".

Usage: python scripts/gate_lane_planner.py [seed0] [episodes] [hw|fast] [steps imagined] [switch margin]
       -> runs/lane_man_wm/gate_<seed0>[_hw].json
       default seeds 7,000,000+ are tuning seeds; the real gate is `490000 2000 hw`, run once.
       hw: on the HighwayEnv lane (slow); without it, the fast lane the model was trained on.
"""

import json
import multiprocessing as mp
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from lwta.lane import BUSY_CONFIG, SHORT, LaneEnv  # noqa: E402
from lwta.lane_hw import HwLaneEnv  # noqa: E402
from lwta.lane_planner import HORIZON, MARGIN, Planner  # noqa: E402
from lwta.lane_policies import make  # noqa: E402

WORKERS = 16
HAND, ASK = f"q{SHORT}_window_hint", f"q{SHORT}_everyone"
KNOW = f"q{SHORT}_oracle"
RULES = ("planner", "planner_asking", "planner_knowing", "planner_roomiest", "planner_next", "planner_cheat", HAND, ASK, KNOW, "back")
SHADOW = {"planner": HAND, "planner_asking": ASK, "planner_knowing": HAND, "planner_roomiest": f"q{SHORT}_roomiest",
          "planner_next": f"q{SHORT}_next", "planner_cheat": f"q{SHORT}_cheat"}     # with the planner, the rule only asks
PRICES = (0.0211, 0.0422, 0.0633)


def run(args):
    name, seeds, hw, horizon, margin = args
    torch.set_num_threads(1)
    env = (HwLaneEnv if hw else LaneEnv)({"cost": 0.0, **BUSY_CONFIG})
    planner = Planner(horizon=horizon, margin=margin) if name.startswith("planner") else None
    out = []
    for s in seeds:
        rule = make(SHADOW.get(name, name))
        env.reset(seed=s)
        rule.reset(env, s)
        if planner:
            planner.reset(env, s)
        ret, done = 0.0, False
        while not done:
            a = rule.act(env)
            if name == "planner_knowing":                 # told, free, what every car would answer right now
                env.answers = {car: (bool(env.willing[car]), env.steps) for car in range(1, len(env.x))}
            if planner:
                a = planner.act(env, a[1])
            _, r, term, trunc, info = env.step(a)
            ret += r
            done = term or trunc
        out.append({"rule": name, "seed": s, "return": ret, "reason": info["reason"], "time": info["time"],
                    "caused": info["caused"], "entered": info["entered"], "cars": info["cars"], "requests": info["requests"], "bits": info["bits"]})
    return out


def ci(d):
    return d.mean(), 1.96 * d.std() / np.sqrt(len(d))


if __name__ == "__main__":
    seed0 = int(sys.argv[1]) if len(sys.argv) > 1 else 7_000_000
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    hw = sys.argv[3:4] == ["hw"]
    horizon = int(sys.argv[4]) if len(sys.argv) > 4 else HORIZON
    margin = float(sys.argv[5]) if len(sys.argv) > 5 else MARGIN
    jobs = [(name, list(range(seed0 + w, seed0 + n, WORKERS)), hw, horizon, margin) for name in RULES for w in range(WORKERS)]
    with mp.Pool(WORKERS) as pool:
        recs = [r for chunk in pool.map(run, jobs, chunksize=1) for r in chunk]
    json.dump(recs, open(f"runs/lane_man_wm/gate_{seed0}{'_hw' if hw else ''}.json", "w"))
    by = {k: sorted([r for r in recs if r["rule"] == k], key=lambda r: r["seed"]) for k in RULES}
    ret = {k: np.array([r["return"] for r in rs]) for k, rs in by.items()}
    crashes = 0
    for k, rs in by.items():
        why = [r["reason"] for r in rs]
        crashes += why.count("crash") if k.startswith("planner") else 0
        print(f"{k:16s} {ret[k].mean():7.2f}  {np.mean([r['requests'] for r in rs]):5.1f} q  made the turn {why.count('arrive') / n:4.0%}  "
              f"crash {why.count('crash') / n:5.1%}  missed {(why.count('missed') + why.count('timeout')) / n:4.0%}  "
              f"time {np.mean([r['time'] for r in rs]):4.0f}s  delay caused {np.mean([r['caused'] for r in rs]):3.0f}s  "
              f"joined the back {np.mean([r['entered'] == 'early' for r in rs]):4.0%}")
    m2, e2 = ci(ret["planner"] - ret[HAND])
    m3, e3 = ci(ret["planner_asking"] - ret["planner"])
    mh, eh = ci(ret[ASK] - ret[HAND])
    mk, ek = ci(ret["planner_knowing"] - ret["planner"])
    mo, eo = ci(ret[KNOW] - ret[HAND])
    ok = [crashes == 0, m2 - e2 > -0.3, m3 - e3 > 0.0]
    print(f"\n1. crashes with the planner driving: {crashes}: {'pass' if ok[0] else 'fail'}")
    print(f"2. planner minus hand-written driver, never asking: {m2:+.2f} +- {e2:.2f}: {'pass' if ok[1] else 'fail'}")
    print(f"3. planner asking minus planner never asking: {m3:+.2f} +- {e3:.2f}: {'pass' if ok[2] else 'fail'}"
          f"   (hand-written driver, same questions: {mh:+.2f} +- {eh:.2f})")
    print(f"   planner knowing every answer minus planner never asking: {mk:+.2f} +- {ek:.2f}   (hand-written driver: {mo:+.2f} +- {eo:.2f})")
    bits = {k: np.array([r["bits"] for r in rs]) for k, rs in by.items()}
    for c in PRICES:                                      # what asking is worth to the planner once questions cost
        line = [f"{k[8:]} {m:+.2f} +- {e:.2f}" for k in ("planner_asking", "planner_roomiest", "planner_next", "planner_cheat")
                for m, e in [ci(ret[k] - c * bits[k] / 100.0 - ret["planner"])]]
        print(f"   price {c}: planner asking minus never asking: " + ";  ".join(line))
    print(f"\n{'PASS' if all(ok) else 'FAIL'} ({sum(ok)} of 3)")
