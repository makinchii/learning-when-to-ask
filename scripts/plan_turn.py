"""Planner reading on blind-turn scene A7 (docs/DECISIONS.md, Dec 5): the world-model planner drives,
against the hand-written drivers on the same episodes. Asking is free here.

  hand/bold, hand/never, hand/everyone   the bold driver; the careful driver never asking / asking everyone
  plan/none, plan/all                    the planner never asking / asking everyone, at each pessimism

Usage: python scripts/plan_turn.py run <episodes> <seed0> <out.json> [workers]
       python scripts/plan_turn.py report <out.json>
PLAN_WM overrides the model files (smoke tests).
"""

import json
import multiprocessing as mp
import os
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from collect_turn import scene_config  # noqa: E402
from lwta.planner import Planner, PlannerAgent  # noqa: E402
from lwta.policies import LineDriver  # noqa: E402
from lwta.turn import TurnEnv  # noqa: E402
from lwta.turn_policies import make, run_episode  # noqa: E402

WM = os.environ.get("PLAN_WM", "runs/wm_a7/wm_*.pt")
CREEP_UNTIL = -1.0          # as the hand-written driver: creep up to 1 m before the line, then only stop or go (Dec 6)
PESSIMISM = (0.0, 1.0)      # 0: the planner as built; 1: the one variant (ensemble mean minus one spread)
CONDS = [("hand", "bold", 0.0), ("hand", "never", 0.0), ("hand", "everyone", 0.0)] + \
        [("plan", mode, p) for p in PESSIMISM for mode in ("none", "all")]


def run(args):
    (kind, mode, pess), seeds = args
    torch.set_num_threads(1)
    env = TurnEnv({**scene_config(), "cost": 0.0})
    planner = Planner(WM, pessimism=pess) if kind == "plan" else None
    rows = []
    for s in seeds:
        if kind == "hand":
            r = run_episode(env, make(mode, 0.0, LineDriver), s)
            rows.append({"cond": f"hand/{mode}", "seed": s, "return": r["return"], "reason": r["reason"],
                         "requests": r["requests"]})
            continue
        agent = PlannerAgent(planner, mode, creep_until=CREEP_UNTIL)
        env.reset(seed=s)
        agent.reset(env)
        ret, done = 0.0, False
        while not done:
            _, r, term, trunc, info = env.step(agent.act(env))
            ret, done = ret + r, term or trunc
        rows.append({"cond": f"plan/{mode}/{pess}", "seed": s, "return": ret, "reason": info["reason"],
                     "requests": info["requests"]})
    return rows


def report(path):
    rows = json.load(open(path))
    by = {}
    for r in rows:
        by.setdefault(r["cond"], {})[r["seed"]] = r
    seeds = sorted(by["hand/never"])
    ret = lambda c: np.array([by[c][s]["return"] for s in seeds])  # noqa: E731
    ci = lambda d: (float(d.mean()), float(1.96 * d.std() / np.sqrt(len(d))))  # noqa: E731
    pm = "{:+.2f} ± {:.2f}".format

    def crossing(c):            # crashes per crossing attempted: an episode that timed out is no attempt
        went = np.array([by[c][s]["reason"] == "crash" for s in seeds if by[c][s]["reason"] != "timeout"])
        return went.mean(), went.var() / len(went)

    print(f"{len(seeds)} episodes, asking free")
    for c in by:
        why = [by[c][s]["reason"] for s in seeds]
        print(f"  {c:16s} return {ret(c).mean():+.3f}  arrive {np.mean([w == 'arrive' for w in why]):4.0%}  crash "
              f"{np.mean([w == 'crash' for w in why]):5.1%}  timeout {np.mean([w == 'timeout' for w in why]):4.0%}  "
              f"crashes per crossing {crossing(c)[0]:5.1%}  questions {np.mean([by[c][s]['requests'] for s in seeds]):.1f}")
    never = max(("hand/bold", "hand/never"), key=lambda c: ret(c).mean())
    print(f"\nbetter hand-written never-asker: {never}; the careful driver gains {pm(*ci(ret('hand/everyone') - ret('hand/never')))} "
          "from asking everyone")
    for p in PESSIMISM:
        none, al = f"plan/none/{p}", f"plan/all/{p}"
        if none not in by or al not in by:
            continue
        d1, d2 = ci(ret(none) - ret(never)), ci(ret(al) - ret(none))
        (cp, vp), (ch, vh) = crossing(al), crossing("hand/everyone")
        ok = (d1[0] - d1[1] > -0.25, d2[0] - d2[1] > 0, cp - ch - 1.96 * np.sqrt(vp + vh) <= 0)
        print(f"\nplanner, pessimism {p}: {'bar met' if all(ok) else 'bar NOT met'}")
        print(f"  1. never asking, minus {never}: {pm(*d1)}  {'pass' if ok[0] else 'FAIL'} (low end above -0.25)")
        print(f"  2. asking everyone minus never asking: {pm(*d2)}  {'pass' if ok[1] else 'FAIL'} (interval above 0)")
        print(f"  3. crashes per crossing, asking everyone: planner {cp:.1%}, careful driver {ch:.1%}  {'pass' if ok[2] else 'FAIL'}")
        print(f"  reported: asking everyone, planner minus careful driver {pm(*ci(ret(al) - ret('hand/everyone')))}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        n, seed0, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        k = int(sys.argv[5]) if len(sys.argv) > 5 else 12
        jobs = [(c, list(range(seed0 + i, seed0 + n, k))) for c in CONDS for i in range(k)]
        with mp.Pool(k) as pool:
            rows = [r for chunk in pool.map(run, jobs, chunksize=1) for r in chunk]
        json.dump(rows, open(out, "w"))
        report(out)
    else:
        report(sys.argv[2])
