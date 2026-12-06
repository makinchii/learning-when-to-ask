"""Risk-line driver on blind-turn scene A7 (docs/DECISIONS.md, Dec 6), against the hand-written drivers on the
same episodes. Asking is free here.

The risk-line driver approaches as the hand-written driver does (go to 8 m before the line, creep to 1 m before
it, then stop). It goes when the world model's imagined crash risk for going now is under ``LINE``; the risk
is the most worried of the three model copies' (Dec 6: the average let it go blind too easily).

  hand/bold, hand/never, hand/everyone   the bold driver; the careful driver never asking / asking everyone
  risk/none, risk/ask                    the risk-line driver never asking / asking everyone the same way
                                         (each neighbour while its answer is missing or older than 2 s)

Usage: python scripts/risk_turn.py run <episodes> <seed0> <out.json> [workers]
       python scripts/risk_turn.py report <out.json>
"""

import json
import multiprocessing as mp
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from collect_turn import scene_config  # noqa: E402
from gate_turn_wm import go_risk  # noqa: E402
from lwta.planner import CREEP, GO, STOP, Planner  # noqa: E402
from lwta.policies import LineDriver  # noqa: E402
from lwta.turn import TurnEnv  # noqa: E402
from lwta.turn_policies import GIVE_UP, STALE, TARGETS, car_unknown, make, run_episode  # noqa: E402

WM = "runs/wm_a7b/wm_*.pt"
LINE = 0.10         # picked on tuning seeds 7,904,000+ and 7,905,000+
CONDS = [("hand", "bold"), ("hand", "never"), ("hand", "everyone"), ("risk", "none"), ("risk", "ask")]


def ask_everyone(env, asked: dict) -> int:
    """The hand rule's "everyone" without its driver: each neighbour while its answer is missing or older than 2 s."""
    pending = {t for _, t in env.pending}
    for t in TARGETS:
        m = env.messages["lane" if t == "car" else t]
        if t == "truck" and asked.get(t, 0) >= GIVE_UP and m is None:
            continue            # the truck never answered: it is not connected
        if t not in pending and not (t == "car" and car_unknown(env)) and (m is None or m["age"] > STALE):
            asked[t] = asked.get(t, 0) + 1
            return 1 + TARGETS.index(t)
    return 0


def run(args):
    (kind, mode), seeds = args
    torch.set_num_threads(1)
    env, rows = TurnEnv({**scene_config(), "cost": 0.0}), []
    planner = Planner(WM) if kind == "risk" else None
    for s in seeds:
        if kind == "hand":
            r = run_episode(env, make(mode, 0.0, LineDriver), s)
            rows.append({"cond": f"hand/{mode}", "seed": s, "return": r["return"], "reason": r["reason"],
                         "requests": r["requests"]})
            continue
        env.reset(seed=s)
        planner.reset()
        ret, done, asked, committed = 0.0, False, {}, False
        while not done:
            planner.observe(env.last_obs, plan=False)
            prog = env.ego_progress()
            if committed or prog > 3.0:
                committed, drive = True, GO
            elif prog < -8.0:
                drive = GO
            elif go_risk(planner, worst=True) < LINE:
                committed, drive = prog > -2.0, GO
            else:
                drive = CREEP if prog < -1.0 else STOP
            a = (drive, ask_everyone(env, asked) if mode == "ask" and not committed else 0)
            planner.record(a)
            _, r, term, trunc, info = env.step(a)
            ret, done = ret + r, term or trunc
        rows.append({"cond": f"risk/{mode}", "seed": s, "return": ret, "reason": info["reason"],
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
    pm = "{:+.2f} +/- {:.2f}".format

    def crossing(c):            # crashes per crossing attempted: an episode that timed out is no attempt
        went = np.array([by[c][s]["reason"] == "crash" for s in seeds if by[c][s]["reason"] != "timeout"])
        return went.mean(), went.var() / len(went)

    print(f"{len(seeds)} episodes, asking free, risk line {LINE:.0%}")
    for c in by:
        why = [by[c][s]["reason"] for s in seeds]
        print(f"  {c:14s} return {ret(c).mean():+.3f}  arrive {np.mean([w == 'arrive' for w in why]):4.0%}  crash "
              f"{np.mean([w == 'crash' for w in why]):5.1%}  timeout {np.mean([w == 'timeout' for w in why]):4.0%}  "
              f"crashes per crossing {crossing(c)[0]:5.1%}  questions {np.mean([by[c][s]['requests'] for s in seeds]):.1f}")
    never = max(("hand/bold", "hand/never"), key=lambda c: ret(c).mean())
    d1, d2 = ci(ret("risk/none") - ret(never)), ci(ret("risk/ask") - ret("risk/none"))
    (cp, vp), (ch, vh) = crossing("risk/ask"), crossing("hand/everyone")
    ok = (d1[0] - d1[1] > -0.25, d2[0] - d2[1] > 0, cp - ch - 1.96 * np.sqrt(vp + vh) <= 0)
    print(f"\nthe careful driver gains {pm(*ci(ret('hand/everyone') - ret('hand/never')))} from asking everyone")
    print(f"risk-line driver: {'bar met' if all(ok) else 'bar NOT met'}")
    print(f"  1. never asking, minus {never}: {pm(*d1)}  {'pass' if ok[0] else 'FAIL'} (low end above -0.25)")
    print(f"  2. asking everyone minus never asking: {pm(*d2)}  {'pass' if ok[1] else 'FAIL'} (interval above 0)")
    print(f"  3. crashes per crossing, asking everyone: risk-line {cp:.1%}, careful driver {ch:.1%}  {'pass' if ok[2] else 'FAIL'}")
    print(f"  reported: asking everyone, risk-line minus careful driver {pm(*ci(ret('risk/ask') - ret('hand/everyone')))}")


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
