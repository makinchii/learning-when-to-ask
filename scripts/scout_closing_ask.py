"""Scout only: what asking is worth on the blocked lane once each question has a price.

    python scripts/scout_closing_ask.py <first seed> <episodes> <hand|wm> [round]

Runs never asking and every simple asking rule of lwta/scout_closing_ask.py on the same
episodes, with the hand-written driver ("hand") or with the planner driving on the learned
world model ("wm"), plus being told every plan. Prices come from a formula: 25%, 50% and 75% of
the price at which the best simple rule stops beating never asking, or are fixed with
SCOUT_PRICES=a,b,c. Exploratory: no pass/fail attached.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lwta.scout_closing import Driver, run_episode  # noqa: E402
from lwta.scout_closing_ask import RULES, AskDriver  # noqa: E402
from lwta.scout_closing_plan import run_planner  # noqa: E402
from lwta.scout_pool import imap  # noqa: E402

OUT = "runs/scout_closing"
_nets = {}


def work(args):
    seed, who, rnd = args
    row = {}
    config = json.loads(os.environ.get("SCOUT_CONFIG", "null"))      # e.g. {"n_cars": 24}
    for rule in ("none",) + RULES + ("all",):
        book = Driver(rule, "back") if rule == "all" else AskDriver(rule, "back")
        if who == "hand":
            r = run_episode(seed, book, config)
        else:
            from lwta.scout_closing_wm import LearnedPlanner, Nets
            if rnd not in _nets:
                _nets[rnd] = Nets(f"{OUT}/wm_r{rnd}.npz")
            planner = LearnedPlanner(_nets[rnd], "none")
            planner.book = book
            r = run_planner(seed, planner, config)
        row[rule] = (r["score"], r["asked"], r["crashed"])
    return seed, row


def ci(d):
    d = np.asarray(d, float)
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))


def main():
    first, n, who = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rnd = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    path = f"{OUT}/ask_{who}_{first}_{n}{os.environ.get('SCOUT_TAG', '')}.json"
    if os.path.exists(path):
        rows = {int(s): r for s, r in json.load(open(path)).items()}
    else:
        rows = dict(imap(work, [(s, who, rnd) for s in range(first, first + n)]))
        json.dump(rows, open(path, "w"))
    seeds = sorted(rows)
    sc = {k: np.array([rows[s][k][0] for s in seeds]) for k in rows[seeds[0]]}
    q = {k: np.array([rows[s][k][1] for s in seeds], float) for k in sc}
    print(f"{who}, {n} episodes from seed {first}; crashes: {sum(rows[s][k][2] for s in seeds for k in sc)}")
    free = {k: (sc[k] - sc["none"]).mean() for k in RULES}
    simple = [k for k in RULES if k != "who"]
    best = max(simple, key=lambda k: free[k] / max(q[k].mean(), 1e-9))
    stop = free[best] / q[best].mean()
    fixed = os.environ.get("SCOUT_PRICES")
    prices = [float(p) for p in fixed.split(",")] if fixed else [0.25 * stop, 0.5 * stop, 0.75 * stop]
    print(f"best simple rule per question: {best}; it stops paying at {stop:.4f} a question; prices {prices[0]:.4f} / {prices[1]:.4f} / {prices[2]:.4f}")
    print(f"{'rule':10s} {'questions':>9s} {'free':>16s}   minus never asking at the three prices (95%)")
    for k in RULES:
        cells = ["%+.3f +- %.3f" % ci(sc[k] - p * q[k] - sc["none"]) for p in [0.0] + prices]
        print(f"{k:10s} {q[k].mean():9.1f} {cells[0]:>16s}   " + "   ".join(cells[1:]))
    if "all" in sc:
        print("told every plan (nothing paid), minus never asking: %+.3f +- %.3f" % ci(sc["all"] - sc["none"]))
    top = [max(simple, key=lambda k: (sc[k] - p * q[k]).mean()) for p in prices]
    print("rule told who will say yes, minus the best simple rule at each price: " +
          "   ".join("%+.3f +- %.3f (%s)" % (*ci((sc["who"] - p * q["who"]) - (sc[t] - p * q[t])), t) for p, t in zip(prices, top)))


if __name__ == "__main__":
    main()
