"""Is there room for a good asker with the risk-line driver on blind-turn scene A7? (docs/DECISIONS.md, Dec 6)

Hand-written asking rules with ``RiskLineDriver`` driving, asking free, the same episodes for every rule.
A rule's return at a price is return - price x bits / 100, which is exact: no rule here looks at the price
and the driver's model is always shown a price of 0.

  never                      the risk-line driver, no questions
  bold                       the hand-written bold driver, no questions (reference)
  truck ... east, everyone   one neighbour, or all five, kept fresh while the driver waits
  truck_lane, truck_then_lane   the two-line rules
  cheat                      copies the episode: asks only if the answer would make the driver go and
                             going would not crash (the copy goes for 8 s)
  random                     random questions at the cheating rule's rate

Usage: python scripts/room_turn.py run <episodes> <seed0> <out.json> [workers]
       python scripts/room_turn.py report <out.json>
"""

import json
import multiprocessing as mp
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import check_turn as ct  # noqa: E402
from lwta.turn import road  # noqa: E402
from lwta.turn_policies import SHORT, TARGETS  # noqa: E402

ASKING = TARGETS + ("everyone",) + SHORT
SIMPLE = ("never", "bold") + ASKING + ("random",)       # what the cheating rule has to beat
MARGIN = 0.10           # bar: the cheating rule's lead over never asking, low end of the interval


def config() -> dict:
    scene = json.load(open(f"{ct.OUT}/night_plan.json"))["scenes"]["A7"]
    return {**ct.CONNECTED, **scene, **road(), "risk_driver": True}


def run(args):
    torch.set_num_threads(1)
    return ct.run(args)


def collect(n, seed0, k):
    cfg = config()
    jobs = lambda names, p=0.0: [(name, list(range(seed0 + i, seed0 + n, k)), cfg, p) for name in names for i in range(k)]  # noqa: E731
    with mp.Pool(k) as pool:
        rows = [r for chunk in pool.map(run, jobs(("never", "bold") + ASKING + ("cheat",)), chunksize=1) for r in chunk]
        cheat = [r for r in rows if r["rule"] == "cheat"]
        p = sum(r["requests"] for r in cheat) / sum(r["steps"] for r in cheat)
        rows += [dict(r, rate=p) for chunk in pool.map(run, jobs(("random",), p), chunksize=1) for r in chunk]
    return rows


def report(path):
    by = ct.group(json.load(open(path)))
    n = len(by["never"])
    pm = "{:+.2f} +/- {:.2f}".format
    bits = lambda k: np.mean([r["bits"] for r in by[k]])  # noqa: E731
    gain = lambda k: ct.ret(by[k]).mean() - ct.ret(by["never"]).mean()  # noqa: E731

    print(f"{n} episodes, asking free, random at rate {by['random'][0]['rate']:.4f} a step")
    print(f"  {'rule':16s} return  arrive  crash  timeout  crashes/crossing  questions  bits  stops paying at")
    for k in ("bold", "never") + ASKING + ("random", "cheat"):
        why = [r["reason"] for r in by[k]]
        went = [w == "crash" for w in why if w != "timeout"]
        be = f"{gain(k) / (bits(k) / 100.0):.4f}" if bits(k) else ""
        print(f"  {k:16s} {ct.ret(by[k]).mean():+.3f}  {why.count('arrive') / n:5.0%}  {why.count('crash') / n:5.1%}  "
              f"{why.count('timeout') / n:6.0%}  {np.mean(went):15.1%}  {np.mean([r['requests'] for r in by[k]]):9.1f}  "
              f"{bits(k):5.0f}  {be}")
    print("  the cheating rule asks: " + ", ".join(f"{t} {v:.0%}" for t, v in ct.shares(by["cheat"]).items()))

    breakeven = {k: gain(k) / (bits(k) / 100.0) for k in ASKING if bits(k)}     # a rule with nobody to ask sends nothing
    top = max(breakeven, key=breakeven.get)
    print(f"\nbest simple asking rule: {top}, stops paying at a price of {breakeven[top]:.4f}")
    if breakeven[top] <= 0:
        print("no simple asking rule beats never asking even when asking is free: bar NOT met")
        return {"met": False, "unit": 0.0}

    def at(price):
        best = max(SIMPLE, key=lambda k: ct.ret(by[k], price).mean())
        d = lambda a, b: ct.ci(ct.ret(by[a], price) - ct.ret(by[b], price))  # noqa: E731
        return d("cheat", "never"), d("cheat", best), best

    def line(price, label):
        never, best_d, best = at(price)
        ok = never[0] - never[1] > MARGIN and best_d[0] - best_d[1] > 0
        print(f"  {label:10s} {price:.4f}  cheat minus never {pm(*never)}  minus best simple ({best}) {pm(*best_d)}  "
              f"{'ok' if ok else 'no'}")
        return ok

    print("\nthe bar's three prices (25%, 50%, 75% of that):")
    met = sum(line(f * breakeven[top], f"{f:.0%}") for f in (0.25, 0.5, 0.75))
    print(f"room: {'bar MET' if met >= 2 else 'bar NOT met'}, {met} of 3 prices (cheat minus never: low end above "
          f"+{MARGIN:.2f}; minus the best simple rule: interval above 0)")

    unit = breakeven["everyone"]
    if unit > 0:
        print(f"\nreported: prices in units of {unit:.4f}, where asking everyone stops paying")
        for u in (0.5, 1, 2, 4, 8, 16):
            line(u * unit, f"{u:g} units")
    # the Dec 4 rule for a learner's unit price (night.facts): where asking everyone stops paying, or if that is
    # next to nothing, a twentieth of where the cheating rule stops
    return {"met": bool(met >= 2), "unit": float(unit if unit > 0.002 else gain("cheat") / (bits("cheat") / 100.0) / 20)}


if __name__ == "__main__":
    if sys.argv[1] == "run":
        n, seed0, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        json.dump(collect(n, seed0, int(sys.argv[5]) if len(sys.argv) > 5 else 12), open(out, "w"))
        report(out)
    else:
        report(sys.argv[2])
