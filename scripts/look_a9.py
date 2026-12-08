"""Road A9, a look before the chain (docs/DECISIONS.md, Dec 8): are the cars waiting at the cross street worth asking?

Hand-written asking rules with the careful hand-written driver (``LineDriver``), asking free, the same episodes
for every rule, tuning seeds. The two bars are in the decision log; this prints them.

Usage: python scripts/look_a9.py run <episodes> <seed0> <out.json> [workers]
       python scripts/look_a9.py report <out.json>
"""

import json
import multiprocessing as mp
import os
import sys

import numpy as np

os.environ["LWTA_ROAD"] = "A9"
sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import check_turn as ct  # noqa: E402
from lwta.turn import road  # noqa: E402

NAMES = ("never", "truck", "lane", "west", "east", "truck_lane", "everyone", "cheat")
SHARE = 0.15            # bar 1: the peeking rule's share of questions that go to waiting cars


def config() -> dict:
    scene = json.load(open(f"{ct.OUT}/night_plan.json"))["scenes"]["A7"]
    return {**ct.CONNECTED, **scene, **road()}


def collect(n, seed0, k):
    cfg = config()
    jobs = [(name, list(range(seed0 + i, seed0 + n, k)), cfg, 0.0) for name in NAMES for i in range(k)]
    with mp.Pool(k) as pool:
        return [r for chunk in pool.map(ct.run, jobs, chunksize=1) for r in chunk]


def report(path) -> bool:
    by = ct.group(json.load(open(path)))
    n = len(by["never"])
    pm = "{:+.2f} +/- {:.2f}".format
    print(f"{n} episodes, asking free, careful hand-written driver; a west car stands in "
          f"{np.mean(['west' in r['waiting'] for r in by['never']]):.0%}, an east car in "
          f"{np.mean(['east' in r['waiting'] for r in by['never']]):.0%}")
    print(f"  {'rule':12s} return  arrive  crash  timeout  crashes/crossing  questions  minus never asking")
    for k in NAMES:
        why = [r["reason"] for r in by[k]]
        went = [w == "crash" for w in why if w != "timeout"]
        print(f"  {k:12s} {ct.ret(by[k]).mean():+.3f}  {why.count('arrive') / n:5.0%}  {why.count('crash') / n:5.1%}  "
              f"{why.count('timeout') / n:6.0%}  {np.mean(went):15.1%}  {np.mean([r['requests'] for r in by[k]]):9.1f}  "
              f"{pm(*ct.ci(ct.ret(by[k]) - ct.ret(by['never'])))}")
    share = ct.shares(by["cheat"])
    print("  the peeking rule asks: " + ", ".join(f"{t} {v:.0%}" for t, v in share.items()))

    to_waiting = share.get("west", 0.0) + share.get("east", 0.0)
    ok1 = to_waiting >= SHARE
    print(f"\nbar 1, the peeking rule sends at least {SHARE:.0%} of its questions to waiting cars: {to_waiting:.0%}  "
          f"{'met' if ok1 else 'NOT met'}")
    ok2 = False
    for side in ("west", "east"):
        here = [i for i, r in enumerate(by["never"]) if side in r["waiting"]]
        d = ct.ci((ct.ret(by[side]) - ct.ret(by["truck"]))[here])
        ok = d[0] - d[1] > 0
        ok2 = ok2 or ok
        print(f"bar 2, asking the {side} car alone minus asking the truck alone, the {len(here)} episodes with a {side} car: "
              f"{pm(*d)}  {'above zero' if ok else 'not above zero'}")
    print(f"bar 2 (either side above zero): {'met' if ok2 else 'NOT met'}")
    print(f"look: {'both bars MET' if ok1 and ok2 else 'NOT met'}")
    return ok1 and ok2


if __name__ == "__main__":
    if sys.argv[1] == "run":
        n, seed0, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        json.dump(collect(n, seed0, int(sys.argv[5]) if len(sys.argv) > 5 else 12), open(out, "w"))
        sys.exit(0 if report(out) else 2)
    sys.exit(0 if report(sys.argv[2]) else 2)
