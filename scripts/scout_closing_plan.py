"""Scout only: the blocked lane driven by a pedal-level planner that uses the real simulator as its model.

    python scripts/scout_closing_plan.py <first seed> <episodes> [told: none,all,ahead3] [tag]

Nothing is learned (lwta/scout_closing_plan.py). The hand-written driver runs the same episodes.
Rows are appended to runs/scout_closing/plan_<tag>_<first>_<episodes>.jsonl as they finish.
"""

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lwta.scout_closing import Driver, run_episode  # noqa: E402
from lwta.scout_closing_plan import Planner, run_planner  # noqa: E402

WORKERS = int(os.environ.get("SCOUT_WORKERS", "8"))


def work(args):
    seed, told = args
    t0 = time.time()
    row = {f"hand_{t}": run_episode(seed, Driver(t, "back")) for t in told}
    row.update({f"plan_{t}": run_planner(seed, Planner(t)) for t in told})
    row["wall"] = time.time() - t0
    return seed, row


def ci(d):
    d = np.asarray(d, float)
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))


def report(rows, told):
    seeds = sorted(rows)
    sc = lambda k: np.array([rows[s][k]["score"] for s in seeds])
    print(f"{len(seeds)} episodes, {np.mean([rows[s]['wall'] for s in seeds]):.0f} s of computer time each")
    print(f"{'driver':14s} {'score':>8s} {'seconds':>8s} {'back%':>6s} {'crash':>6s} {'told':>5s}")
    for kind in ("hand", "plan"):
        for t in told:
            k = f"{kind}_{t}"
            r = [rows[s][k] for s in seeds]
            print(f"{k:14s} {sc(k).mean():8.3f} {np.mean([e['time'] for e in r]):8.2f} {100 * np.mean([e['back'] for e in r]):6.1f} "
                  f"{sum(e['crashed'] for e in r):6d} {np.mean([e['asked'] for e in r]):5.1f}")
    print("planner minus hand-written driver, never asking: %+.3f +- %.3f" % ci(sc("plan_none") - sc("hand_none")))
    for t in told:
        if t != "none":
            print(f"told {t}: planner gains %+.3f +- %.3f" % ci(sc(f"plan_{t}") - sc("plan_none")),
                  "| hand-written gains %+.3f +- %.3f" % ci(sc(f"hand_{t}") - sc("hand_none")),
                  "| planner minus hand-written %+.3f +- %.3f" % ci(sc(f"plan_{t}") - sc(f"hand_{t}")))


def main():
    first, n = int(sys.argv[1]), int(sys.argv[2])
    told = sys.argv[3].split(",") if len(sys.argv) > 3 else ["none", "all"]
    tag = sys.argv[4] if len(sys.argv) > 4 else "sim"
    os.makedirs("runs/scout_closing", exist_ok=True)
    path = f"runs/scout_closing/plan_{tag}_{first}_{n}.jsonl"
    rows = {}
    if os.path.exists(path):
        for line in open(path):
            s, row = json.loads(line)
            rows[s] = row
    todo = [(s, told) for s in range(first, first + n) if s not in rows]
    with Pool(WORKERS) as pool, open(path, "a") as f:
        for i, (s, row) in enumerate(pool.imap_unordered(work, todo)):
            rows[s] = row
            f.write(json.dumps([s, row]) + "\n")
            f.flush()
            if (i + 1) % 40 == 0:
                print(f"{i + 1} of {len(todo)} done", flush=True)
    report(rows, told)


if __name__ == "__main__":
    main()
