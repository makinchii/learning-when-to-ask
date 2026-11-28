"""Scout only: rules-only check of the commute lane with driveways all along it (lwta/scout_driveway.py).

    python scripts/scout_driveway.py measure <first seed> <episodes>     # the queue alone: the driver's constants
    python scripts/scout_driveway.py tune <first seed> <episodes>        # every rule; picks each family's best
    python scripts/scout_driveway.py read <first seed> <episodes> <none rule> <all rule> <notice5 rule> [more]

Rule names: <know>_q<N> (join the back at the signal if fewer than N queue cars are ahead) or
<know>_est. Raw rows go to runs/scout_driveway/. Pass/fail: the notes, written before the run.
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lwta.scout_driveway import Driver, DrivewayLane, run_episode  # noqa: E402

OUT = "runs/scout_driveway"
WORKERS = int(os.environ.get("SCOUT_WORKERS", "8"))
NS = (0, 40, 45, 50, 99)
GRID = [f"{k}_q{n}" for k in ("none", "all", "notice5", "ahead3") for n in NS] + ["all_est"]


def make(name):
    know, start = name.split("_")
    return Driver(know, "est") if start == "est" else Driver(know, "q", int(start[1:]))


def work(args):
    seed, names = args
    env = DrivewayLane()
    return seed, {k: run_episode(env, make(k), seed) for k in names}


def measure_work(seed):
    env = DrivewayLane()
    env.reset(seed=seed)
    times, speeds, through = env.queue_only()
    n = len(env.x) - env.front
    head = np.diff(through[:n]).mean() if len(through) > 2 else np.nan
    return dict(n=n, leavers=len(times), speed=float(speeds.mean()), stand=float((speeds < 2.5).mean()),
                head=float(head), first=float(min(times.values())) if times else np.nan)


def ci(d):
    d = np.asarray(d, float)
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))


def run(first, n, names, tag):
    path = f"{OUT}/{tag}_{first}_{n}.json"
    with Pool(WORKERS) as pool:
        rows = dict(pool.imap_unordered(work, [(s, names) for s in range(first, first + n)], chunksize=4))
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(path, "w"))
    seeds = sorted(rows)
    sc = {k: np.array([rows[s][k]["score"] for s in seeds]) for k in names}
    print(f"{n} episodes from seed {first}")
    print(f"{'rule':14s} {'score':>7s} {'seconds':>8s} {'missed':>7s} {'crash':>6s} {'asked':>6s}")
    for k in names:
        rs = [rows[s][k] for s in seeds]
        print(f"{k:14s} {sc[k].mean():7.3f} {np.mean([r['time'] for r in rs]):8.1f} "
              f"{np.mean([r['reason'] in ('missed', 'timeout') for r in rs]):7.0%} "
              f"{sum(r['reason'] == 'crash' for r in rs):6d} {np.mean([r['asked'] for r in rs]):6.1f}")
    return rows, sc


def main():
    cmd, first, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if cmd == "measure":
        with Pool(WORKERS) as pool:
            ms = pool.map(measure_work, range(first, first + n))
        for k in ms[0]:
            print(f"{k:8s} mean {np.nanmean([m[k] for m in ms]):.2f}")
        return
    if cmd == "tune":
        rows, sc = run(first, n, GRID, "tune")
        for fam in ("none", "all", "notice5", "ahead3"):
            best = max([k for k in GRID if k.startswith(fam + "_")], key=lambda k: sc[k].mean())
            print(f"best {fam}: {best} ({sc[best].mean():.3f})")
        return
    names = sys.argv[4:]
    rows, sc = run(first, n, names, "read")
    none, full, short = names[:3]
    crashes = sum(rows[s][k]["reason"] == "crash" for s in rows for k in names)
    g, e = ci(sc[full] - sc[none])
    h, f = ci(sc[short] - sc[none])
    print(f"\n1. crashes: {crashes}: {'pass' if crashes == 0 else 'fail'}")
    print(f"2. {full} minus {none}: {g:+.3f} +- {e:.3f}: {'pass' if g >= 0.30 and g - e > 0 else 'fail'}")
    print(f"3. {short} minus {none}: {h:+.3f} +- {f:.3f}, {h / g if g else float('nan'):.0%} of 2: "
          f"{'pass' if g > 0 and h >= 0.5 * g else 'fail'}")
    for k in names[3:]:
        print(f"   reported: {k} minus {none}: %+.3f +- %.3f" % ci(sc[k] - sc[none]))


if __name__ == "__main__":
    main()
