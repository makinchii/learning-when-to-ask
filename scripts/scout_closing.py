"""Scout only: rules-only numbers for the blocked-lane scenario (lwta/scout_closing.py).

    python scripts/scout_closing.py <first seed> <episodes> <tune|read> [signal_lead seconds | key=value+key=value] [rules]

Every rule drives the same episodes. Nothing is learned. Rows go to runs/scout_closing/.
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lwta.scout_closing import Driver, run_episode  # noqa: E402

IDLES = ("fwd", "hold", "drift", "back")
TUNE = [("none", i) for i in IDLES] + [("all", "back")] + [(t, i) for t in ("connected", "ahead3", "beside", "one") for i in IDLES]
READ = [("none", i) for i in IDLES] + [("all", "back"), ("connected", "back"), ("ahead3", "back"), ("beside", "back"), ("one", "back")]
WORKERS = int(os.environ.get("SCOUT_WORKERS", "8"))


def work(args):
    seed, rules, config = args
    return seed, {f"{t}_{i}": run_episode(seed, Driver(t, i), config) for t, i in rules}


def ci(d):
    d = np.asarray(d, float)
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))


def main():
    first, n, mode = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    config = {}
    if len(sys.argv) > 4:                                 # a blinker lead in seconds, or settings like n_cars=24
        val = lambda v: tuple(float(p) for p in v.split(":")) if ":" in v else (float(v) if "." in v else int(v))
        config = ({k: val(v) for k, v in (kv.split("=") for kv in sys.argv[4].split("+"))}
                  if "=" in sys.argv[4] else {"signal_lead": float(sys.argv[4])})
    rules = TUNE if mode == "tune" else READ
    if len(sys.argv) > 5:
        rules = [tuple(r.split("_")) for r in sys.argv[5].split(",")]
    with Pool(WORKERS) as pool:
        rows = dict(pool.imap_unordered(work, [(s, rules, config) for s in range(first, first + n)], chunksize=4))
    os.makedirs("runs/scout_closing", exist_ok=True)
    tag = f"{mode}_{first}_{n}" + "".join(f"_{k}{v}" for k, v in config.items()).replace(" ", "").replace("(", "").replace(")", "").replace(",", "-")
    with open(f"runs/scout_closing/{tag}.json", "w") as f:
        json.dump({str(s): r for s, r in sorted(rows.items())}, f)
    seeds = sorted(rows)
    names = [f"{t}_{i}" for t, i in rules]
    score = {k: np.array([rows[s][k]["score"] for s in seeds]) for k in names}
    never = [k for k in names if k.startswith("none_")]
    base = max(never, key=lambda k: score[k].mean())
    print(f"{tag}: {n} episodes, best never-asking rule here: {base}")
    print(f"{'rule':16s} {'score':>8s} {'sd':>6s} {'seconds':>8s} {'back%':>6s} {'crash':>6s} {'line':>5s} {'told':>5s}   minus {base} (95%)")
    for k in names:
        r = [rows[s][k] for s in seeds]
        m, h = ci(score[k] - score[base])
        print(f"{k:16s} {score[k].mean():8.3f} {score[k].std():6.3f} {np.mean([e['time'] for e in r]):8.2f} "
              f"{100 * np.mean([e['back'] for e in r]):6.1f} {sum(e['crashed'] for e in r):6d} {sum(e['line_crash'] for e in r):5d} "
              f"{np.mean([e['asked'] for e in r]):5.1f}   {m:+.3f} +- {h:.3f}  (sd of difference {np.std(score[k] - score[base]):.3f})")


if __name__ == "__main__":
    main()
