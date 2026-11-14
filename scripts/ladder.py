"""Worth-learning ladder: run the hand-written baselines and report the gap.

Usage: python scripts/ladder.py [episodes] [cost]
"""

import collections
import multiprocessing as mp
import sys

import numpy as np

sys.path.insert(0, ".")
from lwta.env import BlindTurnEnv  # noqa: E402
from lwta.policies import ALL, run_episode  # noqa: E402


def run(args):
    policy_idx, seeds, cost = args
    env = BlindTurnEnv({"cost": cost})
    return [run_episode(env, ALL[policy_idx](), s) for s in seeds]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    cost = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    jobs = [(i, list(range(k, n, 2)), cost) for i in range(len(ALL)) for k in range(2)]
    with mp.Pool(2) as pool:
        out = pool.map(run, jobs)
    for i, P in enumerate(ALL):
        rs = out[2 * i] + out[2 * i + 1]
        reasons = collections.Counter(r["reason"] for r in rs)
        ok = [r["time"] for r in rs if r["reason"] == "arrive"]
        print(f"{P.name:24s} return {np.mean([r['return'] for r in rs]):6.2f}  "
              f"success {reasons['arrive'] / n:4.0%}  crash {reasons['crash'] / n:4.0%}  "
              f"timeout {reasons['timeout'] / n:4.0%}  time {np.mean(ok) if ok else 0:4.1f}s  "
              f"requests {np.mean([r['requests'] for r in rs]):4.1f}")
        by = collections.defaultdict(list)
        for r in rs:
            by[r["density"]].append(r)
        print("    " + "   ".join(
            f"{d}: success {np.mean([x['reason'] == 'arrive' for x in v]):3.0%} "
            f"crash {np.mean([x['reason'] == 'crash' for x in v]):3.0%}"
            for d, v in sorted(by.items())))


if __name__ == "__main__":
    main()
