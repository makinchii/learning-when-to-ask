"""Log driving data for the world model: the baselines plus random actions mixed in.

Each episode picks one baseline at random. Each step, with probability P_REQ the request
is replaced by a random target, and with probability P_DRIVE the drive action is replaced
by a random one, so the data covers every neighbor and some risky moves.

Usage: python scripts/collect.py [episodes] [out_dir]
"""

import collections
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from lwta.data import REASONS, record_episode, save_shard  # noqa: E402
from lwta.env import REQUESTS, BlindTurnEnv  # noqa: E402
from lwta.policies import ALL  # noqa: E402

P_REQ, P_DRIVE = 0.15, 0.05
SEED0 = 1_000_000          # keeps data seeds apart from the evaluation seeds (0, 1, 2, ...)
SHARD = 250                # episodes per file
DENSITIES = ("light", "medium", "heavy")


def run(args):
    path, seeds = args
    env = BlindTurnEnv()
    eps, meta = [], collections.defaultdict(list)
    for seed in seeds:
        k = int(np.random.default_rng([seed, 0]).integers(len(ALL)))
        ep = record_episode(env, ALL[k](), seed, P_REQ, P_DRIVE)
        info = ep.pop("info")
        eps.append(ep)
        for key, val in (("seed", seed), ("policy", k), ("density", DENSITIES.index(info["density"])),
                         ("cost", info["cost"]), ("delay", info["delay"]),
                         ("reason", REASONS.index(info["reason"]))):
            meta[key].append(val)
    save_shard(path, eps, meta)
    return path, meta, [e["action"][:-1, 1] for e in eps]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    out = sys.argv[2] if len(sys.argv) > 2 else "runs/data"
    os.makedirs(out, exist_ok=True)
    jobs = [(os.path.join(out, f"shard_{i // SHARD:03d}.npz"), list(range(SEED0 + i, SEED0 + min(i + SHARD, n))))
            for i in range(0, n, SHARD)]
    with mp.Pool(2) as pool:
        results = pool.map(run, jobs)

    policy, reason = [], []
    asks = collections.Counter()
    steps = 0
    for _, meta, reqs in results:
        policy += meta["policy"]
        reason += meta["reason"]
        for r in reqs:
            steps += len(r)
            asks.update(REQUESTS[int(x)] for x in r if x > 0)
    policy, reason = np.array(policy), np.array(reason)
    size = sum(os.path.getsize(p) for p, _, _ in results) / 1e6
    print(f"{len(policy)} episodes, {steps} steps, {size:.0f} MB in {out}")
    for k, P in enumerate(ALL):
        m = policy == k
        print(f"  {P.name:24s} {m.sum():5d} eps  " + "  ".join(
            f"{name} {np.mean(reason[m] == j):4.0%}" for j, name in enumerate(REASONS)))
    print("  requests: " + "  ".join(f"{t} {asks[t]}" for t in REQUESTS[1:]))


if __name__ == "__main__":
    main()
