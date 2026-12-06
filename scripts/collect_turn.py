"""World-model data on blind-turn scene A7 (docs/DECISIONS.md, Dec 5).

Each episode drives with one rule: the careful driver (``LineDriver``) never asking, asking everyone,
asking the truck then the first car in line, or asking at random; or the bold driver. In half the
careful episodes the car is made to go from the line at a random moment, so the data holds crossings
the careful driver would never try. Random requests and drive actions are mixed in as on Nov 19.

Usage: python scripts/collect_turn.py <episodes> <out_dir> [seed0] [workers]
"""

import collections
import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from lwta.data import REASONS, record_episode, save_shard  # noqa: E402
from lwta.policies import GO, LineDriver  # noqa: E402
from lwta.turn import CONNECTED, TurnEnv  # noqa: E402
from lwta.turn_policies import Asker, make  # noqa: E402

P_REQ, P_DRIVE, P_FORCE = 0.15, 0.05, 0.02      # P_FORCE: chance per waiting step that a forced go starts
RULES = ("never", "everyone", "truck_then_lane", "random", "bold")
WEIGHTS = (0.2, 0.3, 0.2, 0.2, 0.1)
SHARD = 250
DENSITIES = ("light", "medium", "heavy")


def scene_config() -> dict:
    plan = json.load(open("runs/turn/night_plan.json"))
    return {**CONNECTED, **plan["scenes"]["A7"], "cost_levels": plan["levels"]["A7"]}


class Mixed:
    """One rule, plus (if ``forced``) a go from the line that starts at a random waiting step and never stops."""

    def __init__(self, name: str, forced: bool, seed: int):
        self.rule, self.forced, self.seed = make(name, 0.1, LineDriver), forced, seed

    def reset(self, env):
        self.rule.reset(env, self.seed) if isinstance(self.rule, Asker) else self.rule.reset(env)
        self.rng, self.go = np.random.default_rng([self.seed, 2]), False

    def act(self, env):
        drive, req = self.rule.act(env)
        if self.forced and not self.go and drive != GO and self.rng.uniform() < P_FORCE:
            self.go = True
        return (GO if self.go else drive), req


def run(args):
    path, seeds = args
    env = TurnEnv(scene_config())
    eps, meta = [], collections.defaultdict(list)
    for seed in seeds:
        rng = np.random.default_rng([seed, 0])
        k = int(rng.choice(len(RULES), p=WEIGHTS))
        forced = bool(RULES[k] != "bold" and rng.uniform() < 0.5)
        ep = record_episode(env, Mixed(RULES[k], forced, seed), seed, P_REQ, P_DRIVE)
        info = ep.pop("info")
        eps.append(ep)
        for key, val in (("seed", seed), ("policy", k), ("forced", forced), ("density", DENSITIES.index(info["density"])),
                         ("cost", info["cost"]), ("delay", info["delay"]), ("reason", REASONS.index(info["reason"]))):
            meta[key].append(val)
    save_shard(path, eps, meta)
    return path, dict(meta)


def main():
    n, out = int(sys.argv[1]), sys.argv[2]
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 40_000_000
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    os.makedirs(out, exist_ok=True)
    jobs = [(os.path.join(out, f"shard_{i // SHARD:03d}.npz"), list(range(seed0 + i, seed0 + min(i + SHARD, n))))
            for i in range(0, n, SHARD)]
    with mp.Pool(workers) as pool:
        results = pool.map(run, jobs, chunksize=1)
    policy = np.concatenate([m["policy"] for _, m in results])
    forced = np.concatenate([m["forced"] for _, m in results])
    reason = np.concatenate([m["reason"] for _, m in results])
    print(f"{len(policy)} episodes in {out}, {sum(os.path.getsize(p) for p, _ in results) / 1e6:.0f} MB")
    for k, name in enumerate(RULES):
        for f in (False, True):
            m = (policy == k) & (forced == f)
            if m.any():
                print(f"  {name:16s} {'forced go' if f else '         '} {m.sum():5d} eps  " + "  ".join(
                    f"{r} {np.mean(reason[m] == j):4.0%}" for j, r in enumerate(REASONS)))


if __name__ == "__main__":
    main()
