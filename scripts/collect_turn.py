"""World-model data on blind-turn scene A7 (docs/DECISIONS.md, Dec 5).

Each episode drives with one rule: the careful driver (``LineDriver``) never asking, asking everyone,
asking the truck then the first car in line, or asking at random; or the bold driver. In half the
careful episodes the car is made to go from the line at a random moment, so the data holds crossings
the careful driver would never try. Random requests and drive actions are mixed in as on Nov 19.

With ``cf`` as the fifth argument, a share of the steps at the line also get a go-now label: the
episode is copied, the copy goes for 8 s, and what happens (crash, arrive, neither) and when is saved.

Usage: python scripts/collect_turn.py <episodes> <out_dir> [seed0] [workers] [cf]
"""

import copy

import collections
import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from lwta.data import REASONS, record_episode, save_shard  # noqa: E402
from lwta.policies import GO, LineDriver  # noqa: E402
from lwta.turn import CONNECTED, TurnEnv, road  # noqa: E402
from lwta.turn_policies import Asker, make  # noqa: E402

P_REQ, P_DRIVE, P_FORCE = 0.15, 0.05, 0.02      # P_FORCE: chance per waiting step that a forced go starts
P_CF, HORIZON = 0.2, 40                         # share of at-the-line steps labelled; steps the copy goes for
EVENT = {"crash": 1, "arrive": 2, "timeout": 3}   # world_model.EVENTS
RULES = ("never", "everyone", "truck_then_lane", "random", "bold")
WEIGHTS = (0.2, 0.3, 0.2, 0.2, 0.1)
SHARD = 250
DENSITIES = ("light", "medium", "heavy")


def scene_config() -> dict:
    plan = json.load(open("runs/turn/night_plan.json"))
    return {**CONNECTED, **plan["scenes"]["A7"], **road(), "cost_levels": plan["levels"]["A7"]}


def fork_go(env) -> tuple[int, int]:
    """Copy the episode and go: (event, step it happened at), or (0, 0) if nothing ends within the horizon."""
    sim = copy.deepcopy(env)
    for k in range(HORIZON):
        _, _, term, trunc, info = sim.step((GO, 0))
        if term or trunc:
            return EVENT[info["reason"]], k
    return 0, 0


class Mixed:
    """One rule, plus (if ``forced``) a go from the line that starts at a random waiting step and never stops."""

    def __init__(self, name: str, forced: bool, seed: int, label: bool = False):
        self.rule, self.forced, self.seed, self.label = make(name, 0.1, LineDriver), forced, seed, label

    def reset(self, env):
        self.rule.reset(env, self.seed) if isinstance(self.rule, Asker) else self.rule.reset(env)
        self.rng, self.go = np.random.default_rng([self.seed, 2]), False
        self.cf_rng, self.cf = np.random.default_rng([self.seed, 4]), []       # one (event, step) per row; -1 = no label

    def act(self, env):
        d = getattr(self.rule, "driver", self.rule)
        at_line = not d.committed and not self.go and env.ego_progress() > -8.0     # before act: a go sets committed
        self.cf.append(fork_go(env) if self.label and at_line and self.cf_rng.uniform() < P_CF else (-1, 0))
        drive, req = self.rule.act(env)
        if self.forced and not self.go and drive != GO and self.rng.uniform() < P_FORCE:
            self.go = True
        return (GO if self.go else drive), req


def run(args):
    path, seeds, label = args
    env = TurnEnv(scene_config())
    eps, meta = [], collections.defaultdict(list)
    for seed in seeds:
        rng = np.random.default_rng([seed, 0])
        k = int(rng.choice(len(RULES), p=WEIGHTS))
        forced = bool(RULES[k] != "bold" and rng.uniform() < 0.5)
        policy = Mixed(RULES[k], forced, seed, label)
        ep = record_episode(env, policy, seed, P_REQ, P_DRIVE)
        if label:
            ep["cf"] = np.array(policy.cf + [(-1, 0)], np.int8)     # the last row has no action
        info = ep.pop("info")
        eps.append(ep)
        for key, val in (("seed", seed), ("policy", k), ("forced", forced), ("density", DENSITIES.index(info["density"])),
                         ("cost", info["cost"]), ("delay", info["delay"]), ("reason", REASONS.index(info["reason"]))):
            meta[key].append(val)
    save_shard(path, eps, meta)
    return path, dict(meta), np.concatenate([e["cf"][:, 0] for e in eps]) if label else np.zeros(0, np.int8)


def main():
    n, out = int(sys.argv[1]), sys.argv[2]
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 40_000_000
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    label = len(sys.argv) > 5 and sys.argv[5] == "cf"
    os.makedirs(out, exist_ok=True)
    jobs = [(os.path.join(out, f"shard_{i // SHARD:03d}.npz"), list(range(seed0 + i, seed0 + min(i + SHARD, n))), label)
            for i in range(0, n, SHARD)]
    with mp.Pool(workers) as pool:
        results = pool.map(run, jobs, chunksize=1)
    policy = np.concatenate([m["policy"] for _, m, _ in results])
    forced = np.concatenate([m["forced"] for _, m, _ in results])
    reason = np.concatenate([m["reason"] for _, m, _ in results])
    print(f"{len(policy)} episodes in {out}, {sum(os.path.getsize(p) for p, _, _ in results) / 1e6:.0f} MB")
    cf = np.concatenate([c for _, _, c in results])
    if label:
        print(f"  go-now labels: {(cf >= 0).sum()}  crash {np.mean(cf[cf >= 0] == 1):.0%}  arrive {np.mean(cf[cf >= 0] == 2):.0%}")
    for k, name in enumerate(RULES):
        for f in (False, True):
            m = (policy == k) & (forced == f)
            if m.any():
                print(f"  {name:16s} {'forced go' if f else '         '} {m.sum():5d} eps  " + "  ".join(
                    f"{r} {np.mean(reason[m] == j):4.0%}" for j, r in enumerate(REASONS)))


if __name__ == "__main__":
    main()
