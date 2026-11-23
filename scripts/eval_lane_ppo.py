"""Evaluate a trained request policy on the turn lane against never asking, random asking at
its own rate, and asking everyone. Same episodes for every rule, paired differences.

Usage: python scripts/eval_lane_ppo.py <run_name> [episodes] [seed0]
Default seeds 7,000,000+ are for tuning. The one real test uses seed0 = 450000.
"""

import json
import multiprocessing as mp
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from lwta.lane import LaneEnv  # noqa: E402
from lwta.lane_policies import run_rule  # noqa: E402
from lwta.lane_ppo import COSTS, Agent, RequestNet, load_wm  # noqa: E402

WORKERS = 16


def run(args):
    kind, name, cost, seeds, p = args
    torch.set_num_threads(1)
    env = LaneEnv({"cost": cost})
    out = []
    if kind == "ppo":
        net = RequestNet()
        net.load_state_dict(torch.load(f"runs/lane_ppo/{name}.pt"))
        count = [0]

        def choose(agent, env, obs):
            count[0] += 1
            x, mask = agent.features(env, obs)
            logits, _ = net(torch.from_numpy(x), torch.from_numpy(mask))
            return int(torch.distributions.Categorical(logits=logits).sample())

        agent = Agent(load_wm(), choose)
    for s in seeds:
        if kind == "ppo":
            torch.manual_seed(s)
            count[0] = 0
            env.reset(seed=s)
            agent.reset(env, s)
            ret, done = 0.0, False
            while not done:
                _, r, term, trunc, info = env.step(agent.act(env))
                ret += r
                done = term or trunc
            out.append({"seed": s, "return": ret, "requests": info["requests"], "decisions": count[0],
                        "by_slot": info["by_slot"], "reason": info["reason"]})
        else:
            e = run_rule(env, name, s, p)
            out.append({"seed": s, "return": e["return"], "requests": e["requests"], "reason": e["reason"]})
    return kind if kind == "ppo" else name, cost, out


def batch(pool, kind, name, cost, seeds, p=0.0):
    jobs = [(kind, name, cost, seeds[w::WORKERS], p) for w in range(WORKERS)]
    return sorted([r for _, _, chunk in pool.map(run, jobs, chunksize=1) for r in chunk], key=lambda r: r["seed"])


def main():
    name = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 7_000_000
    seeds = list(range(seed0, seed0 + n))
    results = {}
    with mp.Pool(WORKERS) as pool:
        for cost in COSTS:
            ppo = batch(pool, "ppo", name, cost, seeds)
            p = sum(r["requests"] for r in ppo) / max(sum(r["decisions"] for r in ppo), 1)
            rows = {"ppo": ppo, "none": batch(pool, "rule", "window_hint", cost, seeds),
                    "random": batch(pool, "rule", "random", cost, seeds, p),
                    "everyone": batch(pool, "rule", "everyone", cost, seeds)}
            results[cost] = rows
            ret = {k: np.array([r["return"] for r in v]) for k, v in rows.items()}
            print(f"cost {cost}: " + "  ".join(f"{k} {ret[k].mean():.2f} ({np.mean([r['requests'] for r in rows[k]]):.1f} q)"
                                               for k in rows))
            for k in ("none", "random", "everyone"):
                d = ret["ppo"] - ret[k]
                print(f"   ppo minus {k:9s} {d.mean():+.2f} +- {1.96 * d.std() / np.sqrt(n):.2f}")
            slots = np.sum([r["by_slot"] for r in ppo], axis=0)
            print("   asks by slot:", (slots / max(slots.sum(), 1)).round(2).tolist(), flush=True)
    json.dump({str(c): v for c, v in results.items()}, open(f"runs/lane_ppo/{name}_eval_{seed0}.json", "w"))


if __name__ == "__main__":
    main()
