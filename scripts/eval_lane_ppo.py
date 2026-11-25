"""Evaluate trained request policies on the busy turn lane against never asking (the same driver
with no questions), random asking at the learner's own rate, the simple asking rules and the
rule that knows who to ask. Same episodes for everything, paired differences. With several runs,
the learner's score on an episode is the mean over the runs.

Usage: python scripts/eval_lane_ppo.py <run_name[,run_name...]> [episodes] [seed0] [hw]
Default seeds 7,000,000+ are for tuning. The one real test on the fast lane used seed0 = 470000.
hw: on the HighwayEnv lane (slow); the one real test there uses seed0 = 490000.
"""

import json
import multiprocessing as mp
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from lwta.lane import BUSY_CONFIG, SLOTS, LaneEnv  # noqa: E402
from lwta.lane_hw import HwLaneEnv  # noqa: E402
from lwta.lane_policies import run_rule  # noqa: E402
from lwta.lane_ppo import BACK, COSTS, NEVER, Agent, RequestNet, call_of, load_wm  # noqa: E402

WORKERS = 16
Q = NEVER.split("_")[0] + "_"
RULES = (NEVER, Q + "roomiest", Q + "next", Q + "everyone", Q + "cheat")
HW = sys.argv[4:] == ["hw"]


def run(args):
    kind, name, cost, seeds, p = args
    torch.set_num_threads(1)
    env = (HwLaneEnv if HW else LaneEnv)({"cost": cost, **BUSY_CONFIG})
    out = []
    if kind == "rule":
        for s in seeds:
            e = run_rule(env, name, s)
            out.append({"seed": s, "return": e["return"], "requests": e["requests"]})
        return out
    count = [0]
    if kind == "ppo":
        net = RequestNet()
        net.load_state_dict(torch.load(f"runs/lane_ppo/{name}.pt"))

        def choose(agent, env, obs):
            count[0] += 1
            x, mask = agent.features(env, obs)
            logits, _ = net(torch.from_numpy(x), torch.from_numpy(mask))
            return int(torch.distributions.Categorical(logits=logits).sample())
    else:                                            # random: any car in reach, at the learner's rate in each phase
        def choose(agent, env, obs):
            count[0] += 1
            ok = np.flatnonzero(agent.askable(env, obs))
            return int(rng.choice(ok)) + 1 if len(ok) and rng.uniform() < p[0 if agent.driver.sampling else 1] else 0

    agent = Agent(load_wm() if kind == "ppo" else None, choose, call_of(name))
    for s in seeds:
        torch.manual_seed(s)
        rng = np.random.default_rng(s)
        count[0] = 0
        env.reset(seed=s)
        agent.reset(env, s)
        ret, done, early, early_steps = 0.0, False, 0, 0
        while not done:
            sampling = agent.driver.sampling
            act = agent.act(env)
            early += int(sampling and 0 < act[1] < BACK)
            early_steps += int(sampling)
            _, r, term, trunc, info = env.step(act)
            ret += r
            done = term or trunc
        out.append({"seed": s, "return": ret, "requests": info["requests"], "decisions": count[0], "early": early, "early_steps": early_steps,
                    "by_slot": info["by_slot"], "reason": info["reason"], "entered": info["entered"]})
    return out


def batch(pool, kind, name, cost, seeds, p=(0.0, 0.0)):
    jobs = [(kind, name, cost, seeds[w::WORKERS], p) for w in range(WORKERS)]
    return sorted([r for chunk in pool.map(run, jobs, chunksize=1) for r in chunk], key=lambda r: r["seed"])


def main():
    names = sys.argv[1].split(",")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 7_000_000
    seeds = list(range(seed0, seed0 + n))
    results = {}
    with mp.Pool(WORKERS) as pool:
        for cost in COSTS:
            runs = [batch(pool, "ppo", name, cost, seeds) for name in names]
            flat = [r for rs in runs for r in rs]
            tot = {k: sum(r[k] for r in flat) for k in ("requests", "decisions", "early", "early_steps")}
            p = (tot["early"] / max(tot["early_steps"], 1),
                 (tot["requests"] - tot["early"]) / max(tot["decisions"] - tot["early_steps"], 1))
            rows = {"random": batch(pool, "random", names[0], cost, seeds, p)}
            rows.update({k: batch(pool, "rule", k, cost, seeds) for k in RULES})
            results[cost] = {"ppo": runs, **rows}
            ppo = np.mean([[r["return"] for r in rs] for rs in runs], axis=0)
            q = np.mean([r["requests"] for r in flat])
            print(f"cost {cost}: learner {ppo.mean():.2f}, {q:.1f} questions ({np.mean([r['early'] for r in flat]):.1f} early), "
                  f"joined the back {np.mean([r['entered'] == 'early' for r in flat]):.0%}, made the turn "
                  f"{np.mean([r['reason'] == 'arrive' for r in flat]):.0%}, crash {np.mean([r['reason'] == 'crash' for r in flat]):.1%}")
            for k, v in rows.items():
                d = ppo - np.array([r["return"] for r in v])
                print(f"   learner minus {k:20s} {d.mean():+.2f} +- {1.96 * d.std() / np.sqrt(n):.2f}   "
                      f"({np.mean([r['requests'] for r in v]):.1f} q)")
            slots = np.sum([r["by_slot"] for r in flat], axis=0)
            print("   asks by position:", (slots / max(slots.sum(), 1)).round(2).tolist(), flush=True)
    json.dump({str(c): v for c, v in results.items()}, open(f"runs/lane_ppo/{names[0]}_eval_{seed0}{'_hw' if HW else ''}.json", "w"))


if __name__ == "__main__":
    main()
