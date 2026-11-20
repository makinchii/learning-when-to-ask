"""Evaluate policies on new episodes and save every episode's record.

Policy names: bold, cautious, rule, oracle (hand-written baselines), and planner:<mode> or
driver:<mode> (world-model planner or the informed hand-written driver does the driving), with
mode none | all | truck | voi | random:<p> | ppo:<path>.
"Commit" is the start of the last unbroken run of "go" actions (the driver never stops or creeps
again after it); "enter" is the first moment the ego is past the stop line.

Usage: python scripts/evaluate.py <out.json> <episodes> <cost|mixed> <seed0> <policy> [<policy> ...]
"""

import json
import multiprocessing as mp
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from lwta.env import BlindTurnEnv  # noqa: E402
from lwta.planner import Planner, PlannerAgent  # noqa: E402
from lwta.policies import HandRule, InformedDriver, NeverAskBold, NeverAskCautious, Oracle  # noqa: E402

HAND = {"bold": NeverAskBold, "cautious": NeverAskCautious, "rule": HandRule, "oracle": Oracle}


def make_agent(name: str, seed: int):
    if name in HAND:
        return HAND[name]()
    who, mode, *arg = name.split(":")
    planner = Planner()
    driver = InformedDriver() if who == "driver" else None
    if mode == "random":
        return PlannerAgent(planner, "random", p=float(arg[0]), driver=driver, seed=seed)
    if mode == "ppo":
        from lwta.ppo import load_request_fn
        return PlannerAgent(planner, "policy", request_fn=load_request_fn(arg[0]), driver=driver)
    return PlannerAgent(planner, mode, driver=driver)


def episode(env, agent, seed):
    env.reset(seed=seed)
    agent.reset(env)
    ret, done, commit, enter = 0.0, False, None, None
    while not done:
        a = agent.act(env)
        if int(a[0]) != 2:
            commit = None
        elif commit is None:
            commit = env.time
        _, r, term, trunc, info = env.step(a)
        ret += r
        done = term or trunc
        if enter is None and env.ego_in_conflict():
            enter = env.time
    return {"seed": seed, "return": ret, "reason": info["reason"], "time": info["time"],
            "commit": commit, "enter": enter,
            "requests": info["requests"], "bits": info["bits"], "density": info["density"],
            "cost": info["cost"], "delay": info["delay"], "by_target": info["by_target"],
            "request_times": [(t, tgt) for t, tgt, _ in info["request_times"]]}


def run(args):
    name, cost, seeds = args
    torch.set_num_threads(1)
    torch.manual_seed(seeds[0])         # sampled request policies are reproducible
    env = BlindTurnEnv({} if cost is None else {"cost": cost})
    agent = make_agent(name, seeds[0])
    levels = getattr(getattr(agent, "request_fn", None), "levels", None)
    if levels:                          # PPO's one-hot cost code uses the grid it was trained on
        env.config["cost_levels"] = levels
    return [dict(episode(env, agent, s), policy=name) for s in seeds]


def summarize(rs):
    reasons = [r["reason"] for r in rs]
    ok = [r["time"] for r in rs if r["reason"] == "arrive"]
    return {"return": np.mean([r["return"] for r in rs]), "success": reasons.count("arrive") / len(rs),
            "crash": reasons.count("crash") / len(rs), "timeout": reasons.count("timeout") / len(rs),
            "time": np.mean(ok) if ok else float("nan"), "requests": np.mean([r["requests"] for r in rs]),
            "bits": np.mean([r["bits"] for r in rs])}


def main():
    out, n, cost, seed0 = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    cost = None if cost == "mixed" else float(cost)
    names = sys.argv[5:]
    workers = 16
    jobs = [(name, cost, list(range(seed0 + k, seed0 + n, workers))) for name in names for k in range(workers)]
    with mp.Pool(workers) as pool:
        res = pool.map(run, jobs)
    records = [r for chunk in res for r in chunk]
    with open(out, "w") as f:
        json.dump(records, f)
    for name in names:
        s = summarize([r for r in records if r["policy"] == name])
        print(f"{name:28s} return {s['return']:6.2f}  success {s['success']:4.0%}  crash {s['crash']:4.0%}  "
              f"timeout {s['timeout']:4.0%}  time {s['time']:4.1f}s  requests {s['requests']:5.1f}  "
              f"bits {s['bits']:6.0f}", flush=True)


if __name__ == "__main__":
    main()
