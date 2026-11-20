"""Final evaluation sweep on test seeds (100,000+), which nothing was tuned on.

Policies whose actions don't depend on the cost run once at cost 0; their return at other costs
is recomputed exactly as driving return - cost * bits / 100. Cost-aware policies (the one-step
rule, PPO, and the planner, which reads the cost through the world model) run at every cost.
"Random at matched bits" asks a random target with the probability that matches PPO's request
rate at each cost, so it runs after PPO.

Usage: python scripts/sweep.py [episodes]
"""

import glob
import json
import subprocess
import sys

import numpy as np

COSTS = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]
SEED0 = 100_000
FIXED = ["bold", "cautious", "rule", "oracle", "driver:none", "driver:all", "driver:truck"]
PPO = sorted(glob.glob("runs/ppo/seed*.pt"))
AWARE = ["planner:none", "driver:voi"] + [f"driver:ppo:{p}" for p in PPO]


def evaluate(out, n, cost, names):
    subprocess.run([sys.executable, "scripts/evaluate.py", out, str(n), str(cost), str(SEED0), *names], check=True)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    evaluate("runs/eval/final_fixed.json", n, 0.0, FIXED)
    for c in COSTS:
        evaluate(f"runs/eval/final_c{c}.json", n, c, AWARE)
    for c in COSTS:
        rs = [r for r in json.load(open(f"runs/eval/final_c{c}.json")) if r["policy"].startswith("driver:ppo")]
        p = np.sum([r["requests"] for r in rs]) / np.sum([r["time"] * 5 for r in rs])
        print(f"cost {c}: PPO asks on {p:.1%} of steps", flush=True)
        evaluate(f"runs/eval/final_random_c{c}.json", n, c, [f"driver:random:{p:.4f}"])


if __name__ == "__main__":
    main()
