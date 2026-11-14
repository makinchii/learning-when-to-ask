"""Render one episode to a GIF.

Usage: python scripts/demo.py [policy] [seed] [density]
    policy: bold | cautious | rule | oracle (default rule)
"""

import os
import sys

import imageio

sys.path.insert(0, ".")
from lwta.env import BlindTurnEnv  # noqa: E402
from lwta.policies import HandRule, NeverAskBold, NeverAskCautious, Oracle, run_episode  # noqa: E402

POLICIES = {"bold": NeverAskBold, "cautious": NeverAskCautious, "rule": HandRule, "oracle": Oracle}

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "rule"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    density = sys.argv[3] if len(sys.argv) > 3 else "heavy"
    env = BlindTurnEnv({"density": density, "cost": 0.1})
    frames = []
    res = run_episode(env, POLICIES[name](), seed, frames)
    os.makedirs("out", exist_ok=True)
    path = f"out/demo_{name}_{seed}.gif"
    imageio.mimsave(path, frames, duration=0.2, loop=0)
    print(path, res)
