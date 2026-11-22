"""Render one episode of the city-corner prototype to a GIF.

Usage: python scripts/demo_corner.py [rule] [seed] [density]
    rule: bold | cautious | oracle | cheat | both_timed | everyone_stale | ... (default cheat)
"""

import os
import sys

import imageio

sys.path.insert(0, ".")
from lwta.corner import CornerEnv  # noqa: E402
from lwta.corner_policies import Asker, make  # noqa: E402
from lwta.corner_render import CornerRenderer  # noqa: E402

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "cheat"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    config = {"cost": 0.0, **({"density": sys.argv[3]} if len(sys.argv) > 3 else {})}
    env = CornerEnv(config)
    rule = make(name)
    env.reset(seed=seed)
    rule.reset(env, seed) if isinstance(rule, Asker) else rule.reset(env)
    renderer = CornerRenderer(env)
    frames, done = [renderer.draw()], False
    while not done:
        _, _, term, trunc, info = env.step(rule.act(env))
        frames.append(renderer.draw())
        done = term or trunc
    os.makedirs("out", exist_ok=True)
    path = f"out/corner_{name}_{seed}.gif"
    imageio.mimsave(path, frames, duration=0.2, loop=0)
    print(path, info["reason"], f"{info['time']:.1f} s", "requests", info["requests"], "replies", info["replies"])
