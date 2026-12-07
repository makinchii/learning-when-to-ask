"""Record one blind-turn A7 episode several ways with the risk-line driver, for the talk. Not a result.

  python scripts/demo_turn.py <seed> [modes, comma-separated] [learner run]   -> out/demo_turn/<seed>_<mode>.gif

  never     no questions
  everyone  every neighbour, kept fresh while the driver waits
  cheat     one well-timed question: found on an undrawn copy of the episode first, then replayed here
  learner   the learned request policy (default run night_A7R_T2_s0)
Every frame also shows the driver's own reading: the crash risk its world model gives for going now.
The price is the middle one tested (4 units); the driver and the hand-written rules do not look at it.
"""

import json
import os
import sys

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import risk_learner as rl  # noqa: E402
from lwta.planner import Planner, PlannerAgent, RiskLineDriver, go_risk  # noqa: E402
from lwta.ppo import load_request_fn  # noqa: E402
from lwta.turn import CONNECTED, TurnEnv  # noqa: E402
from lwta.turn_policies import Asker, make, run_episode  # noqa: E402

OUT = "out/demo_turn"
PRICE = 4 * rl.UNIT
SCENE = {k: v for k, v in rl.PLAN["scenes"][rl.SCENE].items() if k != "risk_driver"}
LABEL = {"never": "No questions", "everyone": "Asks everyone", "cheat": "One well-timed question",
         "learner": "Learned request policy"}
RED, GREEN, INK = (176, 58, 46), (29, 132, 98), (31, 39, 51)
BIG, MID = ImageFont.load_default(size=28), ImageFont.load_default(size=22)


def annotate(frame, mode, driver, env):
    """The mode's name, what the questions have cost, and the driver's reading, bottom left of the road view."""
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    d.text((20, 572), LABEL[mode], fill=INK, font=BIG)
    d.text((20, 612), f"Questions: {env.log['requests']}, cost so far {PRICE * env.log['bits'] / 100:.2f} points", fill=INK,
           font=MID)
    if driver.committed:
        d.text((20, 646), "Driver: going", fill=GREEN, font=MID)
    else:
        risk = go_risk(driver, worst=True)
        d.text((20, 646), f"Driver's model: crash risk if it goes now {risk:.0%}", fill=GREEN if risk < driver.LINE else RED,
               font=MID)
        d.rectangle((20, 684, 320, 698), outline=INK)                              # a bar, the 10% line marked
        d.rectangle((20, 684, 20 + int(300 * min(risk, 1.0)), 698), fill=GREEN if risk < driver.LINE else RED)
        d.line((20 + 300 * driver.LINE, 678, 20 + 300 * driver.LINE, 704), fill=INK, width=2)
        d.text((330, 680), f"goes under {driver.LINE:.0%}", fill=INK, font=MID)
    return np.asarray(img)


def record(mode, seed, run):
    cfg = {**CONNECTED, **SCENE, "cost": PRICE}
    if mode == "learner":
        fn = load_request_fn(f"runs/ppo/{run}.pt")
        cfg["cost_levels"] = list(fn.levels)
        torch.manual_seed(seed)
        rule = PlannerAgent(Planner(RiskLineDriver.WM), "policy", request_fn=fn, driver=RiskLineDriver())
    elif mode == "cheat":       # the cheating rule copies the episode, which a drawn one cannot be
        asked = run_episode(TurnEnv(cfg), make("cheat", driver=RiskLineDriver), seed)["asked"]
        rule = Asker(mode, when="script", script=dict(asked), driver=RiskLineDriver)
    else:
        rule = make(mode, driver=RiskLineDriver)
    env = TurnEnv(cfg, render_mode="rgb_array")
    env.reset(seed=seed)
    rule.reset(env, seed) if isinstance(rule, Asker) else rule.reset(env)
    frames, done, ret = [], False, 0.0
    while not done:
        frame = env.render()
        a = rule.act(env)
        frames.append(annotate(frame, mode, rule.driver, env))       # the reading the driver just acted on
        _, r, term, trunc, info = env.step(a)
        ret, done = ret + r, term or trunc
    frames += [annotate(env.render(), mode, rule.driver, env)] * 10  # hold the ending for 2 s
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/{seed}_{mode}.gif"
    imageio.mimsave(path, frames, duration=0.2, loop=0)
    row = {"mode": mode, "seed": seed, "return": ret, "reason": info["reason"], "time": info["time"],
           "requests": info["requests"], "bits": info["bits"], "by_target": info["by_target"], "file": path}
    print(json.dumps(row), flush=True)
    return row


if __name__ == "__main__":
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    modes = sys.argv[2].split(",") if len(sys.argv) > 2 else ["never", "everyone", "cheat"]
    run = sys.argv[3] if len(sys.argv) > 3 else rl.nt.run_name(rl.SCENE, rl.SETUP, 0)
    rows = [record(m, seed, run) for m in modes]
    json.dump(rows, open(f"{OUT}/{seed}_{'_'.join(modes)}.json", "w"))
