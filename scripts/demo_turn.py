"""Record one blind-turn A7 episode several ways with the risk-line driver, for the talk. Not a result.

  python scripts/demo_turn.py <seed> [modes, comma-separated] [learner run] [gif]
      -> docs/talk/episodes.js, the steps the page replays; with "gif" also out/demo_turn/<seed>_<mode>.gif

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
GIF = "gif" in sys.argv         # also write the clips as GIFs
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


def state(env, driver, ids) -> dict:
    """One step as plain numbers for the page (docs/talk): every car, the area the ego cannot see, the
    questions just sent, the answers held, the driver's reading."""
    seen = {id(v) for v in env.visible_vehicles}
    pose = lambda v: [round(float(v.position[0]), 2), round(float(v.position[1]), 2), round(float(v.heading), 3)]  # noqa: E731
    cars = [[ids.setdefault(id(v), len(ids)), *pose(v), v.LENGTH, v.WIDTH, v.role, int(id(v) in seen),
             int(bool(getattr(v, "yields", False)))] for v in env.road.vehicles if v is not env.ego]
    spot = {"truck": env.truck, "lane": env.hidden, "car": env.hidden}
    asks = []
    for target, valid in env.last_requests:     # where the question went, as lwta/render.py draws it
        car = spot.get(target)
        at = (-30.0, 6.0) if target == "west" else (30.0, -6.0) if target == "east" else \
            car.position if car is not None else (-6.0, -50.0)
        asks.append([target, round(float(at[0]), 1), round(float(at[1]), 1), int(valid)])
    said = {k: None if m is None else [int(m["present"] > 0.5), int(m["age"])] for k, m in env.messages.items()}
    fog = "".join("1" if u else "0" for u in (env.last_obs["grid"][3].ravel() > 0.5))
    return {"t": round(float(env.time), 1), "ego": pose(env.ego), "cars": cars, "asks": asks, "said": said,
            "fog": f"{int(fog, 2):x}", "risk": None if driver.committed else round(go_risk(driver, worst=True), 3),
            "q": int(env.log["requests"]), "cost": round(PRICE * env.log["bits"] / 100, 4)}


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
    frames, steps, ids, done, ret = [], [], {}, False, 0.0
    while not done:
        frame = env.render() if GIF else None
        a = rule.act(env)
        steps.append(state(env, rule.driver, ids))              # the reading the driver just acted on
        if GIF:
            frames.append(annotate(frame, mode, rule.driver, env))
        _, r, term, trunc, info = env.step(a)
        ret, done = ret + r, term or trunc
    steps.append(state(env, rule.driver, ids))
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/{seed}_{mode}.gif"
    if GIF:
        frames += [annotate(env.render(), mode, rule.driver, env)] * 10     # hold the ending for 2 s
        imageio.mimsave(path, frames, duration=0.2, loop=0)
    row = {"mode": mode, "seed": seed, "return": ret, "reason": info["reason"], "time": info["time"],
           "requests": info["requests"], "bits": info["bits"], "by_target": info["by_target"]}
    print(json.dumps(row), flush=True)
    return {**row, "label": LABEL[mode], "steps": steps}


if __name__ == "__main__":
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    args = [a for a in sys.argv[2:] if a != "gif"]
    modes = args[0].split(",") if args else ["never", "everyone", "cheat"]
    run = args[1] if len(args) > 1 else rl.nt.run_name(rl.SCENE, rl.SETUP, 0)
    rows = [record(m, seed, run) for m in modes]
    c = TurnEnv().config
    meta = {"seed": seed, "price": PRICE, "line": RiskLineDriver.LINE, "grid": [c["grid_x"], c["grid_y"], c["cell"]]}
    os.makedirs("docs/talk", exist_ok=True)
    with open("docs/talk/episodes.js", "w") as f:    # a script, so the page opens straight from disk
        print(f"window.EPISODES = {json.dumps(rows, separators=(',', ':'))};", file=f)
        print(f"window.DEMO = {json.dumps(meta)};", file=f)
