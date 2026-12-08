"""Replay the request policy's crash episodes on road A8 (tuning seeds, already used): what did the truck say,
and where was the car that hit the ego when it said it and when the driver went?

  LWTA_ROAD=A8b LWTA_WM=runs/wm_a8/wm_*.pt LWTA_LINE=0.04 python scripts/look_a8b_crashes.py
"""
import collections
import json
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import risk_learner as rl  # noqa: E402
from lwta.env import to_stop_line  # noqa: E402
from lwta.planner import Planner, PlannerAgent, RiskLineDriver  # noqa: E402
from lwta.ppo import load_request_fn  # noqa: E402
from lwta.turn import CONNECTED, TurnEnv  # noqa: E402

rows = [r for r in json.load(open("runs/turn/night_B_A8bR_T2.json"))["learner"] if r["price"] > 0 and r["reason"] == "crash"]
one = {}
for r in rows:                      # one crash per episode: the first run and price that crashed on it
    one.setdefault(r["seed"], r)
planner, fns = Planner(RiskLineDriver.WM), {}
out = []
for seed, r in sorted(one.items()):
    fn = fns.setdefault(r["rule"], load_request_fn(f"runs/ppo/{r['rule']}.pt"))
    scene = dict(rl.PLAN["scenes"][rl.SCENE])
    config = {**CONNECTED, **scene, "cost_levels": list(fn.levels), "cost": r["price"]}
    config.pop("risk_driver")
    env = TurnEnv(config)
    torch.manual_seed(seed)
    agent = PlannerAgent(planner, "policy", request_fn=fn, driver=RiskLineDriver())
    env.reset(seed=seed)
    agent.reset(env)
    done, said, went, asked = False, [], None, []
    while not done:
        was = agent.driver.committed
        act = agent.act(env)
        if act[1]:
            asked.append((round(env.time, 1), act[1]))
        if agent.driver.committed and not was and went is None:
            cars = env.oncoming()
            m = env.messages["truck"]
            went = {"t": round(env.time, 1), "risk": None if agent.driver.risk is None else round(float(agent.driver.risk), 3),
                    "prog": round(env.ego_progress(), 1),
                    "truck_msg": None if m is None else {"present": m["present"], "dist_m": round(m["dist"] * 60, 1), "age_s": m["age"] / 5},
                    "nearest": [(round(to_stop_line(c), 1), round(c.speed, 1)) for c in cars[:2]]}
        _, _, term, trunc, info = env.step(act)
        done = term or trunc
        m = env.messages["truck"]
        if m is not None and m["age"] == 0:
            cars = env.oncoming()
            rects = env._rects(exclude=(env.truck,))
            said.append({"t": round(env.time, 1), "present": m["present"], "dist_m": round(m["dist"] * 60, 1),
                         "true": [(round(to_stop_line(c), 1), round(c.speed, 1),
                                   round(float(np.linalg.norm(c.position - env.truck.position)), 1),
                                   bool(env.can_see(env.truck, c, rects))) for c in cars[:2]]})
    hit = min((v for v in env.road.vehicles if v is not env.ego), key=lambda v: np.linalg.norm(v.position - env.ego.position))
    out.append({"seed": seed, "run": r["rule"][-2:], "reason": info["reason"], "density": info["density"], "asked": asked,
                "truck_said": said, "went": went, "end_t": round(env.time, 1), "hit_role": getattr(hit, "role", None),
                "delay_s": env.delay / 5})
    print(json.dumps(out[-1]))
json.dump(out, open("runs/turn/a8b_crash_replay.json", "w"), indent=1)
print(collections.Counter(o["reason"] for o in out))
