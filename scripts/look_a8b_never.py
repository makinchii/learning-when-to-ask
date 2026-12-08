"""Road A8, the 4% driver never asking: when does it go, and what can it see from the line? Tuning seeds, used.

  LWTA_ROAD=A8b LWTA_WM=runs/wm_a8/wm_*.pt LWTA_LINE=0.04 python scripts/look_a8b_never.py
"""
import collections
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import risk_learner as rl  # noqa: E402
from lwta.env import to_stop_line  # noqa: E402
from lwta.planner import Planner, PlannerAgent, RiskLineDriver  # noqa: E402
from lwta.turn import CONNECTED, TurnEnv  # noqa: E402

scene = dict(rl.PLAN["scenes"][rl.SCENE])
scene.pop("risk_driver")
env = TurnEnv({**CONNECTED, **scene, "cost": 0.0})
planner = Planner(RiskLineDriver.WM)
reasons, go, seen_d, hid_d = collections.Counter(), [], [], []
for seed in range(7_921_000, 7_921_200):
    torch.manual_seed(seed)
    agent = PlannerAgent(planner, "policy", request_fn=lambda feat, env: 0, driver=RiskLineDriver())
    env.reset(seed=seed)
    agent.reset(env)
    done, went = False, None
    while not done:
        was = agent.driver.committed
        act = agent.act(env)
        at_line = -2.0 <= env.ego_progress() <= 1.0
        cars = env.oncoming()
        if at_line and not was:                     # waiting at the line: which oncoming cars can the ego see itself?
            for c in cars:
                (seen_d if env.can_see(env.ego, c) else hid_d).append(to_stop_line(c))
        if agent.driver.committed and not was and went is None:
            near = cars[0] if cars else None
            went = (env.time, None if near is None else to_stop_line(near), None if near is None else bool(env.can_see(env.ego, near)),
                    len(cars), env.ego_progress(), None if near is None else (near.speed, bool(near.yields), env.time))
        _, _, term, trunc, info = env.step(act)
        done = term or trunc
    reasons[info["reason"]] += 1
    if went:
        go.append((*went, info["reason"], env.time))
print(dict(reasons))
t = np.array([g[0] for g in go])
print(f"went in {len(go)} episodes; time of going: median {np.median(t):.1f} s, 10th to 90th {np.percentile(t, 10):.1f} to {np.percentile(t, 90):.1f} s")
none = sum(g[3] == 0 for g in go)
d = np.array([g[1] for g in go if g[1] is not None])
vis = sum(bool(g[2]) for g in go if g[1] is not None)
print(f"at the go: no oncoming car on the road at all in {none}; else nearest car {np.percentile(d, 10):.0f} to {np.percentile(d, 90):.0f} m from its stop line "
      f"(median {np.median(d):.0f}), and the ego could see it in {vis} of {len(d)}")
seen_d, hid_d = np.array(seen_d), np.array(hid_d)
for lo, hi in ((-14, 0), (0, 15), (15, 30), (30, 45), (45, 60), (60, 90), (90, 400)):
    a, b = ((seen_d >= lo) & (seen_d < hi)).sum(), ((hid_d >= lo) & (hid_d < hi)).sum()
    if a + b:
        print(f"  waiting at the line, cars {lo} to {hi} m from their stop line: the ego sees {a / (a + b):.0%} ({a + b} car-steps)")
sp = np.array([g[5][0] for g in go]); yl = [g[5][1] for g in go]
print(f"nearest car at the go: yielding driver in {sum(yl)} of {len(yl)}; its speed median {np.median(sp):.1f} m/s, under 5 m/s in {(sp < 5).sum()}")
print("by outcome:", collections.Counter((g[6], g[5][1]) for g in go))
