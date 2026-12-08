"""What hides a car from the parked truck on road A8? No policy: the cars on the road at the start of 200 episodes.

  LWTA_ROAD=A8b python scripts/look_a8b_truck_view.py
"""
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import risk_learner as rl  # noqa: E402
from lwta.env import to_stop_line  # noqa: E402
from lwta.turn import CONNECTED, TurnEnv  # noqa: E402

scene = dict(rl.PLAN["scenes"][rl.SCENE])
scene.pop("risk_driver")
env = TurnEnv({**CONNECTED, **scene})
far_seen, near_hidden = [], []
for seed in range(7_921_000, 7_921_200):
    env.reset(seed=seed)
    cars = env.oncoming()
    if not cars:
        continue
    car = cars[0]
    with_van = env._rects(exclude=(env.truck,))
    no_van = env._rects(exclude=(env.truck, env.van))
    for c in env.oncoming():
        d_truck = float(np.linalg.norm(c.position - env.truck.position))
        if d_truck > 60:
            continue
        a, b = env.can_see(env.truck, c, with_van), env.can_see(env.truck, c, no_van)
        (far_seen if a else near_hidden).append((round(d_truck, 1), round(to_stop_line(c), 1), b))
hid = np.array([h[0] for h in near_hidden]); seen = np.array([s[0] for s in far_seen])
print("cars within 60 m of the truck at the start of 200 episodes:", len(hid) + len(seen))
print(f"  seen: {len(seen)}, distance from the truck {seen.min():.0f} to {seen.max():.0f} m")
print(f"  hidden: {len(hid)}, distance from the truck {hid.min():.0f} to {hid.max():.0f} m")
print("  hidden ones the truck would see with the van taken away:", sum(h[2] for h in near_hidden), "of", len(hid))
print("truck length, van length, gap:", env.truck.LENGTH, env.van.LENGTH,
      round(float(np.linalg.norm(env.truck.position - env.van.position)), 1))
print("truck lane", env.truck.lane_index, "van lane", env.van.lane_index, "car lane", car.lane_index)
