"""Paper estimate for situation A (passing a slow truck on a two-lane road).

Question: when the oncoming lane really is clear for long enough to pass, how often can
anyone confirm it? A car can vouch for the stretch its own forward sensors cover. The ego can
reach cars within radio range. "Confirmed" means the stretches of the cars it can ask (plus
its own view when it peeks out) cover the whole distance a pass needs, with no hole.

No simulator: traffic is drawn as random positions along a straight road.
"""

import numpy as np

MPH = 0.44704
V_MAX = 55 * MPH            # speed limit, also the oncoming speed
TRUCK = 20.0                # length of the vehicle being passed [m]
EGO = 5.0
HEADWAY = 1.0               # gap kept behind the truck before, and ahead of it after [s]


def pass_distance(v_lead, accel, over=0.0):
    """Clear road needed to start and finish a pass [m], and the seconds it takes."""
    top = V_MAX + over
    dv = top - v_lead
    rel = 2 * HEADWAY * v_lead + TRUCK + EGO          # distance to gain on the truck
    t_acc, d_acc = dv / accel, dv * dv / (2 * accel)
    t = np.sqrt(2 * rel / accel) if rel <= d_acc else t_acc + (rel - d_acc) / dv
    ego_travel = v_lead * t + rel
    return ego_travel + V_MAX * t + HEADWAY * (top + V_MAX), t


def covered(windows, need):
    """Do the windows cover [0, need] without a hole?"""
    reach = 0.0
    for a, b in sorted(windows):
        if a > reach:
            return False
        reach = max(reach, b)
        if reach >= need:
            return True
    return reach >= need


def estimate(v_lead, flow, p=0.5, sensor=250.0, radio=300.0, accel=2.5, over=0.0, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    need, t = pass_distance(v_lead, accel, over)
    k = flow / 3600.0 / V_MAX                          # cars per metre, each direction
    x_truck = HEADWAY * v_lead + TRUCK
    out = dict(need=need, t=t, clear=np.exp(-k * need), conf=0, peek=0, truck=0, one_other=0, more=0)
    for _ in range(n):
        own = (0.0, sensor)                            # the ego's own view when it peeks out
        truck = [(x_truck, x_truck + sensor)] if rng.uniform() < p else []
        ahead = rng.uniform(x_truck, radio, rng.poisson(k * p * max(radio - x_truck, 0)))
        same = [(x, x + sensor) for x in ahead]        # connected cars ahead, going my way
        far = rng.uniform(need, max(radio, need), rng.poisson(k * p * max(radio - need, 0)))
        onc = [(x - sensor, x) for x in far]           # connected oncoming cars beyond the pass
        if not covered([own] + truck + same + onc, need):
            continue
        out["conf"] += 1
        if covered([own], need):
            out["peek"] += 1
        elif covered([own] + truck, need):
            out["truck"] += 1
        elif any(covered([own] + truck + [w], need) for w in same + onc):
            out["one_other"] += 1
        else:
            out["more"] += 1
    for key in ("conf", "peek", "truck", "one_other", "more"):
        out[key] /= n
    return out


def table(title, **kw):
    print(f"\n{title}")
    print("truck mph | pass takes | clear road needed | flow/h | P(road clear) | confirmable when clear |"
          " of those: own peek / +truck / +one more car / +several")
    for mph in (30, 35, 40, 45):
        for flow in (100, 200, 400):
            r = estimate(mph * MPH, flow, **kw)
            c = max(r["conf"], 1e-9)
            print(f"   {mph}     |  {r['t']:4.1f} s   |      {r['need']:4.0f} m       |  {flow:3d}   |"
                  f"     {r['clear']:4.0%}      |          {r['conf']:4.0%}          |"
                  f"   {r['peek'] / c:4.0%} / {r['truck'] / c:4.0%} / {r['one_other'] / c:4.0%} / {r['more'] / c:4.0%}")


if __name__ == "__main__":
    table("BASE: half of cars connected, sensors see 250 m, radio reaches 300 m, no speeding, accel 2.5 m/s2")
    table("GENEROUS: 70% connected, sensors 300 m, radio 600 m, passing at 65 mph, accel 2.5 m/s2",
          p=0.7, sensor=300.0, radio=600.0, over=10 * MPH)
    table("STRICT: half connected, sensors 250 m, radio 300 m, no speeding, accel 1.5 m/s2", accel=1.5)
