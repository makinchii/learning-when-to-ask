"""Scout only: paper estimate for "passing on a three-lane highway with hidden lane-change plans".

No vehicles are simulated; cars are points on three lanes. The ego (30 m/s) is in the middle
lane, 40 m behind a car doing 22 m/s. Each side lane has a car somewhere ahead doing 22 to
29 m/s. Hidden plans: each of those three cars leaves its lane with chance 0.3 at a random
moment, and with chance 0.2 a slower car pulls into a lane ahead of the ego. A plan shows
(blinker) 1 s before it happens. Every 0.5 s the ego picks stay / left / right by how far it
would get in the next 15 s on what it believes; a lane change takes 3 s. The never-asker
believes only what it sees; the told driver knows every plan.

    python scripts/scout_pass_estimate.py <first seed> <episodes>

Score = -0.05 per second to cover 600 m.
"""

import sys

import numpy as np

V, GOAL, DT, CHANGE, LOOK, SHOWS = 30.0, 600.0, 0.5, 3.0, 15.0, 1.0


def make(rng):
    lanes = []
    for lane in range(3):
        d, v = (40.0, 22.0) if lane == 1 else (rng.uniform(20.0, 150.0), rng.uniform(22.0, 29.0))
        cars = [dict(x=d, v=v, start=0.0, end=rng.uniform(2.0, 12.0) if rng.random() < 0.3 else np.inf)]
        if rng.random() < 0.2:
            cars.append(dict(x=None, v=rng.uniform(22.0, 26.0), start=rng.uniform(2.0, 12.0), end=np.inf, ahead=rng.uniform(20.0, 60.0)))
        lanes.append(cars)
    return lanes


def lookahead(lanes, lane, x, t, told):
    """Metres covered in the next LOOK seconds staying in `lane`, on what the driver believes."""
    cars = [dict(c) for c in lanes[lane]]
    dist, tt = 0.0, t
    while tt < t + LOOK:
        v = V
        for c in cars:
            if c["x"] is None:
                if told and tt >= c["start"]:
                    c["x"] = x + dist + c["ahead"]            # a told driver knows a car will pull in ahead
                continue
            gone = tt >= c["end"] if told else t >= c["end"] - SHOWS   # the never-asker only knows a leaving it can see now
            if not gone and 0.0 < c["x"] - (x + dist) < 15.0 + (V - c["v"]):
                v = min(v, c["v"])
        dist += v * DT
        for c in cars:
            if c["x"] is not None:
                c["x"] += c["v"] * DT
        tt += DT
    return dist


def episode(seed, told):
    rng = np.random.default_rng(seed)
    lanes = make(rng)
    x, lane, t, switching, target = 0.0, 1, 0.0, 0.0, 1
    while x < GOAL and t < 120.0:
        for cars in lanes:                                    # cars that pull in appear ahead of the ego
            for c in cars:
                if c["x"] is None and t >= c["start"]:
                    c["x"] = x + c["ahead"]
        if switching <= 0.0:
            lane = target
            opts = {l: lookahead(lanes, l, x, t, told) - (0.0 if l == lane else 5.0) for l in (lane - 1, lane, lane + 1) if 0 <= l <= 2}
            best = max(opts, key=opts.get)
            if best != lane:
                target, switching = best, CHANGE
        v = V
        for l in {lane, target}:                              # while changing, both lanes hold it back
            for c in lanes[l]:
                if c["x"] is not None and c["start"] <= t < c["end"] and 0.0 < c["x"] - x < 15.0 + (V - c["v"]):
                    v = min(v, c["v"])
        x += v * DT
        for cars in lanes:
            for c in cars:
                if c["x"] is not None:
                    c["x"] += c["v"] * DT
        t += DT
        switching -= DT
    return t


def main():
    first, n = int(sys.argv[1]), int(sys.argv[2])
    never = np.array([episode(first + i, False) for i in range(n)])
    told = np.array([episode(first + i, True) for i in range(n)])
    d = 0.05 * (never - told)
    print(f"{n} episodes: never-asker {never.mean():.2f} s (sd {never.std():.2f}), told every plan {told.mean():.2f} s")
    print(f"gain of knowing every plan: {d.mean():+.4f} +- {1.96 * d.std(ddof=1) / np.sqrt(n):.4f} points "
          f"({20 * d.mean():.2f} s), sd of gain {d.std():.3f}; knowing helps in {100 * np.mean(d > 0.01):.0f}% and hurts in {100 * np.mean(d < -0.01):.0f}%")


if __name__ == "__main__":
    main()
