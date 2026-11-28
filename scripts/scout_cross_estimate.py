"""Scout only: paper estimate for "turning left onto a busy road where some cars turn off".

No vehicles are simulated. Cars arrive on the main road from both sides at random; 40% turn
right into a side street and never cross the ego's path. The ego reaches the stop line after
5 s and goes at the first moment every car that may cross its path leaves it room. A right-
turner shows itself (blinker, slowing) 2 s before the crossing. The never-asker has to wait for
every other car; a driver told a car's route does not wait for a right-turner.

    python scripts/scout_cross_estimate.py <first seed> <episodes>

Score = -0.05 per second. A HighwayEnv build of this was started and set aside: on the stock
intersection, turning cars swing a lane wide and hit cars their route never crosses.
"""

import sys

import numpy as np

ARRIVE = 5.0      # the ego reaches the stop line
CLEAR = 6.0       # seconds from pulling out to being in the main-road lane
AHEAD, BEHIND = 1.0, 0.5
OCC = {"s": 2.2, "l": 3.4, "r": 3.5}   # seconds a car spends in the crossing
SHOWS = 2.0       # a right-turner is visible as one this long before the crossing
T_MAX = 60.0
P_RIGHT, P_LEFT, CONNECTED = 0.4, 0.15, 0.8


def episode(rng, mean):
    cars = []                                  # (time it enters the crossing, kind, side, connected)
    for side in (0, 1):
        t = rng.uniform(0.0, mean)
        while t < T_MAX + 20.0:
            u = rng.random()
            cars.append((t, "r" if u < P_RIGHT else ("l" if u < P_RIGHT + P_LEFT else "s"), side, rng.random() < CONNECTED))
            t += 1.5 + rng.exponential(mean - 1.5)
    out = {}
    for told in ("none", "all", "connected", "next1", "next2"):
        t, asked = ARRIVE, set()
        while t < T_MAX:
            lo, hi = t - BEHIND, t + CLEAR + AHEAD
            if told in ("next1", "next2"):
                for side in (0, 1):
                    coming = [i for i, c in enumerate(cars) if c[2] == side and c[0] + OCC[c[1]] > t]
                    asked.update(i for i in coming[:int(told[-1])] if cars[i][3])
            blocked = False
            for i, (a, kind, side, conn) in enumerate(cars):
                if a + OCC[kind] <= lo or a >= hi:
                    continue
                if kind == "r":
                    known = a <= t + SHOWS or told == "all" or (told == "connected" and conn) or i in asked
                    if known:
                        continue
                blocked = True
                break
            if not blocked:
                break
            t += 0.1
        out[told] = (min(t, T_MAX) + CLEAR, len(asked))
    return out


def ci(d):
    d = np.asarray(d, float)
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))


def main():
    first, n = int(sys.argv[1]), int(sys.argv[2])
    for mean in (5.0, 7.0, 9.0, 12.0):
        rows = [episode(np.random.default_rng(first + i), mean) for i in range(n)]
        t = {k: np.array([r[k][0] for r in rows]) for k in rows[0]}
        print(f"a car every {mean:.0f} s each way, {n} episodes: never-asker {t['none'].mean():.1f} s "
              f"(sd {t['none'].std():.1f}, over 30 s in {100 * np.mean(t['none'] > 30):.0f}%, timed out {100 * np.mean(t['none'] >= T_MAX + CLEAR):.0f}%)")
        for k in ("all", "connected", "next2", "next1"):
            m, h = ci(0.05 * (t["none"] - t[k]))
            print(f"    told {k:10s} {t[k].mean():5.1f} s   gain {m:+.3f} +- {h:.3f}   sd of gain {np.std(0.05 * (t['none'] - t[k])):.3f}"
                  f"   cars told {np.mean([r[k][1] for r in rows]):.1f}")


if __name__ == "__main__":
    main()
