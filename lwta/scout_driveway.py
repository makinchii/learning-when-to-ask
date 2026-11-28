"""Scout only (rules, nothing learned): the busy right-turn lane with driveways all along it.

``LaneEnv`` (the fast twin of the commute lane, ``BUSY_CONFIG``) with three changes:
nobody lets the ego in; the line is dashed from the signal to the end of the window, so the ego
can move over anywhere up to there; and some queue cars turn into one of the driveways along the
lane. While one turns in, the car behind it waits a moment, so a space opens in the line if the
cars ahead are moving. Each driver knows its own plan; the ego sees the blinker 1 s before. The
plan does not depend on the ego. Not part of the reported scenario.
"""

from __future__ import annotations

import copy

import numpy as np

from .env import DRIVE_SPEED
from .lane import BUSY_CONFIG, CREEP, GO, MOVE, STOP, LaneEnv, idm

DRIVEWAY_CONFIG = {**BUSY_CONFIG, "friendly": (0.0, 0.0), "early": 390.0,
                   "driveways": (80.0, 140.0, 200.0, 260.0, 320.0, 380.0), "p_drive": 0.2,
                   "turn_time": 2.0, "blinker": 1.0}


class DrivewayLane(LaneEnv):
    def __init__(self, config: dict | None = None):
        super().__init__({**DRIVEWAY_CONFIG, **(config or {})})

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        c, rng = self.config, self.np_random
        n = len(self.x)
        ways = np.array(c["driveways"])
        self.ids = np.arange(n)
        self.drive_to = np.full(n, np.nan)                # the driveway a car will turn into, or nan
        for i in range(1, n):                             # car 0 is already through the turn
            ahead = ways[ways > self.x[i] + 5.0]
            if len(ahead) and rng.uniform() < c["p_drive"]:
                self.drive_to[i] = float(rng.choice(ahead))
        self.hold_until, self.hold_x = np.zeros(n), np.zeros(n)
        self.blink = np.zeros(n, bool)
        self.turned = []                                  # (id, time, driveway)
        return self._observe(), self._info()

    # -------------------------------------------------------------- driveways
    def _driveways(self):
        c = self.config
        with np.errstate(invalid="ignore"):
            self.blink = self.drive_to - self.x <= np.maximum(self.v, 0.5) * c["blinker"] + 0.5
            gone = np.flatnonzero(self.x >= self.drive_to)
        for j in gone[::-1]:
            self._remove(int(j))

    def _remove(self, j: int):
        assert j >= self.front
        way = float(self.drive_to[j])
        self.turned.append((int(self.ids[j]), self.time, way))
        for name in ("x", "v", "willing", "time_gap", "acc", "brake", "connected", "hesitant", "opening", "open_at",
                     "closing_until", "ids", "drive_to", "hold_until", "hold_x", "blink"):
            setattr(self, name, np.delete(getattr(self, name), j))
        n = len(self.x)
        if j < n:                                         # the car behind waits while it turns in
            self.hold_until[j], self.hold_x[j] = self.time + self.config["turn_time"], way

        def shift(i, same):
            if i is None or i < j:
                return i
            if i > j:
                return i - 1
            return same

        if self.leader is not None:
            self.leader = shift(self.leader, j - 1 if j - 1 >= 1 else None)
        if self.follower is not None:
            self.follower = shift(self.follower, j if j < n else None)
        if self.moving is not None and self.moving["car"] is not None:
            m = shift(self.moving["car"], j if j < n else None)
            self.moving["car"] = m
        self.beside_since = (shift(self.beside_since[0], None), self.beside_since[1])
        self.pending = [(due, shift(car, None)) for due, car in self.pending if car != j]
        self.answers = {shift(car, None): a for car, a in self.answers.items() if car != j}

    def _queue(self, dt: float):
        c = self.config
        self._at_turn(dt)
        self._driveways()
        lead_x, lead_v = self.x[:-1].copy(), self.v[:-1].copy()
        if self.mode == "queue" and self.follower is not None:
            lead_x[self.follower - 1], lead_v[self.follower - 1] = self.x_e, self.v_e
        ego_first = self.mode == "queue" and (self.leader is None or self.leader < self.front)
        if self._held() and self.front < len(self.x) and not ego_first:
            lead_x[self.front - 1], lead_v[self.front - 1] = min(lead_x[self.front - 1], c["turn"] + 4.5), 0.0
        waiting = (self.hold_until[1:] > self.time) & (self.hold_x[1:] < lead_x)   # the car ahead is turning in
        lead_x, lead_v = np.where(waiting, self.hold_x[1:], lead_x), np.where(waiting, 0.0, lead_v)
        want_min = np.where(self.opening[1:], self.open_cc + 0.5, 0.0)
        keeps = np.where(self.closing_until[1:] > self.time, 0.0, self.time_gap[1:])
        acc = idm(self.v[1:], lead_v, lead_x - self.x[1:], self.flow, self.acc[1:], self.brake[1:], keeps, want_min)
        self.v[1:] = np.maximum(self.v[1:] + acc * dt, 0.0)
        self.v[0] = self.flow
        self.x += self.v * dt

    # ------------------------------------------------------------ for the check
    def queue_only(self, horizon: float = 300.0):
        """The queue run on its own from now (the ego far behind, asking nothing): when each car turns in,
        and samples of the queue's motion. The real episode differs only where the ego changes the queue."""
        sim = copy.deepcopy(self)
        sim.x_e, sim.mode = -1e4, "left"
        c = sim.config
        dt = 1.0 / c["simulation_frequency"]
        speeds, through = [], []
        while sim.time < horizon and sim.front < len(sim.x):
            for _ in range(c["simulation_frequency"] // c["policy_frequency"]):
                f0 = sim.front
                sim._queue(dt)
                sim.time += dt
                through += [sim.time] * (sim.front - f0)
            sim.steps += 1
            sim._minds()
            q = sim.v[sim.front:]
            speeds.append(q)
        return {i: t for i, t, _ in sim.turned}, np.concatenate(speeds) if speeds else np.zeros(0), np.array(through)


# ---------------------------------------------------------------------------------------------
# One hand-written driver. What differs between rules is which cars' plans it has been told.
# Every rule sees positions, speeds, blinkers and open spaces.
# ---------------------------------------------------------------------------------------------
QV = 2.27       # assumed average speed of a queue car, standing included [m/s]
H = 5.16        # assumed seconds per car through the turn
STAND = 0.5     # assumed share of the time a queue car stands (below 2.5 m/s)
# All three measured from the queue alone: `scripts/scout_driveway.py measure 7610000 100`.
SPACING = 7.5   # metres per car in a standing queue (STANDSTILL plus half a metre)
# Tuning change 1 (seeds 7,900,100+ trace): the wait for a car to reach its driveway was distance / QV,
# far too short at the back of the line, where cars stand until the front clears. Now: the cars that must
# go through the turn first, times H.


class Driver:
    """know: "none" | "all" | "notice5" (a plan is told 5 s before the car turns in) | "ahead3" (the
    three cars just ahead, as it goes along; connected cars only). start: "q" joins the back at the
    signal if fewer than n queue cars are ahead; "est" compares its own estimates instead."""

    def __init__(self, know: str = "none", start: str = "q", n: int = 40):
        self.know, self.start, self.n = know, start, n

    def reset(self, env: DrivewayLane, turn_times: dict | None = None):
        self.back, self.target, self.asked = None, None, 0
        self.turn_times = turn_times or {}
        self.known = set(int(i) for i in env.ids) if self.know == "all" else set()

    def _learn(self, env: DrivewayLane):
        if self.know == "notice5":
            self.known |= {i for i, t in self.turn_times.items() if env.time >= t - 5.0}
        elif self.know == "ahead3":
            i = env.beside() or len(env.x)
            for k in range(max(env.front, i - 3), i):
                if env.connected[k] and int(env.ids[k]) not in self.known:
                    self.known.add(int(env.ids[k]))
                    self.asked += 1

    def _options(self, env: DrivewayLane) -> dict:
        """{target: estimated seconds to the turn} for the back (while behind the line) and every
        car it knows or sees will turn in, where it could still catch the space."""
        c = env.config
        out = {}
        left = c["patience"] - env.waited - 3.0
        if env.clear() and self.start == "est":
            out["back"] = (len(env.x) - env.front) * H
        for j in range(env.front, len(env.x)):
            way = env.drive_to[j]
            if np.isnan(way) or way > c["window"][1] - 3.0 or not (env.blink[j] or int(env.ids[j]) in self.known):
                continue
            wait = max(way - env.x[j], 0.0) / SPACING * H     # the queue moves up one car each time one turns
            spot = env.x[j] + 2.0
            if spot > env.x_e:
                if (spot - env.x_e) / max(DRIVE_SPEED[2] - QV, 1.0) > wait + 0.5:
                    continue                              # cannot get level with it in time
                stand = STAND * wait
            else:
                stand = (env.x_e - spot) / QV + STAND * wait  # stops and lets it come up
            if stand <= left:
                out[j] = (j - env.front) * H              # it takes that car's place in the line
        return out

    def _drive(self, env: DrivewayLane, aim: float, vref: float) -> int:
        end = env.config["window"][1] - 3.0
        v = env.v_e
        if end - env.x_e <= max(v * v - 4.0, 0.0) / 12.0 + v * 0.2 + 1.5:
            return CREEP if end - env.x_e > 0.3 else STOP     # never past the end of the window
        want = vref + 0.8 * (min(aim, end) - env.x_e)
        if want > v + 0.2:
            return GO
        return STOP if want < 0.8 else CREEP

    def act(self, env: DrivewayLane):
        if env.mode != "left" or env.moving is not None:
            return GO, 0
        self._learn(env)
        if self.back is None and self.start == "q":
            self.back = int(((env.x > env.x_e) & (env.x < env.config["turn"])).sum()) < self.n
        if self.back:
            return (MOVE if env.clear() else STOP), 0
        i = env.beside()
        if i is not None and env.can_enter(i):
            return MOVE, 0
        opts = self._options(env)
        if opts:
            best = min(opts, key=opts.get)
            if self.target not in opts or opts[best] < opts[self.target] - 2.0:
                self.target = best
            if self.target == "back":
                return MOVE, 0
            j = self.target
            return self._drive(env, float(env.x[j]) + 2.0, float(env.v[j])), 0
        self.target = None
        return self._drive(env, env.config["window"][1] - 3.0, 0.0), 0


def run_episode(env: DrivewayLane, driver: Driver, seed: int) -> dict:
    env.reset(seed=seed)
    turn_times = env.queue_only()[0] if driver.know == "notice5" else None
    driver.reset(env, turn_times)
    ret, done = 0.0, False
    while not done:
        _, r, term, trunc, info = env.step(driver.act(env))
        ret += r
        done = term or trunc
    return {"score": ret, "reason": info["reason"], "time": info["time"], "asked": driver.asked,
            "turned": len(env.turned), "leavers": int(np.sum(~np.isnan(env.drive_to))) + len(env.turned)}
