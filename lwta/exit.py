"""ExitEnv: getting into a backed-up exit lane before the lanes split (rough prototype).

The ego's lane is clear. The exit lane beside it is a crawling queue in which no gap is big
enough for the ego. Some queue drivers would let it in, and only they know it. The ego can:

* test: slow down beside a gap with the signal on; a willing driver notices after a moment
  and opens the gap, anyone else never does (costs time);
* force: steer into a gap that is not open (a crash unless that driver happens to be willing);
* ask: a connected car in range answers yes or no after the reply delay (costs bits). A yes
  is a promise: that car starts opening its gap at once and holds it open for a few seconds.

The queue is a line of cars following each other with the car-following formula HighwayEnv
uses (IDM). Steering is not simulated: moving over is a fixed-time manoeuvre. Design, fixed
numbers and the check it is judged by: docs/DECISIONS.md, Nov 22.

Action: MultiDiscrete([4, 10])
    drive   0 stop | 1 creep | 2 go | 3 move over into the gap beside me
    request 0 none | 1 the car behind the gap beside me | 2..9 the 1st..8th car ahead of it
"""

from __future__ import annotations

import copy

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .env import DEFAULT_CONFIG, DRIVE_SPEED

EXIT_CONFIG = {
    "split": (120.0, 240.0),        # distance from the start to where the lanes split [m]
    "crawl": (0.5, 2.0),            # queue speed [m/s], drawn per episode
    "time_gap_willing": (1.3, 2.3),  # time gap a willing driver keeps to the car ahead [s]
    "time_gap_other": (1.0, 2.0),
    "notice": 1.5,                  # a willing driver reacts to the signal beside its gap after this [s]
    "hold": 5.0,                    # how long an opened gap is held [s]
    "range": 70.0,                  # how far ahead the ego can ask [m]
    "need": 7.0,                    # bumper-to-bumper gap the ego fits into [m]
    "move_over": 3.0,               # time to move over one lane at walking pace [s]
    "header": 100, "payload": 64,   # bits per question, and per answer
    "detour": (120.0, 180.0),       # extra time if the exit is missed: on to the next road and back [s]
    "crash": 100.0,                 # a crash is far worse than any detour
    "promise": False,               # does a yes make the car open its gap? The assignment says no.
}

LENGTH = 5.0
STANDSTILL = 7.0                    # centre-to-centre spacing of stopped queue cars: 2 m gap + a car [m]
ACC, BRAKE = 4.0, 4.0               # queue cars' comfortable acceleration and braking, as the blind turn's cars
FREE_SPEED = 16.0                   # what queue cars would do on an empty lane (the road's speed limit)
SLOTS = 9                           # the car behind the gap beside me, and eight ahead of it
STOP, CREEP, GO, MOVE = 0, 1, 2, 3
SIGNAL_SPEED = 2.5                  # the signal counts as "beside a gap" at or below this speed [m/s]


class ExitEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: dict | None = None):
        self.config = {k: copy.deepcopy(DEFAULT_CONFIG[k]) for k in
                       ("policy_frequency", "simulation_frequency", "duration", "p_yield", "delay_steps",
                        "cost_levels", "cost", "rewards")}
        self.config["p_connected"] = DEFAULT_CONFIG["p_cross_connected"]
        self.config.update(EXIT_CONFIG)
        if config:
            self.config.update(config)
        self.open_cc = self.config["need"] + LENGTH          # centre-to-centre spacing of an open gap
        self.action_space = spaces.MultiDiscrete([4, 1 + SLOTS])
        self.observation_space = spaces.Box(-5.0, 5.0, (4 + SLOTS * 7,), np.float32)

    # ------------------------------------------------------------------ setup
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        c, rng = self.config, self.np_random
        self.cost = c["cost"] if c["cost"] is not None else float(rng.choice(c["cost_levels"]))
        self.delay = int(rng.integers(c["delay_steps"][0], c["delay_steps"][1] + 1))
        self.crawl = float(rng.uniform(*c["crawl"]))
        self.split = float(rng.uniform(*c["split"]))
        self.detour = float(rng.uniform(*c["detour"]))
        self.time, self.steps = 0.0, 0
        self.x_e, self.v_e = 0.0, DRIVE_SPEED[2]

        # The queue, front to back: car 0 sets the pace beyond the split, the rest follow.
        xs, gaps, willing = [self.split + 60.0], [1.5], [False]
        while xs[-1] > -60.0:
            w = bool(rng.uniform() < c["p_yield"])
            t = float(rng.uniform(*(c["time_gap_willing"] if w else c["time_gap_other"])))
            xs.append(xs[-1] - (STANDSTILL + self.crawl * t))
            gaps.append(t)
            willing.append(w)
        n = len(xs)
        self.x = np.array(xs)
        self.v = np.full(n, self.crawl)
        self.time_gap = np.array(gaps)
        self.willing = np.array(willing)
        self.connected = rng.uniform(size=n) < c["p_connected"]
        self.opening = np.zeros(n, bool)          # is this driver making room right now?
        self.open_at = np.full(n, np.nan)         # when its gap first became big enough
        self.beside_since = (None, 0.0)           # (car behind the gap beside the ego, since when)
        self.moving = None                        # the gap the ego is moving into, if any
        self.answers = {}                         # car -> True / False
        self.pending: list[tuple[int, int]] = []
        self.done_reason = None
        self.log = {"requests": 0, "replies": 0, "bits": 0, "paid": 0.0, "by_slot": [0] * SLOTS}
        return self._observe(), self._info()

    # -------------------------------------------------------------- geometry
    def beside(self):
        """The car behind the gap the ego is beside (the gap is between it and the car ahead)."""
        i = int(np.searchsorted(-self.x, -self.x_e))
        return i if 1 <= i < len(self.x) else None

    def gap(self, i: int) -> float:
        """Centre-to-centre room in front of car i."""
        return float(self.x[i - 1] - self.x[i])

    def is_open(self, i: int) -> bool:
        return self.gap(i) >= self.open_cc

    def slot_car(self, slot: int):
        """The car a request slot points at right now, or None if there is none in range."""
        i = self.beside()
        if i is None:
            return None
        j = i - slot
        return j if j >= 1 and self.x[j] - self.x_e <= self.config["range"] else None

    def making_room(self, i: int) -> bool:
        """What the ego can see: car i is dropping back from the car ahead, or its gap is open."""
        return self.is_open(i) or self.v[i - 1] - self.v[i] > 0.3

    # ---------------------------------------------------------------- stepping
    def step(self, action):
        drive, req = int(action[0]), int(action[1])
        c = self.config
        reward = c["rewards"]["step"]
        reward -= self._send(req)
        crashed = False
        if drive == MOVE and self.moving is None:
            i = self.beside()
            if i is not None:
                if not self.is_open(i) and not self.willing[i]:
                    crashed = True                   # forced into a gap nobody opens
                else:
                    self.opening[i] = True
                    self.moving = {"car": i, "left": c["move_over"]}

        dt = 1.0 / c["simulation_frequency"]
        for _ in range(c["simulation_frequency"] // c["policy_frequency"]):
            if crashed:
                break
            self._queue(dt)
            self._ego(dt, DRIVE_SPEED[min(drive, 2)])
            self.time += dt
        self.steps += 1
        self._signals()
        reward -= self._deliver()

        terminated, truncated = False, False
        missed = c["rewards"]["step"] * c["policy_frequency"] * self.detour     # the detour, at the price of time
        if crashed:
            reward -= c["crash"]
            terminated, self.done_reason = True, "crash"
        elif self.moving is not None and self.moving["left"] <= 0:
            reward += c["rewards"]["arrive"]
            terminated, self.done_reason = True, "arrive"
        elif self.moving is None and self.x_e >= self.split:
            reward += missed
            terminated, self.done_reason = True, "missed"
        elif self.time >= c["duration"]:
            reward += missed
            truncated, self.done_reason = True, "timeout"
        return self._observe(), float(reward), terminated, truncated, self._info()

    def _queue(self, dt: float):
        """Car following for the queue; drivers who are making room want an open gap in front."""
        v, lead = self.v[1:], self.v[:-1]
        gap = np.maximum(self.x[:-1] - self.x[1:], 0.1)
        want = STANDSTILL + np.maximum(0.0, v * self.time_gap[1:] + v * (v - lead) / (2 * np.sqrt(ACC * BRAKE)))
        want = np.where(self.opening[1:], np.maximum(want, self.open_cc + 0.5), want)
        acc = np.clip(ACC * (1 - (v / FREE_SPEED) ** 4 - (want / gap) ** 2), -6.0, ACC)
        self.v[1:] = np.maximum(v + acc * dt, 0.0)
        self.v[0] = self.crawl
        self.x += self.v * dt

    def _ego(self, dt: float, target: float):
        if self.moving is not None:
            i = self.moving["car"]
            self.x_e, self.v_e = (self.x[i] + self.x[i - 1]) / 2, float(self.v[i - 1])
            if self.is_open(i):
                self.moving["left"] -= dt
            return
        self.v_e = max(self.v_e + float(np.clip((target - self.v_e) / 0.6, -6.0, 2.5)) * dt, 0.0)
        self.x_e += self.v_e * dt

    def _signals(self):
        """Willing drivers notice a car signalling beside their gap; opened gaps are held, then closed."""
        c = self.config
        i = self.beside() if self.moving is None and self.v_e <= SIGNAL_SPEED else None
        if i != self.beside_since[0]:
            self.beside_since = (i, self.time)
        elif i is not None and self.willing[i] and self.time - self.beside_since[1] >= c["notice"]:
            self.opening[i] = True
        for j in np.flatnonzero(self.opening):
            if self.moving is not None and self.moving["car"] == j:
                continue
            if np.isnan(self.open_at[j]):
                if self.is_open(j):
                    self.open_at[j] = self.time
            elif self.time - self.open_at[j] > c["hold"]:
                self.opening[j], self.open_at[j] = False, np.nan
                if self.beside_since[0] == j:
                    self.beside_since = (j, self.time)     # it has to notice the signal again

    # ---------------------------------------------------------- communication
    def _send(self, req: int) -> float:
        if req == 0:
            return 0.0
        c = self.config
        bits = c["header"]
        self.log["requests"] += 1
        self.log["by_slot"][req - 1] += 1
        self.log["bits"] += bits
        self.log["paid"] += self.cost * bits / 100.0
        car = self.slot_car(req - 1)
        if car is not None and not any(p[1] == car for p in self.pending):
            self.pending.append((self.steps + self.delay, car))
        return self.cost * bits / 100.0

    def _deliver(self) -> float:
        cost, still = 0.0, []
        for due, car in self.pending:
            if due > self.steps:
                still.append((due, car))
            elif self.connected[car]:               # an unconnected car never answers
                bits = self.config["payload"]
                self.log["bits"] += bits
                self.log["replies"] += 1
                self.log["paid"] += self.cost * bits / 100.0
                cost += self.cost * bits / 100.0
                self.answers[car] = bool(self.willing[car])
                if self.willing[car] and self.config["promise"]:
                    self.promise(car)
        self.pending = still
        return cost

    def promise(self, car: int):
        """A yes: the car starts making room now and holds the gap once it is open."""
        if not self.opening[car]:
            self.opening[car], self.open_at[car] = True, np.nan

    # ------------------------------------------------------------ observation
    def _observe(self) -> np.ndarray:
        c = self.config
        vec = [self.v_e / 10.0, (self.split - self.x_e) / 100.0, self.time / c["duration"], self.cost]
        pending = {car for _, car in self.pending}
        for slot in range(SLOTS):
            car = self.slot_car(slot)
            if car is None:
                vec += [0.0] * 7
                continue
            ans = self.answers.get(car)
            vec += [1.0, (self.x[car] - self.x_e) / 100.0, (self.gap(car) - LENGTH) / 10.0, self.v[car] / 2.0,
                    0.0 if ans is None else (1.0 if ans else -1.0), float(self.making_room(car)), float(car in pending)]
        return np.array(vec, np.float32)

    def _info(self) -> dict:
        return {"crawl": self.crawl, "split": self.split, "detour": self.detour, "cost": self.cost, "delay": self.delay,
                "time": self.time, "reason": self.done_reason, **self.log}
