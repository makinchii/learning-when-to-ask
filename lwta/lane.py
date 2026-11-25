"""LaneEnv: getting into a backed-up right-turn lane, second version (rough prototype).

Modelled on a real turn. The ego comes on at a signal in the faster lane. The right-turn lane
beside it is a queue that moves in fits and can reach all the way back to the signal. The line
between the lanes is solid except in two places:

* early, just after the signal: the ego can move right and join the back of the queue. This
  always works, and it then rides the whole queue;
* a short dashed window near the turn: getting in there skips most of the queue, but if the
  queue is standing in the window somebody has to leave room.

Past the window in the faster lane, the turn is missed and the ego takes the long way round.
In the window the ego can test a gap (signal beside it), force it, or ask a connected car
whether it would let it in. A reply only informs: being asked changes nothing.

The queue is a line of cars with the car-following formula HighwayEnv uses (IDM); moving over
is a fixed-time manoeuvre. Design and numbers: docs/DECISIONS.md, Nov 22.

Action: MultiDiscrete([4, 10])
    drive   0 stop | 1 creep | 2 go | 3 move over (only where the line is dashed)
    request 0 none | 1 the car behind the gap beside me | 2..9 the 1st..8th car ahead of it
"""

from __future__ import annotations

import copy

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .env import DEFAULT_CONFIG, DRIVE_SPEED

LANE_CONFIG = {
    "turn": 450.0,                  # distance from the signal to the turn [m]
    "early": 40.0,                  # the line is dashed up to here ...
    "window": (310.0, 390.0),       # ... and again here, about ten car lengths
    "queue": (8, 57),               # cars in the queue; 57 standing cars reach back to the signal
    "flow": (4.5, 6.0),             # queue speed when it moves [m/s], drawn per episode
    "accel": (1.0, 2.5),            # each driver's own acceleration and braking [m/s2]
    "brake": (2.0, 4.0),
    "time_gap_willing": (1.3, 2.3),  # time gap a willing driver keeps [s]
    "time_gap_other": (1.0, 2.0),
    "friendly": None,               # (low, high): share of willing drivers drawn per episode; None = p_yield
    "signal_moving": False,         # True: the signal also counts while rolling along beside a car at its speed
    "patience": None,               # seconds the ego may sit in the faster lane before it has to drive on; None = no limit
    "p_change": 0.01,               # chance per step that a driver reconsiders letting the ego in
    "pedestrian_every": 20.0,       # mean time between pedestrians at the turn [s]
    "pedestrian_stop": (5.0, 8.0),  # how long one holds the front car up [s]
    "p_hesitant": 0.2,              # drivers who stop at the turn for no reason ...
    "hesitation": 2.0,              # ... for this long [s]
    "notice": 1.5, "hold": 5.0, "range": 70.0, "need": 7.0, "move_over": 3.0,
    "header": 100, "payload": 64,
    "detour": (120.0, 180.0), "crash": 100.0, "duration": 400.0,
    "leave_rate": 0.5,              # held-up cars get going again at one per 2 s
    "match": 2.5,                   # moving over needs the ego within this speed of the car ahead of the gap [m/s]
}

# The friendly-or-not queue: some days nobody lets you in, and the window can fail.
FRIENDLY_CONFIG = {"friendly": (0.0, 0.9), "patience": 20.0, "need": 14.0, "range": 400.0, "signal_moving": True}

# The busy turn lane: the queue is long on most days, so the window is usually the plan and the open
# question is who lets you in. SHORT: with fewer queue cars ahead than this the driver joins the back.
BUSY_CONFIG = {**FRIENDLY_CONFIG, "queue": (35, 57), "p_connected": 0.8}
SHORT = 40

LENGTH, STANDSTILL = 5.0, 7.0
SLOTS = 9
STOP, CREEP, GO, MOVE = 0, 1, 2, 3
SIGNAL_SPEED = 2.5
EGO_ACC, EGO_BRAKE, EGO_GAP = 2.5, 4.0, 1.5      # how the ego follows once it is in the queue


def idm(v, lead_v, gap, v0, a, b, t, want_min=0.0):
    want = np.maximum(STANDSTILL + np.maximum(0.0, v * t + v * (v - lead_v) / (2 * np.sqrt(a * b))), want_min)
    return np.clip(a * (1 - (v / v0) ** 4 - (want / np.maximum(gap, 0.1)) ** 2), -6.0, a)


class LaneEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: dict | None = None):
        self.config = {k: copy.deepcopy(DEFAULT_CONFIG[k]) for k in
                       ("policy_frequency", "simulation_frequency", "p_yield", "delay_steps", "cost_levels",
                        "cost", "rewards", "densities")}
        self.config["p_connected"] = DEFAULT_CONFIG["p_cross_connected"]
        self.config.update(LANE_CONFIG)
        if config:
            self.config.update(config)
        self.open_cc = self.config["need"] + LENGTH
        self.action_space = spaces.MultiDiscrete([4, 1 + SLOTS])
        self.observation_space = spaces.Box(-10.0, 10.0, (10 + SLOTS * 7 + 1,), np.float32)

    # ------------------------------------------------------------------ setup
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        c, rng = self.config, self.np_random
        self.cost = c["cost"] if c["cost"] is not None else float(rng.choice(c["cost_levels"]))
        self.delay = int(rng.integers(c["delay_steps"][0], c["delay_steps"][1] + 1))
        self.flow = float(rng.uniform(*c["flow"]))
        names = list(c["densities"])
        self.density = names[rng.choice(len(names))]
        self.behind_rate = c["densities"][self.density]["oncoming_rate"]   # cars per second in the faster lane
        self.waited = 0.0                             # seconds spent sitting in the faster lane
        self.held = 0.0                               # cars the ego is holding up right now
        self.caused = 0.0                             # seconds of other people's time it has cost so far
        self.pay_leaving = False
        self.detour = float(rng.uniform(*c["detour"]))
        n = int(rng.integers(c["queue"][0], c["queue"][1] + 1)) + 1     # + car 0, already through the turn
        self.p_yield = float(rng.uniform(*c["friendly"])) if c["friendly"] else c["p_yield"]
        self.willing = rng.uniform(size=n) < self.p_yield
        self.time_gap = np.where(self.willing, rng.uniform(*c["time_gap_willing"], n), rng.uniform(*c["time_gap_other"], n))
        self.acc, self.brake = rng.uniform(*c["accel"], n), rng.uniform(*c["brake"], n)
        self.connected = rng.uniform(size=n) < c["p_connected"]
        self.hesitant = rng.uniform(size=n) < c["p_hesitant"]
        self.x = np.empty(n)
        self.x[0] = c["turn"] + 30.0
        self.x[1] = c["turn"] - 3.0
        for i in range(2, n):                                           # a standing queue, bumper to bumper
            self.x[i] = self.x[i - 1] - STANDSTILL - rng.uniform(0.0, 1.0)
        self.v = np.zeros(n)
        self.v[0] = self.flow
        self.opening = np.zeros(n, bool)
        self.open_at = np.full(n, np.nan)
        self.closing_until = np.zeros(n)              # unwilling drivers who saw the signal close up until then
        self.blocked_until = float(rng.uniform(0.0, c["pedestrian_stop"][1]))   # it starts held up
        self.front = 1
        self.time, self.steps = 0.0, 0
        self.x_e, self.v_e, self.mode = 0.0, DRIVE_SPEED[2], "left"
        self.leader, self.follower = None, None      # once in the queue: the cars ahead of and behind the ego
        self.moving = None
        self.beside_since = (None, 0.0)
        self.answers, self.pending = {}, []
        self.done_reason = None
        self.log = {"requests": 0, "replies": 0, "bits": 0, "paid": 0.0, "by_slot": [0] * SLOTS, "entered": None}
        return self._observe(), self._info()

    # -------------------------------------------------------------- geometry
    def legal(self) -> bool:
        w = self.config["window"]
        return self.mode == "left" and (self.x_e <= self.config["early"] or w[0] <= self.x_e <= w[1])

    def beside(self):
        """The queue car just behind the ego (the gap beside the ego is in front of that car), or None."""
        i = int(np.searchsorted(-self.x, -self.x_e))
        return i if 1 <= i < len(self.x) else None

    def gap(self, i: int) -> float:
        return float(self.x[i - 1] - self.x[i])

    def is_open(self, i: int) -> bool:
        return self.gap(i) >= self.open_cc

    def can_enter(self, i) -> bool:
        """An open gap whose speed the ego is close enough to for moving over."""
        return self.is_open(i) and abs(self.v_e - float(self.v[i - 1])) <= self.config["match"]

    def clear(self) -> bool:
        """Nobody behind the ego in the turn lane: it can move over without anyone's help."""
        return self.beside() is None

    def slot_car(self, slot: int):
        i = self.beside()
        if i is None:
            i = len(self.x)                       # behind the whole queue: slot k is the k-th car ahead
        j = i - slot
        return j if 1 <= j < len(self.x) and 0 <= self.x[j] - self.x_e + LENGTH <= self.config["range"] + LENGTH else None

    def signalling(self):
        """The car the ego is signalling to (it is beside it, slow or at that car's speed), or None."""
        if self.mode != "left" or self.moving is not None or not self.legal():
            return None
        i = self.beside()
        along = self.config["signal_moving"] and i is not None and abs(self.v_e - float(self.v[i])) <= self.config["match"]
        return i if self.v_e <= SIGNAL_SPEED or along else None

    def making_room(self, i: int) -> bool:
        return self.is_open(i) or self.v[i - 1] - self.v[i] > 0.3

    def tail(self) -> float:
        return float(self.x[-1])

    # ---------------------------------------------------------------- stepping
    def step(self, action):
        drive, req = int(action[0]), int(action[1])
        c = self.config
        reward = c["rewards"]["step"]
        reward -= self._send(req)
        crashed = False
        if drive == MOVE and self.legal() and self.moving is None:
            i = self.beside()
            if i is not None and self.is_open(i) and not self.can_enter(i):
                pass                                  # the gap is going by at the wrong speed: nothing happens
            elif i is not None and not self.is_open(i) and not self.willing[i]:
                crashed = True
            else:
                if i is not None:
                    self.opening[i] = True
                self.moving = {"car": i, "left": c["move_over"]}
                self.log["entered"] = "early" if self.x_e <= c["early"] else "window"

        dt = 1.0 / c["simulation_frequency"]
        for _ in range(c["simulation_frequency"] // c["policy_frequency"]):
            if crashed:
                break
            self._queue(dt)
            self._ego(dt, DRIVE_SPEED[min(drive, 2)])
            reward -= self._behind(dt)
            self.time += dt
            if self.mode == "left" and self.moving is None and self.v_e <= SIGNAL_SPEED:
                self.waited += dt
        self.steps += 1
        self._signals()
        self._minds()
        reward -= self._deliver()

        terminated, truncated = False, False
        price = c["rewards"]["step"] * c["policy_frequency"]            # reward per second, negative
        gave_up = c["patience"] is not None and self.waited > c["patience"] and self.mode == "left" and self.moving is None
        if crashed or gave_up or (self.mode == "left" and self.moving is None and self.x_e > c["window"][1]):
            reward -= self._behind(0.0, leaving=True)
        if crashed:
            reward -= c["crash"]
            terminated, self.done_reason = True, "crash"
        elif self.mode == "queue" and self.x_e >= c["turn"]:
            reward += c["rewards"]["arrive"]
            terminated, self.done_reason = True, "arrive"
        elif gave_up or (self.mode == "left" and self.moving is None and self.x_e > c["window"][1]):
            reward += price * self.detour
            terminated, self.done_reason = True, "missed"
        elif self.time >= c["duration"]:
            reward += price * self.detour
            truncated, self.done_reason = True, "timeout"
        return self._observe(), float(reward), terminated, truncated, self._info()

    def _held(self) -> bool:
        return self.time < self.blocked_until

    def _at_turn(self, dt: float):
        """Cars leaving at the front, and what holds the front car up (pedestrians, hesitant drivers)."""
        c = self.config
        while self.front < len(self.x) and self.x[self.front] >= c["turn"]:
            self.front += 1                       # that car has made the turn
            if self.front < len(self.x) and self.hesitant[self.front]:
                self.blocked_until = max(self.blocked_until, self.time + c["hesitation"])
                self.hesitant[self.front] = False
        if not self._held() and self.np_random.uniform() < dt / c["pedestrian_every"]:
            self.blocked_until = self.time + float(self.np_random.uniform(*c["pedestrian_stop"]))

    def _queue(self, dt: float):
        c = self.config
        self._at_turn(dt)
        lead_x, lead_v = self.x[:-1].copy(), self.v[:-1].copy()
        if self.mode == "queue" and self.follower is not None:
            lead_x[self.follower - 1], lead_v[self.follower - 1] = self.x_e, self.v_e   # the ego is ahead of it
        ego_first = self.mode == "queue" and (self.leader is None or self.leader < self.front)
        if self._held() and self.front < len(self.x) and not ego_first:
            lead_x[self.front - 1], lead_v[self.front - 1] = min(lead_x[self.front - 1], c["turn"] + 4.5), 0.0
        want_min = np.where(self.opening[1:], self.open_cc + 0.5, 0.0)
        keeps = np.where(self.closing_until[1:] > self.time, 0.0, self.time_gap[1:])    # closing up: no time gap
        acc = idm(self.v[1:], lead_v, lead_x - self.x[1:], self.flow, self.acc[1:], self.brake[1:], keeps, want_min)
        self.v[1:] = np.maximum(self.v[1:] + acc * dt, 0.0)
        self.v[0] = self.flow
        self.x += self.v * dt

    def _ego(self, dt: float, target: float):
        c = self.config
        if self.moving is not None:
            i = self.moving["car"]
            if i is None:                         # moving in behind the tail (or into an empty lane)
                self.v_e = max(self.v_e + float(np.clip((DRIVE_SPEED[1] - self.v_e) / 0.6, -6.0, 2.5)) * dt, 0.0)
                self.x_e = min(self.x_e + self.v_e * dt, self.tail() - STANDSTILL) if self.x_e < self.tail() else self.x_e + self.v_e * dt
                self.moving["left"] -= dt
            else:
                self.x_e, self.v_e = (self.x[i] + self.x[i - 1]) / 2, float(self.v[i - 1])
                if self.is_open(i):
                    self.moving["left"] -= dt
            if self.moving["left"] <= 0:
                j = self.beside()
                self.follower = j
                self.leader = (j - 1) if j is not None else len(self.x) - 1
                if self.leader < 1:
                    self.leader = None
                self.mode, self.moving = "queue", None
                self.pay_leaving = True
            return
        if self.mode == "queue":
            lx, lv = (np.inf, self.flow) if self.leader is None or self.leader < self.front else \
                (float(self.x[self.leader]), float(self.v[self.leader]))
            if self._held() and (self.leader is None or self.leader < self.front):
                lx, lv = c["turn"] + 4.5, 0.0
            free = self.flow if np.isfinite(lx) and lx - self.x_e < 40.0 else DRIVE_SPEED[2]   # empty lane: its own speed
            a = float(idm(self.v_e, lv, lx - self.x_e, free, EGO_ACC, EGO_BRAKE, EGO_GAP))
            self.v_e = max(self.v_e + a * dt, 0.0)
        else:
            self.v_e = max(self.v_e + float(np.clip((target - self.v_e) / 0.6, -6.0, 2.5)) * dt, 0.0)
        self.x_e += self.v_e * dt

    def _signals(self):
        c = self.config
        i = self.signalling()
        if i != self.beside_since[0]:
            self.beside_since = (i, self.time)
        elif i is not None and self.time - self.beside_since[1] >= c["notice"]:
            if self.willing[i]:
                self.opening[i] = True
            elif self.closing_until[i] <= self.time:
                self.closing_until[i] = self.time + c["hold"]
        for j in np.flatnonzero(self.opening):
            if self.moving is not None and self.moving["car"] == j:
                continue
            if np.isnan(self.open_at[j]):
                if self.is_open(j):
                    self.open_at[j] = self.time
            elif self.time - self.open_at[j] > c["hold"]:
                self.opening[j], self.open_at[j] = False, np.nan
                if self.beside_since[0] == j:
                    self.beside_since = (j, self.time)

    def _behind(self, dt: float, leaving: bool = False) -> float:
        """Cost of the delay the ego causes cars behind it in the faster lane, at the price of its own time."""
        c = self.config
        price = -c["rewards"]["step"] * c["policy_frequency"]
        out = self.held * dt
        if leaving or self.pay_leaving:
            self.pay_leaving = False
            out += self.held ** 2 / (2 * (c["leave_rate"] - self.behind_rate))      # the time they need to clear
            self.held = 0.0
        elif self.mode == "left":
            slow = max(1.0 - self.v_e / DRIVE_SPEED[2], 0.0)
            if slow > 0.05:
                self.held += self.behind_rate * slow * dt
            else:
                self.held = max(self.held - (c["leave_rate"] - self.behind_rate) * dt, 0.0)
        self.caused += out
        return price * out

    def _minds(self):
        """Drivers reconsider now and then; over time the share who would let the ego in stays the same."""
        c = self.config
        again = self.np_random.uniform(size=len(self.x)) < c["p_change"]
        fresh = self.np_random.uniform(size=len(self.x)) < self.p_yield
        busy = self.opening.copy()
        if self.moving is not None and self.moving["car"] is not None:
            busy[self.moving["car"]] = True
        self.willing = np.where(again & ~busy, fresh, self.willing)

    # ---------------------------------------------------------- communication
    def _send(self, req: int) -> float:
        if req == 0:
            return 0.0
        c = self.config
        self.log["requests"] += 1
        self.log["by_slot"][req - 1] += 1
        self.log["bits"] += c["header"]
        self.log["paid"] += self.cost * c["header"] / 100.0
        car = self.slot_car(req - 1) if self.mode == "left" else None
        if car is not None and not any(p[1] == car for p in self.pending):
            self.pending.append((self.steps + self.delay, car))
        return self.cost * c["header"] / 100.0

    def _deliver(self) -> float:
        cost, still = 0.0, []
        for due, car in self.pending:
            if due > self.steps:
                still.append((due, car))
            elif self.connected[car]:
                bits = self.config["payload"]
                self.log["bits"] += bits
                self.log["replies"] += 1
                self.log["paid"] += self.cost * bits / 100.0
                cost += self.cost * bits / 100.0
                self.answers[car] = (bool(self.willing[car]), self.steps)
        self.pending = still
        return cost

    # ------------------------------------------------------------ observation
    def _observe(self) -> np.ndarray:
        c = self.config
        vec = [self.v_e / 10.0, self.x_e / 100.0, (c["window"][0] - self.x_e) / 100.0, (c["window"][1] - self.x_e) / 100.0,
               self.tail() / 100.0, float(self.mode == "left"), float(self.legal()), self.cost,
               float(((self.x > self.x_e) & (self.x < c["turn"])).sum()) / 10.0,    # queue cars still ahead of the ego
               self.held / 5.0]                                                       # cars it is holding up behind it
        pending = {car for _, car in self.pending}
        for slot in range(SLOTS):
            car = self.slot_car(slot) if self.mode == "left" else None
            if car is None:
                vec += [0.0] * 7
                continue
            ans = self.answers.get(car)
            vec += [1.0, (self.x[car] - self.x_e) / 100.0, (self.gap(car) - LENGTH) / 10.0, self.v[car] / 4.0,
                    0.0 if ans is None else (1.0 if ans[0] else -1.0), float(self.making_room(car)), float(car in pending)]
        vec.append(self.waited / 10.0)                 # the patience clock: seconds it has sat in the faster lane
        return np.array(vec, np.float32)

    def _info(self) -> dict:
        return {"cars": len(self.x) - 1, "flow": self.flow, "detour": self.detour, "cost": self.cost,
                "density": self.density, "caused": self.caused,
                "delay": self.delay, "time": self.time, "reason": self.done_reason, **self.log}
