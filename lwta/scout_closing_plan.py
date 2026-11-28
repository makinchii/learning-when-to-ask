"""Scout only: a pedal-level planner for the blocked lane that uses the real simulator as its model.

Nothing is learned. This is the ceiling for a learned world model: if short pedal plans imagined
in a perfect model cannot drive this road, no learned model will.

Every 0.5 s, while still in the blocked lane, the planner imagines plans in a copy of the
road: hold one of seven speeds for 5 s, pressing "move over" or not (14 plans). After the 5 s
every plan is finished by the same fixed fallback driver (head for the back of the line, take
any space that is safe) and scored by the time to get past the blockage. That stands in for a
learned estimate of what the rest of the episode is worth. The planner takes the first 0.5 s of
the best plan and plans again. The fallback driver never drives the real car.

What the planner does not know is left out of its copy of the road: a car turns off in the copy
only if its blinker is already on or the planner has been told its plan. An answer is used by
putting it into the model, nowhere else.
"""

from __future__ import annotations

import copy

import numpy as np
from highway_env.road.road import Road
from highway_env.vehicle.objects import Landmark

from .scout_closing import DT, V_MAX, V_SLOW, ClosingLane, Driver

HORIZON = 5.0
EVERY = 0.5


class FastRoad(Road):
    """HighwayEnv's Road with its two searches written for straight parallel lanes. Same answers."""

    def neighbour_vehicles(self, vehicle, lane_index=None):
        lane_index = lane_index or vehicle.lane_index
        if not lane_index:
            return None, None
        lane = self.network.get_lane(lane_index)
        x0, y0 = float(lane.start[0]), float(lane.start[1])
        half, lo, hi = lane.width / 2 + 1, -lane.VEHICLE_LENGTH, lane.length + lane.VEHICLE_LENGTH
        s = float(vehicle.position[0]) - x0
        s_front = s_rear = v_front = v_rear = None
        for v in self.vehicles + self.objects:
            if v is vehicle or isinstance(v, Landmark):
                continue
            s_v = float(v.position[0]) - x0
            if abs(float(v.position[1]) - y0) > half or not (lo <= s_v < hi):
                continue
            if s <= s_v and (s_front is None or s_v <= s_front):
                s_front, v_front = s_v, v
            if s_v < s and (s_rear is None or s_v > s_rear):
                s_rear, v_rear = s_v, v
        return v_front, v_rear

    def step(self, dt: float) -> None:
        for vehicle in self.vehicles:
            vehicle.step(dt)
        pos = [(float(v.position[0]), float(v.position[1])) for v in self.vehicles]
        for i, vehicle in enumerate(self.vehicles):
            ax, ay = pos[i]
            for j in range(i + 1, len(self.vehicles)):
                if abs(pos[j][0] - ax) < 15.0 and abs(pos[j][1] - ay) < 6.0:   # the stock check gives up beyond 7.5 m
                    vehicle.handle_collisions(self.vehicles[j], dt)
            for other in self.objects:
                if abs(float(other.position[0]) - ax) < 15.0:
                    vehicle.handle_collisions(other, dt)


def imagine(env: ClosingLane, known: np.ndarray) -> ClosingLane:
    """A copy of the road as the planner believes it: unknown plans are left out."""
    net = env.road.network
    memo = {id(net): net}
    for lane in net.lanes_list():
        memo[id(lane)] = lane
    im = copy.deepcopy(env, memo)
    im.road.__class__ = FastRoad
    im.leaves = env.leaves & (env.signal | known)
    return im


def _trim(im: ClosingLane):
    """Once the ego is in the line, cars further back than the one right behind it cannot affect it."""
    behind = [c for c in im.road.vehicles if c is not im.ego and c.position[0] < im.xe]
    if len(behind) > 1:
        keep = max(behind, key=lambda c: c.position[0])
        im.road.vehicles = [c for c in im.road.vehicles if c not in behind or c is keep]


def finish_with_fallback(im: ClosingLane) -> float:
    base = Driver("none", "back")
    trimmed = False
    while not im.done:
        if im.moving_over:
            if not trimmed and abs(im.ego.position[1]) < 0.5:
                _trim(im)
                trimmed = True
            im.step(V_MAX, True)
        else:
            im.step(*base.act(im))
    return im.score()


class Planner:
    """told: which cars' plans it has been given, as in ``Driver`` ("none", "all", "connected", "ahead3", ...)."""

    def __init__(self, told: str = "none", horizon: float = HORIZON, every: float = EVERY):
        self.book = Driver(told, "back")          # only keeps the list of cars it has been told about
        self.horizon, self.every = horizon, every
        self.current = (V_MAX, False)
        self.since = np.inf
        self.rollouts = 0

    @property
    def asked(self):
        return self.book.asked

    def _plans(self, env: ClosingLane):
        vline = float(np.mean(env.v[env.line]))
        speeds = [V_SLOW, 8.0, vline - 2.0, vline, vline + 2.0, 16.0, V_MAX]
        return [(s, press) for s in speeds for press in (True, False)]

    def _score(self, env: ClosingLane, plan) -> float:
        im = imagine(env, self.book.known)
        self.rollouts += 1
        for _ in range(int(round(self.horizon / DT))):
            if im.done or im.moving_over:
                break
            im.step(*plan)
        return finish_with_fallback(im)

    def _score_all(self, env: ClosingLane, plans) -> list:
        return [self._score(env, p) for p in plans]

    def act(self, env: ClosingLane):
        self.book._update_known(env)
        if self.since >= self.every - 1e-9:
            plans = self._plans(env)
            scores = self._score_all(env, plans)
            self.current = plans[int(np.argmax(scores))]
            self.scores = scores                          # read by the request learner
            self.since = 0.0
        self.since += DT
        return self.current


def run_planner(seed: int, planner: Planner, config: dict | None = None) -> dict:
    env = ClosingLane(seed, config)
    while not env.done:
        if env.moving_over:
            env.step(V_MAX, True)
        else:
            env.step(*planner.act(env))
    return dict(score=env.score(), time=env.t, crashed=env.crashed, timeout=(not env.moving_over) or env.t >= 70.0,
                place=env.place(), back=env.place() == len(env.line), line_crash=env.line_crash,
                asked=planner.asked, n_leave=int(env.leaves.sum()), rollouts=planner.rollouts)
