"""CornerEnv: a city corner where buildings hide both side streets (rough prototype).

The ego rolls up from the south at a yield sign and goes straight across. Buildings on all
four corners hide the west and east streets until the car is almost at the edge of the cross
road. It can find out what is coming in three ways:

* look: slow down and nose up to the edge, where the view opens (costs time);
* roll through blind (risk);
* ask a connected car in the west street, in the east street, or on the opposite approach.
  Each answers with what it can see of both side streets from where it is.

Reuses the road, vehicles, line of sight and request pricing of ``BlindTurnEnv``; that
environment is not changed. Design and the check it is judged by: docs/DECISIONS.md, Nov 22.

Action: MultiDiscrete([3, 4])
    drive   0 stop | 1 creep | 2 go
    request 0 none | 1 a car in the west street | 2 a car in the east street | 3 a car opposite
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .env import DRIVE, DRIVE_SPEED, BlindTurnEnv, BlindTurnRoad, Ego
from .geometry import point_in_rect, visible
from .road import ACCESS, HALF_BOX, LANE_WIDTH

CORNER_CONFIG = {
    "setback": (2.5, 5.0),          # building line behind the curb [m], drawn per episode
    "start": 40.0,                  # ego start: metres before the yield line, at "go" speed
    "payload": 64,                  # bits per reply
    "grid_x": (-64.0, 64.0),
    "grid_y": (-40.0, 40.0),
}

REQUESTS = ("none", "west", "east", "opposite")
TARGETS = REQUESTS[1:]
STREETS = ("west", "east")
EGO_X = 1.5 * LANE_WIDTH            # the ego's lane centre
# Where the ego's path crosses each side street's through lane, which way its traffic comes
# from, how far that lane reaches, and the lanes that carry it.
CONFLICT = {"west": np.array([EGO_X, 1.5 * LANE_WIDTH]), "east": np.array([EGO_X, -1.5 * LANE_WIDTH])}
UPSTREAM = {"west": np.array([-1.0, 0.0]), "east": np.array([1.0, 0.0])}
STREET_END = {"west": HALF_BOX + ACCESS + EGO_X, "east": HALF_BOX + ACCESS - EGO_X}
INBOUND = {"west": ("o1R", "i1R"), "east": ("o3R", "i3R")}
CAR_PAST = 4.0                      # a car this far beyond the crossing point no longer matters [m]
OPPOSITE_STOP = -HALF_BOX + 0.3     # where a car waiting opposite stops (y of its centre): mirrors the ego
SAMPLE = 2.0                        # spacing of the points used to measure how far a viewer sees [m]


class CornerEnv(BlindTurnEnv):
    def __init__(self, config: dict | None = None, render_mode: str | None = None):
        super().__init__({**CORNER_CONFIG, **(config or {})}, render_mode)
        self.vec_dim = 6 + 4 * len(STREETS) + len(TARGETS) * (3 + 3 * len(STREETS))
        self.observation_space = spaces.Dict({
            "grid": spaces.Box(-1.5, 1.5, (4, self.ny, self.nx), np.float32),
            "vec": spaces.Box(-5.0, 5.0, (self.vec_dim,), np.float32),
        })
        self.action_space = spaces.MultiDiscrete([len(DRIVE), len(REQUESTS)])
        self.sample_d = {s: np.arange(0.0, STREET_END[s] + 1e-6, SAMPLE) for s in STREETS}
        self.sample_pts = {s: CONFLICT[s] + self.sample_d[s][:, None] * UPSTREAM[s] for s in STREETS}

    # ------------------------------------------------------------------ setup
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        gym.Env.reset(self, seed=seed)
        c, rng = self.config, self.np_random
        names = list(c["densities"])
        if c["density"]:
            self.density = c["density"]
        else:
            w = np.array([c["densities"][n]["weight"] for n in names])
            self.density = names[rng.choice(len(names), p=w / w.sum())]
        self.ctx = c["densities"][self.density]
        self.cost = c["cost"] if c["cost"] is not None else float(rng.choice(c["cost_levels"]))
        self.delay = int(rng.integers(c["delay_steps"][0], c["delay_steps"][1] + 1))
        self.setback = float(rng.uniform(*c["setback"]))
        off = 2 * LANE_WIDTH + self.setback + ACCESS / 2
        self.buildings = [(np.array([sx * off, sy * off]), ACCESS, ACCESS, 0.0)
                          for sx in (-1, 1) for sy in (-1, 1)]
        self.time, self.steps, self.next_vid = 0.0, 0, 0
        self.road = BlindTurnRoad(network=self.network, np_random=rng)
        self.messages = {t: None for t in TARGETS}
        self.pending: list[tuple[int, str]] = []
        self.known_vid = None
        self.log = {"requests": 0, "bits": 0, "paid": 0.0, "replies": 0,
                    "by_target": dict.fromkeys(TARGETS, 0), "request_times": []}
        self.last_requests: list[tuple[str, bool]] = []

        lane = self.road.network.get_lane(("o0R", "i0R", 0))
        long = ACCESS - c["start"]
        self.ego = Ego(self.road, lane.position(long, 0), heading=lane.heading_at(long), speed=DRIVE_SPEED[2])
        self.ego.plan_route_to("x2O")
        self.ego.target_speed = DRIVE_SPEED[2]
        self.road.vehicles.append(self.ego)
        self.road.ego = self.ego
        # Both side streets and the opposite approach carry the same kind of traffic. Cars are
        # placed on the way in and on the way out, as if the streams had been running.
        for corner in (1, 3, 2):
            self._populate(f"o{corner}R", self.ctx["cross_rate"], lambda long, k=corner: self._spawn_cross(k, long))
            self._populate("out", self.ctx["cross_rate"], lambda long, k=corner: self._spawn_out(k, long))
        self.done_reason = None
        return self._observe(), self._info()

    def _spawn_out(self, corner: int, long: float):
        """A car from approach ``corner`` that has already crossed and is driving away."""
        out = (corner + 2) % 4
        lane_index = (f"e{out}O", f"x{out}O", 0)
        if not self._clear_of(lane_index, long, 15.0):
            return
        speed = 9.0 + self.np_random.normal()
        self._npc(lane_index, long, speed, f"x{out}O", "cross",
                  connected=bool(self.np_random.uniform() < self.config["p_cross_connected"]),
                  yields=bool(self.np_random.uniform() < self.config["p_cross_attentive"]), base_speed=speed)

    # --------------------------------------------------------------- behaviors
    def _apply_behaviors(self):
        """Cars on the opposite approach also have a yield sign: they wait with their nose at the
        edge of the cross road (where the ego stops to look) until both streams leave a gap.
        HighwayEnv's own right-of-way rule alone let them drive into cross traffic."""
        super()._apply_behaviors()
        for v in self.road.vehicles:
            if v is self.ego or v.lane_index[0] not in ("o2R", "i2R") or getattr(v, "crossing", False):
                continue
            to_stop = OPPOSITE_STOP - v.position[1]
            if to_stop > v.speed ** 2 / 12.0 + v.speed / 15.0 + 0.5:
                continue                          # still far enough to decide later
            need = (max(to_stop, 0.0) + 23.2) / max(v.speed, 4.5) + 1.0
            gap = True
            for s in STREETS:
                for u in self.road.vehicles:
                    if u.lane_index[0] in INBOUND[s]:
                        d = float((u.position[0] - v.position[0]) * UPSTREAM[s][0])
                        if d > -CAR_PAST and max(d - 4.0, 0.0) / max(u.speed, 6.0) < need:
                            gap = False
            if gap:
                v.crossing = True
            else:
                v.target_speed = 0.0

    # -------------------------------------------------------------- geometry
    def _rects(self, exclude=()) -> list:
        return super()._rects(exclude) + self.buildings

    def ego_progress(self) -> float:
        """Distance travelled past the yield line [m] (the ego drives straight north)."""
        return float(HALF_BOX - self.ego.position[1])

    def street_cars(self, street: str) -> list:
        """(distance to the ego's path, car) for cars still coming down a side street, nearest first."""
        out = []
        for v in self.road.vehicles:
            if v is not self.ego and v.lane_index[0] in INBOUND[street]:
                d = float((v.position - CONFLICT[street]) @ UPSTREAM[street])
                if d > -CAR_PAST:
                    out.append((d, v))
        return sorted(out, key=lambda t: t[0])

    def view(self, viewer, rects: list | None = None) -> dict:
        """What ``viewer`` can vouch for in each side street.

        Returns {street: (extent, car)}: the lane is seen to be empty from the ego's path out to
        ``extent`` metres; ``car`` is (distance, speed) of a car at the end of that stretch, or
        None if the stretch ends where the view does.
        """
        if rects is None:
            rects = self._rects(exclude=(viewer,))
        eye = self._eye(viewer)
        out = {}
        for s in STREETS:
            vis = visible(eye, self.sample_pts[s], rects)
            extent = STREET_END[s] if vis.all() else float(self.sample_d[s][np.argmin(vis)])
            car = None
            for d, v in self.street_cars(s):
                if d > extent + 3.0:
                    break
                if v is viewer or self.can_see(viewer, v, rects):
                    car, extent = (d, float(v.speed)), min(extent, max(d, 0.0))
                    break
            out[s] = (extent, car)
        return out

    def witness(self, target: str):
        """The connected car nearest the intersection in the named street, if any is in range."""
        best, best_d = None, self.config["witness_range"]
        for v in self.road.vehicles:
            if v is self.ego or not getattr(v, "connected", False):
                continue
            x, y = v.position
            where = "west" if x < -HALF_BOX else "east" if x > HALF_BOX else "opposite" if y < -HALF_BOX else None
            d = float(np.hypot(x, y))
            if where == target and d < best_d:
                best, best_d = v, d
        return best

    # ---------------------------------------------------------------- stepping
    def step(self, action):
        drive, req = int(action[0]), int(action[1])
        c = self.config
        reward = c["rewards"]["step"]
        self.ego.target_speed = DRIVE_SPEED[drive]
        reward -= self._send_request(REQUESTS[req])

        n_sub = c["simulation_frequency"] // c["policy_frequency"]
        dt = 1.0 / c["simulation_frequency"]
        for _ in range(n_sub):
            self._apply_behaviors()
            self.road.act()
            self.road.step(dt)
            self.time += dt
            if self.ego.crashed:
                break
        self.steps += 1

        step_s = 1.0 / c["policy_frequency"]
        for corner in (1, 3, 2):
            if self.np_random.uniform() < self.ctx["cross_rate"] * step_s:
                self._spawn_cross(corner)
        self.road.vehicles = [v for v in self.road.vehicles if v is self.ego or not (
            v.lane_index[0].startswith("x")
            or (v.lane_index[0].startswith("e") and v.lane.local_coordinates(v.position)[0] > ACCESS - 10))]

        for t in TARGETS:
            if self.messages[t] is not None:
                self.messages[t]["age"] += 1
        reward -= self._deliver()

        terminated, truncated = False, False
        if self.ego.crashed:
            reward += c["rewards"]["crash"]
            terminated, self.done_reason = True, "crash"
        elif self.ego.lane_index[0] == "e2O" and self.ego.lane.local_coordinates(self.ego.position)[0] > 10:
            reward += c["rewards"]["arrive"]
            terminated, self.done_reason = True, "arrive"
        elif self.time >= c["duration"]:
            reward += c["rewards"]["timeout"]
            truncated, self.done_reason = True, "timeout"
        return self._observe(), float(reward), terminated, truncated, self._info()

    # ---------------------------------------------------------- communication
    def _deliver(self) -> float:
        cost, still = 0.0, []
        for due, target in self.pending:
            if due > self.steps:
                still.append((due, target))
                continue
            w = self.witness(target)
            if w is not None:           # nobody there: the request cost its header and gets no reply
                bits = self.config["payload"]
                self.log["bits"] += bits
                self.log["replies"] += 1
                self.log["paid"] += self.cost * bits / 100.0
                cost += self.cost * bits / 100.0
                self.messages[target] = {"age": 0, **self.view(w)}
        self.pending = still
        return cost

    # ------------------------------------------------------------ observation
    def _observe(self) -> dict:
        c = self.config
        rects = self._rects(exclude=(self.ego,))
        vis_cells = visible(self._eye(self.ego), self.cell_centers, rects)
        grid = np.zeros((4, self.ny * self.nx), np.float32)
        grid[3] = (~vis_cells).astype(np.float32)
        self.visible_vehicles = []
        for v in self.road.vehicles:
            if v is self.ego or not self.can_see(self.ego, v, rects):
                continue
            self.visible_vehicles.append(v)
            inside = point_in_rect(self.cell_centers, (v.position, v.LENGTH + 1.0, v.WIDTH + 1.0, v.heading))
            grid[0, inside] = 1.0
            grid[1, inside] = v.velocity[0] / 12.0
            grid[2, inside] = v.velocity[1] / 12.0
            grid[3, inside] = 0.0
        self.own_view = self.view(self.ego, rects)

        def street_fields(view):
            out = []
            for s in STREETS:
                extent, car = view[s]
                out += [extent / 100.0, float(car is not None), (car[1] if car else 0.0) / 12.0]
            return out

        vec = [self.ego.speed / 10.0, self.ego_progress() / 40.0, self.time / c["duration"], self.cost,
               float(self.ego_progress() > 0.5), 0.0]
        for s in STREETS:
            extent, car = self.own_view[s]
            vec += [extent / 100.0, float(car is not None), (car[0] if car else 0.0) / 100.0,
                    (car[1] if car else 0.0) / 12.0]
        pending = {t for _, t in self.pending}
        for t in TARGETS:
            m = self.messages[t]
            vec += [float(m is not None), min(m["age"], 50) / 10.0 if m else 0.0, float(t in pending)]
            vec += street_fields(m) if m else [0.0] * (3 * len(STREETS))
        self.last_obs = {"grid": grid.reshape(4, self.ny, self.nx), "vec": np.array(vec, np.float32)}
        return self.last_obs

    def _info(self) -> dict:
        return {"density": self.density, "cost": self.cost, "delay": self.delay, "setback": self.setback,
                "time": self.time, "reason": self.done_reason, **self.log,
                "wrecks": sum(bool(v.crashed) for v in self.road.vehicles if v is not self.ego)}

    def oracle(self) -> dict:
        """Ground truth, for the free-full-information baseline and the cheating rule only."""
        return {s: [(d, float(v.speed)) for d, v in self.street_cars(s)] for s in STREETS}
