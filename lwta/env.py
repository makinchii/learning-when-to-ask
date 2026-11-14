"""BlindTurn: an unprotected left turn where the view of oncoming traffic is blocked.

The ego car approaches from the south and turns left (west). A truck waiting to
turn left from the north blocks the ego's view of the north through lane, where
a hidden car may be coming. The ego can find out what's behind the truck in
three ways:

* wait: the truck leaves at a random time and the view clears;
* creep: edging forward widens the view but exposes the car;
* ask: query a connected vehicle; replies arrive after a delay and cost bits.

Built on HighwayEnv's road, lanes and vehicle models. The environment loop,
observations, communication and behaviors are our own.

Action: MultiDiscrete([3, 6])
    drive   0 stop | 1 creep | 2 go
    request 0 none | 1 truck | 2 broadcast to the hidden lane | 3 the hidden car
            (directed; needs its ID) | 4 a west cross-traffic car | 5 an east one
"""

from __future__ import annotations

import copy

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from highway_env.road.regulation import RegulatedRoad
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.controller import ControlledVehicle

from .geometry import Rect, point_in_rect, visible
from .road import ACCESS, HALF_BOX, LANE_WIDTH, build_network

DEFAULT_CONFIG = {
    "policy_frequency": 5,
    "simulation_frequency": 15,
    "duration": 25.0,                        # [s]
    # Traffic context: probability a hidden car exists, cross-traffic spawn rate
    # (per decision step per approach), and how often each context is drawn.
    "densities": {
        "light": {"hidden_p": 0.25, "cross_rate": 0.04, "weight": 1 / 3},
        "medium": {"hidden_p": 0.5, "cross_rate": 0.08, "weight": 1 / 3},
        "heavy": {"hidden_p": 0.8, "cross_rate": 0.14, "weight": 1 / 3},
    },
    "density": None,                          # force a context by name
    "hidden_arrival": (2.0, 14.0),            # hidden car reaches the stop line [s]
    "hidden_speed": (8.0, 11.0),
    "p_hidden_connected": 0.5,
    "p_cross_connected": 0.5,
    "p_yield": 0.5,
    "p_switch": 0.01,                         # intent flip chance per decision step
    "switch_boost_after_truck": 3.0,
    "truck_depart": (2.0, 20.0),              # [s]
    "truck_offset": (0.0, 6.0),               # gap between truck front and stop line [m]
    "p_second_occluder": 0.3,
    "delay_steps": (3, 7),                    # reply delay in decision steps (0.6-1.4 s)
    "cost_levels": [0.0, 0.05, 0.1, 0.2, 0.5, 1.0],
    "cost": None,                             # force a cost level
    "header_bits": {"direct": 100, "broadcast": 200},
    "payload_bits": {"truck": 64, "lane": 32, "west": 64, "east": 64},
    "truck_range": 60.0,
    "witness_range": 70.0,
    "rewards": {"arrive": 1.0, "crash": -5.0, "timeout": -1.0, "step": -0.01},
    # Observation grid (world frame): x, y extents and cell size [m]
    "grid_x": (-40.0, 24.0),
    "grid_y": (-60.0, 20.0),
    "cell": 2.0,
}

DRIVE = ("stop", "creep", "go")
DRIVE_SPEED = (0.0, 2.0, 8.0)
REQUESTS = ("none", "truck", "lane", "car", "west", "east")
SLOTS = ("truck", "lane", "west", "east")
SLOT_OF = {"truck": "truck", "lane": "lane", "car": "lane", "west": "west", "east": "east"}
SLOT_FIELDS = 8   # has_info, age, pending, present, dist, speed, yields, extra
EGO_ROUTE_END = "x1I"


class RouteLaneTracking:
    """Faster lane lookup: only check the current lane and the next lanes on the route.

    HighwayEnv's default scans every lane in the network on every physics step.
    """

    def on_state_update(self) -> None:
        if not self.road:
            return
        net = self.road.network
        candidates = [self.lane_index] + [(a, b, 0) for a, b, _ in (self.route or [])[:2]]
        best = min(candidates, key=lambda i: net.get_lane(i).distance_with_heading(self.position, self.heading))
        self.lane_index = best
        self.lane = net.get_lane(best)


class Ego(RouteLaneTracking, ControlledVehicle):
    """The ego car: follows its route, speed set by the drive action."""

    ACC_LIMITS = (-6.0, 3.0)

    def act(self, action=None):
        self.follow_road()
        acc = float(np.clip(self.speed_control(self.target_speed), *self.ACC_LIMITS))
        steer = float(np.clip(self.steering_control(self.target_lane_index),
                              -self.MAX_STEERING_ANGLE, self.MAX_STEERING_ANGLE))
        super(ControlledVehicle, self).act({"steering": steer, "acceleration": acc})


class NPC(RouteLaneTracking, IDMVehicle):
    """A scripted vehicle with a role, a driver type and a connection flag."""

    DISTANCE_WANTED = 7.0
    COMFORT_ACC_MAX = 4.0
    COMFORT_ACC_MIN = -4.0

    vid: int = -1
    role: str = "traffic"          # hidden | truck | van | cross
    yields: bool = True
    connected: bool = False
    depart_time: float = np.inf
    base_speed: float = 9.0


class BlindTurnRoad(RegulatedRoad):
    """HighwayEnv right-of-way rules between NPCs; the ego is never forced to yield."""

    def __init__(self, *args, ego=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ego = ego

    def enforce_road_rules(self) -> None:
        for v in self.vehicles:
            if getattr(v, "is_yielding", False):
                v.is_yielding = False
        npcs = [v for v in self.vehicles if isinstance(v, NPC)]
        for i in range(len(npcs) - 1):
            for j in range(i + 1, len(npcs)):
                a, b = npcs[i], npcs[j]
                if self.is_conflict_possible(a, b):
                    y = self.respect_priorities(a, b)
                    if y is not None:
                        y.is_yielding = True


class BlindTurnEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 5}

    def __init__(self, config: dict | None = None, render_mode: str | None = None):
        self.config = copy.deepcopy(DEFAULT_CONFIG)
        if config:
            self.config.update(config)
        self.render_mode = render_mode
        c = self.config
        self.nx = int((c["grid_x"][1] - c["grid_x"][0]) / c["cell"])
        self.ny = int((c["grid_y"][1] - c["grid_y"][0]) / c["cell"])
        xs = c["grid_x"][0] + c["cell"] * (np.arange(self.nx) + 0.5)
        ys = c["grid_y"][0] + c["cell"] * (np.arange(self.ny) + 0.5)
        gx, gy = np.meshgrid(xs, ys)
        self.cell_centers = np.stack([gx.ravel(), gy.ravel()], axis=1)
        self.vec_dim = 6 + len(SLOTS) * SLOT_FIELDS
        self.observation_space = spaces.Dict({
            "grid": spaces.Box(-1.5, 1.5, (4, self.ny, self.nx), np.float32),
            "vec": spaces.Box(-5.0, 5.0, (self.vec_dim,), np.float32),
        })
        self.action_space = spaces.MultiDiscrete([len(DRIVE), len(REQUESTS)])
        self.network = build_network()
        self._renderer = None

    # ------------------------------------------------------------------ setup
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        c = self.config
        rng = self.np_random
        names = list(c["densities"])
        if c["density"]:
            self.density = c["density"]
        else:
            w = np.array([c["densities"][n]["weight"] for n in names])
            self.density = names[rng.choice(len(names), p=w / w.sum())]
        self.ctx = c["densities"][self.density]
        self.cost = c["cost"] if c["cost"] is not None else float(rng.choice(c["cost_levels"]))
        self.delay = int(rng.integers(c["delay_steps"][0], c["delay_steps"][1] + 1))
        self.time = 0.0
        self.steps = 0
        self.next_vid = 0
        self.road = BlindTurnRoad(network=self.network, np_random=rng)
        self.messages = {s: None for s in SLOTS}
        self.pending: list[tuple[int, str]] = []
        self.car_known = False
        self.log = {"requests": 0, "bits": 0, "cost": 0.0, "by_target": dict.fromkeys(REQUESTS[1:], 0),
                    "request_times": []}
        self.last_requests: list[tuple[str, bool]] = []   # for rendering

        self._make_ego()
        self._make_truck()
        self._make_hidden()
        self._make_cross_initial()
        self.road.ego = self.ego
        self.done_reason = None
        return self._observe(), self._info()

    def _npc(self, lane_index, longitudinal, speed, dest, role, **attrs) -> NPC:
        v = NPC.make_on_lane(self.road, lane_index, longitudinal=longitudinal, speed=speed)
        v.plan_route_to(dest)
        v.vid = self.next_vid
        self.next_vid += 1
        v.role = role
        for k, val in attrs.items():
            setattr(v, k, val)
        v.target_speed = v.base_speed
        self.road.vehicles.append(v)
        return v

    def _make_ego(self):
        lane = self.road.network.get_lane(("o0L", "i0L", 0))
        long = ACCESS - 20.0
        self.ego = Ego(self.road, lane.position(long, 0), heading=lane.heading_at(long), speed=5.0)
        self.ego.plan_route_to(EGO_ROUTE_END)
        self.ego.target_speed = 5.0
        self.road.vehicles.append(self.ego)

    def _make_truck(self):
        c, rng = self.config, self.np_random
        offset = rng.uniform(*c["truck_offset"])
        long = ACCESS - 5.0 - offset
        self.truck = self._npc(("o2L", "i2L", 0), long, 0.0, "x3I", "truck", connected=True,
                               depart_time=float(rng.uniform(*c["truck_depart"])), base_speed=6.0)
        self.truck.LENGTH, self.truck.WIDTH = 10.0, 2.5
        self.van = None
        if rng.uniform() < c["p_second_occluder"]:
            self.van = self._npc(("o2L", "i2L", 0), long - 10.0 - 1.5, 0.0, "x3I", "van",
                                 depart_time=self.truck.depart_time + 1.5, base_speed=6.0)
            self.van.LENGTH, self.van.WIDTH = 7.0, 2.3

    def _make_hidden(self):
        c, rng = self.config, self.np_random
        self.hidden = None
        if rng.uniform() >= self.ctx["hidden_p"]:
            return
        speed = rng.uniform(*c["hidden_speed"])
        arrival = rng.uniform(*c["hidden_arrival"])
        long = max(0.0, ACCESS - speed * arrival)
        yields = bool(rng.uniform() < c["p_yield"])
        self.hidden = self._npc(("o2R", "i2R", 0), long, speed, "x0O", "hidden",
                                connected=bool(rng.uniform() < c["p_hidden_connected"]),
                                yields=yields, base_speed=8.0 if yields else 11.0)

    def _make_cross_initial(self):
        for c in (1, 3):
            for long in self.np_random.uniform(0, 60, size=self.np_random.integers(0, 3)):
                self._spawn_cross(c, long)

    def _spawn_cross(self, corner: int, long: float = 0.0):
        lane_index = (f"o{corner}R", f"i{corner}R", 0)
        lane = self.road.network.get_lane(lane_index)
        pos = lane.position(long, 0)
        if any(np.linalg.norm(v.position - pos) < 15 for v in self.road.vehicles):
            return
        dest = f"x{(corner + 2) % 4}O"
        self._npc(lane_index, long, 9.0 + self.np_random.normal(), dest, "cross",
                  connected=bool(self.np_random.uniform() < self.config["p_cross_connected"]),
                  yields=False, base_speed=9.0 + self.np_random.normal())

    # -------------------------------------------------------------- geometry
    def _rects(self, exclude=()) -> list[Rect]:
        """Blocking rectangles. The truck is a cab and a trailer with a small gap."""
        rects = []
        for v in self.road.vehicles:
            if v in exclude:
                continue
            if getattr(v, "role", None) == "truck":
                u = np.array([np.cos(v.heading), np.sin(v.heading)])
                rects.append((v.position + u * 3.5, 3.0, v.WIDTH, v.heading))
                rects.append((v.position - u * 1.8, 6.4, v.WIDTH, v.heading))
            else:
                rects.append((v.position, v.LENGTH, v.WIDTH, v.heading))
        return rects

    def _eye(self, v) -> np.ndarray:
        u = np.array([np.cos(v.heading), np.sin(v.heading)])
        return v.position + u * (v.LENGTH / 2 - 1.0)

    def can_see(self, viewer, target, rects: list | None = None) -> bool:
        """Can viewer see any part of target? (The target's own box never blocks it.)"""
        pts = np.vstack([target.position, *self._corners(target)])
        if rects is None:
            rects = self._rects(exclude=(viewer,))
        return bool(visible(self._eye(viewer), pts, rects).any())

    @staticmethod
    def _corners(v) -> np.ndarray:
        u = np.array([np.cos(v.heading), np.sin(v.heading)])
        n = np.array([-u[1], u[0]])
        hl, hw = v.LENGTH / 2 - 0.2, v.WIDTH / 2 - 0.2
        return np.array([v.position + u * hl + n * hw, v.position + u * hl - n * hw,
                         v.position - u * hl - n * hw, v.position - u * hl + n * hw])

    # ---------------------------------------------------------------- stepping
    def ego_progress(self) -> float:
        """Distance along the route relative to the stop line [m]."""
        lane_from, _, _ = self.ego.lane_index
        long, _ = self.ego.lane.local_coordinates(self.ego.position)
        if lane_from.startswith("o"):
            return long - ACCESS
        if lane_from.startswith("i"):
            return long
        return (HALF_BOX + LANE_WIDTH / 2) * np.pi / 2 + long   # past the left-turn arc

    def ego_in_conflict(self) -> bool:
        return self.ego_progress() > -1.0

    def _apply_behaviors(self):
        for v in self.road.vehicles:
            if not isinstance(v, NPC):
                continue
            desired = v.base_speed
            if v.role in ("truck", "van") and self.time < v.depart_time:
                desired = 0.0
            if v.role == "hidden":
                # Hint: yielding drivers cover the brake approaching the intersection
                to_line = ACCESS - v.lane.local_coordinates(v.position)[0] if v.lane_index[0] == "o2R" else -1
                if v.yields and 0 <= to_line < 30:
                    desired = min(desired, 6.0)
                if v.yields and to_line > -4 and self.ego_in_conflict() and self.can_see(v, self.ego):
                    desired = 0.0
            if getattr(v, "is_yielding", False):
                desired = 0.0
            v.target_speed = desired

    def step(self, action):
        drive, req = int(action[0]), int(action[1])
        c = self.config
        reward = c["rewards"]["step"]
        self.ego.target_speed = DRIVE_SPEED[drive]
        reward -= self._send_request(REQUESTS[req])

        # Intent switching
        if self.hidden is not None:
            p = c["p_switch"] * (c["switch_boost_after_truck"] if self.time > self.truck.depart_time else 1.0)
            if self.np_random.uniform() < p:
                self.hidden.yields = not self.hidden.yields
                self.hidden.base_speed = 8.0 if self.hidden.yields else 11.0

        # Simulate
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

        # Traffic upkeep
        for corner in (1, 3):
            if self.np_random.uniform() < self.ctx["cross_rate"]:
                self._spawn_cross(corner)
        self._clear_vehicles()

        # Deliver replies and age messages
        for s in SLOTS:
            if self.messages[s] is not None:
                self.messages[s]["age"] += 1
        reward -= self._deliver()

        # Termination
        terminated, truncated = False, False
        if self.ego.crashed:
            reward += c["rewards"]["crash"]
            terminated, self.done_reason = True, "crash"
        elif self.ego.lane_index[0] == "e1I" and self.ego.lane.local_coordinates(self.ego.position)[0] > 10:
            reward += c["rewards"]["arrive"]
            terminated, self.done_reason = True, "arrive"
        elif self.time >= c["duration"]:
            reward += c["rewards"]["timeout"]
            truncated, self.done_reason = True, "timeout"
        return self._observe(), float(reward), terminated, truncated, self._info()

    def _clear_vehicles(self):
        keep = []
        for v in self.road.vehicles:
            if v is self.ego:
                keep.append(v)
                continue
            if v.lane_index[0].startswith("x") or (
                    v.lane_index[0].startswith("e")
                    and v.lane.local_coordinates(v.position)[0] > ACCESS - 10):
                if v.role in ("hidden", "truck", "van"):
                    keep.append(v)   # keep scenario actors so references stay valid
                continue
            keep.append(v)
        self.road.vehicles = keep

    # ---------------------------------------------------------- communication
    def _send_request(self, target: str) -> float:
        self.last_requests = []
        if target == "none":
            return 0.0
        c = self.config
        kind = "broadcast" if target == "lane" else "direct"
        bits = c["header_bits"][kind]
        self.log["requests"] += 1
        self.log["by_target"][target] += 1
        self.log["request_times"].append((self.time, target, self.ego_progress()))
        self.log["bits"] += bits
        cost = self.cost * bits / 100.0
        self.log["cost"] += cost
        slot = SLOT_OF[target]
        valid = not (target == "car" and not self.car_known)
        if valid and not any(p[1] == target for p in self.pending):
            self.pending.append((self.steps + self.delay, target))
        self.last_requests.append((target, valid))
        return cost

    def _deliver(self) -> float:
        cost = 0.0
        still = []
        for due, target in self.pending:
            if due > self.steps:
                still.append((due, target))
                continue
            reply = self._respond(target)
            if reply is not None:
                bits = self.config["payload_bits"][SLOT_OF[target]]
                self.log["bits"] += bits
                c = self.cost * bits / 100.0
                self.log["cost"] += c
                cost += c
                reply["age"] = 0
                reply["target"] = target
                self.messages[SLOT_OF[target]] = reply
        self.pending = still
        return cost

    def _lane_report(self, viewer, noisy: bool) -> dict:
        """What a viewer sees of the north through lane."""
        h = self.hidden
        rep = {"present": 0.0, "dist": 1.0, "speed": 0.0, "yields": 0.5, "extra": 0.0}
        if h is None or h.lane_index[0] not in ("o2R", "i2R"):
            return rep
        d_line = ACCESS - h.lane.local_coordinates(h.position)[0] if h.lane_index[0] == "o2R" else 0.0
        dist_to_viewer = np.linalg.norm(h.position - viewer.position)
        if not self.can_see(viewer, h):
            return rep
        if noisy:
            if dist_to_viewer > self.config["truck_range"]:
                return rep
            if self.np_random.uniform() < min(0.6, dist_to_viewer / 120.0):
                return rep
            d_line += self.np_random.normal(0, 0.5 + 0.03 * dist_to_viewer)
        rep.update(present=1.0, dist=float(np.clip(d_line / 60.0, 0, 1)), speed=h.speed / 12.0)
        self.car_known = True
        return rep

    def _respond(self, target: str) -> dict | None:
        if target == "truck":
            if self.truck.lane_index[0] not in ("o2L", "i2L"):
                rep = {"present": 0.0, "dist": 1.0, "speed": 0.0, "yields": 0.5, "extra": 0.0}
            else:
                rep = self._lane_report(self.truck, noisy=True)
            eta = max(0.0, self.truck.depart_time - self.time + self.np_random.normal(0, 1.0))
            rep["extra"] = float(np.clip(eta / 20.0, 0, 1))
            return rep
        if target in ("lane", "car"):
            h = self.hidden
            if h is None or not h.connected or h.lane_index[0] not in ("o2R", "i2R"):
                return None
            d_line = ACCESS - h.lane.local_coordinates(h.position)[0] if h.lane_index[0] == "o2R" else 0.0
            if target == "lane" and d_line > 90:
                return None
            self.car_known = True
            return {"present": 1.0, "dist": float(np.clip(d_line / 60.0, 0, 1)), "speed": h.speed / 12.0,
                    "yields": 1.0 if h.yields else 0.0, "extra": 0.0}
        corner = 1 if target == "west" else 3
        best, best_d = None, np.inf
        for v in self.road.vehicles:
            if isinstance(v, NPC) and v.role == "cross" and v.connected and v.lane_index[0] == f"o{corner}R":
                d = np.linalg.norm(v.position)
                if d < self.config["witness_range"] and d < best_d:
                    best, best_d = v, d
        if best is None:
            return None
        return self._lane_report(best, noisy=False)

    # ------------------------------------------------------------ observation
    def _observe(self) -> dict:
        c = self.config
        eye = self._eye(self.ego)
        rects = self._rects(exclude=(self.ego,))
        vis_cells = visible(eye, self.cell_centers, rects)
        grid = np.zeros((4, self.ny * self.nx), np.float32)
        grid[3] = (~vis_cells).astype(np.float32)
        self.visible_vehicles = []
        for v in self.road.vehicles:
            if v is self.ego or not self.can_see(self.ego, v, rects):
                continue
            self.visible_vehicles.append(v)
            inside = point_in_rect(self.cell_centers, (v.position, v.LENGTH + 1.0, v.WIDTH + 1.0, v.heading))
            if not inside.any():
                continue
            grid[0, inside] = 1.0
            grid[1, inside] = v.velocity[0] / 12.0
            grid[2, inside] = v.velocity[1] / 12.0
            grid[3, inside] = 0.0
            if v is self.hidden:
                self.car_known = True
        grid = grid.reshape(4, self.ny, self.nx)

        vec = np.zeros(self.vec_dim, np.float32)
        vec[0] = self.ego.speed / 10.0
        vec[1] = self.ego_progress() / 40.0
        vec[2] = self.time / c["duration"]
        vec[3] = self.cost
        vec[4] = float(self.ego_in_conflict())
        vec[5] = float(self.car_known)
        pending_slots = {SLOT_OF[t] for _, t in self.pending}
        for i, s in enumerate(SLOTS):
            o = 6 + i * SLOT_FIELDS
            m = self.messages[s]
            vec[o + 2] = float(s in pending_slots)
            if m is not None:
                vec[o] = 1.0
                vec[o + 1] = min(m["age"], 50) / 10.0
                vec[o + 3:o + 8] = [m["present"], m["dist"], m["speed"], m["yields"], m["extra"]]
        self.last_obs = {"grid": grid, "vec": vec}
        return self.last_obs

    def _info(self) -> dict:
        return {"density": self.density, "cost": self.cost, "delay": self.delay,
                "time": self.time, "reason": self.done_reason, **{k: v for k, v in self.log.items()}}

    # ----------------------------------------------------------------- oracle
    def oracle(self) -> dict:
        """Ground truth, for the free-full-information baseline only."""
        h = self.hidden
        state = {"truck_eta": max(0.0, self.truck.depart_time - self.time), "hidden": None}
        if h is not None and h.lane_index[0] in ("o2R", "i2R"):
            d_line = ACCESS - h.lane.local_coordinates(h.position)[0] if h.lane_index[0] == "o2R" else 0.0
            state["hidden"] = {"dist": d_line, "speed": h.speed, "yields": h.yields}
        return state

    # ----------------------------------------------------------------- render
    def render(self):
        from .render import Renderer
        if self._renderer is None:
            self._renderer = Renderer(self)
        return self._renderer.draw()
