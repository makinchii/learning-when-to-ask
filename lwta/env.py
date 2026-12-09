"""BlindTurn: an unprotected left turn where the view of oncoming traffic is blocked.

The ego car approaches from the south and turns left (west). A truck waiting to
turn left from the north blocks the ego's view of the north through lane, which
carries a stream of oncoming cars. The ego can find out what's behind the truck
in three ways:

* wait: the truck leaves at a random time and the view clears;
* creep: edging forward widens the view but exposes the car to cross traffic;
* ask: query a connected vehicle; replies arrive after a delay and cost bits.

Built on HighwayEnv's road, lanes and vehicle models. The environment loop,
observations, communication and behaviors are our own.

Action: MultiDiscrete([3, 6])
    drive   0 stop | 1 creep | 2 go
    request 0 none | 1 truck | 2 broadcast to the oncoming lane | 3 the next
            oncoming car (directed; needs its ID) | 4 a west cross-traffic car
            | 5 an east one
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
    "duration": 30.0,                         # [s]
    # Traffic context: oncoming arrivals per second in the occluded lane, and
    # eastbound cross-traffic arrivals per second (the stream the ego crosses first).
    "densities": {
        "light": {"oncoming_rate": 0.10, "cross_rate": 0.04, "weight": 1 / 3},
        "medium": {"oncoming_rate": 0.20, "cross_rate": 0.08, "weight": 1 / 3},
        "heavy": {"oncoming_rate": 0.30, "cross_rate": 0.12, "weight": 1 / 3},
    },
    "density": None,                          # force a context by name
    "oncoming_speed": (12.0, 15.0),           # ~27-34 mph
    "p_oncoming_connected": 0.5,
    "p_cross_connected": 0.5,
    "p_cross_attentive": 0.7,                 # cross drivers who brake early for a car in their path
    "p_yield": 0.3,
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
    "lane_query_range": 90.0,
    # Dec 1 blind-turn fixes, off by default so earlier checks reproduce exactly
    "reply_rng": False,                       # replies draw their own random numbers, not the world's
    "lane_nearest": False,                    # lane and car questions: only the first car in line answers
    "truck_misses": True,                     # the truck randomly misses cars it can see (up to half at 60 m)
    # Dec 3 look: a reply also carries what the answering car sees (the road it can see and the cars
    # on it), and the ego reads it as its own view for ``view_fresh`` steps
    "share_views": False,
    "view_fresh": 10,
    # Dec 4 look: ``far_reports`` a reported distance is not cut off at 60 m; ``relay`` the "car"
    # question goes to the second car in line, which reports the car in front of it (not its intent)
    "far_reports": False,
    "hidden_extra": 0.0,                      # metres added to the far end of the hidden lane (80 m without)
    "relay": False,
    # Dec 7 road A8, both off by default so earlier runs reproduce exactly. ``pin_parked``: the truck and the van
    # stand still while they wait (without it the van creeps back about 2 m and turns: HighwayEnv's car-following
    # at a target speed of zero). ``absent``: neighbours the hand-written asking rules know are not there; the
    # learner is not told and a question to one is still charged.
    "pin_parked": False,
    "absent": (),
    # Dec 8 road A9, off by default: the chance, for the west and for the east stop line each, that a car stands
    # there for the whole episode. It answers the "west" / "east" question like any cross-street car.
    "p_waiting": 0.0,
    # Dec 8 road A10, 1 by default: how many times the bits of any other direct message the truck's question and
    # its answer cost.
    "truck_bits_x": 1,
    # Dec 8 road A11, off by default: an empty hidden-lane broadcast (no car within lane_query_range) replies "no car"
    # instead of returning nothing and leaving a stale reply in the slot.
    "lane_empty_reply": False,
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
ONCOMING_LANES = ("o2R", "i2R")
LEFT_ARC = (HALF_BOX + LANE_WIDTH / 2) * np.pi / 2
EMPTY_REPORT = {"present": 0.0, "dist": 1.0, "speed": 0.0, "yields": 0.5, "extra": 0.0}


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

    ACC_LIMITS = (-6.0, 2.5)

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
    role: str = "traffic"          # oncoming | truck | van | cross
    yields: bool = True
    connected: bool = False
    depart_time: float = np.inf
    base_speed: float = 9.0


class BlindTurnRoad(RegulatedRoad):
    """HighwayEnv right-of-way rules between NPCs; the ego is never forced to yield.

    Inattentive drivers (assertive oncoming, inattentive cross traffic) don't
    react to the ego in their lane until it is within ``INATTENTIVE_RANGE``.
    HighwayEnv's IDM otherwise brakes smoothly for anything on its lane from far
    away, which made blind turns almost free of risk.
    """

    INATTENTIVE_RANGE = 6.0
    ego = None

    def neighbour_vehicles(self, vehicle, lane_index=None):
        ego = self.ego
        if (isinstance(vehicle, NPC) and not vehicle.yields and ego is not None and ego in self.vehicles
                and np.linalg.norm(ego.position - vehicle.position) > self.INATTENTIVE_RANGE):
            i = self.vehicles.index(ego)
            self.vehicles.pop(i)
            try:
                return super().neighbour_vehicles(vehicle, lane_index)
            finally:
                self.vehicles.insert(i, ego)
        return super().neighbour_vehicles(vehicle, lane_index)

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


def to_stop_line(v) -> float:
    """Distance from an oncoming car to its stop line (negative once inside the box)."""
    if v.lane_index[0] == "o2R":
        return ACCESS + getattr(v.lane, "extra", 0.0) - v.lane.local_coordinates(v.position)[0]
    return -v.lane.local_coordinates(v.position)[0]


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
        self.network = build_network(c["hidden_extra"])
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
        self.views: dict[str, dict] = {}        # slot -> the answering car's view (share_views)
        self.viewer = None
        self.known_vid: int | None = None
        self.log = {"requests": 0, "bits": 0, "paid": 0.0, "by_target": dict.fromkeys(REQUESTS[1:], 0),
                    "request_times": []}
        self.last_requests: list[tuple[str, bool]] = []

        self._make_ego()
        self._make_truck()
        self._populate(ONCOMING_LANES[0], self.ctx["oncoming_rate"], self._spawn_oncoming, c["hidden_extra"])
        self._populate("o1R", self.ctx["cross_rate"], lambda long: self._spawn_cross(1, long))
        self._populate("o3R", self.ctx["cross_rate"], lambda long: self._spawn_cross(3, long))
        self.waiting = {}
        if c["p_waiting"] > 0:
            for target, corner in (("west", 1), ("east", 3)):
                if rng.uniform() < c["p_waiting"]:
                    self.waiting[target] = self._npc((f"o{corner}R", f"i{corner}R", 0), ACCESS - 3.0, 0.0, f"x{(corner + 2) % 4}O",
                                                     "cross", connected=bool(rng.uniform() < c["p_cross_connected"]), base_speed=0.0)
        self.reply_random = np.random.default_rng(rng.integers(2**63)) if c["reply_rng"] else rng
        self.done_reason = None
        return self._observe(), self._info()

    def _populate(self, lane_from: str, rate: float, spawn, extra: float = 0.0):
        """Place vehicles along an approach as if the stream had been running."""
        long = 0.0
        while True:
            long += self.np_random.exponential(10.0 / max(rate, 1e-6)) if rate > 0 else np.inf
            if long > ACCESS + extra - 15:
                break
            spawn(long)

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

    def _clear_of(self, lane_index, long, gap=12.0) -> bool:
        pos = self.road.network.get_lane(lane_index).position(long, 0)
        return all(np.linalg.norm(v.position - pos) > gap for v in self.road.vehicles)

    def _make_ego(self):
        lane = self.road.network.get_lane(("o0L", "i0L", 0))
        long = ACCESS - 3.0           # waiting at the stop line, from a standstill
        self.ego = Ego(self.road, lane.position(long, 0), heading=lane.heading_at(long), speed=0.0)
        self.ego.plan_route_to(EGO_ROUTE_END)
        self.ego.target_speed = 0.0
        self.road.vehicles.append(self.ego)
        self.road.ego = self.ego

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

    def _spawn_oncoming(self, long: float = 0.0):
        c, rng = self.config, self.np_random
        lane_index = ("o2R", "i2R", 0)
        if not self._clear_of(lane_index, long):
            return
        yields = bool(rng.uniform() < c["p_yield"])
        speed = rng.uniform(*c["oncoming_speed"])
        self._npc(lane_index, long, speed, "x0O", "oncoming",
                  connected=bool(rng.uniform() < c["p_oncoming_connected"]),
                  yields=yields, base_speed=speed if yields else speed + 1.5)

    def _spawn_cross(self, corner: int, long: float = 0.0):
        lane_index = (f"o{corner}R", f"i{corner}R", 0)
        if not self._clear_of(lane_index, long, 15.0):
            return
        speed = 9.0 + self.np_random.normal()
        self._npc(lane_index, long, speed, f"x{(corner + 2) % 4}O", "cross",
                  connected=bool(self.np_random.uniform() < self.config["p_cross_connected"]),
                  yields=bool(self.np_random.uniform() < self.config["p_cross_attentive"]),
                  base_speed=speed)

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

    @staticmethod
    def _eye(v) -> np.ndarray:
        u = np.array([np.cos(v.heading), np.sin(v.heading)])
        return v.position + u * (v.LENGTH / 2 - 1.0)

    @staticmethod
    def _corners(v) -> np.ndarray:
        u = np.array([np.cos(v.heading), np.sin(v.heading)])
        n = np.array([-u[1], u[0]])
        hl, hw = v.LENGTH / 2 - 0.2, v.WIDTH / 2 - 0.2
        return np.array([v.position + u * hl + n * hw, v.position + u * hl - n * hw,
                         v.position - u * hl - n * hw, v.position - u * hl + n * hw])

    def can_see(self, viewer, target, rects: list | None = None) -> bool:
        """Can viewer see any part of target? (The target's own box never blocks it.)"""
        pts = np.vstack([target.position, *self._corners(target)])
        if rects is None:
            rects = self._rects(exclude=(viewer,))
        return bool(visible(self._eye(viewer), pts, rects).any())

    def oncoming(self) -> list:
        """Oncoming cars that haven't yet passed the ego's path, nearest first."""
        cars = [v for v in self.road.vehicles
                if getattr(v, "role", None) == "oncoming" and v.lane_index[0] in ONCOMING_LANES
                and to_stop_line(v) > -14.0]
        return sorted(cars, key=to_stop_line)

    @property
    def hidden(self):
        """The next oncoming car (used by the renderer and the oracle)."""
        cars = self.oncoming()
        return cars[0] if cars else None

    # ---------------------------------------------------------------- stepping
    def ego_progress(self) -> float:
        """Distance along the route relative to the stop line [m]."""
        lane_from = self.ego.lane_index[0]
        long = self.ego.lane.local_coordinates(self.ego.position)[0]
        if lane_from.startswith("o"):
            return long - ACCESS
        if lane_from.startswith("i"):
            return long
        return LEFT_ARC + long

    def ego_in_conflict(self) -> bool:
        return self.ego_progress() > -1.0

    def _obstructed(self, v) -> bool:
        """Is the ego physically in v's path ahead, close enough for v to react?

        Attentive drivers react from 30 m out. Assertive oncoming drivers and
        inattentive cross-traffic drivers react only from 4 m, which is
        too late to stop.
        """
        u = np.array([np.cos(v.heading), np.sin(v.heading)])
        rel = self.ego.position - v.position
        ahead, lateral = rel @ u, abs(rel @ np.array([-u[1], u[0]]))
        reach = 30.0 if v.yields else 4.0
        return 0 < ahead < reach and lateral < 3.2

    def _apply_behaviors(self):
        rects = None
        for v in self.road.vehicles:
            if not isinstance(v, NPC):
                continue
            desired = v.base_speed
            if v.role in ("truck", "van") and self.time < v.depart_time:
                desired = 0.0
            if v.role in ("oncoming", "cross") and self._obstructed(v):
                rects = rects if rects is not None else self._rects()
                if self.can_see(v, self.ego, [r for r in rects if not point_in_rect(self._eye(v), r).any()]):
                    desired = 0.0       # anyone brakes for a car already in their path
            if v.role == "oncoming" and v.yields:
                d = to_stop_line(v)
                if 0 <= d < 30:
                    desired = min(desired, 6.0)   # hint: covering the brake
                if d > -4 and self.ego_in_conflict():
                    rects = rects if rects is not None else self._rects()
                    if self.can_see(v, self.ego, [r for r in rects if not point_in_rect(self._eye(v), r).any()]):
                        desired = 0.0   # courtesy: lets the turning car go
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
        p = c["p_switch"] * (c["switch_boost_after_truck"] if self.time > self.truck.depart_time else 1.0)
        for v in self.oncoming():
            if self.np_random.uniform() < p:
                v.yields = not v.yields
                v.base_speed += -1.5 if v.yields else 1.5

        # Simulate
        n_sub = c["simulation_frequency"] // c["policy_frequency"]
        dt = 1.0 / c["simulation_frequency"]
        for _ in range(n_sub):
            self._apply_behaviors()
            self.road.act()
            if c["pin_parked"]:
                for v in (self.truck, self.van):
                    if v is not None and self.time < v.depart_time:
                        v.speed, v.action = 0.0, {"steering": 0.0, "acceleration": 0.0}
            for v in self.waiting.values():
                v.speed, v.action = 0.0, {"steering": 0.0, "acceleration": 0.0}
            self.road.step(dt)
            self.time += dt
            if self.ego.crashed:
                break
        self.steps += 1

        # Traffic upkeep
        step_s = 1.0 / c["policy_frequency"]
        if self.np_random.uniform() < self.ctx["oncoming_rate"] * step_s:
            self._spawn_oncoming()
        for corner in (1, 3):
            if self.np_random.uniform() < self.ctx["cross_rate"] * step_s:
                self._spawn_cross(corner)
        self._clear_vehicles()

        # Deliver replies and age messages
        for s in SLOTS:
            if self.messages[s] is not None:
                self.messages[s]["age"] += 1
        for view in self.views.values():
            view["age"] += 1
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
            leaving = v is not self.ego and (
                v.lane_index[0].startswith("x")
                or (v.lane_index[0].startswith("e") and v.lane.local_coordinates(v.position)[0] > ACCESS - 10))
            if not leaving or v in (self.truck, self.van):
                keep.append(v)
        self.road.vehicles = keep

    # ---------------------------------------------------------- communication
    def absent(self) -> tuple:
        """Neighbours the hand-written asking rules know are not there: the road's list, and on a road with
        waiting cars a stop line nobody stands at. The learner is not told."""
        if not self.config["p_waiting"] > 0:
            return tuple(self.config["absent"])
        return tuple(self.config["absent"]) + tuple(t for t in ("west", "east") if t not in self.waiting)

    def _send_request(self, target: str) -> float:
        self.last_requests = []
        if target == "none":
            return 0.0
        c = self.config
        bits = c["header_bits"]["broadcast" if target == "lane" else "direct"] * (c["truck_bits_x"] if target == "truck" else 1)
        self.log["requests"] += 1
        self.log["by_target"][target] += 1
        self.log["request_times"].append((self.time, target, self.ego_progress()))
        self.log["bits"] += bits
        cost = self.cost * bits / 100.0
        self.log["paid"] += cost
        valid = not (target == "car" and self.known_vid is None)
        if valid and not any(p[1] == target for p in self.pending):
            self.pending.append((self.steps + self.delay, target))
        self.last_requests.append((target, valid))
        return cost

    def _deliver(self) -> float:
        cost, still = 0.0, []
        for due, target in self.pending:
            if due > self.steps:
                still.append((due, target))
                continue
            self.viewer = None
            reply = self._respond(target)
            if reply is not None and self.config["share_views"] and self.viewer is not None:
                self.views[SLOT_OF[target]] = self._view(self.viewer, target == "truck")
            if reply is not None:
                bits = self.config["payload_bits"][SLOT_OF[target]] * (self.config["truck_bits_x"] if target == "truck" else 1)
                self.log["bits"] += bits
                cost += self.cost * bits / 100.0
                self.log["paid"] += self.cost * bits / 100.0
                old = self.messages["lane"]
                keep = old is not None and old["target"] == "lane" and old["age"] <= 10
                if target == "car" and self.config["relay"] and keep:
                    reply["yields"] = old["yields"]     # the first car's own word on stopping stands for 2 s
                reply.update(age=0, target=target)
                self.messages[SLOT_OF[target]] = reply
        self.pending = still
        return cost

    def _view(self, viewer, ranged: bool) -> dict:
        """What ``viewer`` sees now: which grid cells, and which cars (itself included)."""
        rects = self._rects(exclude=(viewer,))
        eye = self._eye(viewer)
        reach = self.config["truck_range"] if ranged else np.inf
        cells = visible(eye, self.cell_centers, rects) & (np.linalg.norm(self.cell_centers - eye, axis=1) <= reach)
        cars = [v for v in self.road.vehicles if v is not self.ego and (
            v is viewer or (np.linalg.norm(v.position - eye) <= reach and self.can_see(viewer, v, rects)))]
        return {"age": 0, "cells": cells, "cars": cars}

    def _report(self, car, noise: float = 0.0) -> dict:
        d = to_stop_line(car) + (self.reply_random.normal(0, noise) if noise else 0.0)
        self.known_vid = car.vid
        far = 4.0 if self.config["far_reports"] else 1
        return {"present": 1.0, "dist": float(np.clip(d / 60.0, -0.25, far)), "speed": car.speed / 12.0,
                "yields": 0.5, "extra": 0.0}

    def _lane_report(self, viewer, noisy: bool) -> dict:
        """The nearest approaching oncoming car the viewer can see."""
        rects = self._rects(exclude=(viewer,))
        for car in self.oncoming():
            dist = np.linalg.norm(car.position - viewer.position)
            if noisy and dist > self.config["truck_range"]:
                break
            if not self.can_see(viewer, car, rects):
                continue
            if noisy and self.reply_random.uniform() < min(0.6, dist / 120.0) and self.config["truck_misses"]:
                continue
            return self._report(car, noise=0.5 + 0.03 * dist if noisy else 0.0)
        return dict(EMPTY_REPORT)

    def _respond(self, target: str) -> dict | None:
        if target == "truck":
            parked = self.truck.lane_index[0] in ("o2L", "i2L")
            self.viewer = self.truck if parked else None
            rep = self._lane_report(self.truck, noisy=True) if parked else dict(EMPTY_REPORT)
            eta = max(0.0, self.truck.depart_time - self.time + self.reply_random.normal(0, 1.0))
            rep["extra"] = float(np.clip(eta / 20.0, 0, 1))
            return rep
        if target == "car" and self.config["relay"]:
            cars = self.oncoming()
            if len(cars) < 2 or not cars[1].connected or to_stop_line(cars[1]) > self.config["lane_query_range"]:
                return None
            self.viewer = cars[1]
            return self._report(cars[0])
        if target in ("lane", "car"):
            for car in self.oncoming():
                if to_stop_line(car) > self.config["lane_query_range"]:
                    break
                if target == "car" and car.vid != self.known_vid:
                    if self.config["lane_nearest"]:
                        return None     # the car it knows is not first in line
                    continue
                if not car.connected:
                    if target == "car" or self.config["lane_nearest"]:
                        return None
                    continue
                rep = self._report(car)
                rep["yields"] = 1.0 if car.yields else 0.0
                self.viewer = car
                return rep
            return dict(EMPTY_REPORT) if (target == "lane" and self.config["lane_empty_reply"]) else None
        corner = 1 if target == "west" else 3
        best, best_d = None, np.inf
        for v in self.road.vehicles:
            if getattr(v, "role", None) == "cross" and v.connected and v.lane_index[0] == f"o{corner}R":
                d = np.linalg.norm(v.position)
                if d < self.config["witness_range"] and d < best_d:
                    best, best_d = v, d
        self.viewer = best
        return None if best is None else self._lane_report(best, noisy=False)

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
            if getattr(v, "role", None) == "oncoming" and self.known_vid is None:
                self.known_vid = v.vid
            inside = point_in_rect(self.cell_centers, (v.position, v.LENGTH + 1.0, v.WIDTH + 1.0, v.heading))
            grid[0, inside] = 1.0
            grid[1, inside] = v.velocity[0] / 12.0
            grid[2, inside] = v.velocity[1] / 12.0
            grid[3, inside] = 0.0
        for view in self.views.values():        # shared views count as the ego's own while fresh
            if view["age"] <= c["view_fresh"]:
                grid[3, view["cells"]] = 0.0
                if view["age"] == 0:            # its cars enter the driver's tracker when the view arrives
                    self.visible_vehicles += [v for v in view["cars"]
                                              if v in self.road.vehicles and v not in self.visible_vehicles]
        grid = grid.reshape(4, self.ny, self.nx)

        vec = np.zeros(self.vec_dim, np.float32)
        vec[:6] = [self.ego.speed / 10.0, self.ego_progress() / 40.0, self.time / c["duration"],
                   self.cost, float(self.ego_in_conflict()), float(self.known_vid is not None)]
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
                "time": self.time, "reason": self.done_reason, **self.log}

    # ----------------------------------------------------------------- oracle
    def oracle(self) -> dict:
        """Ground truth, for the free-full-information baseline only."""
        return {"truck_eta": max(0.0, self.truck.depart_time - self.time),
                "oncoming": [{"car": v, "dist": to_stop_line(v), "speed": v.speed, "yields": v.yields}
                             for v in self.oncoming()]}

    # ----------------------------------------------------------------- render
    def render(self):
        from .render import Renderer
        if self._renderer is None:
            self._renderer = Renderer(self)
        return self._renderer.draw()
