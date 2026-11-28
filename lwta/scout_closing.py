"""Scout only (rules, nothing learned): leaving a blocked lane.

The ego's lane is blocked a few hundred metres ahead. The lane beside it is a tight line of cars,
too tight to get into. Some of those cars are about to turn off into a side lane; each driver
knows its own plan, and the only thing the ego can see is the blinker, a moment before the car
goes. A car that turns off leaves a space that the car behind closes within a few seconds. The
plan does not depend on the ego. The ego gets into such a space, or it waits for the whole line
to pass and goes in behind it.

Built on HighwayEnv's road, lanes and ``IDMVehicle`` (its car following, steering and collision
check, unmodified). Score = -0.05 per second until the ego is past the blockage (the project's
price of time). Not part of the reported scenario.
"""

from __future__ import annotations

import numpy as np
from highway_env.road.lane import LineType, StraightLane
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Obstacle

W = 4.0
SIDE_LANE, LINE_LANE, SHUT_LANE = ("a", "b", 0), ("a", "b", 1), ("a", "b", 2)   # y = -4, 0, +4
DT = 0.1
T_MAX = 70.0
V_MAX = 20.0
V_SLOW = 4.0            # the slowest the ego rolls while it lets the line go by
FRONT_MIN = REAR_MIN = 12.0   # centre to centre, i.e. 7 m bumper to bumper
REL = 1.5               # extra metres of room ahead per m/s the ego is faster than the car in front
ENTER = 2.5             # seconds the ego needs to get into the line (room behind: closing speed times this, plus braking)
NEED = 26.0             # a space is worth going for at this size
WAIT_BACK = 40.0        # the ego never drives closer to the blockage than this while in its lane
CLEAR = 1.0             # seconds from a car starting to turn off to it being out of the line
WINDOW = 2.0            # seconds a fresh space stays usable (the driver's assumption)
EGO_TAU = 0.35
TIME_PRICE = 0.05
CRASH_PRICE = 100.0

CONFIG = dict(n_cars=14, lead_x=(100.0, 160.0), flow=(11.0, 13.0), tau=(0.35, 0.65), p_leave=0.25,
              t_leave=(0.0, 12.0), signal_lead=1.0, block=(200.0, 260.0), connected=0.8)


class LineCar(IDMVehicle):
    def randomize_behavior(self):
        pass


class Ego(IDMVehicle):
    """IDM speed control. While it moves over it follows the car ahead in the lane it is entering."""

    def randomize_behavior(self):
        pass

    def act(self, action=None):
        if self.crashed:
            return
        lane = self.target_lane_index
        steer = float(np.clip(self.steering_control(lane), -self.MAX_STEERING_ANGLE, self.MAX_STEERING_ANGLE))
        front, rear = self.road.neighbour_vehicles(self, lane)
        acc = self.acceleration(ego_vehicle=self, front_vehicle=front, rear_vehicle=rear)
        Vehicle.act(self, {"steering": steer, "acceleration": float(np.clip(acc, -self.ACC_MAX, self.ACC_MAX))})


class ClosingLane:
    def __init__(self, seed: int, config: dict | None = None):
        c = dict(CONFIG, **(config or {}))
        self.c = c
        rng = np.random.default_rng(seed)
        n = c["n_cars"]
        self.n = n
        self.flow = rng.uniform(*c["flow"])
        self.block = rng.uniform(*c["block"])
        self.finish = self.block + 20.0
        self.tau = rng.uniform(*c["tau"], size=n)
        self.leaves = rng.random(n) < c["p_leave"]
        self.t_leave = rng.uniform(*c["t_leave"], size=n)
        self.connected = rng.random(n) < c["connected"]
        net = RoadNetwork()
        for y, lines in ((-W, (LineType.CONTINUOUS, LineType.STRIPED)), (0.0, (LineType.NONE, LineType.STRIPED)),
                         (W, (LineType.NONE, LineType.CONTINUOUS))):
            net.add_lane("a", "b", StraightLane([-500.0, y], [3000.0, y], line_types=lines))
        self.road = Road(net, np_random=np.random.RandomState(seed % (2**32)), record_history=False)
        self.cars = []
        x = rng.uniform(*c["lead_x"])
        for k in range(n):
            if k:
                x -= 1.03 * (LineCar.DISTANCE_WANTED + self.tau[k] * self.flow)
            car = LineCar(self.road, [x, 0.0], speed=self.flow, target_lane_index=LINE_LANE,
                          target_speed=self.flow if k == 0 else 2.0 * self.flow, enable_lane_change=False)
            car.TIME_WANTED = float(self.tau[k])
            self.cars.append(car)
        self.ego = Ego(self.road, [0.0, W], speed=18.0, target_lane_index=SHUT_LANE, target_speed=V_MAX,
                       enable_lane_change=False)
        self.ego.TIME_WANTED = EGO_TAU
        self.road.vehicles = self.cars + [self.ego]
        self.road.objects.append(Obstacle(self.road, [self.block, W]))
        self.t = 0.0
        self.moving_over = False
        self.done = False
        self.crashed = False
        self.line_crash = False
        self._read()

    def _read(self):
        self.x = np.array([car.position[0] for car in self.cars])
        self.y = np.array([car.position[1] for car in self.cars])
        self.v = np.array([car.speed for car in self.cars])
        self.xe, self.ve = float(self.ego.position[0]), float(self.ego.speed)
        self.line = np.flatnonzero(self.y > -3.0)             # cars still in the line, front first
        self.signal = self.leaves & (self.t >= self.t_leave - self.c["signal_lead"])   # blinkers the ego can see

    # what the ego can see ------------------------------------------------------------------
    def place(self) -> int:
        """How many cars of the line are ahead of the ego."""
        return int(np.sum(self.x[self.line] > self.xe))

    def safe_to_move(self) -> bool:
        p, line = self.place(), self.line
        if p > 0:
            f = line[p - 1]
            if self.x[f] - self.xe < FRONT_MIN + REL * max(0.0, self.ve - self.v[f]):
                return False
        if p < len(line):
            r = line[p]
            closing = max(0.0, self.v[r] - self.ve)           # the car behind sees the ego only once it is nearly in
            if self.xe - self.x[r] < REAR_MIN + ENTER * closing + closing**2 / (2.0 * 4.0):
                return False
        return self.block - self.xe >= 15.0 + 2.5 * self.ve

    # one step ------------------------------------------------------------------------------
    def step(self, speed: float, move_over: bool):
        """speed: the ego's wanted speed. move_over: start moving over (ignored unless it is safe)."""
        if not self.moving_over:
            if move_over and self.safe_to_move():
                self.moving_over = True
                self.ego.target_lane_index = LINE_LANE
            else:
                room = max(0.0, self.block - WAIT_BACK - self.xe)
                speed = min(speed, np.sqrt(2.0 * 2.5 * room))
        self.ego.target_speed = V_MAX if self.moving_over else float(np.clip(speed, 0.0, V_MAX))
        for k, car in enumerate(self.cars):
            if self.leaves[k] and self.t >= self.t_leave[k] and car.target_lane_index != SIDE_LANE:
                car.target_lane_index = SIDE_LANE
                car.target_speed = self.flow
        self.road.act()
        self.road.step(DT)
        self.t += DT
        for car in self.cars:
            if car.position[1] < -3.5 and car in self.road.vehicles:
                self.road.vehicles.remove(car)                # it has turned off; its last position stays on record
        self._read()
        self.line_crash = self.line_crash or any(car.crashed for car in self.cars)
        if self.ego.crashed:
            self.crashed = self.done = True
        elif self.moving_over and self.xe >= self.finish:
            self.done = True
        elif self.t >= T_MAX:
            self.done = True

    def score(self) -> float:
        return -TIME_PRICE * self.t - (CRASH_PRICE if self.crashed else 0.0)


# ---------------------------------------------------------------------------------------------
# One hand-written driver. What differs between rules is which cars' plans it has been told.
# Every rule sees positions, speeds and blinkers.
# ---------------------------------------------------------------------------------------------
class Driver:
    """Goes for the space that gets it past the blockage soonest, by its own estimate.

    told: "none"; "all"; "connected"; "beside" (the car next to it, as it goes along);
    "ahead3" (the three cars just ahead of it, as it goes along); "one" (one car picked at
    random among the connected ones).
    idle: what it does while it knows of no space to go for: "fwd" drive on along the line,
    "hold" stay level, "drift" fall back slowly, "back" go for the back of the line now.
    """

    def __init__(self, told: str = "none", idle: str = "hold"):
        self.told, self.idle = told, idle
        self.known = None
        self.target = None
        self.asked = 0

    def _update_known(self, env: ClosingLane):
        if self.known is None:
            self.known = np.zeros(env.n, bool)
            if self.told == "all":
                self.known[:] = True
            elif self.told == "connected":
                self.known[:] = env.connected
            elif self.told == "one":
                pick = np.flatnonzero(env.connected)
                if len(pick):
                    self.known[np.random.default_rng(env.n + int(env.block * 1e6)).choice(pick)] = True
        if self.told in ("beside", "ahead3"):
            p, line = env.place(), env.line
            near = line[max(0, p - 3):p] if self.told == "ahead3" else line[max(0, p - 1):p + 1]
            if self.told == "beside" and len(near):
                near = near[[int(np.argmin(np.abs(env.x[near] - env.xe)))]]
            for k in near:
                if env.connected[k] and not self.known[k]:
                    self.known[k] = True
                    self.asked += 1

    def _options(self, env: ClosingLane):
        """{name: (seconds until past the blockage, place in line, spot, its speed)} for every usable space."""
        out = {}
        line = env.line
        vp = max(float(np.mean(env.v[line])), 1.0)
        limit = env.block - WAIT_BACK - 5.0

        def add(name, spot, vg, wait, place, last=False, window=None):
            d = spot - env.xe
            reach = d / max(V_MAX - vg, 1.0) if d > 0 else -d / max(vg - V_SLOW, 1.0)
            if window is not None and reach > window:
                return
            ready = max(reach + 0.5, wait)
            x_ready = spot + vg * ready
            if not last and x_ready > limit:
                return
            out[name] = (ready + (2.0 if last else 0.0) + (env.finish - x_ready) / vp, place, spot, vg)

        add("front", env.x[line[0]] + FRONT_MIN + 2.0, env.v[line[0]], 0.0, 0)
        add("back", env.x[line[-1]] - REAR_MIN - 2.0, env.v[line[-1]], 0.0, len(line), last=True)
        for i in range(1, len(line)):
            a, b = line[i - 1], line[i]
            size, grow = env.x[a] - env.x[b], env.v[a] - env.v[b]
            if size >= NEED:                                   # a space that is there now and closing
                life = np.inf if grow >= -0.1 else (size - (NEED - 2.0)) / -grow
                add(("gap", b), 0.5 * (env.x[a] + env.x[b]), env.v[b], 0.0, i, window=life)
        for i, k in enumerate(line):
            if env.leaves[k] and (env.signal[k] or self.known[k]):   # a car that will turn off
                wait = max(0.0, env.t_leave[k] + CLEAR - env.t)
                add(("leave", k), env.x[k], env.v[k], wait, i, window=wait + WINDOW)
        return out

    def act(self, env: ClosingLane):
        self._update_known(env)
        opts = self._options(env)
        best = min(opts, key=lambda name: opts[name][0])
        if self.target not in opts or opts[best][0] < opts[self.target][0] - 1.0:
            self.target = best
        _, place, spot, vg = opts[self.target]
        here = env.place()
        nothing_more = bool(self.known[env.line].all())
        if self.target == "back" and self.idle != "back" and not nothing_more:
            vb = float(env.v[env.line[min(here, len(env.line) - 1)]])
            speed = {"fwd": V_MAX, "hold": vb, "drift": max(vb - 4.0, V_SLOW)}[self.idle]
            return speed, True
        lo = V_SLOW if self.target == "back" else 0.0
        return float(np.clip(vg + 0.6 * (spot - env.xe), lo, V_MAX)), here <= place


def run_episode(seed: int, driver: Driver, config: dict | None = None) -> dict:
    env = ClosingLane(seed, config)
    while not env.done:
        speed, move = driver.act(env)
        env.step(speed, move)
    return dict(score=env.score(), time=env.t, crashed=env.crashed, timeout=(not env.moving_over) or env.t >= T_MAX,
                place=env.place(), back=env.place() == len(env.line), line_crash=env.line_crash,
                asked=driver.asked, n_leave=int(env.leaves.sum()))
