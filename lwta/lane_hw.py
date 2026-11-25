"""The right-turn lane built on HighwayEnv: its road network and lanes, its car-following vehicle
(``IDMVehicle``) for every car in the queue and for the ego once it is in the queue, and its speed
controller for the ego before that.

``HwLaneEnv`` is ``LaneEnv`` with the motion handed to HighwayEnv. What stays ours, as extensions
on top: who would let the ego in and how a driver opens or closes a gap, the dashed window and
the move-over manoeuvre, pedestrians at the turn, and the questions, replies and prices. The
rules, the planner and the learner read the same ``x`` and ``v`` arrays as before; here they are
copied from the vehicles after every physics step.

HighwayEnv also searches every lane for a vehicle's lane after each step; here a lane only
changes when the ego moves over, so that search is skipped too.

HighwayEnv's ``Road`` searches every vehicle for the one ahead and checks every pair for
collisions. In a single-file queue the car ahead is known and a crash is decided by our own rule
(moving into a gap that is not open), so ``LaneRoad`` replaces those two searches.
"""

from __future__ import annotations

import numpy as np
from highway_env.road.lane import LineType, StraightLane
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Obstacle

from .env import DRIVE_SPEED
from .lane import EGO_ACC, EGO_BRAKE, EGO_GAP, STANDSTILL, LaneEnv

LANE_WIDTH = 4.0
QUEUE_LANE, FASTER_LANE = ("a", "b", 1), ("a", "b", 0)


class LaneRoad(Road):
    def neighbour_vehicles(self, vehicle, lane_index=None):
        return vehicle.env.ahead_of(vehicle), None

    def step(self, dt: float) -> None:
        for vehicle in self.vehicles:
            vehicle.step(dt)


class QueueCar(IDMVehicle):
    """HighwayEnv's car-following driver, with a gap it may be holding open for the ego."""

    DISTANCE_WANTED = STANDSTILL
    want_min = 0.0

    def desired_gap(self, ego_vehicle, front_vehicle=None, projected=True):
        return max(super().desired_gap(ego_vehicle, front_vehicle, projected), self.want_min)

    def step(self, dt: float) -> None:
        super().step(dt)
        self.speed = max(self.speed, 0.0)                 # nobody reverses in a queue

    def on_state_update(self) -> None:
        pass                                              # a car's lane only changes when the env moves the ego over


class HwLaneEnv(LaneEnv):
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        out = super().reset(seed=seed, options=options)
        c = self.config
        end = c["turn"] + 4000.0
        net = RoadNetwork()
        net.add_lane("a", "b", StraightLane([0.0, 0.0], [end, 0.0], line_types=(LineType.CONTINUOUS, LineType.STRIPED)))
        net.add_lane("a", "b", StraightLane([0.0, LANE_WIDTH], [end, LANE_WIDTH], line_types=(LineType.NONE, LineType.CONTINUOUS)))
        self.road = LaneRoad(net, np_random=self.np_random)
        self.cars = []
        for k in range(len(self.x)):
            car = QueueCar(self.road, [self.x[k], LANE_WIDTH], speed=float(self.v[k]), target_lane_index=QUEUE_LANE,
                           target_speed=self.flow, enable_lane_change=False)
            car.env, car.k = self, k
            car.COMFORT_ACC_MAX, car.COMFORT_ACC_MIN = float(self.acc[k]), -float(self.brake[k])
            self.cars.append(car)
        e = QueueCar(self.road, [self.x_e, 0.0], speed=self.v_e, target_lane_index=FASTER_LANE,
                     target_speed=DRIVE_SPEED[2], enable_lane_change=False)
        e.env, e.k = self, None
        e.COMFORT_ACC_MAX, e.COMFORT_ACC_MIN, e.TIME_WANTED = EGO_ACC, -EGO_BRAKE, EGO_GAP
        self.ego_car = e
        self.road.vehicles = self.cars + [e]
        self.crossing = Obstacle(self.road, [c["turn"] + 4.5, LANE_WIDTH])     # where a pedestrian holds the front car
        self.road.objects.append(self.crossing)
        return out

    def ahead_of(self, car):
        """The vehicle a car follows: the next one in the queue, the ego if it got in ahead, or the crossing."""
        ego_first = self.mode == "queue" and (self.leader is None or self.leader < self.front)
        if car is self.ego_car:
            if ego_first:
                return self.crossing if self._held() else None
            return self.cars[self.leader]
        if car.k == 0:
            return None
        lead = self.ego_car if self.mode == "queue" and self.follower == car.k else self.cars[car.k - 1]
        if self._held() and car.k == self.front and not ego_first and self.crossing.position[0] < lead.position[0]:
            return self.crossing
        return lead

    def _queue(self, dt: float):
        self._at_turn(dt)
        want = self.open_cc + 0.5
        for k, car in enumerate(self.cars):
            car.TIME_WANTED = 0.0 if self.closing_until[k] > self.time else float(self.time_gap[k])   # closing up: no time gap
            car.want_min = want if self.opening[k] else 0.0
            car.act()
        for car in self.cars:
            car.step(dt)
        self.x = np.array([car.position[0] for car in self.cars])
        self.v = np.array([car.speed for car in self.cars])

    def _ego(self, dt: float, target: float):
        e = self.ego_car
        if self.moving is not None:                       # the move-over manoeuvre is ours
            before = self.moving
            super()._ego(dt, target)
            done = 1.0 if self.moving is None else 1.0 - before["left"] / self.config["move_over"]
            e.position[:] = self.x_e, LANE_WIDTH * min(max(done, 0.0), 1.0)
            e.speed = self.v_e
            if self.moving is None:
                e.lane_index = e.target_lane_index = QUEUE_LANE
                e.lane = self.road.network.get_lane(QUEUE_LANE)
            return
        if self.mode == "queue":
            lead = self.ahead_of(e)
            e.target_speed = self.flow if lead is not None and lead.position[0] - self.x_e < 40.0 else DRIVE_SPEED[2]
            a = e.acceleration(e, lead)
        else:
            a = min(e.speed_control(target), EGO_ACC)
        Vehicle.act(e, {"steering": 0.0, "acceleration": float(np.clip(a, -e.ACC_MAX, e.ACC_MAX))})
        e.step(dt)
        self.x_e, self.v_e = float(e.position[0]), float(e.speed)
