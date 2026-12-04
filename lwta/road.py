"""Two-lane, four-way intersection built from HighwayEnv lanes.

Coordinates follow HighwayEnv (x right, y down on screen). Corner c is the
approach rotated by 90*c degrees: 0 = south, 1 = west, 2 = north, 3 = east.

Each approach has two inbound lanes and two outbound lanes, each its own edge
so routing is explicit:

    o{c}L -> i{c}L   inbound left lane   (left turns only)
    o{c}R -> i{c}R   inbound right lane  (straight and right turns)
    i{c}L -> e{c+1}I left turn into the inner exit lane
    i{c}R -> e{c+2}O straight into the outer exit lane
    i{c}R -> e{c+3}O right turn into the outer exit lane
    e{c}I -> x{c}I   outbound inner lane
    e{c}O -> x{c}O   outbound outer lane

Priorities match intersection-v0: east-west traffic has the right of way, and
left turns yield to straight traffic. The ego's left turn from the south is the
lowest-priority movement.
"""

from __future__ import annotations

import numpy as np
from highway_env.road.lane import CircularLane, LineType, StraightLane
from highway_env.road.road import RoadNetwork

LANE_WIDTH = 4.0
HALF_BOX = 12.0       # half-size of the intersection box [m]
ACCESS = 80.0         # length of approach and exit lanes [m]
SPEED_LIMIT = 16.0         # IDM clips target speeds to the lane limit


def _rot(c: int) -> np.ndarray:
    a = np.radians(90 * c)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def build_network(hidden_extra: float = 0.0) -> RoadNetwork:
    """``hidden_extra``: metres added to the far end of the hidden lane (o2R), Dec 4 look."""
    w, b, A = LANE_WIDTH, HALF_BOX, ACCESS
    n = LineType.NONE
    net = RoadNetwork()
    for c in range(4):
        R = _rot(c)
        angle = np.radians(90 * c)
        horizontal = c % 2 == 1
        p_straight = 3 if horizontal else 1
        p_left = 2 if horizontal else 0
        kw = dict(line_types=[n, n], width=w, speed_limit=SPEED_LIMIT)

        # Inbound lanes
        for side, x in (("L", w / 2), ("R", 3 * w / 2)):
            extra = hidden_extra if (c, side) == (2, "R") else 0.0
            lane = StraightLane(R @ [x, b + A + extra], R @ [x, b],
                                priority=p_left if side == "L" else p_straight, **kw)
            lane.extra = extra
            net.add_lane(f"o{c}{side}", f"i{c}{side}", lane)
        # Left turn: inbound left -> inner exit of the next corner
        net.add_lane(f"i{c}L", f"e{(c + 1) % 4}I",
                     CircularLane(R @ [-b, b], b + w / 2, angle, angle - np.pi / 2,
                                  clockwise=False, priority=p_left, **kw))
        # Straight: inbound right -> outer exit of the opposite corner
        net.add_lane(f"i{c}R", f"e{(c + 2) % 4}O",
                     StraightLane(R @ [3 * w / 2, b], R @ [3 * w / 2, -b],
                                  priority=p_straight, **kw))
        # Right turn: inbound right -> outer exit of the previous corner
        net.add_lane(f"i{c}R", f"e{(c + 3) % 4}O",
                     CircularLane(R @ [b, b], b - 3 * w / 2, angle + np.pi,
                                  angle + 1.5 * np.pi, clockwise=True,
                                  priority=p_straight, **kw))
        # Outbound lanes
        for side, x in (("I", -w / 2), ("O", -3 * w / 2)):
            net.add_lane(f"e{c}{side}", f"x{c}{side}",
                         StraightLane(R @ [x, b], R @ [x, b + A],
                                      priority=p_straight, **kw))
    return net
