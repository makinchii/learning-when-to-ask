"""TurnEnv: the blind left turn where the truck is connected like any other car.

Identical to ``BlindTurnEnv`` except that the truck answers only if it is connected, drawn per
episode with ``p_truck_connected``. An unconnected truck never replies; the question still
costs its header. ``BlindTurnEnv`` itself is not changed.
"""

from __future__ import annotations

import os

from .env import BlindTurnEnv

# Dec 2 (docs/DECISIONS.md): answers on their own random numbers, only the first car in line answers,
# the truck never randomly misses a car it sees, and every car and the truck connected
CONNECTED = {"reply_rng": True, "lane_nearest": True, "truck_misses": False,
             "p_oncoming_connected": 1.0, "p_cross_connected": 1.0, "p_truck_connected": 1.0}


# Dec 7 (docs/DECISIONS.md): road A8 is scene A7 with these on top. No cross traffic, the parked truck and van
# held still, and the asking rules told the cross street is empty. Hidden-lane traffic as on A7.
NO_CROSS = {"densities": {"light": {"oncoming_rate": 0.15, "cross_rate": 0.0, "weight": 1 / 3},
                          "medium": {"oncoming_rate": 0.30, "cross_rate": 0.0, "weight": 1 / 3},
                          "heavy": {"oncoming_rate": 0.45, "cross_rate": 0.0, "weight": 1 / 3}},
            "pin_parked": True, "absent": ("west", "east")}
# Dec 8 (docs/DECISIONS.md): road A9 is road A8 with, at each of the west and east stop lines, a car standing there
# in half the episodes. The asking rules are told which stop lines are empty in the episode.
WAITING = {**NO_CROSS, "absent": (), "p_waiting": 0.5}
# Dec 8 (docs/DECISIONS.md): road A10 is road A9 with the truck's message, question and answer, at three times the bits.
DEAR_TRUCK = {**WAITING, "truck_bits_x": 3}
# Dec 8 (docs/DECISIONS.md): road A11 (B1) is road A8 with three geometry/protocol fixes: no second parked van
# blocking the truck, unclipped distances, and empty hidden-lane broadcasts reply "no car".
CLEAN_TURN = {**NO_CROSS, "p_second_occluder": 0.0, "far_reports": True, "lane_empty_reply": True}
# "A8b" is road A8 itself: the name keeps the second try's files (the 4% line, Dec 8) apart from the first try's.
# "A11b" is road A11 itself, with the full 4,000-episode / 20-epoch world model (Dec 8).
ROADS = {"A7": {}, "A8": NO_CROSS, "A8b": NO_CROSS, "A9": WAITING, "A10": DEAR_TRUCK, "A11": CLEAN_TURN, "A11b": CLEAN_TURN}


def road() -> dict:
    """What the road named by LWTA_ROAD changes on scene A7 (nothing if it is not set)."""
    return ROADS[os.environ.get("LWTA_ROAD", "A7")]


class TurnEnv(BlindTurnEnv):
    def __init__(self, config: dict | None = None, render_mode: str | None = None):
        super().__init__({"p_truck_connected": 0.5, **(config or {})}, render_mode)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        self.truck.connected = bool(self.np_random.uniform() < self.config["p_truck_connected"])
        return self.last_obs, self._info()

    def _respond(self, target: str):
        if target == "truck" and not self.truck.connected:
            return None
        return super()._respond(target)
