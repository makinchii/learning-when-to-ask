"""TurnEnv: the blind left turn where the truck is connected like any other car.

Identical to ``BlindTurnEnv`` except that the truck answers only if it is connected, drawn per
episode with ``p_truck_connected``. An unconnected truck never replies; the question still
costs its header. ``BlindTurnEnv`` itself is not changed.
"""

from __future__ import annotations

from .env import BlindTurnEnv

# Dec 2 (docs/DECISIONS.md): answers on their own random numbers, only the first car in line answers,
# the truck never randomly misses a car it sees, and every car and the truck connected
CONNECTED = {"reply_rng": True, "lane_nearest": True, "truck_misses": False,
             "p_oncoming_connected": 1.0, "p_cross_connected": 1.0, "p_truck_connected": 1.0}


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
