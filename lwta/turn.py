"""TurnEnv: the blind left turn where the truck is connected like any other car.

Identical to ``BlindTurnEnv`` except that the truck answers only if it is connected, drawn per
episode with ``p_truck_connected``. An unconnected truck never replies; the question still
costs its header. ``BlindTurnEnv`` itself is not changed.
"""

from __future__ import annotations

from .env import BlindTurnEnv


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
