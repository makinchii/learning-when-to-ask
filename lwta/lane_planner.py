"""Planner for the right-turn lane: tries drive plans in the world model and takes the best first step.

Each step, while the ego is still in the faster lane, a fixed set of short drive plans is rolled
out in the world model from its current state (its own predicted observations are fed back in).
A plan is scored by the predicted running cost, the predicted chance and price of each ending
(made the turn, crash, missed), and the model's estimate of the return after the last step. The
first action of the best plan is executed, and everything is recomputed at the next step.
"""

from __future__ import annotations

import numpy as np
import torch

from .lane import GO, MOVE, STOP, CREEP, SLOTS, LaneEnv
from .lane_wm import GAMMA, N_ACT, R_SCALE, LaneWorldModel

HORIZON = 25                      # steps imagined ahead (5 s)
END_PRICE = torch.tensor([0.0, 1.0, -100.0, -7.5])    # none, made the turn, crash, missed (a typical detour)


def plans() -> torch.Tensor:
    """Drive plans: hold one speed, or hold it for a while and then move over."""
    out = []
    for base in (STOP, CREEP, GO):
        out.append([base] * HORIZON)
        for k in (0, 2, 5, 10, 15):
            out.append([base] * k + [MOVE] * (HORIZON - k))
    return torch.tensor(out)


class Planner:
    name = "world-model planner"

    def __init__(self, path: str = "runs/lane_wm/model0.pt"):
        self.model = LaneWorldModel()
        self.model.load_state_dict(torch.load(path))
        self.model.eval()
        self.plans = plans()
        k = len(self.plans)
        self.acts = torch.zeros(k, HORIZON, N_ACT)
        self.acts[torch.arange(k)[:, None], torch.arange(HORIZON)[None], self.plans] = 1.0
        self.acts[:, :, 4] = 1.0                        # no question while imagining

    def reset(self, env: LaneEnv, seed: int = 0):
        self.h = None

    @torch.no_grad()
    def scores(self, obs: torch.Tensor) -> torch.Tensor:
        k = len(self.plans)
        h = None if self.h is None else self.h.repeat(1, k, 1)
        o = obs.repeat(k, 1)
        total, alive = torch.zeros(k), torch.ones(k)
        for t in range(HORIZON):
            p, h = self.model(o[:, None], self.acts[:, t:t + 1], h)
            ev = p["event"][:, 0].softmax(-1)
            total += alive * (p["cost"][:, 0] / R_SCALE + ev @ END_PRICE)
            alive = alive * ev[:, 0]
            o = p["next_obs"][:, 0]
            value = p["value"][:, 0]
        return total + alive * GAMMA ** HORIZON * value / R_SCALE

    @torch.no_grad()
    def act(self, env: LaneEnv, request: int = 0):
        obs = torch.from_numpy(env._observe())
        drive = GO
        if env.mode == "left" and env.moving is None:
            drive = int(self.plans[int(self.scores(obs).argmax()), 0])
        a = torch.zeros(1, 1, N_ACT)
        a[0, 0, drive] = 1.0
        a[0, 0, 4 + request] = 1.0
        _, self.h = self.model(obs[None, None], a, self.h)     # keep the model's state in step with reality
        return drive, request
