"""Planner for the right-turn lane: tries drive plans in the world model and takes the best first step.

Each step, while the ego is still in the faster lane, a fixed set of short drive plans is rolled
out in the world model from its current state (its own predicted observations are fed back in).
A plan is scored by the predicted running cost, the predicted chance and price of each ending
(made the turn, missed), and the model's estimate of the return after the last step. The first
action of the best plan is executed, and everything is recomputed at the next step.

One safety rule sits between the planner and the car (``shield``): moving over never starts
into a gap that is not open; the car holds beside it instead. The car can see whether a gap is
open, so this needs no model. The world model is trained on what the shielded action did, so
"move over" at a closed gap means "wait beside it" in its imagination too.
"""

from __future__ import annotations

import torch

from .lane import GO, MOVE, STOP, CREEP, LaneEnv
from .lane_wm import N_ACT, R_SCALE, LaneWorldModel

HORIZON = 25                      # steps imagined ahead (5 s)
END_PRICE = torch.tensor([0.0, 1.0, -100.0, -7.5])    # none, made the turn, crash, missed (a typical detour)
MODEL = "runs/lane_plan_wm/model0.pt"


def shield(env: LaneEnv, drive: int) -> int:
    """The safety rule: never start moving over into a gap that is not open."""
    if drive == MOVE and env.legal() and env.moving is None:
        i = env.beside()
        if i is not None and not env.is_open(i):
            return STOP
    return drive


def plans(horizon: int = HORIZON) -> torch.Tensor:
    """Drive plans: hold one speed, or hold it for a while and then move over. Moving over is one
    press and then driving on, as in the data the model learned from."""
    out = []
    for base in (STOP, CREEP, GO):
        out.append([base] * horizon)
        for k in (0, 2, 5, 10, 15):
            if k < horizon:
                out.append([base] * k + [MOVE] + [GO] * (horizon - k - 1))
    return torch.tensor(out)


class Planner:
    name = "world-model planner"

    def __init__(self, path: str = MODEL, horizon: int = HORIZON):
        self.model = LaneWorldModel()
        self.model.load_state_dict(torch.load(path))
        self.model.eval()
        self.horizon = horizon
        self.plans = plans(horizon)
        k = len(self.plans)
        self.acts = torch.zeros(k, horizon, N_ACT)
        self.acts[torch.arange(k)[:, None], torch.arange(horizon)[None], self.plans] = 1.0
        self.acts[:, :, 4] = 1.0                        # no question while imagining

    def reset(self, env: LaneEnv, seed: int = 0):
        self.h = None

    @torch.no_grad()
    def scores(self, obs: torch.Tensor) -> torch.Tensor:
        k = len(self.plans)
        h = None if self.h is None else self.h.repeat(1, k, 1)
        o = obs.repeat(k, 1)
        total, alive = torch.zeros(k), torch.ones(k)
        for t in range(self.horizon):
            p, h = self.model(o[:, None], self.acts[:, t:t + 1], h)
            ev = p["event"][:, 0].softmax(-1)
            total += alive * (p["cost"][:, 0] / R_SCALE + ev @ END_PRICE)
            alive = alive * ev[:, 0]
            o = p["next_obs"][:, 0]
            value = p["value"][:, 0]
        return total + alive * value / R_SCALE

    @torch.no_grad()
    def drive(self, env: LaneEnv, obs) -> int:
        """The first action of the best plan (before the safety rule)."""
        if env.mode != "left" or env.moving is not None:
            return GO
        return int(self.plans[int(self.scores(torch.from_numpy(obs)).argmax()), 0])

    @torch.no_grad()
    def saw(self, obs, drive: int, request: int):
        """Keep the model's state in step with what really happened."""
        a = torch.zeros(1, 1, N_ACT)
        a[0, 0, drive] = 1.0
        a[0, 0, 4 + request] = 1.0
        _, self.h = self.model(torch.from_numpy(obs)[None, None], a, self.h)

    def act(self, env: LaneEnv, request: int = 0):
        obs = env._observe()
        drive = self.drive(env, obs)
        self.saw(obs, drive, request)
        return shield(env, drive), request
