"""Planner for the right-turn lane: chooses a manoeuvre with the world model; a fixed controller drives it.

Each step, while the ego is still in the faster lane, the planner lists the manoeuvres open to
it: join the back (only while it is still behind the whole queue), drive on, or go for the gap
behind one of the nearest cars ahead (gaps in the dashed window only). The world model, with
the manoeuvre as its action, imagines holding each one for a few steps and predicts the score;
the best is taken, and everything is decided again at the next step.

The controller that turns a manoeuvre into pedals is the hand-written driver's: drive to the
gap, hold beside it, move over once it is open and the speeds match. One safety rule sits in
front of the car whatever is chosen (``shield``): moving over never starts into a gap that is
not open.

An earlier version planned pedals directly (stop, creep, go, move over). It never crashed but
could not get into the lane: docs/DECISIONS.md, "The planner that drives, and its gate".
"""

from __future__ import annotations

import torch

from .lane import GO, MOVE, SLOTS, STOP, LaneEnv
from .lane_policies import Driver
from .lane_wm import R_SCALE, LaneWorldModel

BACK, ON = 0, 1                   # manoeuvres; 2 + k is "go for the gap behind the k-th car" (the observation's slot k)
N_MAN = 2 + SLOTS
N_ACT = N_MAN + 1 + SLOTS         # manoeuvre and request, one-hot
HORIZON = 1                       # steps a manoeuvre is imagined for
END_PRICE = torch.tensor([0.0, 1.0, -100.0, -7.5])    # none, made the turn, crash, missed (a typical detour)
MARGIN = 0.25                     # another manoeuvre has to score this much better to drop the gap it is going for
MODEL = "runs/lane_man_wm/model0.pt"


def shield(env: LaneEnv, drive: int) -> int:
    """The safety rule: never start moving over into a gap that is not open."""
    if drive == MOVE and env.legal() and env.moving is None:
        i = env.beside()
        if i is not None and not env.is_open(i):
            return STOP
    return drive


def deciding(env: LaneEnv) -> bool:
    return env.mode == "left" and env.moving is None


def manoeuvre_of(driver: Driver, opts: dict) -> int:
    """The manoeuvre a hand-written driver is on, for the data."""
    if driver.back and BACK in opts:
        return BACK
    return next((m for m, car in opts.items() if m >= 2 and car == driver.target), ON)


class Controller:
    """Turns a manoeuvre into a drive action. No model."""

    def __init__(self):
        self.d = Driver("controller")

    def reset(self, env: LaneEnv, seed: int = 0):
        self.d.reset(env, seed)

    def options(self, env: LaneEnv) -> dict:
        """Manoeuvres open right now -> the car whose gap it goes for (None for back and drive on)."""
        out = {ON: None}
        if env.x_e <= env.config["early"] and env.clear():
            out[BACK] = None
        i = env.beside() or len(env.x)
        for car in self.d.candidates(env):
            if 0 <= i - car < SLOTS and env.slot_car(i - car) == car:
                out[2 + i - car] = car
        return out

    def drive(self, env: LaneEnv, m: int, opts: dict) -> int:
        self.d.back, self.d.target = m == BACK, opts.get(m)
        return shield(env, self.d.drive(env))


class Planner(Controller):
    name = "world-model planner"

    def __init__(self, path: str = MODEL, horizon: int = HORIZON, margin: float = MARGIN):
        super().__init__()
        self.margin = margin
        self.model = LaneWorldModel(N_ACT)
        self.model.load_state_dict(torch.load(path))
        self.model.eval()
        self.horizon = horizon

    def reset(self, env: LaneEnv, seed: int = 0):
        super().reset(env, seed)
        self.h, self.car = None, None                   # the car whose gap it is going for

    @torch.no_grad()
    def scores(self, obs, ms: list) -> torch.Tensor:
        """Predicted score of holding each manoeuvre: running cost and endings on the way, then the
        model's estimate of the return from the last imagined step on."""
        k = len(ms)
        acts = torch.zeros(k, 1, N_ACT)
        acts[torch.arange(k), 0, torch.tensor(ms)] = 1.0
        acts[:, 0, N_MAN] = 1.0                         # no question while imagining
        h = None if self.h is None else self.h.repeat(1, k, 1)
        o = torch.from_numpy(obs).repeat(k, 1)
        total, alive = torch.zeros(k), torch.ones(k)
        for t in range(self.horizon):
            p, h = self.model(o[:, None], acts, h)
            if t == self.horizon - 1:
                break
            ev = p["event"][:, 0].softmax(-1)
            total += alive * (p["cost"][:, 0] / R_SCALE + ev @ END_PRICE)
            alive = alive * ev[:, 0]
            o = p["next_obs"][:, 0]
        return total + alive * p["value"][:, 0] / R_SCALE

    def choose(self, env: LaneEnv, obs, opts: dict) -> int:
        ms = sorted(opts)
        s = self.scores(obs, ms)
        best = int(s.argmax())
        held = next((k for k, m in enumerate(ms) if m >= 2 and opts[m] == self.car), None)
        if held is not None and s[best] - s[held] < self.margin:
            best = held
        self.car = opts[ms[best]]
        return ms[best]

    @torch.no_grad()
    def saw(self, obs, m: int, request: int):
        """Keep the model's state in step with what really happened."""
        a = torch.zeros(1, 1, N_ACT)
        a[0, 0, m] = 1.0
        a[0, 0, N_MAN + request] = 1.0
        _, self.h = self.model(torch.from_numpy(obs)[None, None], a, self.h)

    def act(self, env: LaneEnv, request: int = 0):
        obs = env._observe()
        m, drive = ON, GO
        if deciding(env):
            opts = self.options(env)
            m = self.choose(env, obs, opts)
            drive = self.drive(env, m, opts)
        self.saw(obs, m, request)
        return drive, request
