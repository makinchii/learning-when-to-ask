"""Planner over the world model, and agents that drive with it.

The planner scores a fixed set of drive plans over the next H steps ("stop or creep for s
steps, then go") in imagination, averaged over the ensemble, and takes the first action of
the best one. It only decides stop/creep/go; who to ask is up to a request policy.
"""

from __future__ import annotations

import copy
import glob
import os

import numpy as np
import torch

from .env import REQUESTS, SLOT_FIELDS, SLOT_OF
from .policies import NONE, Policy
from .world_model import HID, N_ACT, WorldModel

STOP, CREEP, GO = 0, 1, 2
TARGETS = ("truck", "lane", "car", "west", "east")        # request indices 1..5
SLOT_IDX = {"truck": 0, "lane": 1, "car": 1, "west": 2, "east": 3}
BITS = {"truck": 164, "lane": 232, "car": 132, "west": 164, "east": 164}   # header + payload


SWITCH = (1, 2, 3, 4, 6, 8, 10, 15, 20, 30, 40)    # steps of stop/creep before going


def drive_plans(horizon: int) -> torch.Tensor:
    plans = [[GO] * horizon]
    for a in (STOP, CREEP):
        plans += [[a] * s + [GO] * (horizon - s) for s in SWITCH if s <= horizon]
    p = torch.tensor(plans)
    acts = torch.zeros(len(plans), horizon, N_ACT)
    acts.scatter_(2, p.unsqueeze(-1), 1.0)
    acts[:, :, 3] = 1.0                                     # request "none"
    return acts


class Planner:
    def __init__(self, model_glob: str = "runs/wm/wm_*.pt", horizon: int = 40, pessimism: float = 0.0):
        self.pessimism = pessimism          # plan value = ensemble mean - pessimism * ensemble std
        self.models = []
        for path in sorted(glob.glob(model_glob)):
            m = WorldModel()
            m.load_state_dict(torch.load(path))
            m.eval()
            self.models.append(m)
        assert self.models, f"no world models at {model_glob}"
        self.plans = drive_plans(horizon)
        self.first = self.plans[:, 0, :3].argmax(-1)

    def reset(self):
        self.h = [torch.zeros(1, HID) for _ in self.models]
        self.prev = torch.zeros(1, N_ACT)

    @torch.no_grad()
    def observe(self, obs: dict, plan: bool = True):
        """Update every member's state with the new observation (and re-plan if ``plan``)."""
        self.h_before = self.h
        self.grid = torch.from_numpy(obs["grid"].astype(np.float16)).unsqueeze(0)   # as stored in training
        self.vec = torch.from_numpy(obs["vec"]).unsqueeze(0)
        self.h = [m.step_filter(h, self.grid, self.vec, self.prev) for m, h in zip(self.models, self.h)]
        if plan:
            self.values = self.plan_values()[0]

    def record(self, action):
        self.prev = torch.zeros(1, N_ACT)
        self.prev[0, int(action[0])] = 1.0
        self.prev[0, 3 + int(action[1])] = 1.0

    @torch.no_grad()
    def plan_values(self, hs: list[torch.Tensor] | None = None) -> torch.Tensor:
        """Ensemble value of every plan. hs: per-member states (N,HID) -> (N, n_plans)."""
        hs = self.h if hs is None else hs
        n, P = hs[0].shape[0], len(self.plans)
        acts = self.plans.repeat(n, 1, 1)
        vals = torch.stack([m.rollout_value(h.repeat_interleave(P, 0), acts).view(n, P)
                            for m, h in zip(self.models, hs)])
        return vals.mean(0) - self.pessimism * vals.std(0)

    def drive(self, creep: bool = True) -> int:
        """First action of the best plan; without ``creep``, of the best plan that only stops and goes."""
        n = len(self.values) if creep else 1 + len(SWITCH)       # plans: go now, the stop plans, the creep plans
        return int(self.first[self.values[:n].argmax()])

    @torch.no_grad()
    def belief(self) -> np.ndarray:
        return torch.stack([m.belief_probs(h)[0] for m, h in zip(self.models, self.h)]).mean(0).numpy()

    # ------------------------------------------------------ value of information
    def _answers(self, target: str):
        """Possible replies (probability, slot content) under the current belief."""
        p_car, dist, speed, p_yield, _, eta = self.belief()
        p_car, p_yield = float(np.clip(p_car, 0, 1)), float(np.clip(p_yield, 0, 1))
        empty = [0.0, 1.0, 0.0, 0.5, 0.0]
        if target in ("lane", "car"):
            # a lane reply comes from a connected car and reports its intent; no car -> no reply
            return [(p_car * p_yield, [1.0, dist, speed, 1.0, 0.0]),
                    (p_car * (1 - p_yield), [1.0, dist, speed, 0.0, 0.0])]
        extra = float(np.clip(eta, 0, 1)) if target == "truck" else 0.0
        return [(p_car, [1.0, dist, speed, 0.5, extra]), (1 - p_car, empty[:4] + [extra])]

    @torch.no_grad()
    def answer_values(self, targets: list[str]) -> list[tuple]:
        """For every possible answer of every target: (target, probability, slot content,
        value of going now, value of the best waiting plan), as if the answer arrived now.
        All answers are scored in one batch."""
        rows, meta = [], []
        for t in targets:
            o = 6 + SLOT_IDX[t] * SLOT_FIELDS
            for p, content in self._answers(t):
                v = self.vec[0].clone()
                v[o:o + 3] = torch.tensor([1.0, 0.0, 0.0])           # has_info, age 0, not pending
                v[o + 3:o + 8] = torch.tensor(content)
                rows.append(v)
                meta.append((t, p, content))
        if not rows:
            return []
        n = len(rows)
        hs = [m.step_filter(h.repeat(n, 1), self.grid.repeat(n, 1, 1, 1), torch.stack(rows),
                            self.prev.repeat(n, 1)) for m, h in zip(self.models, self.h_before)]
        v = self.plan_values(hs)                                     # (n, plans); plan 0 = go now
        return [(t, p, c, float(v[i, 0]), float(v[i, 1:].max())) for i, (t, p, c) in enumerate(meta)]


@torch.no_grad()
def go_risk(planner, worst: bool = False, horizon: int = 40) -> float:
    """Chance of a crash within the horizon (8 s) if the car goes now and keeps going: the ensemble's
    average, or with ``worst`` its most worried member. ``planner``: anything with ``models`` and ``h``."""
    act = torch.zeros(1, N_ACT)
    act[0, GO], act[0, 3] = 1.0, 1.0
    out = []
    for m, h in zip(planner.models, planner.h):
        z, alive, pc = h, 1.0, 0.0
        for _ in range(horizon):
            z = m.imagine(z, act)
            p = m.event(z).softmax(-1)[0]
            pc += alive * float(p[1])
            alive *= float(p[0])
        out.append(pc)
    return float(np.max(out) if worst else np.mean(out))


_MODELS: dict = {}      # world-model copies by path pattern, loaded once per process


class RiskLineDriver(Policy):
    """Model-based driver for blind-turn scene A7 (docs/DECISIONS.md, Dec 6).

    It approaches as the hand-written driver does (``Policy.drive``: go to 8 m before the line, creep
    to 1 m before it, then stop) and goes when the world model's imagined crash risk for going now,
    read from the most worried of the three copies, is under ``LINE``. It asks nobody.

    It keeps its own model state, so any loop that calls ``reset`` once and ``act`` every step can use
    it. The model is always shown a price of 0, as in the run it passed: the price does not drive.
    """
    name = "risk-line driver"
    # the A7 model and line; LWTA_WM and LWTA_LINE swap in another road's (scripts/road_a8.py sets them for road A8)
    WM = os.environ.get("LWTA_WM", "runs/wm_a7b/wm_*.pt")
    LINE = float(os.environ.get("LWTA_LINE", 0.10))         # 0.10 picked on tuning seeds 7,904,000+ and 7,905,000+

    @property
    def models(self):
        if self.WM not in _MODELS:
            _MODELS[self.WM] = Planner(self.WM).models
        return _MODELS[self.WM]

    def reset(self, env):
        super().reset(env)
        self.h = [torch.zeros(1, HID) for _ in self.models]
        self.last_drive, self.risk = None, None

    def right_to_go(self, env) -> bool:
        """Ground truth, for the cheating rule only: copy the episode and go for 8 s; right if it does not crash."""
        sim = copy.deepcopy(env)
        for _ in range(40):
            _, _, term, trunc, info = sim.step((GO, 0))
            if term or trunc:
                return info["reason"] != "crash"
        return True

    def safe_with(self, env, messages=None) -> bool:
        """Would it go now? The model reads answers from the observation, so ``messages`` is not used."""
        if self.risk is None:
            self.risk = go_risk(self, worst=True)
        return self.risk < self.LINE

    @torch.no_grad()
    def act(self, env):
        prev = torch.zeros(1, N_ACT)
        if self.last_drive is not None:     # last step's action: its own drive and the question the env sent
            asked = env.last_requests[0][0] if env.last_requests else "none"
            prev[0, self.last_drive] = prev[0, 3 + REQUESTS.index(asked)] = 1.0
        grid = torch.from_numpy(env.last_obs["grid"].astype(np.float16)).unsqueeze(0)
        vec = torch.from_numpy(env.last_obs["vec"]).unsqueeze(0).clone()
        vec[0, 3] = 0.0                     # the price
        self.h = [m.step_filter(h, grid, vec, prev) for m, h in zip(self.models, self.h)]
        self.risk = None
        deciding = not self.committed and -8.0 <= env.ego_progress() <= 3.0    # else ``drive`` goes anyway
        self.last_drive = self.drive(env, deciding and self.safe_with(env))
        return self.last_drive, NONE


class PlannerAgent:
    """Keeps the world model's state up to date; drives with the planner, or with ``driver``
    (a hand-written policy) if one is given; asks according to ``mode``.

    none     never ask
    all      ask everyone: cycle through the five targets, one request per step
    truck    one neighbor only: ask the truck whenever its reply is stale and none is pending
    random   ask a random target with probability ``p`` each step
    voi      the one-step world-model rule (needs ``driver``): ask the target whose possible
             answers would most likely flip the driver from waiting to going, weighted by how
             much the world model thinks going would gain, if that beats the price in bits
    policy   a learned request policy: ``request_fn(features, env) -> request index``
    """

    def __init__(self, planner: Planner, mode: str = "none", p: float = 0.1, request_fn=None,
                 driver=None, seed: int = 0, creep_until: float | None = None):
        self.planner, self.mode, self.p, self.request_fn, self.driver = planner, mode, p, request_fn, driver
        self.creep_until = creep_until      # the planner may creep only before this point on the route [m from the line]
        self.name = f"{'driver' if driver else 'planner'} + {mode}"
        self.rng = np.random.default_rng(seed)

    def reset(self, env):
        self.planner.reset()
        if self.driver:
            self.driver.reset(env)
        self.k = 0

    def features(self, env) -> np.ndarray:
        """Request-policy input: world-model state (member 0), observation vector, one-hot cost level."""
        levels = env.config["cost_levels"]
        cost = np.eye(len(levels), dtype=np.float32)[int(np.argmin([abs(env.cost - c) for c in levels]))]
        return np.concatenate([self.planner.h[0][0].numpy(), env.last_obs["vec"], cost])

    def voi_request(self, env) -> int:
        d = self.driver
        if d.committed or d.safe_with(env, env.messages):
            return 0
        pending = {t for _, t in env.pending}
        ok = [t for t in TARGETS if t not in pending and not (t == "car" and env.known_vid is None)]
        gain = dict.fromkeys(ok, 0.0)
        for t, p, content, v_go, v_wait in self.planner.answer_values(ok):
            msgs = dict(env.messages)
            msgs[SLOT_OF[t]] = dict(zip(("present", "dist", "speed", "yields", "extra"), content), age=0)
            if d.safe_with(env, msgs):
                gain[t] += p * max(0.0, v_go - v_wait)
        best, top = 0, 1e-3
        for t, g in gain.items():
            g -= env.cost * BITS[t] / 100.0
            if g > top:
                best, top = TARGETS.index(t) + 1, g
        return best

    def request(self, env) -> int:
        pending = {t for _, t in env.pending}
        if self.mode == "none":
            return 0
        if self.mode == "all":
            self.k += 1
            return 1 + (self.k - 1) % 5
        if self.mode == "truck":
            m = env.messages["truck"]
            return 1 if "truck" not in pending and (m is None or m["age"] > 10) else 0
        if self.mode == "random":
            return int(self.rng.integers(1, 6)) if self.rng.uniform() < self.p else 0
        if self.mode == "voi":
            return self.voi_request(env)
        # learned policy: same gate as the one-step rule, it only decides while the driver waits
        if self.driver and (self.driver.committed or self.driver.safe_with(env, env.messages)):
            return 0
        return int(self.request_fn(self.features(env), env))

    def act(self, env):
        self.planner.observe(env.last_obs, plan=self.driver is None)
        drive = self.driver.act(env)[0] if self.driver else self.planner.drive(
            self.creep_until is None or env.ego_progress() < self.creep_until)
        a = (drive, self.request(env))
        self.planner.record(a)
        return a
