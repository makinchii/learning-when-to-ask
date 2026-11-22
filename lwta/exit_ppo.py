"""PPO on the backed-up exit lane: one policy that drives and asks.

Input: the environment's 67-number observation plus the cost level as a one-hot code.
Output every step: a drive action (stop, creep, go, move over) and a question (none, or one of
nine cars). With ``ask=False`` the question is always "none", which gives the same learner
with asking switched off. Design and pass/fail: docs/DECISIONS.md, Nov 22.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .exit import SLOTS, ExitEnv

COSTS = (0.0, 0.0767, 0.1534, 0.2300)     # 0 and the three costs from the exit check with the real detour
N_OBS = 4 + SLOTS * 7
SCALE = 0.1                               # rewards are scaled for training: a crash is -100


class ExitNet(nn.Module):
    def __init__(self, ask: bool = True):
        super().__init__()
        self.ask = ask
        self.body = nn.Sequential(nn.Linear(N_OBS + len(COSTS), 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.drive = nn.Linear(128, 4)
        self.request = nn.Linear(128, 1 + SLOTS)
        self.v = nn.Linear(128, 1)
        for head in (self.drive, self.request):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        with torch.no_grad():
            self.drive.bias[3] = -3.0      # start out rarely moving over: into a closed gap it is a crash
            self.request.bias[0] = 2.5     # start out asking on about one step in three

    def forward(self, x):
        y = self.body(x)
        return self.drive(y), self.request(y), self.v(y)[..., 0]

    def dists(self, x):
        d, r, v = self(x)
        return torch.distributions.Categorical(logits=d), torch.distributions.Categorical(logits=r), v


def features(obs: np.ndarray, cost: float) -> np.ndarray:
    onehot = np.zeros(len(COSTS), np.float32)
    onehot[int(np.argmin([abs(cost - c) for c in COSTS]))] = 1.0
    return np.concatenate([obs, onehot])


@torch.no_grad()
def act(net: ExitNet, x: torch.Tensor):
    """Sample an action; returns (drive, request, log-probability, value)."""
    dd, dr, v = net.dists(x)
    drive = dd.sample()
    request = dr.sample() if net.ask else torch.tensor(0)
    logp = dd.log_prob(drive) + (dr.log_prob(request) if net.ask else 0.0)
    return int(drive), int(request), float(logp), float(v)


def run_episode(env: ExitEnv, net: ExitNet, seed: int, buf: dict | None = None) -> dict:
    obs, _ = env.reset(seed=seed)
    ret, done, forced = 0.0, False, 0
    while not done:
        x = torch.from_numpy(features(obs, env.cost))
        drive, request, logp, v = act(net, x)
        obs, r, term, trunc, info = env.step((drive, request))
        done = term or trunc
        ret += r
        if buf is not None:
            for k, val in (("x", x.numpy()), ("drive", drive), ("request", request), ("logp", logp), ("v", v),
                           ("r", r * SCALE), ("done", done)):
                buf[k].append(val)
    return {"seed": seed, "return": ret, "reason": info["reason"], "time": info["time"], "cost": info["cost"],
            "requests": info["requests"], "replies": info["replies"], "bits": info["bits"],
            "by_slot": info["by_slot"], "crawl": info["crawl"]}


# ------------------------------------------------------------- rollout worker
_W = {}


def init_worker():
    torch.set_num_threads(1)
    _W["env"] = ExitEnv({"cost_levels": list(COSTS)})


def collect(args):
    """Run whole episodes with the current policy until at least ``steps`` steps."""
    state, ask, seed, steps = args
    net = ExitNet(ask)
    net.load_state_dict(state)
    torch.manual_seed(seed)
    buf = {k: [] for k in ("x", "drive", "request", "logp", "v", "r", "done")}
    eps = []
    while len(buf["r"]) < steps:
        eps.append(run_episode(_W["env"], net, seed, buf))
        seed += 1
    return {k: np.array(v) for k, v in buf.items()}, eps
