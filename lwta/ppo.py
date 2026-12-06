"""PPO request policy: decides who to ask (or nobody) while the informed hand-written driver drives.

Input: the world model's state h_t (member 0), the observation vector (message slots etc.) and the
cost level as a one-hot code. Output: one of the 6 request options.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .env import BlindTurnEnv
from .planner import Planner, PlannerAgent, RiskLineDriver
from .policies import GapDriver, InformedDriver, LineDriver
from .turn import CONNECTED, TurnEnv
from .turn_policies import Asker, run_episode
from .world_model import HID

N_FEAT = HID + 38 + 6          # world-model state, observation vector, one-hot cost level
GRIDS = {"wide": (0.0, 0.05, 0.1, 0.2, 0.5, 1.0),      # first sweep
         "fine": (0.0, 0.005, 0.01, 0.02, 0.03, 0.05),  # second sweep, where some asking pays
         # Dec 2, every car connected: free, the check's three formula prices at a crash of -5
         # (docs/RESULTS_turn_connected.md), and 12.5% and 100% of its break-even 0.0229 to fill
         # the network's six price slots
         "connected": (0.0, 0.0029, 0.0057, 0.0115, 0.0172, 0.0229)}


class RequestNet(nn.Module):
    def __init__(self, levels=GRIDS["wide"]):
        super().__init__()
        self.register_buffer("levels", torch.tensor(levels))   # cost grid it's trained on (one-hot code)
        self.body = nn.Sequential(nn.Linear(N_FEAT, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.pi = nn.Linear(128, 6)
        self.v = nn.Linear(128, 1)
        nn.init.zeros_(self.pi.weight)
        nn.init.constant_(self.pi.bias, 0.0)
        with torch.no_grad():
            self.pi.bias[0] = 3.3           # start out asking on ~15% of steps

    def forward(self, x):
        y = self.body(x)
        return self.pi(y), self.v(y)[..., 0]


def load_request_fn(path: str):
    state = torch.load(path)
    state.setdefault("levels", torch.tensor(GRIDS["wide"]))   # checkpoints from before the grid was saved
    net = RequestNet()
    net.load_state_dict(state)
    net.eval()

    @torch.no_grad()
    def fn(feat, env):
        # sample, as in training: the policy asks on ~10-20% of waiting steps, so argmax would never ask
        logits = net(torch.from_numpy(feat).float())[0]
        return int(torch.distributions.Categorical(logits=logits).sample())
    fn.levels = net.levels.tolist()
    return fn


# ------------------------------------------------------------- rollout worker
_W = {}


def _init_worker(levels=GRIDS["wide"], connected=False, relative=False, scene=None):
    """``connected``: the Dec 2 blind turn (every car connected, answer fixes) with the careful driver.

    ``scene`` with ``risk_driver``: the model-based risk-line driver drives (Dec 6), and the learner's input
    comes from the same world model.

    ``relative`` (connected only): the blocked lane's scoring. Each step's reward is minus the price
    paid at that step; the last step adds the episode's score before prices minus the same driver's
    score with no questions on the same road. ``scene``: config changes on top (Dec 4 search).
    """
    torch.set_num_threads(1)
    risk = False
    if connected:
        config = {**CONNECTED, **(scene or {}), "cost_levels": list(levels)}
        gap, risk = config.pop("gap_driver", False), config.pop("risk_driver", False)      # Dec 4 long road; Dec 6
        _W["driver_cls"] = RiskLineDriver if risk else GapDriver if gap else LineDriver
        _W["env"] = TurnEnv(config)
        _W["driver"] = _W["driver_cls"]()
        # same config, price left unset: the price is drawn from the world's random numbers in reset
        _W["never_env"] = TurnEnv(config) if relative else None
    else:
        _W["env"] = BlindTurnEnv({"cost_levels": list(levels)})
        _W["driver"] = InformedDriver()
    _W["planner"] = Planner(RiskLineDriver.WM) if risk else Planner()


def collect(args):
    """Run whole episodes with the current policy until at least ``steps`` steps."""
    state, seed0, steps = args
    net = RequestNet()
    net.load_state_dict(state)
    env, rng = _W["env"], np.random.default_rng(seed0)
    buf = {k: [] for k in ("x", "a", "logp", "v", "r", "done", "decide")}
    eps, seed = [], seed0
    while len(buf["r"]) < steps:
        captured = {}       # filled only at steps where the policy decides (the driver is waiting)

        @torch.no_grad()
        def request_fn(feat, env):
            x = torch.from_numpy(feat).float()
            logits, v = net(x)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            captured.update(x=x, a=int(a), logp=float(dist.log_prob(a)), v=float(v))
            return int(a)

        agent = PlannerAgent(_W["planner"], "policy", request_fn=request_fn, driver=_W["driver"])
        env.reset(seed=seed)
        agent.reset(env)
        seed += 1
        ret, done, paid, start = 0.0, False, 0.0, len(buf["r"])
        while not done:
            captured.clear()
            act = agent.act(env)
            buf["decide"].append(bool(captured))
            if not captured:            # gated step: no choice made, but its value still feeds GAE
                with torch.no_grad():
                    x = torch.from_numpy(agent.features(env)).float()
                    captured.update(x=x, a=0, logp=0.0, v=float(net(x)[1]))
            _, r, term, trunc, info = env.step(act)
            done = term or trunc
            ret += r
            for k in ("x", "a", "logp", "v"):
                buf[k].append(captured[k])
            if _W.get("never_env"):
                r, paid = paid - env.log["paid"], env.log["paid"]      # minus the price paid at this step
            buf["r"].append(r)
            buf["done"].append(done)
        if _W.get("never_env"):
            base = run_episode(_W["never_env"], Asker("never", driver=_W["driver_cls"]), seed - 1)["return"]
            buf["r"][-1] += ret + paid - base
        eps.append({"return": ret, "train_return": float(sum(buf["r"][start:])), "reason": info["reason"],
                    "requests": info["requests"], "cost": info["cost"]})
    out = {k: np.array(v) if k != "x" else torch.stack(v).numpy() for k, v in buf.items()}
    return out, eps


def gae(r, v, done, gamma=0.99, lam=0.95):
    """Advantages for a buffer of whole episodes (every episode ends inside the buffer)."""
    adv = np.zeros_like(r)
    last = 0.0
    for t in range(len(r) - 1, -1, -1):
        nxt = 0.0 if done[t] else v[t + 1]
        delta = r[t] + gamma * nxt - v[t]
        last = delta + gamma * lam * (0.0 if done[t] else last)
        adv[t] = last
    return adv, adv + v
