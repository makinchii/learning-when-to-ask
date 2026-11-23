"""PPO request policy for the right-turn lane: decides who to ask (or nobody) while the
hand-written window driver drives and uses the answers.

Input: the observation, the world model's state, and the cost level as a one-hot code.
Output: one of ten request options. It only chooses while the car is still getting into the
lane; a slot with no car in it cannot be chosen.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .lane import FRIENDLY_CONFIG, SLOTS, LaneEnv
from .lane_policies import Driver, run_rule
from .lane_wm import HID, N_ACT, N_OBS, LaneWorldModel

COSTS = (0.0, 0.0211, 0.0422, 0.0633)
EARLY = (9, 1)                           # the early phase lasts as if asking 9 cars; back unless 1 says yes
N_FEAT = N_OBS + HID + len(COSTS)
BACK = 1 + SLOTS                         # extra choice in the early phase when the learner makes the call: join the back now


def call_of(run_name: str) -> str:
    """Who makes the back-or-window call in a run: "learner" if its name says so, else the fixed rule."""
    return "learner" if "learnercall" in run_name else "rule"
SCALE = 1.0                              # the reward is already a small difference


class RequestNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(N_FEAT, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.pi = nn.Linear(128, 2 + SLOTS)
        self.v = nn.Linear(128, 1)
        nn.init.zeros_(self.pi.weight)
        nn.init.zeros_(self.pi.bias)
        with torch.no_grad():
            self.pi.bias[0] = 4.0        # start out asking on a few percent of steps

    def forward(self, x, mask):
        y = self.body(x)
        return self.pi(y).masked_fill(~mask, -1e9), self.v(y)[..., 0]


class Agent:
    """The window driver, the world model kept in step (if given), and a request chosen by ``choose``.
    call "rule": the driver joins the back unless an early answer is a yes. call "learner": the car
    goes to the window unless ``choose`` picks BACK during the early phase."""

    def __init__(self, wm, choose, call="rule"):
        self.wm, self.choose, self.call = wm, choose, call
        self.driver = Driver("driver", who="external", sample=EARLY if call == "rule" else (EARLY[0], 0))

    def reset(self, env: LaneEnv, seed: int = 0):
        self.driver.reset(env, seed)
        self.h = None

    def deciding(self, env: LaneEnv) -> bool:
        return env.mode == "left" and env.moving is None and (self.driver.sampling or not self.driver.back)

    def features(self, env: LaneEnv, obs: np.ndarray):
        onehot = np.zeros(len(COSTS), np.float32)
        onehot[int(np.argmin([abs(env.cost - c) for c in COSTS]))] = 1.0
        h = np.zeros(HID, np.float32) if self.h is None else self.h[0, 0].numpy()
        mask = np.ones(2 + SLOTS, bool)
        mask[1:BACK] = obs[10::7][:SLOTS] > 0.5      # only slots that hold a car
        mask[BACK] = self.call == "learner" and self.driver.sampling
        return np.concatenate([obs, h, onehot]), mask

    @torch.no_grad()
    def act(self, env: LaneEnv):
        obs = env._observe()
        deciding = self.deciding(env)
        request = self.choose(self, env, obs) if deciding else 0
        if request == BACK:
            self.driver.sampling, self.driver.back, request = False, True, 0
        drive = self.driver.act(env)[0]
        if self.wm is None:
            return drive, request
        a = torch.zeros(1, 1, N_ACT)
        a[0, 0, drive] = 1.0
        a[0, 0, 4 + request] = 1.0
        _, self.h = self.wm(torch.from_numpy(obs)[None, None], a, self.h)
        return drive, request


def load_wm(path: str = "runs/lane_friendly_wm/model0.pt") -> LaneWorldModel:
    wm = LaneWorldModel()
    wm.load_state_dict(torch.load(path))
    wm.eval()
    return wm


# ------------------------------------------------------------- rollout worker
_W = {}


def init_worker():
    torch.set_num_threads(1)
    _W["env"] = LaneEnv({"cost": None, "cost_levels": list(COSTS), **FRIENDLY_CONFIG})
    _W["wm"] = load_wm()


def collect(args):
    """Run whole episodes with the current policy until at least ``steps`` decision steps."""
    state, seed, steps, call = args
    net = RequestNet()
    net.load_state_dict(state)
    torch.manual_seed(seed)
    buf = {k: [] for k in ("x", "mask", "a", "logp", "v", "r", "done")}
    eps = []

    def choose(agent, env, obs):
        x, mask = agent.features(env, obs)
        logits, v = net(torch.from_numpy(x), torch.from_numpy(mask))
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        buf["x"].append(x), buf["mask"].append(mask), buf["a"].append(int(a))
        buf["logp"].append(float(dist.log_prob(a))), buf["v"].append(float(v))
        return int(a)

    agent = Agent(_W["wm"], choose, call)
    env = _W["env"]
    while len(buf["r"]) < steps:
        base = run_rule(env, "back", seed)["return"]          # the same episode with no questions: it joins the back
        env.reset(seed=seed)
        agent.reset(env, seed)
        seed += 1
        ret, done, bits, paid, first = 0.0, False, 0, 0.0, len(buf["r"])
        while not done:
            n = len(buf["a"])
            _, r, term, trunc, info = env.step(agent.act(env))
            done = term or trunc
            ret += r
            if len(buf["a"]) > n:                    # a decision step pays for its own question at once
                price = env.cost * (info["bits"] - bits) / 100.0
                paid += price
                buf["r"].append(-price * SCALE), buf["done"].append(False)
            bits = info["bits"]
        if len(buf["r"]) > first:                    # what the questions changed in the driving, paid at the end
            buf["r"][-1] += (ret + paid - base) * SCALE
            buf["done"][-1] = True
        eps.append({"return": ret, "gain": ret - base,"reason": info["reason"], "requests": info["requests"], "cost": info["cost"],
                    "caused": info["caused"]})
    return {k: np.array(v) for k, v in buf.items()}, eps
