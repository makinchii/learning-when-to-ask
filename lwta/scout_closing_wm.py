"""Scout only: a learned world model for the blocked lane, and the same pedal planner run inside it.

Two small networks, trained on logged driving, replace the simulator in the planner of
``scout_closing_plan.py``:

- the car model: how one car of the line moves in the next 0.5 s, given its speed, the car ahead
  of it, whether it has started to turn off, and its usual following gap. One network, shared by
  every car in the line.
- the ego model: how the ego moves in the next 0.5 s given its pedal action (wanted speed, "move
  over" pressed or not), the blockage and the line cars just ahead of and behind it, and whether
  pressing "move over" takes effect (the safety rule is learned from what it did in the data).

Written by hand, not learned: who is ahead of whom in the line, a car counting as out of the line
once it is 3 m to the side, and the score (time until the ego is past the blockage). The model
never predicts a crash; the safety rule on the real car is what prevents them.

What the planner does not know is left out, as before: a car turns off in imagination only if
its blinker is on or the planner was told its plan.
"""

from __future__ import annotations

import numpy as np

from .scout_closing import DT, T_MAX, TIME_PRICE, V_MAX, WAIT_BACK, ClosingLane, Driver
from .scout_closing_plan import HORIZON, FastRoad, Planner

STEP = 0.5
SUB = int(round(STEP / DT))
N_CAR, N_EGO = 8, 12


# --------------------------------------------------------------------------------------------
# What the networks are shown. The same two functions build training data and drive imagination.
# --------------------------------------------------------------------------------------------
def car_features(x, v, y, xe, ve, ye, since, flow, usual):
    """One row per car. since: seconds since the car started to turn off, -1 if it has not (or is not known to)."""
    n = len(x)
    inline = y > -3.0
    gap, vl, has = np.full(n, 200.0), v.copy(), np.zeros(n)
    idx = np.flatnonzero(inline)                       # front first: cars in the line never overtake
    if len(idx) > 1:
        gap[idx[1:]] = x[idx[:-1]] - x[idx[1:]]
        vl[idx[1:]] = v[idx[:-1]]
        has[idx[1:]] = 1.0
    if ye <= 3.0:                                      # the ego is in the line (or nearly): the car behind it follows it
        behind = idx[x[idx] < xe]
        if len(behind) and xe - x[behind[0]] < gap[behind[0]]:
            i = behind[0]
            gap[i], vl[i], has[i] = xe - x[i], ve, 1.0
    target = np.full(n, 2.0 * flow)
    target[0] = flow
    f = np.stack([v / 20.0, np.minimum(gap, 200.0) / 50.0, (vl - v) / 10.0 * has, has, y / 4.0, since, target / 20.0, usual], 1)
    return f, inline


def ego_features(x, v, y, xe, ve, ye, mo, cmd, press, block):
    inline = y > -3.0
    ahead, behind = inline & (x > xe), inline & (x <= xe)
    hf = hr = 0.0
    dxf = dxr = 100.0
    vf = vr = ve
    if ahead.any():
        i = np.flatnonzero(ahead)[np.argmin(x[ahead])]
        hf, dxf, vf = 1.0, min(x[i] - xe, 100.0), v[i]
    if behind.any():
        i = np.flatnonzero(behind)[np.argmax(x[behind])]
        hr, dxr, vr = 1.0, min(xe - x[i], 100.0), v[i]
    room = float(np.clip(block - WAIT_BACK - xe, -60.0, 300.0))
    live = 0.0 if mo else 1.0
    return np.array([ve / 20.0, ye / 4.0, float(mo), cmd / 20.0 * live, float(press) * live, room / 100.0,
                     hf, dxf / 50.0, (vf - ve) / 10.0, hr, dxr / 50.0, (vr - ve) / 10.0])


def since_turning(t, leaves, t_leave):
    return np.where(leaves, np.clip(t - t_leave, -1.0, 3.0), -1.0)


def usual_gap(x0, flow):
    """Each car's usual time gap to the car ahead, read off the line at the start (0.5 for the first car)."""
    u = np.full(len(x0), 0.5)
    u[1:] = ((x0[:-1] - x0[1:]) / 1.03 - 10.0) / flow
    return u


# --------------------------------------------------------------------------------------------
# The trained networks, run with numpy (two hidden layers each)
# --------------------------------------------------------------------------------------------
class Nets:
    def __init__(self, path: str):
        z = np.load(path)
        self.car = [z[f"car_{i}"] for i in range(6)]
        self.ego = [z[f"ego_{i}"] for i in range(6)]
        self.car_in, self.car_out, self.ego_in, self.ego_out = z["car_in"], z["car_out"], z["ego_in"], z["ego_out"]

    @staticmethod
    def _mlp(w, h):
        h = np.maximum(h @ w[0] + w[1], 0.0)
        h = np.maximum(h @ w[2] + w[3], 0.0)
        return h @ w[4] + w[5]

    def cars(self, f):
        return self._mlp(self.car, (f - self.car_in[0]) / self.car_in[1]) * self.car_out[1] + self.car_out[0]

    def ego_step(self, f):
        """f: one row per imagined road."""
        out = self._mlp(self.ego, (f - self.ego_in[0]) / self.ego_in[1])
        return out[:, :3] * self.ego_out[1] + self.ego_out[0], out[:, 3]


class ModelLane:
    """The blocked lane as the learned model imagines it. Same attributes the drivers read on the real one."""

    def __init__(self, env: ClosingLane, known: np.ndarray, nets: Nets, flow: float, usual: np.ndarray):
        self.nets, self.flow, self.usual = nets, flow, usual
        self.c, self.n, self.block, self.finish = env.c, env.n, env.block, env.finish
        self.x, self.v, self.y = env.x.copy(), env.v.copy(), env.y.copy()
        self.xe, self.ve, self.ye = env.xe, env.ve, float(env.ego.position[1])
        self.t = env.t
        self.leaves = env.leaves & (env.signal | known)      # only the plans the planner knows of
        self.t_leave = env.t_leave
        self.moving_over = env.moving_over
        self.done = self.crashed = False
        self.t_done = None
        self._derive()

    def _derive(self):
        self.line = np.flatnonzero(self.y > -3.0)
        self.signal = self.leaves & (self.t >= self.t_leave - self.c["signal_lead"])

    def place(self) -> int:
        return int(np.sum(self.x[self.line] > self.xe))

    def step(self, speed: float, move_over: bool):
        step_all([self], [(speed, move_over)])

    def _inputs(self, speed: float, move_over: bool):
        since = since_turning(self.t, self.leaves, self.t_leave)
        f, inline = car_features(self.x, self.v, self.y, self.xe, self.ve, self.ye, since, self.flow, self.usual)
        fe = ego_features(self.x, self.v, self.y, self.xe, self.ve, self.ye, self.moving_over, speed, move_over, self.block)
        return f[inline], inline, fe

    def _apply(self, inline, d, de, start, move_over: bool):
        self.x[inline] += d[:, 0]
        self.v[inline] = np.maximum(self.v[inline] + d[:, 1], 0.0)
        self.y[inline] = np.minimum(self.y[inline] + d[:, 2], 0.0)
        if not self.moving_over and move_over and start > 0.0:
            self.moving_over = True
        self.xe += max(float(de[0]), 0.0)
        self.ve = max(self.ve + float(de[1]), 0.0)
        self.ye = float(np.clip(self.ye + de[2], 0.0, 4.0)) if self.moving_over else 4.0
        self.t += STEP
        self._derive()
        if self.moving_over and self.xe >= self.finish:
            self.done = True
            self.t_done = self.t - (self.xe - self.finish) / max(self.ve, 1.0)
        elif self.t >= T_MAX or len(self.line) == 0:
            self.done = True

    def score(self) -> float:
        return -TIME_PRICE * (self.t_done if self.t_done is not None else self.t)


def step_all(ims: list, acts: list):
    """One 0.5 s step of several imagined roads, with one call to each network for all of them."""
    inputs = [im._inputs(*a) for im, a in zip(ims, acts)]
    nets = ims[0].nets
    d = nets.cars(np.concatenate([f for f, _, _ in inputs]))
    de, start = nets.ego_step(np.stack([fe for _, _, fe in inputs]))
    k = 0
    for p, (im, (f, inline, _), a) in enumerate(zip(ims, inputs, acts)):
        im._apply(inline, d[k:k + len(f)], de[p], start[p], a[1])
        k += len(f)


class LearnedPlanner(Planner):
    """The planner of ``scout_closing_plan.py`` with the learned model in place of the simulator."""

    def __init__(self, nets: Nets, told: str = "none", horizon: float = HORIZON, every: float = 0.5,
                 shortcut: bool = False):
        super().__init__(told, horizon, every)
        self.nets = nets
        self.flow = self.usual = None
        self.shortcut = shortcut          # once the imagined ego is in the line, estimate the rest from the car ahead's speed

    def decide(self, env: ClosingLane):
        """A fresh plan now (used when logging driving, where an action is held for 0.5 s)."""
        if env.moving_over:
            return V_MAX, True
        self.since = np.inf
        return self.act(env)

    def _score_all(self, env: ClosingLane, plans) -> list:
        """Every plan imagined side by side: hold it for the horizon (or until moving over), then the fallback."""
        if self.flow is None:                             # first look at the road: its speed and each car's usual gap
            self.flow, self.usual = float(env.v[0]), usual_gap(env.x, float(env.v[0]))
        ims = [ModelLane(env, self.book.known, self.nets, self.flow, self.usual) for _ in plans]
        bases = [Driver("none", "back") for _ in plans]
        held = [0] * len(plans)
        self.rollouts += len(plans)
        hold = int(round(self.horizon / STEP))
        while True:
            live = [p for p, im in enumerate(ims) if not im.done]
            if not live:
                return [im.score() for im in ims]
            acts = []
            for p in live:
                im = ims[p]
                if held[p] < hold and not im.moving_over:
                    held[p] += 1
                    acts.append(plans[p])
                else:
                    held[p] = hold                        # the plan is over once it has moved over
                    acts.append((V_MAX, True) if im.moving_over else bases[p].act(im))
            step_all([ims[p] for p in live], acts)
            if self.shortcut:
                for p in live:
                    im = ims[p]
                    if im.moving_over and im.ye < 0.5 and not im.done:
                        ahead = im.line[im.x[im.line] > im.xe]             # front first: the last one is the nearest
                        v = float(im.v[ahead[-1]]) if len(ahead) else im.ve
                        im.t_done = min(im.t + max(im.finish - im.xe, 0.0) / max(v, 1.0), T_MAX)
                        im.done = True


# --------------------------------------------------------------------------------------------
# Logged driving for training
# --------------------------------------------------------------------------------------------
def snap(env: ClosingLane):
    return (env.x.copy(), env.v.copy(), env.y.copy(), env.xe, env.ve, float(env.ego.position[1]), bool(env.moving_over), env.t)


def collect_episode(seed: int, policy=None, t_stop: float = 45.0, config: dict | None = None) -> dict:
    """One logged episode: the road every 0.5 s and the pedal action held in between.

    policy: None for the round-0 mix (hand-written rules with random pedal stretches, or all
    random), or a function env -> (speed, press) called every 0.5 s (a planner).
    """
    rng = np.random.default_rng(seed + 1)
    env = ClosingLane(seed, config)
    env.road.__class__ = FastRoad
    driver = None
    if policy is None and rng.random() < 0.5:
        driver = Driver(str(rng.choice(["none", "all"])), str(rng.choice(["fwd", "hold", "drift", "back"])))
    eps = 0.15 if driver is not None else (1.0 if policy is None else 0.1)
    snaps, acts = [snap(env)], []
    hold, held = 0, (V_MAX, False)
    while not env.done and env.t < t_stop:
        if hold > 0:
            action, hold = held, hold - 1
        elif rng.random() < eps:
            vline = float(np.mean(env.v[env.line]))
            held = (float(rng.choice([0.0, 4.0, 8.0, vline - 2.0, vline, vline + 2.0, 16.0, V_MAX])), bool(rng.random() < 0.5))
            action, hold = held, int(rng.integers(0, 10))
        else:
            action = driver.act(env) if driver is not None else policy(env)
        for _ in range(SUB):
            if not env.done:
                env.step(*action)
        snaps.append(snap(env))
        acts.append((float(action[0]), bool(action[1])))
    return dict(seed=seed, snaps=snaps, acts=acts, leaves=env.leaves.copy(), t_leave=env.t_leave.copy(), block=env.block,
                flow=float(snaps[0][1][0]), usual=usual_gap(snaps[0][0], float(snaps[0][1][0])), crashed=env.crashed)


def training_rows(ep: dict):
    """(car inputs, car targets, ego inputs, ego targets) for one logged episode."""
    ci, co, ei, eo = [], [], [], []
    for (a, act), b in zip(zip(ep["snaps"][:-1], ep["acts"]), ep["snaps"][1:]):
        x, v, y, xe, ve, ye, mo, t = a
        x2, v2, y2, xe2, ve2, ye2, mo2, t2 = b
        if abs((t2 - t) - STEP) > 1e-6:
            continue                                        # the episode ended inside this step
        f, inline = car_features(x, v, y, xe, ve, ye, since_turning(t, ep["leaves"], ep["t_leave"]), ep["flow"], ep["usual"])
        ci.append(f[inline])
        co.append(np.stack([x2 - x, v2 - v, y2 - y], 1)[inline])
        ei.append(ego_features(x, v, y, xe, ve, ye, mo, act[0], act[1], ep["block"]))
        eo.append([xe2 - xe, ve2 - ve, ye2 - ye, float(mo2 and not mo), float(act[1] and not mo)])
    if not ci:
        return None
    return np.concatenate(ci), np.concatenate(co), np.array(ei), np.array(eo)
