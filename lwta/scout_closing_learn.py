"""The request learner on the blocked lane: every 0.5 s it picks whom to ask, or nobody, while
the planner on the learned world model drives and uses the answers (plan and pass/fail:
docs/DECISIONS.md, Nov 27).

Choices: nobody, or one of 8 cars of the line: the 4 just ahead of the ego (nearest first), then
the 4 just behind. A car cannot be picked if its slot is empty, it is not connected, it has
already answered, or its blinker is on. The reply is instant and truthful and goes into the
planner's model before it plans on the same step.

Input (86 numbers): the ego; each slot; the planner's last imagined scores; questions so far;
the price as a one-hot code. The policy runs here in numpy, so the workers need no torch.
"""

from __future__ import annotations

import numpy as np

from .scout_closing import V_MAX, ClosingLane
from .scout_closing_wm import LearnedPlanner, Nets

PRICES = (0.0, 0.0095, 0.0191, 0.0286)       # free, then the road check's three formula prices
CONFIG = {"n_cars": 24}
AHEAD = BEHIND = 4
SLOTS = AHEAD + BEHIND
N_ACT = 1 + SLOTS
PER_SLOT = 9
N_FEAT = 5 + PER_SLOT * SLOTS + 4 + 1 + len(PRICES)

_nets = {}


def slot_cars(env: ClosingLane) -> np.ndarray:
    """The car in each slot, -1 where there is none."""
    p, line = env.place(), env.line
    ahead = list(line[max(0, p - AHEAD):p][::-1])
    behind = list(line[p:p + BEHIND])
    return np.array(ahead + [-1] * (AHEAD - len(ahead)) + behind + [-1] * (BEHIND - len(behind)))


def choice_mask(env: ClosingLane, known: np.ndarray, cars: np.ndarray) -> np.ndarray:
    c = np.maximum(cars, 0)
    return np.concatenate([[True], (cars >= 0) & env.connected[c] & ~known[c] & ~env.signal[c]])


def features(env: ClosingLane, known: np.ndarray, planner, cars: np.ndarray, price_i: int, asked: int) -> np.ndarray:
    x = np.zeros(N_FEAT, np.float32)
    x[:5] = env.ve / 20, (env.block - env.xe) / 100, env.place() / env.n, len(env.line) / env.n, env.t / 30
    where = {k: j for j, k in enumerate(env.line)}
    for s, k in enumerate(cars):
        if k < 0:
            continue
        j = where[k]
        room = (env.x[env.line[j - 1]] - env.x[k]) / 50 if j > 0 else 2.0
        yes = bool(known[k] and env.leaves[k])
        x[5 + PER_SLOT * s:5 + PER_SLOT * (s + 1)] = (
            1.0, (env.x[k] - env.xe) / 50, env.v[k] / 20, room, env.signal[k], env.connected[k],
            yes, known[k] and not env.leaves[k], (env.t_leave[k] - env.t) / 10 if yes else 0.0)
    o = 5 + PER_SLOT * SLOTS
    scores = getattr(planner, "scores", None)
    if scores is not None:
        top = np.sort(scores)[::-1]
        x[o:o + 4] = top[0], top[0] - top[1], planner.current[0] / 20, float(planner.current[1])
    x[o + 4] = asked / 10
    x[o + 5 + price_i] = 1.0
    return x


def forward(w: dict, x: np.ndarray):
    """The request net (weights named as in the torch module of scripts/scout_closing_learn.py)."""
    h = np.tanh(w["body.0.weight"] @ x + w["body.0.bias"])
    h = np.tanh(w["body.2.weight"] @ h + w["body.2.bias"])
    return w["pi.weight"] @ h + w["pi.bias"], float((w["v.weight"] @ h + w["v.bias"])[0])


def chooser(kind: str, w: dict | None = None, rng=None, eps: float = 0.0, rate: float = 0.0):
    """kind "ppo": sample from the policy; "dqn": the best value, a random open choice with
    probability eps; "random": a random open slot with probability rate; "none": never asks."""

    def choose(x, m):
        if kind == "none":
            return 0, None
        if kind == "random":
            free = np.flatnonzero(m[1:])
            return (int(rng.choice(free)) + 1 if len(free) and rng.random() < rate else 0), None
        out, v = forward(w, x)
        out = np.where(m, out, -1e9)
        if kind == "ppo":
            logp = out - out.max()
            logp -= np.log(np.exp(logp).sum())
            a = int(rng.choice(N_ACT, p=np.exp(logp)))
            return a, (float(logp[a]), v)
        if eps and rng.random() < eps:
            return int(rng.choice(np.flatnonzero(m))), None
        return int(np.argmax(out)), None

    return choose


def run_episode(seed: int, choose, price_i: int, config: dict = CONFIG, rnd: int = 3):
    """One episode with the planner driving. Returns (result, steps), one step per decision:
    (input, open choices, action, what the chooser kept)."""
    if rnd not in _nets:
        _nets[rnd] = Nets(f"runs/scout_closing/wm_r{rnd}.npz")
    env = ClosingLane(seed, config)
    planner = LearnedPlanner(_nets[rnd], "none")
    book = planner.book
    steps, asked_cars, slot_count = [], [], [0] * SLOTS
    while not env.done:
        if env.moving_over:
            env.step(V_MAX, True)
            continue
        if planner.since >= planner.every - 1e-9:
            book._update_known(env)
            cars = slot_cars(env)
            m = choice_mask(env, book.known, cars)
            x = features(env, book.known, planner, cars, price_i, book.asked)
            a, kept = choose(x, m)
            if a:
                book.known[cars[a - 1]] = True
                book.asked += 1
                asked_cars.append(int(cars[a - 1]))
                slot_count[a - 1] += 1
            steps.append((x, m, a, kept))
        env.step(*planner.act(env))
    res = dict(score=env.score(), crashed=bool(env.crashed), asked=book.asked,
               yes=int(sum(env.leaves[k] for k in asked_cars)), slots=slot_count,
               open_steps=int(sum(m[1:].any() for _, m, _, _ in steps)), decisions=len(steps))
    return res, steps
