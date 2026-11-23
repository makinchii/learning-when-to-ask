"""Hand-written drivers and asking rules for the right-turn lane, second version.

Two plans: join the back early (always works, slow), or drive on to the dashed window and get
in there. In the window every rule drives the same way: pick a gap, hold beside it with the
signal on, move over when it is open, cross a driver off after watching it not react. Rules
differ in the plan, which gap they pick, and who they ask. Used by ``scripts/check_lane.py``.
"""

from __future__ import annotations

import numpy as np

from .lane import CREEP, GO, MOVE, SIGNAL_SPEED, SLOTS, STANDSTILL, STOP, LaneEnv

DT = 0.2
WATCH = 2.2              # seconds beside a gap before concluding its driver is not making room
MAX_DELAY = 7            # reply delay honest rules allow for, in steps
TRUST = 25               # steps an answer is believed for (5 s): drivers reconsider
EARLY = 10               # "2 s earlier", in steps
LOOK_AHEAD = 4
PLAN = "window"          # the asking rules drive to the window, like the best never-ask rule on the dev seeds


def centre(env: LaneEnv, i: int) -> float:
    return float(env.x[i] + env.x[i - 1]) / 2


def room_kept(env: LaneEnv, i: int) -> float:
    return (env.gap(i) - STANDSTILL) / max(float(env.v[i]), 0.5)


class Driver:
    """plan: "back" joins the back at once; "window" always drives to the window; "choose" joins the
    back only if the queue already reaches past the window. hint: go for the roomiest nearby gap.
    who: who it asks in the window (see ``request``). sample: (n, yeses) asks the n nearest cars
    right after the signal and joins the back unless at least that many say yes. short: with fewer
    queue cars than this ahead at the start, it just joins the back and asks nothing."""

    def __init__(self, name, plan="window", hint=True, who=None, force=False, p=0.0, script=None, sample=None):
        self.name, self.plan, self.hint, self.who, self.force, self.p, self.script = name, plan, hint, who, force, p, script
        self.sample, self.short = sample, None

    def reset(self, env: LaneEnv, seed: int = 0):
        self.no, self.yes, self.asked = {}, {}, {}       # car -> step it was learned / asked
        self.watch, self.target = (None, 0.0), None
        self.rng = np.random.default_rng(seed)
        w0 = env.config["window"][0]
        self.back = self.plan == "back" or (self.plan == "choose" and env.tail() < w0 - 20.0)
        self.sampling = self.sample is not None
        if self.short and ((env.x > env.x_e) & (env.x < env.config["turn"])).sum() < self.short:
            self.back, self.sampling = True, False        # a short queue: the back is cheap, nothing worth asking

    # ---------------------------------------------------------------- knowledge
    def learn(self, env: LaneEnv):
        cheat = self.who in ("cheat", "script", "oracle")
        if cheat:                                         # knows what it would be told, right now
            known = np.arange(len(env.x)) if self.who == "oracle" else np.flatnonzero(env.connected)
            self.yes = {int(j): env.steps for j in known if env.willing[j]}
            self.no = {int(j): env.steps for j in known if not env.willing[j]}
        else:
            for car, (answer, step) in env.answers.items():
                (self.yes if answer else self.no)[car] = max(step, (self.yes if answer else self.no).get(car, -1))
                (self.no if answer else self.yes).pop(car, None) if step >= max(self.yes.get(car, -1), self.no.get(car, -1)) else None
            i = env.signalling()
            if i in self.yes and env.making_room(i):
                self.yes[i] = env.steps                   # it can see this one making room: no need to ask again
            for book in (self.yes, self.no):
                for car in [c for c, step in book.items() if env.steps - step > TRUST]:
                    del book[car]                         # too old to believe
        i = env.signalling()
        if i != self.watch[0]:
            self.watch = (i, env.time)
        elif i is not None and i not in self.yes and env.time - self.watch[1] >= WATCH and not env.making_room(i):
            self.no[i] = env.steps                        # watched it: it is not making room (for now)

    def candidates(self, env: LaneEnv) -> list:
        """Gaps still ahead of the ego that lie in the window, nearest first, not crossed off."""
        w0, w1 = env.config["window"]
        start = env.beside() or len(env.x)
        out = []
        for j in range(min(start, len(env.x) - 1), 0, -1):
            c = centre(env, j)
            if c > w1 - 4.0:
                break
            if c >= w0 and j not in self.no:
                out.append(j)
        return out

    def slot(self, env: LaneEnv, car: int) -> int:
        i = env.beside() or len(env.x)
        return 1 + i - car if 0 <= i - car < SLOTS and env.slot_car(i - car) == car else 0

    def ask(self, env: LaneEnv, car) -> int:
        r = self.slot(env, car) if car is not None else 0
        if r:
            self.asked[car] = env.steps
        return r

    def unknown(self, env: LaneEnv, car: int) -> bool:
        """Worth asking: nothing known, or its answer is about to go stale (ask again before it does)."""
        known = car in self.yes or car in self.no
        return env.steps - self.asked.get(car, -1000) > TRUST - MAX_DELAY - 1 and (not known or car in self.asked)

    # ------------------------------------------------------------------ the rule
    def choose(self, env: LaneEnv, cands: list):
        said_yes = [j for j in cands if j in self.yes]
        if said_yes:
            return said_yes[0]
        if self.target in cands:
            return self.target
        if not cands:
            return None
        return max(cands[:LOOK_AHEAD], key=lambda j: room_kept(env, j)) if self.hint else cands[0]

    def request(self, env: LaneEnv, cands: list) -> int:
        if self.who in (None, "external") or env.mode != "left" or env.moving is not None or self.back:
            return 0
        if self.who == "script":
            car = self.script.get(env.steps)
            return self.ask(env, car) if car is not None else 0
        if self.who == "random":
            return int(self.rng.integers(1, SLOTS + 1)) if self.rng.uniform() < self.p else 0
        t = self.target
        if self.who in ("cheat", "oracle"):               # one question, to the car it is going for
            return self.ask(env, t) if self.who == "cheat" and t in self.yes and env.steps - self.asked.get(t, -1000) > TRUST else 0
        if t in self.yes and self.who != "everyone":
            return 0                                      # someone said yes: go there
        if self.who == "next":
            return self.ask(env, t) if t is not None and self.unknown(env, t) else 0
        fresh = [j for j in cands if self.unknown(env, j) and self.slot(env, j)]
        if self.who == "roomiest":
            waiting = any(env.steps - s <= MAX_DELAY for s in self.asked.values())
            return self.ask(env, max(fresh, key=lambda j: room_kept(env, j))) if fresh and not waiting else 0
        return self.ask(env, fresh[0]) if fresh else 0    # everyone

    # ------------------------------------------------------------------ driving
    def drive(self, env: LaneEnv) -> int:
        if env.mode != "left" or env.moving is not None:
            return GO
        w0, w1 = env.config["window"]
        if self.back:
            return MOVE                                   # join the back, right after the signal
        if env.legal() and env.x_e >= w0:
            i = env.beside()
            if i is None or env.can_enter(i) or self.force:
                return MOVE
        aim = w1 - 3.0                                    # nothing to go for: wait at the end of the window
        if self.target is not None:
            aim = min(centre(env, self.target), aim)
        d, v = aim - env.x_e, env.v_e
        if d > max(v * v - 4.0, 0.0) / 12.0 + v * DT + 1.5:
            return GO
        return CREEP if d > 0.3 else STOP

    def act(self, env: LaneEnv):
        if self.sampling:                                 # the early questions: how friendly is the queue today?
            n, yeses = self.sample
            if self.who == "cheat":                       # knows what the n nearest would say; pays for one question
                cars = [c for c in (env.slot_car(k) for k in range(n)) if c is not None and env.connected[c]]
                said_yes = [c for c in cars if env.willing[c]]
                self.sampling, self.back = False, len(said_yes) < yeses
                self.learn(env)
                self.target = None
                return self.drive(env), self.ask(env, (said_yes or cars or [None])[0])
            last_chance = min(env.config["early"], env.tail() - 8.0)
            if env.steps < n + MAX_DELAY and env.x_e + 3 * env.v_e * DT <= last_chance:
                if self.who == "external":                # someone else picks the questions
                    return GO, 0
                return GO, (env.steps + 1 if env.steps < n and env.slot_car(env.steps) is not None else 0)
            self.sampling = False
            self.back = sum(answer for answer, _ in env.answers.values()) < yeses
        self.learn(env)
        cands = self.candidates(env) if env.mode == "left" else []
        self.target = self.choose(env, cands)
        return self.drive(env), self.request(env, cands)


NEVER = ("back", "window_turn", "window_hint", "choose_hint", "force")
SIMPLE_ASKING = ("next", "roomiest", "everyone")
RULES = NEVER + SIMPLE_ASKING + ("oracle", "cheat", "cheat_early")


def make(name: str, p: float = 0.0, script=None):
    if name[0] == "q" and name[1].isdigit():              # q<N>_<rule>: join the back if fewer than N queue cars ahead, else <rule>
        short, rest = name[1:].split("_", 1)
        rule = make(rest, p, script)
        rule.name, rule.short = name, int(short)
        return rule
    if name.startswith("sample_"):                        # sample_<who>_<n>_<yeses>: early questions, then <who> in the window
        _, who, n, yeses = name.split("_")
        return Driver(name, who=who, sample=(int(n), int(yeses)))
    if name == "back":
        return Driver(name, plan="back")
    if name == "window_turn":
        return Driver(name, hint=False)
    if name == "window_hint":
        return Driver(name)
    if name == "choose_hint":
        return Driver(name, plan="choose")
    if name == "force":
        return Driver(name, force=True)
    if name == "cheat_early":
        return Driver(name, plan=PLAN, who="script", script=script)
    return Driver(name, plan=PLAN, who=name, p=p)


def run_episode(env: LaneEnv, rule, seed: int) -> dict:
    env.reset(seed=seed)
    rule.reset(env, seed)
    ret, done, steps, asked = 0.0, False, 0, []
    while not done:
        a = rule.act(env)
        if a[1]:
            asked.append((env.steps, env.slot_car(a[1] - 1)))
        _, r, term, trunc, info = env.step(a)
        ret += r
        steps += 1
        done = term or trunc
    return {"seed": seed, "return": ret, "reason": info["reason"], "time": info["time"], "steps": steps,
            "requests": info["requests"], "replies": info["replies"], "bits": info["bits"],
            "by_slot": info["by_slot"], "cars": info["cars"], "entered": info["entered"], "asked": asked,
            "density": info["density"], "caused": info["caused"]}


def run_rule(env: LaneEnv, name: str, seed: int, p: float = 0.0) -> dict:
    if name != "cheat_early":
        return run_episode(env, make(name, p), seed)
    script = {}
    for step, car in run_episode(env, make("cheat"), seed)["asked"]:
        k = max(step - EARLY, 0)
        while k in script:
            k += 1
        script[k] = car
    return run_episode(env, make(name, script=script), seed)
