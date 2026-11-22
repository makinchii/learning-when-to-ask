"""Hand-written drivers and asking rules for the city-corner prototype.

Every driver uses the same go / no-go test: go only if nothing can reach the ego's path in
either side street before the ego has left it, plus a margin. They differ only in what they
know about the side streets. Asking rules all drive with ``Informed`` and differ only in who
they ask and when.
"""

from __future__ import annotations

import copy
import itertools

import numpy as np

from .corner import STREET_END, STREETS, TARGETS, CornerEnv

STOP, CREEP, GO = 0, 1, 2
DT = 0.2                 # one decision step [s]
V_GO = 8.0
P_EDGE = 0.3             # where a driver stops to look: nose at the edge of the cross road [m past the line]
ZONE_END = {"west": 11.5, "east": 23.5}   # progress at which the ego's body has left each stream
MARGIN = 1.0             # spare time demanded on top of the time needed to get clear [s]
V_UNSEEN = 12.0          # speed assumed for a car just beyond what is known (cross speed + 3 sd) [m/s]
V_KNOWN_MIN = 9.0        # a known car is assumed to travel at least this fast (it may speed back up)
CAR_HALF = 4.0           # a cross car blocks the ego's path from this far before the crossing point [m]
STALE = 10               # steps after which an answer counts as stale (2 s, as on the blind turn)
MAX_DELAY = 7            # reply delay the timed rules allow for (the longest one, 1.4 s)


def stop_dist(v: float) -> float:
    """Distance the ego needs to stop from speed v (its controller brakes at up to 6 m/s^2)."""
    return 0.6 * v if v <= 3.6 else (v * v - 3.6 ** 2) / 12.0 + 2.16


def roll_room(env: CornerEnv) -> float:
    """Metres of slack before the ego must start braking to stop at the edge. <= 0: it must brake now."""
    v = env.ego.speed
    return P_EDGE - env.ego_progress() - (v * DT + 0.05 + stop_dist(min(V_GO, v + 0.5)) + 0.5)


def steps_left(env: CornerEnv) -> int:
    """How many more steps the ego can keep rolling before the last moment to brake."""
    room = roll_room(env)
    return int(np.ceil(room / (max(env.ego.speed, 1.0) * DT))) if room > 0 else 0


def times_clear(p: float, v: float) -> dict:
    """Seconds until the ego has left each stream if it goes from now on."""
    out, t = {}, 0.0
    for s in STREETS:
        while p < ZONE_END[s] and t < 30.0:
            v += float(np.clip((V_GO - v) / 0.6, -6.0, 2.5)) * 0.05
            p += v * 0.05
            t += 0.05
        out[s] = t
    return out


def bound(extent: float, car) -> float:
    """Seconds until something could reach the ego's path, given a view of one street."""
    if car is not None:
        return max(car[0] - CAR_HALF, 0.0) / max(car[1] + 1.0, V_KNOWN_MIN)
    return max(extent - CAR_HALF, 0.0) / V_UNSEEN


class Driver:
    """Shared driving logic; subclasses say when the next threat could arrive."""
    name = "driver"

    def reset(self, env):
        self.committed = False

    def threat_time(self, env, street: str) -> float:
        raise NotImplementedError

    def safe(self, env) -> bool:
        need = times_clear(env.ego_progress(), env.ego.speed)
        return all(self.threat_time(env, s) > need[s] + MARGIN for s in STREETS)

    def drive(self, env) -> int:
        if self.committed:
            return GO
        v = env.ego.speed
        room = P_EDGE - env.ego_progress()
        can_roll = roll_room(env) > 0
        if self.safe(env):
            self.committed = not can_roll      # past the last moment to brake: the decision is made
            return GO
        if can_roll:
            return GO                          # keep rolling toward the edge; brake later if still unsure
        if room > max(v, 2.0) * DT + stop_dist(max(2.0, v - 1.2)) + 0.3:
            return CREEP
        return CREEP if v < 0.3 and room > 0.3 else STOP

    def act(self, env):
        return self.drive(env), 0


class Bold(Driver):
    """Rolls through unless it sees a car: what it can't see, it assumes is empty."""
    name = "never ask (bold)"

    def threat_time(self, env, street):
        extent, car = env.own_view[street]
        return bound(extent, car) if car is not None else np.inf


class Cautious(Driver):
    """Trusts only what it sees: slows down and noses up to the edge until it can see both streets."""
    name = "never ask (cautious)"

    def threat_time(self, env, street):
        return bound(*env.own_view[street])


class Informed(Cautious):
    """The cautious driver plus trust in answers, aged by assuming the worst since they arrived."""
    name = "informed driver"

    def threat_time(self, env, street):
        own_extent, own_car = env.own_view[street]
        guarantee = bound(own_extent, own_car)
        cap = guarantee if own_car is not None else np.inf
        for m in env.messages.values():
            if m is None:
                continue
            age = m["age"] * DT
            extent, car = m[street]
            b = bound(extent, car) - age
            if car is None:
                guarantee = max(guarantee, b)
            elif b > -1.0:                     # the reported car has not passed yet
                guarantee = max(guarantee, b)
                if car[0] - max(car[1] + 1.0, V_KNOWN_MIN) * age > own_extent:
                    cap = min(cap, b)          # a real car the ego can't check for itself
        return min(guarantee, cap)


class Oracle(Driver):
    """Free full information: knows every car in both side streets."""
    name = "free full information"

    def threat_time(self, env, street):
        cars = env.oracle()[street]
        return bound(cars[0][0], cars[0]) if cars else bound(STREET_END[street], None)


class Asker:
    """Drives with ``Informed``; asks according to ``when``.

    stale   ask each target whenever its answer is missing or older than 2 s (and none is on its way)
    timed   ask each target once, so the answers land just before the last moment to brake
    random  ask a random target with probability ``p`` each step
    cheat   reads the simulator: tries each set of targets in a copy of the episode and asks the
            smallest set whose answers let the driver keep rolling; asks nobody if none would.
            ``early`` shifts every question that many steps earlier.
    """

    def __init__(self, name: str, targets=TARGETS, when: str = "stale", early: int = 0, p: float = 0.0):
        self.name, self.targets, self.when, self.early, self.p = name, tuple(targets), when, early, p
        self.driver = Informed()

    def reset(self, env, seed: int = 0):
        self.driver.reset(env)
        self.rng = np.random.default_rng(seed)
        self.sent = 0
        self.plan = None
        self.would_settle = None       # cheat only: which single neighbors would have settled it

    def schedule(self, env, plan, delay: int) -> int:
        """Send plan[i] so the last answer arrives ``delay`` steps before the brake point."""
        if self.sent < len(plan) and steps_left(env) <= delay + self.early + (len(plan) - 1 - self.sent):
            self.sent += 1
            return 1 + TARGETS.index(plan[self.sent - 1])
        return 0

    def request(self, env) -> int:
        if self.when == "random":
            return int(self.rng.integers(1, len(TARGETS) + 1)) if self.rng.uniform() < self.p else 0
        if self.driver.committed or env.ego_progress() > P_EDGE - 1.0:
            return 0                   # decided, or at the edge where it can see for itself
        if self.when == "stale":
            pending = {t for _, t in env.pending}
            for t in self.targets:
                m = env.messages[t]
                if t not in pending and (m is None or m["age"] > STALE):
                    return 1 + TARGETS.index(t)
            return 0
        if self.when == "timed":
            return self.schedule(env, self.targets, MAX_DELAY)
        if self.plan is None and steps_left(env) <= env.delay + self.early + len(TARGETS) - 1:
            self.plan = self.choose(env)
        return self.schedule(env, self.plan, env.delay) if self.plan else 0

    def rollout(self, env, plan, driver) -> bool:
        """Copy the episode, roll to the brake point asking ``plan`` on schedule: would ``driver`` go?"""
        sim = copy.deepcopy(env)
        probe = Asker("probe", when="timed", early=self.early)
        probe.reset(sim)
        while steps_left(sim) > 0:
            _, _, term, trunc, _ = sim.step((GO, probe.schedule(sim, plan, env.delay)))
            if term or trunc:
                return False
        driver.reset(sim)
        return driver.safe(sim)

    def choose(self, env) -> tuple:
        if not self.rollout(env, (), Oracle()):
            return ()                  # something really is coming: no answer would let it go
        if self.rollout(env, (), Informed()):
            return ()                  # it will see enough for itself
        for k in range(1, len(TARGETS) + 1):
            works = [c for c in itertools.combinations(TARGETS, k) if self.rollout(env, c, Informed())]
            if k == 1:
                self.would_settle = [c[0] for c in works]
            if works:
                return works[int(self.rng.integers(len(works)))]
        return ()

    def act(self, env):
        drive = self.driver.drive(env)
        return drive, self.request(env)


def make(name: str, p: float = 0.0):
    """Build a rule by its short name."""
    if name in ("bold", "cautious", "oracle"):
        return {"bold": Bold, "cautious": Cautious, "oracle": Oracle}[name]()
    if name == "random":
        return Asker(name, when="random", p=p)
    if name == "cheat":
        return Asker(name, when="cheat")
    if name == "cheat_early":
        return Asker(name, when="cheat", early=10)
    who, when = name.split("_")
    targets = {"both": ("west", "east"), "everyone": TARGETS}.get(who, (who,))
    return Asker(name, targets, when)


NEVER = ("bold", "cautious")
SIMPLE_ASKING = tuple(f"{who}_{when}" for who in ("west", "east", "opposite", "both", "everyone")
                      for when in ("stale", "timed"))
RULES = NEVER + SIMPLE_ASKING + ("oracle", "cheat", "cheat_early")


def run_episode(env: CornerEnv, rule, seed: int, frames: list | None = None) -> dict:
    env.reset(seed=seed)
    if isinstance(rule, Asker):
        rule.reset(env, seed)
    else:
        rule.reset(env)
    ret, done, steps = 0.0, False, 0
    while not done:
        _, r, term, trunc, info = env.step(rule.act(env))
        ret += r
        steps += 1
        done = term or trunc
        if frames is not None:
            frames.append(env.render())
    return {"seed": seed, "return": ret, "reason": info["reason"], "time": info["time"], "steps": steps,
            "requests": info["requests"], "replies": info["replies"], "bits": info["bits"],
            "by_target": info["by_target"], "density": info["density"], "delay": info["delay"],
            "setback": info["setback"], "wrecks": info["wrecks"],
            "would_settle": getattr(rule, "would_settle", None)}
