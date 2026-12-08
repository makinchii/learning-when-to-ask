"""Hand-written asking rules for the blind turn with a truck that may not be connected.

Every asking rule drives with ``InformedDriver`` (``LineDriver`` in the Dec 1 re-check) and differs
only in who it asks and when. Used by ``scripts/check_turn.py``; the check is written in
docs/DECISIONS.md (Nov 22).
"""

from __future__ import annotations

import copy

import numpy as np

from .env import REQUESTS
from .policies import CLEAR_TIME, InformedDriver, NeverAskBold, Oracle, eta_to_conflict

TARGETS = REQUESTS[1:]          # truck, lane, car, west, east
STALE = 10                      # steps after which an answer counts as stale (2 s)
GIVE_UP = 2                     # unanswered questions before a rule stops asking the truck
EARLY = 10                      # "2 s earlier", in steps


def truly_clear(env) -> bool:
    """Ground truth: nothing in the hidden lane would hit the ego if it went now."""
    return all(eta_to_conflict(o["car"]) > CLEAR_TIME + 1.0 or o["yields"] for o in env.oracle()["oncoming"])


def right_to_go(env, d) -> bool:
    """The cheating rule's truth: would going now be right? A driver with its own answer (the risk-line
    driver copies the episode and goes) is asked; the hand-written ones use the lane's truth and their threat check."""
    return d.right_to_go(env) if hasattr(d, "right_to_go") else truly_clear(env) and not d.threat


class Asker:
    """Drives with ``driver`` (``InformedDriver`` by default); asks according to ``when``.

    stale     ask each target while the driver is waiting and its answer is missing or older than 2 s
    then      the same, but the first car in line is asked only once a car is known to be coming
              (the truck reported one, or one is in view)
    random    ask a random target with probability ``p`` each step
    cheat     copies the episode: asks one target only if its answer would make the driver go
              and going would be right
    cheat_go  the same without seeing the truth: asks if the answer would make the driver go
    script    sends the questions in ``script`` ({step: request index}) and nothing else
    """

    def __init__(self, name: str, targets=(), when: str = "stale", p: float = 0.0, script: dict | None = None,
                 driver=InformedDriver):
        self.name, self.targets, self.when, self.p, self.script = name, tuple(targets), when, p, script or {}
        self.driver = driver()

    def reset(self, env, seed: int = 0):
        self.driver.reset(env)
        self.rng = np.random.default_rng(seed)
        self.asked = {}

    def would_go(self, env, drive: int, request: int) -> tuple[bool, object]:
        """Copy the episode and send ``request`` now: does the driver go once the reply is in, and is that right?

        "Right" comes back as a function, worked out only if the caller asks (for the risk-line driver it
        costs another copy of the episode)."""
        sim, d = copy.deepcopy(env), copy.deepcopy(self.driver)
        _, _, term, trunc, _ = sim.step((drive, request))
        for _ in range(env.delay):
            if term or trunc:
                return False, lambda: False
            a = d.act(sim)
            if d.committed or d.safe_with(sim, sim.messages):
                return True, lambda: right_to_go(sim, d)
            _, _, term, trunc, _ = sim.step(a)
        if term or trunc:
            return False, lambda: False
        d.act(sim)
        return d.committed or d.safe_with(sim, sim.messages), lambda: right_to_go(sim, d)

    def request(self, env, drive: int) -> int:
        if self.when == "script":
            return self.script.get(env.steps, 0)
        absent = env.absent()       # neighbours known not to be there (roads A8, A9); empty on every earlier road
        if self.when == "random":
            if self.rng.uniform() >= self.p:
                return 0
            if not absent:
                return int(self.rng.integers(1, len(TARGETS) + 1))
            here = [t for t in TARGETS if t not in absent]
            return 1 + TARGETS.index(here[int(self.rng.integers(len(here)))])
        d = self.driver
        if d.committed or d.safe_with(env, env.messages):
            return 0                    # only ask while the driver is still waiting
        pending = {t for _, t in env.pending}
        if self.when in ("stale", "then"):
            for t in self.targets:
                if t in absent:
                    continue
                if self.when == "then" and t == "lane" and not car_coming(env):
                    continue
                m = env.messages["lane" if t == "car" else t]
                if t == "truck" and self.asked.get(t, 0) >= GIVE_UP and m is None:
                    continue            # the truck never answered: it is not connected
                if t not in pending and not (t == "car" and car_unknown(env)) and (m is None or m["age"] > STALE):
                    self.asked[t] = self.asked.get(t, 0) + 1
                    return 1 + TARGETS.index(t)
            return 0
        if pending:
            return 0
        go, right = self.would_go(env, drive, 0)
        if go or (self.when == "cheat" and not right()):
            return 0                    # it will go anyway, or going then would be wrong
        for i in self.rng.permutation(len(TARGETS)):
            if TARGETS[i] in absent or (TARGETS[i] == "car" and car_unknown(env)):
                continue
            go, right = self.would_go(env, drive, 1 + int(i))
            if go and (self.when == "cheat_go" or right()):
                return 1 + int(i)
        return 0

    def act(self, env):
        drive = self.driver.act(env)[0]
        return drive, self.request(env, drive)


def car_unknown(env) -> bool:
    """No car to send the "car" question to (with ``relay`` it goes to the second car in line, known or not)."""
    return env.known_vid is None and not env.config["relay"]


def car_coming(env) -> bool:
    m = env.messages["truck"]
    return env.known_vid is not None or (m is not None and m["age"] <= STALE and m["present"] > 0.5)


NEVER = ("bold", "never")
SIMPLE_ASKING = TARGETS + ("everyone",)
SHORT = ("truck_lane", "truck_then_lane")       # two-line rules (Dec 2 two-line test)
RULES = NEVER + SIMPLE_ASKING + ("oracle", "cheat", "cheat_early", "cheat_go")


def make(name: str, p: float = 0.0, driver=InformedDriver):
    if name == "bold":
        return NeverAskBold()
    if name == "oracle":
        return Oracle()
    if name == "never":
        return Asker(name, driver=driver)
    if name in ("cheat", "cheat_go"):
        return Asker(name, when=name, driver=driver)
    if name == "random":
        return Asker(name, when="random", p=p, driver=driver)
    if name == "lane_car":          # first and second car in line, kept fresh (Dec 4 relay look)
        return Asker(name, ("lane", "car"), driver=driver)
    if name in SHORT:
        return Asker(name, ("truck", "lane"), when="then" if name == "truck_then_lane" else "stale", driver=driver)
    return Asker(name, TARGETS if name == "everyone" else (name,), driver=driver)


def run_episode(env, rule, seed: int) -> dict:
    env.reset(seed=seed)
    rule.reset(env, seed) if isinstance(rule, Asker) else rule.reset(env)
    ret, done, steps, asked = 0.0, False, 0, []
    while not done:
        a = rule.act(env)
        if a[1]:
            asked.append((env.steps, int(a[1])))
        _, r, term, trunc, info = env.step(a)
        ret += r
        steps += 1
        done = term or trunc
    return {"seed": seed, "return": ret, "reason": info["reason"], "time": info["time"], "steps": steps,
            "requests": info["requests"], "bits": info["bits"], "by_target": info["by_target"],
            "density": info["density"], "delay": info["delay"],
            "truck_connected": bool(env.truck.connected), "asked": asked, "waiting": sorted(env.waiting)}


def run_rule(env, name: str, seed: int, p: float = 0.0, driver=InformedDriver) -> dict:
    """One episode of a named rule. ``cheat_early`` replays the cheating rule's questions 2 s sooner."""
    if name != "cheat_early":
        return run_episode(env, make(name, p, driver), seed)
    script = {}
    for step, request in run_episode(env, make("cheat", driver=driver), seed)["asked"]:
        k = max(step - EARLY, 0)
        while k in script:
            k += 1
        script[k] = request
    return run_episode(env, Asker(name, when="script", script=script, driver=driver), seed)
