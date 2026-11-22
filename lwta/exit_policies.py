"""Hand-written drivers and asking rules for the backed-up exit lane.

Every rule shares one way of driving: pick a gap, go to it, hold beside it with the signal on,
move over once it is open, and cross a driver off after watching it not react. Rules differ in
which gap they pick, who they ask and when. Used by ``scripts/check_exit.py``; the check is
written in docs/DECISIONS.md (Nov 22).
"""

from __future__ import annotations

import numpy as np

from .exit import CREEP, GO, MOVE, SIGNAL_SPEED, SLOTS, STANDSTILL, STOP, ExitEnv

DT = 0.2                 # one decision step [s]
V_GO = 8.0
WATCH = 2.2              # seconds beside a gap before concluding its driver is not making room
MAX_DELAY = 7            # reply delay honest rules allow for, in steps (the longest one)
EARLY = 10               # "2 s earlier", in steps
LOOK_AHEAD = 4           # how many gaps ahead the hint rules compare


def centre(env: ExitEnv, i: int) -> float:
    return float(env.x[i] + env.x[i - 1]) / 2


def travel_time(env: ExitEnv, i: int) -> float:
    """Rough seconds for the ego to get beside gap i."""
    d = centre(env, i) - env.x_e
    return 0.0 if d <= 0 else d / max(V_GO - env.crawl, 1.0) + 1.0


def open_time(env: ExitEnv, i: int) -> float:
    """Seconds car i needs to open its gap once it starts: it stops, the car ahead pulls away."""
    return max(env.open_cc + 0.5 - env.gap(i), 0.0) / max(float(env.v[i - 1]), 0.1)


def room_kept(env: ExitEnv, i: int) -> float:
    """The hint the ego can see: the time gap car i keeps to the car ahead."""
    return (env.gap(i) - STANDSTILL) / max(float(env.v[i]), 0.1)


class Planner:
    """Shared driving; ``choose`` (which gap) and ``request`` (who to ask) are the rule."""
    name = "planner"
    hint = False             # go for the roomiest of the next few gaps, not simply the next one

    def reset(self, env: ExitEnv, seed: int = 0):
        self.no, self.yes, self.silent = set(), set(), set()
        self.asked = {}                  # car -> step it was last asked
        self.watch = (None, 0.0)
        self.target = None
        self.rng = np.random.default_rng(seed)

    # ---------------------------------------------------------------- knowledge
    def learn(self, env: ExitEnv):
        for car, answer in env.answers.items():
            (self.yes if answer else self.no).add(car)
        for car, step in self.asked.items():
            if car not in env.answers and env.steps - step > MAX_DELAY:
                self.silent.add(car)     # no answer: not connected
        i = env.beside() if env.v_e <= SIGNAL_SPEED and env.moving is None else None
        if i != self.watch[0]:
            self.watch = (i, env.time)
        elif i is not None and i not in self.yes and env.time - self.watch[1] >= WATCH and not env.making_room(i):
            self.no.add(i)               # watched it long enough: it is not making room

    def candidates(self, env: ExitEnv) -> list:
        """Gaps the ego can still take, nearest first: beside it or ahead, before the split, not crossed off."""
        out = []
        for j in range(env.beside() or 0, 0, -1):
            if centre(env, j) >= env.split - 3.0:
                break
            if j not in self.no:
                out.append(j)
        return out

    def unknown(self, car: int) -> bool:
        return car not in self.yes and car not in self.no and car not in self.silent and car not in self.asked

    def slot(self, env: ExitEnv, car: int) -> int:
        """Request index for a car, or 0 if it cannot be asked from here."""
        i = env.beside()
        if i is None or not 0 <= i - car < SLOTS or env.slot_car(i - car) != car:
            return 0
        return 1 + i - car

    def ask(self, env: ExitEnv, car) -> int:
        r = self.slot(env, car) if car is not None else 0
        if r:
            self.asked[car] = env.steps
        return r

    # ------------------------------------------------------------------ the rule
    def choose(self, env: ExitEnv, cands: list):
        said_yes = [j for j in cands if j in self.yes]
        if said_yes:
            return said_yes[0]           # go straight to a car that said yes
        if self.target in cands:
            return self.target           # stay with the gap already chosen
        if not cands:
            return None
        return max(cands[:LOOK_AHEAD], key=lambda j: room_kept(env, j)) if self.hint else cands[0]

    def request(self, env: ExitEnv, cands: list) -> int:
        return 0

    # ------------------------------------------------------------------ driving
    def drive(self, env: ExitEnv) -> int:
        if env.moving is not None:
            return GO
        i = env.beside()
        if i is not None and env.is_open(i):
            return MOVE
        aim = env.split - 4.0            # with nothing to go for, wait at the split
        if self.target is not None:
            aim = min(centre(env, self.target), aim)
        d, v = aim - env.x_e, env.v_e
        if d > max(v * v - 4.0, 0.0) / 12.0 + v * DT + 1.5:
            return GO
        return CREEP if d > 0.3 else STOP

    def act(self, env: ExitEnv):
        self.learn(env)
        cands = self.candidates(env)
        self.target = self.choose(env, cands)
        return self.drive(env), self.request(env, cands)


class Tester(Planner):
    """Never asks: tests each gap in turn."""
    name = "test each gap in turn"


class HintTester(Planner):
    """Never asks: tests the gap with the most room first."""
    name = "test the roomiest gap first"
    hint = True


class Bold(Planner):
    """Never asks: steers into the first gap, open or not."""
    name = "force the first gap"

    def drive(self, env):
        return GO if env.moving is not None else MOVE


class Waiter(Planner):
    """Never asks: drives to the split and waits there with the signal on."""
    name = "wait at the split"

    def choose(self, env, cands):
        return None


class Asker(HintTester):
    """Drives like the better never-ask tester and uses answers: it skips cars that said no, goes
    straight to one that said yes, and asks that car again, timed, if its promise has run out.
    ``who`` says who else it asks:

    beside       its next gap, once it is beside it
    next         its next gap, as soon as that car is in range
    next_timed   its next gap, timed so a yes has the gap open as it arrives
    roomiest     the car in range that leaves the most room, one question at a time
    everyone     every car in range it knows nothing about, nearest first
    ..._timed    the same, but each car is asked only once the timing is right for it
    random       a random car in range with probability ``p`` each step
    hint         (reported only) like next_timed, looking twice as far ahead for the roomiest gap
    cheat        knows what every connected car would answer, so it asks only the one it will use.
                 It knows nothing about cars that cannot answer.
    script       cheat's knowledge, but it sends the questions in ``script`` ({step: car}) and no others
    """

    def __init__(self, who: str, p: float = 0.0, script: dict | None = None):
        self.name, self.who, self.p, self.script = who, who, p, script

    def learn(self, env):
        super().learn(env)
        if self.who in ("cheat", "script"):
            able = np.flatnonzero(env.connected)
            self.yes.update(int(j) for j in able if env.willing[j])
            self.no.update(int(j) for j in able if not env.willing[j])

    def choose(self, env, cands):
        if self.who == "hint" and not any(j in self.yes for j in cands) and self.target not in cands and cands:
            return max(cands[:2 * LOOK_AHEAD], key=lambda j: room_kept(env, j))
        return super().choose(env, cands)

    def timed(self, env, car) -> bool:
        """Late enough that a promised gap is still held on arrival, early enough not to wait for it."""
        delay = env.delay if self.who == "cheat" else MAX_DELAY
        return travel_time(env, car) <= delay * DT + open_time(env, car) + env.config["hold"] / 2

    def request(self, env, cands):
        if env.moving is not None:
            return 0
        if self.who == "script":
            car = self.script.get(env.steps)
            return self.ask(env, car) if car is not None else 0
        if self.who == "random":
            return int(self.rng.integers(1, SLOTS + 1)) if self.rng.uniform() < self.p else 0
        t = self.target
        if t in self.yes:                # heading for a car that says yes
            if env.config["promise"]:    # a yes opens the gap: get it open in time, again if it ran out
                answered = env.steps - self.asked.get(t, -100) > MAX_DELAY
                if answered and not env.making_room(t) and self.timed(env, t):
                    return self.ask(env, t)
            elif self.who == "cheat" and t not in self.asked:
                return self.ask(env, t)  # a yes only informs: the one question it pays for
            if not self.who.startswith("everyone"):
                return 0
        if self.who == "cheat":
            return 0
        if self.who == "beside":
            return self.ask(env, t) if t is not None and t == env.beside() and self.unknown(t) else 0
        if self.who == "next":
            return self.ask(env, t) if t is not None and self.unknown(t) else 0
        if self.who in ("next_timed", "hint"):
            return self.ask(env, t) if t is not None and self.unknown(t) and self.timed(env, t) else 0
        fresh = [j for j in cands if self.unknown(j) and self.slot(env, j)]
        if self.who.endswith("_timed"):
            fresh = [j for j in fresh if self.timed(env, j)]
        if self.who.startswith("roomiest"):
            waiting = any(car not in env.answers and car not in self.silent for car in self.asked)
            return self.ask(env, max(fresh, key=lambda j: room_kept(env, j))) if fresh and not waiting else 0
        return self.ask(env, fresh[0]) if fresh else 0        # everyone


class Oracle(Planner):
    """Everything known for free: every driver's answer and who is connected. Goes for the willing
    car that gets it in soonest; connected willing cars open for it at the best moment, at no cost."""
    name = "everything known for free"

    def finish_time(self, env, j) -> float:
        travel, opening = travel_time(env, j), open_time(env, j)
        if env.opening[j] or (env.connected[j] and env.config["promise"]):
            return max(travel, opening) + env.config["move_over"]
        return travel + env.config["notice"] + opening + env.config["move_over"]

    def candidates(self, env):
        return [j for j in super().candidates(env) if env.willing[j]]

    def choose(self, env, cands):
        if self.target in cands and (self.target in self.asked or env.opening[self.target]):
            return self.target
        return min(cands, key=lambda j: self.finish_time(env, j)) if cands else None

    def request(self, env, cands):
        t = self.target
        if env.config["promise"] and env.moving is None and t is not None and env.connected[t] and not env.opening[t] \
                and travel_time(env, t) <= open_time(env, t) + env.config["hold"] / 2:
            self.asked[t] = env.steps
            env.promise(t)               # free and instant
        return 0


NEVER = ("tester", "hint_tester", "bold", "waiter")
SIMPLE_ASKING = ("beside", "next", "next_timed", "roomiest", "roomiest_timed", "everyone", "everyone_timed")
RULES = NEVER + SIMPLE_ASKING + ("oracle", "cheat", "cheat_early", "hint")


def make(name: str, p: float = 0.0):
    if name in NEVER:
        return {"tester": Tester, "hint_tester": HintTester, "bold": Bold, "waiter": Waiter}[name]()
    return Oracle() if name == "oracle" else Asker(name, p)


def run_episode(env: ExitEnv, rule, seed: int) -> dict:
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
            "by_slot": info["by_slot"], "crawl": info["crawl"], "split": info["split"], "delay": info["delay"],
            "asked": asked}


def run_rule(env: ExitEnv, name: str, seed: int, p: float = 0.0) -> dict:
    """One episode of a named rule. ``cheat_early`` sends the cheating rule's questions 2 s sooner."""
    if name != "cheat_early":
        return run_episode(env, make(name, p), seed)
    script = {}
    for step, car in run_episode(env, make("cheat"), seed)["asked"]:
        k = max(step - EARLY, 0)
        while k in script:
            k += 1
        script[k] = car
    return run_episode(env, Asker("script", script=script), seed)
