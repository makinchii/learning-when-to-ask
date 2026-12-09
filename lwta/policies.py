"""Hand-written baseline policies for the worth-learning ladder.

All policies except the oracle use only what the ego could know: the vehicles it
can currently see, its own blind-spot mask, and replies it has received.
"""

from __future__ import annotations

import numpy as np

from .env import ACCESS, BlindTurnEnv, to_stop_line

STOP, CREEP, GO = 0, 1, 2
NONE, TRUCK, LANE, CAR, WEST, EAST = range(6)

# Where each conflicting stream crosses the ego's turn path
CONFLICT = {"o1R": np.array([0.65, 6.0]), "i1R": np.array([0.65, 6.0]),     # eastbound
            "o2R": np.array([-6.0, -0.65]), "i2R": np.array([-6.0, -0.65])}  # southbound
CLEAR_TIME = 5.0      # seconds the ego needs from the stop line to clear both streams
LOOK = 60.0           # how far up the hidden lane the ego must be able to see [m]


def eta_to_conflict(v) -> float:
    """Seconds until vehicle v reaches its conflict point with the ego (inf if passed)."""
    key = v.lane_index[0]
    if key not in CONFLICT:
        return np.inf
    p = CONFLICT[key]
    u = np.array([np.cos(v.heading), np.sin(v.heading)])
    ahead = float((p - v.position) @ u)
    if ahead < -3.0:
        return np.inf
    return max(ahead, 0.0) / max(v.speed, 0.5)


class Policy:
    name = "policy"

    def reset(self, env: BlindTurnEnv):
        self.committed = False
        self.tracks = {}
        self._t = 0.0

    def drive(self, env: BlindTurnEnv, safe: bool) -> int:
        prog = env.ego_progress()
        if self.committed or prog > 3.0:
            self.committed = True
            return GO
        if prog < -8.0:
            return GO
        if safe:
            self.committed = prog > -2.0 or self.committed
            return GO
        return CREEP if prog < -1.0 else STOP

    def visible_threat(self, env) -> bool:
        """Is a car the ego has seen recently due at its path soon?

        Cars are tracked for 3 s after they were last seen, so a car that briefly
        disappears behind another vehicle isn't forgotten.
        """
        if not hasattr(self, "tracks") or env.time < getattr(self, "_t", 0):
            self.tracks = {}
        self._t = env.time
        for v in env.visible_vehicles:
            if v.role not in ("truck", "van"):
                self.tracks[id(v)] = (env.time, eta_to_conflict(v))
        threat = False
        for key, (seen, eta) in list(self.tracks.items()):
            age = env.time - seen
            if age > 3.0:
                del self.tracks[key]
            elif -1.0 < eta - age < CLEAR_TIME + 1.0:
                threat = True
        return threat

    def lane_seen_clear(self, env) -> bool:
        """Can the ego see the hidden lane far enough up to rule out a car?"""
        g = env.last_obs["grid"]
        c = env.config
        xs = c["grid_x"][0] + c["cell"] * (np.arange(env.nx) + 0.5)
        ys = c["grid_y"][0] + c["cell"] * (np.arange(env.ny) + 0.5)
        cols = (xs > -8) & (xs < -4)
        rows = (ys < -12) & (ys > -12 - LOOK)
        return not bool(g[3][np.ix_(rows, cols)].any())

    def act(self, env) -> tuple[int, int]:
        raise NotImplementedError


class NeverAskBold(Policy):
    """Ignores the blind spot: goes when nothing visible is in the way."""
    name = "never ask (bold)"

    def act(self, env):
        return self.drive(env, not self.visible_threat(env)), NONE


class NeverAskCautious(Policy):
    """Never asks; creeps or waits until it can see the hidden lane itself."""
    name = "never ask (cautious)"

    def act(self, env):
        threat = self.visible_threat(env)
        seen = self.lane_seen_clear(env)
        prog = env.ego_progress()
        if not threat and not seen and not self.committed and -1.0 <= prog < 7.0:
            return CREEP, NONE   # pull forward to peek past the truck
        safe = not threat and seen
        return self.drive(env, safe), NONE


class HandRule(Policy):
    """Ask the truck at the stop line; if it reports a car, ask the lane; trust fresh replies."""
    name = "hand-written rule"

    def act(self, env):
        prog = env.ego_progress()
        req = NONE
        m_truck, m_lane = env.messages["truck"], env.messages["lane"]
        pending = {t for _, t in env.pending}
        if not self.committed and prog > -6.0:
            if (m_truck is None or m_truck["age"] > 10) and "truck" not in pending:
                req = TRUCK
            elif m_truck is not None and m_truck["present"] > 0.5 and \
                    (m_lane is None or m_lane["age"] > 10) and "lane" not in pending:
                req = LANE
        lane_ok = self.lane_seen_clear(env)
        if not lane_ok and m_truck is not None and m_truck["age"] <= 10:
            if m_truck["present"] < 0.5:
                lane_ok = True
            elif m_lane is not None and m_lane["age"] <= 10 and m_lane["yields"] > 0.5:
                lane_ok = True
        safe = not self.visible_threat(env) and lane_ok
        return self.drive(env, safe), req


class Oracle(Policy):
    """Free full information: knows whether a hidden car exists, where, and its intent."""
    name = "free full information"

    def act(self, env):
        lane_ok = all(eta_to_conflict(o["car"]) > CLEAR_TIME + 1.0 or o["yields"]
                      for o in env.oracle()["oncoming"])
        safe = not self.visible_threat(env) and lane_ok
        return self.drive(env, safe), NONE


class InformedDriver(Policy):
    """The cautious driver, plus it trusts fresh replies (asks nobody itself).

    The hidden lane counts as clear if the ego can see it, or a reply from the last 2 s says so:
    the truck or a cross-traffic witness reports no car, or the lane reports a car that yields.
    With no replies this drives exactly like ``NeverAskCautious``. A request policy decides who
    to ask.
    """
    name = "informed driver"
    FRESH = 10      # steps

    def reply_clear(self, messages) -> bool:
        def fresh(s):
            return messages[s] is not None and messages[s]["age"] <= self.FRESH
        if any(fresh(s) and messages[s]["present"] < 0.5 for s in ("truck", "lane", "west", "east")):
            return True
        return fresh("lane") and messages["lane"]["present"] > 0.5 and messages["lane"]["yields"] > 0.5

    def safe_with(self, env, messages) -> bool:
        """Would it go now with these messages? (Uses this step's threat check.)"""
        return not self.threat and (self.lane_seen_clear(env) or self.reply_clear(messages))

    def act(self, env):
        self.threat = self.visible_threat(env)
        seen = self.lane_seen_clear(env) or self.reply_clear(env.messages)
        prog = env.ego_progress()
        if not self.threat and not seen and not self.committed and -1.0 <= prog < 7.0:
            return CREEP, NONE
        return self.drive(env, not self.threat and seen), NONE


class LineDriver(InformedDriver):
    """``InformedDriver`` that waits at the line instead of creeping in to peek (Dec 1).

    Creeping 7 m in showed only 2-6 m more of the hidden lane, parked the car in the cross street's
    lane, and past 3 m ``drive`` counted it as committed, so it went even with a car in view.
    The hidden lane also counts as clear when the nearest oncoming car is in view and nothing in
    front of it is hidden: in one lane nothing gets past that car. (A car due soon is still a
    visible threat, so it waits for that one.) This is how a polite driver's stop is read.
    """
    name = "line driver"

    def lane_clear(self, env) -> bool:
        if self.lane_seen_clear(env):
            return True
        cars = [v for v in env.visible_vehicles if getattr(v, "role", None) == "oncoming" and v.lane_index[0] == "o2R"]
        if not cars:
            return False
        first = min(cars, key=to_stop_line)
        c = env.config
        xs = c["grid_x"][0] + c["cell"] * (np.arange(env.nx) + 0.5)
        ys = c["grid_y"][0] + c["cell"] * (np.arange(env.ny) + 0.5)
        cols = (xs > -8) & (xs < -4)
        rows = (ys < -12) & (ys > first.position[1] + first.LENGTH / 2)    # the lane between the box and that car
        return not bool(env.last_obs["grid"][3][np.ix_(rows, cols)].any())

    def safe_with(self, env, messages) -> bool:
        return not self.threat and (self.lane_clear(env) or self.reply_clear(messages))

    def act(self, env):
        self.threat = self.visible_threat(env)
        return self.drive(env, self.safe_with(env, env.messages)), NONE


class ViewDriver(LineDriver):
    """``LineDriver`` for shared views (Dec 3 look): a "no car" answer no longer clears the lane.

    What the answering car saw is already in the ego's own view (``share_views``), so the lane is
    clear only if the merged view shows it, or the first car in line says it will stop.
    """
    name = "view driver"

    def reply_clear(self, messages) -> bool:
        m = messages["lane"]
        return m is not None and m["age"] <= self.FRESH and m["present"] > 0.5 and m["yields"] > 0.5


class GapDriver(LineDriver):
    """``LineDriver`` for a long hidden lane: it uses a reported position and speed (Dec 4 look).

    A fresh answer clears the lane if it reports the nearest car at least ``CLEAR_TIME`` + 1 s from
    the stop line, or the first car in line says it will stop, or a cross-street car sees no car.
    The truck's "no car" no longer clears it: the truck sees 60 m, under 5 s of road.
    """
    name = "gap driver"

    def reply_clear(self, messages) -> bool:
        for s in ("truck", "lane", "west", "east"):
            m = messages[s]
            if m is None or m["age"] > self.FRESH:
                continue
            if m["present"] < 0.5:
                if s != "truck":
                    return True
            elif s == "lane" and m["yields"] > 0.5:
                return True
            elif m["dist"] * 60.0 / max(m["speed"] * 12.0, 0.5) - m["age"] * 0.2 > CLEAR_TIME + 1.0:
                return True
        return False


ALL = [NeverAskBold, NeverAskCautious, HandRule, Oracle]


def run_episode(env: BlindTurnEnv, policy: Policy, seed: int, frames: list | None = None) -> dict:
    obs, info = env.reset(seed=seed)
    policy.reset(env)
    ret, done = 0.0, False
    while not done:
        a = policy.act(env)
        obs, r, term, trunc, info = env.step(a)
        ret += r
        done = term or trunc
        if frames is not None:
            frames.append(env.render())
    return {"return": ret, "reason": info["reason"], "time": info["time"],
            "requests": info["requests"], "bits": info["bits"], "density": info["density"]}
