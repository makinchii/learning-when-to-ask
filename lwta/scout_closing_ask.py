"""Scout only: simple ways of asking on the blocked lane, each counted question by question.

Adds asking rules to the hand-written driver of ``scout_closing.py`` (the driving is unchanged).
A question goes to one connected car and is answered at once and truthfully ("I am turning off
in x seconds" or "I am not"). A "no" changes nothing for any driver here: a car it knows
nothing about is already assumed to stay.

    aheadK / behindK   the K cars just ahead of / behind the ego, as it goes along
    nearK              K/2 each side, as it goes along
    everyone           every connected car, once, at the start
    who                is told in advance which connected cars will say yes, and asks exactly those
"""

from __future__ import annotations

import re

import numpy as np

from .scout_closing import ClosingLane, Driver

RULES = ("ahead1", "ahead3", "behind1", "behind3", "near2", "near4", "everyone", "who")


class AskDriver(Driver):
    def _update_known(self, env: ClosingLane):
        if self.known is None:
            self.known = np.zeros(env.n, bool)
            if self.told in ("everyone", "who"):
                self.known[:] = env.connected
                self.asked = int((env.connected & env.leaves).sum()) if self.told == "who" else int(env.connected.sum())
        m = re.fullmatch(r"(ahead|behind|near)(\d)", self.told)
        if m:
            kind, k = m.group(1), int(m.group(2))
            p, line = env.place(), env.line
            cars = {"ahead": line[max(0, p - k):p], "behind": line[p:p + k], "near": line[max(0, p - k // 2):p + k // 2]}[kind]
            for i in cars:
                if env.connected[i] and not self.known[i]:
                    self.known[i] = True
                    self.asked += 1
