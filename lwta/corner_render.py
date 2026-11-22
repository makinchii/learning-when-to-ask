"""Top-down renderer for the city-corner prototype: buildings, blind area, requests and replies."""

from __future__ import annotations

import numpy as np
import pygame

from .corner import STREETS, TARGETS
from .render import CROSS, EGO, H, MUTED, PANEL, PANEL_W, TEXT, VIEW_W, Renderer

BUILDING = (150, 146, 138)
HALF_VIEW = 50.0        # the view shows 100 m x 100 m centred on the intersection
ANCHOR = {"west": (-30.0, 6.0), "east": (30.0, -6.0), "opposite": (-6.0, -30.0)}


class CornerRenderer(Renderer):
    def px(self, p) -> tuple[int, int]:
        return (int((p[0] + HALF_VIEW) * self.scale), int((p[1] + HALF_VIEW) * self.scale))

    def _buildings(self, s):
        for center, length, width, _ in self.env.buildings:
            x0, y0 = self.px((center[0] - length / 2, center[1] - width / 2))
            x1, y1 = self.px((center[0] + length / 2, center[1] + width / 2))
            pygame.draw.rect(s, BUILDING, (x0, y0, x1 - x0, y1 - y0))

    def _requests(self, s):
        env = self.env
        for target, _ in env.last_requests:
            w = env.witness(target)
            self._dashed_color(s, env.ego.position, w.position if w is not None else ANCHOR[target],
                               EGO if w is not None else CROSS)

    @staticmethod
    def _street(view, street) -> str:
        extent, car = view[street]
        if car is not None:
            return f"{street}: car {car[0]:.0f} m out, {car[1]:.0f} m/s"
        return f"{street}: empty for {extent:.0f} m"

    def _panel(self, s):
        env = self.env
        x0 = VIEW_W
        pygame.draw.rect(s, PANEL, (x0, 0, PANEL_W, H))
        y = 16
        self._label(s, f"t = {env.time:4.1f} s", (x0 + 16, y), TEXT, self.big)
        y += 34
        for line in (f"traffic: {env.density}", f"cost per 100 bits: {env.cost:g}",
                     f"reply delay: {env.delay / env.config['policy_frequency']:.1f} s",
                     f"buildings {env.setback:.1f} m behind the curb",
                     f"ego speed: {env.ego.speed:4.1f} m/s   past the line: {env.ego_progress():5.1f} m",
                     f"requests: {env.log['requests']}   replies: {env.log['replies']}   bits: {env.log['bits']}"):
            self._label(s, line, (x0 + 16, y), MUTED, self.font)
            y += 24
        y += 8
        self._label(s, "What the ego sees itself", (x0 + 16, y), TEXT, self.big)
        y += 30
        for street in STREETS:
            self._label(s, self._street(env.own_view, street), (x0 + 16, y), TEXT)
            y += 22
        y += 8
        self._label(s, "Answers", (x0 + 16, y), TEXT, self.big)
        y += 30
        pending = {t for _, t in env.pending}
        for t in TARGETS:
            m = env.messages[t]
            if m is None:
                self._label(s, f"car in {t}: " + ("waiting..." if t in pending else "-"), (x0 + 16, y), MUTED)
                y += 22
                continue
            age = m["age"] / env.config["policy_frequency"]
            self._label(s, f"car in {t} ({age:.1f} s old):", (x0 + 16, y), TEXT)
            y += 20
            for street in STREETS:
                self._label(s, self._street(m, street), (x0 + 32, y), TEXT)
                y += 20

    def draw(self) -> np.ndarray:
        s = self.surf
        s.fill((237, 239, 236))
        self._road(s)
        self._blind_spot(s)
        self._buildings(s)
        self._vehicles(s)
        self._requests(s)
        self._panel(s)
        if self.env.done_reason:
            self._label(s, self.env.done_reason.upper(), (20, 20), EGO, self.big)
        return np.transpose(pygame.surfarray.array3d(s), (1, 0, 2)).copy()
