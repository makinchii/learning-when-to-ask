"""Top-down renderer with overlays: blind spot, requests, replies and true driver types."""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

from .road import HALF_BOX, LANE_WIDTH

BG = (237, 239, 236)
ROAD = (205, 208, 204)
LINE = (250, 250, 247)
YELLOW = (180, 154, 60)
TEXT = (31, 39, 51)
MUTED = (74, 85, 99)
EGO = (37, 99, 168)
NEIGHBOR = (200, 102, 43)
NEIGHBOR_DARK = (169, 82, 29)
CROSS = (120, 126, 134)
CONNECTED = (29, 158, 117)
PANEL = (247, 247, 244)

VIEW_W, PANEL_W, H = 720, 380, 720
WORLD_X, WORLD_Y = (-55.0, 45.0), (-70.0, 30.0)


class Renderer:
    def __init__(self, env):
        pygame.display.init()
        pygame.font.init()
        self.env = env
        self.surf = pygame.Surface((VIEW_W + PANEL_W, H))
        self.font = pygame.font.Font(None, 22)
        self.small = pygame.font.Font(None, 18)
        self.big = pygame.font.Font(None, 28)
        self.scale = VIEW_W / (WORLD_X[1] - WORLD_X[0])

    def px(self, p) -> tuple[int, int]:
        return (int((p[0] - WORLD_X[0]) * self.scale), int((p[1] - WORLD_Y[0]) * self.scale))

    # ------------------------------------------------------------------ parts
    def _road(self, s):
        w, b = LANE_WIDTH, HALF_BOX
        x0, y0 = self.px((-2 * w, WORLD_Y[0]))
        x1, _ = self.px((2 * w, 0))
        pygame.draw.rect(s, ROAD, (x0, 0, x1 - x0, H))
        _, ya = self.px((0, -2 * w))
        _, yb = self.px((0, 2 * w))
        pygame.draw.rect(s, ROAD, (0, ya, VIEW_W, yb - ya))
        # centre lines and lane dividers outside the box
        for sign in (-1, 1):
            pygame.draw.line(s, YELLOW, self.px((0, sign * b)), self.px((0, sign * 200)), 3)
            pygame.draw.line(s, YELLOW, self.px((sign * b, 0)), self.px((sign * 200, 0)), 3)
            for off in (-w, w):
                self._dashed(s, (off, sign * b), (off, sign * 120))
                self._dashed(s, (sign * b, off), (sign * 120, off))
        # stop lines
        pygame.draw.line(s, LINE, self.px((0, b)), self.px((2 * w, b)), 4)
        pygame.draw.line(s, LINE, self.px((-2 * w, -b)), self.px((0, -b)), 4)
        pygame.draw.line(s, LINE, self.px((-b, -2 * w)), self.px((-b, 0)), 4)
        pygame.draw.line(s, LINE, self.px((b, 0)), self.px((b, 2 * w)), 4)

    def _dashed(self, s, a, b, dash=3.0, gap=3.0):
        a, b = np.array(a, float), np.array(b, float)
        L = np.linalg.norm(b - a)
        u = (b - a) / L
        t = 0.0
        while t < L:
            pygame.draw.line(s, LINE, self.px(a + u * t), self.px(a + u * min(t + dash, L)), 2)
            t += dash + gap

    def _blind_spot(self, s):
        env = self.env
        unk = env.last_obs["grid"][3].ravel() > 0.5
        overlay = pygame.Surface((VIEW_W, H), pygame.SRCALPHA)
        c = env.config["cell"]
        for (x, y), u in zip(env.cell_centers, unk):
            if u:
                p0 = self.px((x - c / 2, y - c / 2))
                p1 = self.px((x + c / 2, y + c / 2))
                pygame.draw.rect(overlay, (74, 85, 99, 70), (p0[0], p0[1], p1[0] - p0[0] + 1, p1[1] - p0[1] + 1))
        s.blit(overlay, (0, 0))

    def _vehicle(self, s, v, color, alpha=255, outline=None):
        u = np.array([np.cos(v.heading), np.sin(v.heading)])
        n = np.array([-u[1], u[0]])
        hl, hw = v.LENGTH / 2, v.WIDTH / 2
        pts = [v.position + u * hl + n * hw, v.position + u * hl - n * hw,
               v.position - u * hl - n * hw, v.position - u * hl + n * hw]
        layer = pygame.Surface((VIEW_W, H), pygame.SRCALPHA)
        pygame.draw.polygon(layer, (*color, alpha), [self.px(p) for p in pts])
        if outline:
            pygame.draw.polygon(layer, (*outline, 255), [self.px(p) for p in pts], 2)
        s.blit(layer, (0, 0))

    def _label(self, s, text, pos, color=TEXT, font=None):
        img = (font or self.small).render(text, True, color)
        s.blit(img, pos)

    def _vehicles(self, s):
        env = self.env
        seen = set(id(v) for v in env.visible_vehicles)
        for v in env.road.vehicles:
            if v is env.ego:
                continue
            alpha = 255 if id(v) in seen else 90
            role = getattr(v, "role", "")
            color = NEIGHBOR if role in ("truck", "hidden", "van") else CROSS
            self._vehicle(s, v, color, alpha, outline=CONNECTED if v.connected else None)
            p = self.px(v.position)
            if role == "hidden":
                tag = "yields" if v.yields else "assertive"
                self._label(s, f"hidden car ({tag})", (p[0] - 110, p[1] - 8), NEIGHBOR_DARK)
            elif role == "truck":
                eta = max(0.0, v.depart_time - env.time)
                self._label(s, f"truck (leaves in {eta:.1f}s)" if eta > 0 else "truck (leaving)",
                            (p[0] - 150, p[1] - 8), NEIGHBOR_DARK)
        self._vehicle(s, env.ego, EGO)

    def _requests(self, s):
        env = self.env
        targets = {"truck": env.truck, "lane": env.hidden, "car": env.hidden}
        for target, valid in env.last_requests:
            tgt = targets.get(target)
            if target in ("west", "east"):
                pt = (-30.0, 6.0) if target == "west" else (30.0, -6.0)
            elif tgt is None:
                pt = (-6.0, -50.0)
            else:
                pt = tgt.position
            self._dashed_color(s, env.ego.position, pt, EGO if valid else CROSS)

    def _dashed_color(self, s, a, b, color):
        a, b = np.array(a, float), np.array(b, float)
        L = max(np.linalg.norm(b - a), 1e-6)
        u = (b - a) / L
        t = 0.0
        while t < L:
            pygame.draw.circle(s, color, self.px(a + u * t), 3)
            t += 2.0

    def _panel(self, s):
        env = self.env
        x0 = VIEW_W
        pygame.draw.rect(s, PANEL, (x0, 0, PANEL_W, H))
        y = 16
        self._label(s, f"t = {env.time:4.1f} s", (x0 + 16, y), TEXT, self.big)
        y += 34
        for line in (f"traffic: {env.density}", f"cost per 100 bits: {env.cost:g}",
                     f"reply delay: {env.delay / env.config['policy_frequency']:.1f} s",
                     f"ego speed: {env.ego.speed:4.1f} m/s   progress: {env.ego_progress():5.1f} m",
                     f"requests: {env.log['requests']}   bits: {env.log['bits']}"):
            self._label(s, line, (x0 + 16, y), MUTED, self.font)
            y += 24
        y += 8
        self._label(s, "Replies", (x0 + 16, y), TEXT, self.big)
        y += 30
        pend = {t for _, t in env.pending}
        for slot in ("truck", "lane", "west", "east"):
            m = env.messages[slot]
            waiting = any(t == slot or (slot == "lane" and t == "car") for t in pend)
            if m is None:
                txt = f"{slot}: " + ("waiting..." if waiting else "-")
            else:
                if m["present"] > 0.5:
                    body = f"car {m['dist'] * 60:4.0f} m out, {m['speed'] * 12:4.1f} m/s"
                    if m["yields"] != 0.5:
                        body += ", yields" if m["yields"] > 0.5 else ", won't yield"
                else:
                    body = "lane clear"
                if slot == "truck":
                    body += f"; leaves in ~{m['extra'] * 20:.0f}s"
                txt = f"{slot} ({m['age'] / env.config['policy_frequency']:.1f}s old): {body}"
            self._label(s, txt, (x0 + 16, y), TEXT if m else MUTED)
            y += 22
        # The ego's own view
        y += 14
        self._label(s, "What the ego sees", (x0 + 16, y), TEXT, self.big)
        y += 30
        g = env.last_obs["grid"]
        ny, nx = g.shape[1:]
        cell = min((PANEL_W - 32) // nx, (H - y - 16) // ny)
        for j in range(ny):
            for i in range(nx):
                if g[0, j, i] > 0.5:
                    col = EGO
                elif g[3, j, i] > 0.5:
                    col = (150, 156, 164)
                else:
                    col = (226, 229, 225)
                pygame.draw.rect(s, col, (x0 + 16 + i * cell, y + j * cell, cell, cell))

    def draw(self) -> np.ndarray:
        s = self.surf
        s.fill(BG)
        self._road(s)
        self._blind_spot(s)
        self._vehicles(s)
        self._requests(s)
        self._panel(s)
        if self.env.done_reason:
            self._label(s, self.env.done_reason.upper(), (20, 20), EGO, self.big)
        return np.transpose(pygame.surfarray.array3d(s), (1, 0, 2)).copy()
