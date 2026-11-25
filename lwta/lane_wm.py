"""World model for the right-turn lane (second version).

A GRU reads the observation and the action taken each step. From its state it predicts the next
observation, the running cost of the step, how the episode ends at this step (not yet, made the
turn, crash, missed), the return still to come, and for each nearby queue car whether it would
let the ego in right now (never observed directly; an answer to a question shows up in the
observation). To imagine ahead, its own predicted observation is fed back in.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .lane import SLOTS

N_OBS = 10 + SLOTS * 7 + 1
N_ACT = 4 + 1 + SLOTS
HID = 128
EVENTS = ("none", "arrive", "crash", "missed")
R_SCALE = 0.1            # rewards and returns are scaled for training
GAMMA = 0.997


def encode_action(drive: torch.Tensor, request: torch.Tensor, n: int = 4) -> torch.Tensor:
    return torch.cat([nn.functional.one_hot(drive, n), nn.functional.one_hot(request, 1 + SLOTS)], -1).float()


class LaneWorldModel(nn.Module):
    def __init__(self, n_act: int = N_ACT):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(N_OBS + n_act, HID), nn.ReLU())
        self.gru = nn.GRU(HID, HID, batch_first=True)
        self.next_obs = nn.Sequential(nn.Linear(HID, HID), nn.ReLU(), nn.Linear(HID, N_OBS))   # change in the observation
        self.cost = nn.Sequential(nn.Linear(HID, 64), nn.ReLU(), nn.Linear(64, 1))
        self.event = nn.Sequential(nn.Linear(HID, 64), nn.ReLU(), nn.Linear(64, len(EVENTS)))
        self.value = nn.Sequential(nn.Linear(HID, 64), nn.ReLU(), nn.Linear(64, 1))
        self.willing = nn.Sequential(nn.Linear(HID, 64), nn.ReLU(), nn.Linear(64, SLOTS))

    def forward(self, obs, act, h=None):
        """obs (B, T, N_OBS), act (B, T, N_ACT) -> predictions for each step, and the final state."""
        y, h = self.gru(self.inp(torch.cat([obs, act], -1)), h)
        return {"next_obs": obs + self.next_obs(y), "cost": self.cost(y)[..., 0], "event": self.event(y),
                "value": self.value(y)[..., 0], "willing": self.willing(y)}, h
