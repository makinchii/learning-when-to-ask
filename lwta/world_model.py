"""Recurrent latent world model.

* A filter reads each observation (grid + vec) and the previous action into a GRU state h_t:
  everything the ego has seen and been told so far.
* A belief head guesses the hidden truth from h_t (is an oncoming car coming, where, does it yield,
  when does the truck leave).
* A dynamics cell imagines forward without observations: z_{k+1} = T(z_k, a_k), starting at z_0 = h_t.
  Heads on each imagined step predict the event (none / crash / arrive / timeout), the ego's next
  speed and progress, and the driving value (return to go, not counting request costs).
* Imagined states are pulled toward the real filter states h_{t+k}, so the heads work on both.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_ACT = 3 + 6          # drive one-hot + request one-hot
EVENTS = ("none", "crash", "arrive", "timeout")
EVENT_REWARD = torch.tensor([0.0, -5.0, 1.0, -1.0])
STEP_REWARD = -0.01
HID = 128
K = 40                 # imagined steps used in training (8 s): long enough to cover the whole turn


def one_hot_actions(action: torch.Tensor) -> torch.Tensor:
    """(..., 2) int actions -> (..., 9); rows with action -1 become zeros."""
    valid = (action[..., :1] >= 0).float()
    a = action.clamp(min=0).long()
    return torch.cat([F.one_hot(a[..., 0], 3), F.one_hot(a[..., 1], 6)], -1).float() * valid


class WorldModel(nn.Module):
    def __init__(self, vec_dim: int = 38, n_labels: int = 6):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 16, 4, 2, 1), nn.ELU(), nn.Conv2d(16, 32, 4, 2, 1), nn.ELU(),
            nn.Conv2d(32, 32, 4, 2, 1), nn.ELU(), nn.Flatten())
        self.enc = nn.Sequential(nn.Linear(32 * 5 * 4 + vec_dim, HID), nn.ELU())
        self.gru = nn.GRU(HID + N_ACT, HID, batch_first=True)
        self.dyn_in = nn.Sequential(nn.Linear(N_ACT, HID), nn.ELU())
        self.dyn = nn.GRUCell(HID, HID)
        def head(n): return nn.Sequential(nn.Linear(HID, HID), nn.ELU(), nn.Linear(HID, n))
        self.belief = head(n_labels)      # logits for exists/yields/visible, values for the rest
        self.event = head(len(EVENTS))
        self.vec_next = head(6)
        self.value = head(1)

    # ------------------------------------------------------------ filtering
    def encode(self, grid, vec):
        lead = grid.shape[:-3]
        g = self.conv(grid.reshape(-1, *grid.shape[-3:]).float())
        e = self.enc(torch.cat([g, vec.reshape(-1, vec.shape[-1])], -1))
        return e.reshape(*lead, HID)

    def filter(self, grid, vec, prev_act, h0=None):
        """grid (B,L,4,40,32), vec (B,L,38), prev_act (B,L,9) -> h (B,L,HID)."""
        x = torch.cat([self.encode(grid, vec), prev_act], -1)
        h, _ = self.gru(x, None if h0 is None else h0.unsqueeze(0))
        return h

    def step_filter(self, h, grid, vec, prev_act):
        """One filter step for a single time step. h (B,HID) -> (B,HID)."""
        return self.filter(grid.unsqueeze(1), vec.unsqueeze(1), prev_act.unsqueeze(1), h)[:, 0]

    # ----------------------------------------------------------- imagining
    def imagine(self, z, act):
        """z (N,HID), act (N,9) -> next imagined state."""
        return self.dyn(self.dyn_in(act), z)

    def rollout_value(self, z, acts):
        """Expected driving return of action sequences. z (N,HID), acts (N,H,9) -> (N,)."""
        alive = torch.ones(z.shape[0])
        total = torch.zeros(z.shape[0])
        for k in range(acts.shape[1]):
            z = self.imagine(z, acts[:, k])
            p = self.event(z).softmax(-1)
            total = total + alive * (p @ EVENT_REWARD + STEP_REWARD)
            alive = alive * p[:, 0]
        return total + alive * self.value(z)[:, 0]

    def belief_probs(self, h):
        """Readable belief: p(car coming), dist, speed, p(yields), p(visible), truck ETA (all scaled)."""
        b = self.belief(h)
        return torch.stack([b[..., 0].sigmoid(), b[..., 1], b[..., 2], b[..., 3].sigmoid(),
                            b[..., 4].sigmoid(), b[..., 5]], -1)


# ---------------------------------------------------------------- training
def pad_batch(eps: list[dict], extra: int = K + 1) -> dict:
    """Pad a list of episodes to one length (plus room for K imagined steps)."""
    L = max(len(e["reward"]) for e in eps) + extra
    B = len(eps)
    out = {"grid": torch.zeros(B, L, 4, 40, 32, dtype=torch.float16), "vec": torch.zeros(B, L, 38),
           "label": torch.zeros(B, L, 6), "action": -torch.ones(B, L, 2, dtype=torch.long),
           "event": torch.zeros(B, L, dtype=torch.long), "ret": torch.zeros(B, L),
           "valid_t": torch.zeros(B, L, dtype=torch.bool), "valid_o": torch.zeros(B, L, dtype=torch.bool)}
    if "cf" in eps[0]:                # go-now labels (event, step), -1 where there is none
        out["cf"] = -torch.ones(B, L, 2, dtype=torch.long)
    for i, e in enumerate(eps):
        n = len(e["reward"])          # observations; transitions = n - 1
        if "cf" in e:
            out["cf"][i, :n] = torch.from_numpy(e["cf"].astype(np.int64))
        out["grid"][i, :n] = torch.from_numpy(e["grid"])
        out["vec"][i, :n] = torch.from_numpy(e["vec"])
        out["label"][i, :n] = torch.from_numpy(e["label"])
        out["action"][i, :n] = torch.from_numpy(e["action"].astype(np.int64))
        out["event"][i, n - 2] = (2, 1, 3)[int(e["reason"])]   # REASONS order -> EVENTS index
        term = [1.0, -5.0, -1.0][int(e["reason"])]
        out["ret"][i, :n - 1] = torch.from_numpy(STEP_REWARD * np.arange(n - 1, 0, -1) + term).float()
        out["valid_t"][i, :n - 1] = True
        out["valid_o"][i, :n] = True
    return out


def masked_mean(x, m):
    m = m.float()
    return (x * m).sum() / m.sum().clamp(min=1)


def loss_fn(model: WorldModel, b: dict) -> tuple[torch.Tensor, dict]:
    act = one_hot_actions(b["action"])                       # (B,L,9): a_t
    prev = torch.cat([torch.zeros_like(act[:, :1]), act[:, :-1]], 1)
    h = model.filter(b["grid"], b["vec"], prev)              # (B,L,H)
    B, L, _ = h.shape
    Lr = L - (K + 1)                                         # start positions that have room for K steps
    lab, vo = b["label"], b["valid_o"]

    # belief at every real observation
    bl = model.belief(h)
    exists = lab[..., 0]
    m_car = vo & (exists > 0.5)
    l_belief = (masked_mean(F.binary_cross_entropy_with_logits(bl[..., 0], exists, reduction="none"), vo)
                + masked_mean(F.binary_cross_entropy_with_logits(bl[..., 3], lab[..., 3], reduction="none"), m_car)
                + masked_mean(F.binary_cross_entropy_with_logits(bl[..., 4], lab[..., 4], reduction="none"), m_car)
                + masked_mean((bl[..., 1] - lab[..., 1]) ** 2 + (bl[..., 2] - lab[..., 2]) ** 2, m_car)
                + masked_mean((bl[..., 5] - lab[..., 5]) ** 2, vo))
    l_value = masked_mean((model.value(h)[..., 0] - b["ret"]) ** 2, b["valid_t"])

    # imagine K steps from every start t, using the actions actually taken
    z = h[:, :Lr].reshape(-1, HID)
    l_ev = l_vec = l_val_im = l_cons = 0.0
    alive = b["valid_t"][:, :Lr].reshape(-1)
    for k in range(K):
        sl = slice(k, k + Lr)
        sl1 = slice(k + 1, k + 1 + Lr)
        m = alive & b["valid_t"][:, sl].reshape(-1)          # transition t+k exists
        z = model.imagine(z, act[:, sl].reshape(-1, N_ACT))
        l_ev = l_ev + masked_mean(F.cross_entropy(model.event(z), b["event"][:, sl].reshape(-1),
                                                  reduction="none"), m)
        l_vec = l_vec + masked_mean(((model.vec_next(z) - b["vec"][:, sl1, :6].reshape(-1, 6)) ** 2).sum(-1), m)
        mv = m & b["valid_t"][:, sl1].reshape(-1)
        l_val_im = l_val_im + masked_mean((model.value(z)[:, 0] - b["ret"][:, sl1].reshape(-1)) ** 2, mv)
        l_cons = l_cons + masked_mean(((z - h[:, sl1].reshape(-1, HID).detach()) ** 2).mean(-1), m)
    loss = l_belief + l_value + (l_ev + l_vec + l_val_im + l_cons) / K
    parts = {"belief": l_belief.item(), "value": l_value.item(), "event": l_ev.item() / K,
             "vec": l_vec.item() / K, "cons": l_cons.item() / K}
    if "cf" in b and (b["cf"][..., 0] >= 0).any():
        l_go = go_now_loss(model, h, b["cf"])
        loss, parts["go"] = loss + l_go, l_go.item()
    return loss, parts


def go_now_loss(model: WorldModel, h, cf) -> torch.Tensor:
    """Imagine going from each labelled state and match what really happened in the copied episode:
    nothing until step k, then the crash or arrival; nothing at all if the copy was still driving."""
    m = cf[..., 0] >= 0
    z, ev, k = h[m], cf[..., 0][m], cf[..., 1][m]
    go = torch.zeros(1, N_ACT)
    go[0, 2], go[0, 3] = 1.0, 1.0                      # drive "go", request "none"
    total, count = 0.0, 0.0
    for j in range(K):
        z = model.imagine(z, go.expand(len(z), -1))
        alive = ((ev == 0) | (j <= k)).float()
        target = torch.where((ev > 0) & (j == k), ev, torch.zeros_like(ev))
        total = total + (F.cross_entropy(model.event(z), target, reduction="none") * alive).sum()
        count = count + alive.sum()
    return total / count
