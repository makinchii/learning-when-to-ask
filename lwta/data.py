"""Driving data for world-model training: recording one episode, saving and loading shards.

Each episode is stored as T+1 rows. Row t holds the observation at step t, the action
taken from it and the reward that followed; the last row holds the final observation
with action -1 and reward 0. ``label`` is hidden ground truth at step t, used only as a
training target for the world model's belief head, never as policy input.
"""

from __future__ import annotations

import glob
import os

import numpy as np

from .env import BlindTurnEnv, to_stop_line

LABELS = ("hidden_exists", "hidden_dist", "hidden_speed", "hidden_yields", "hidden_visible", "truck_eta")
REASONS = ("arrive", "crash", "timeout")
ROWS = ("grid", "vec", "label", "action", "reward")


def hidden_label(env: BlindTurnEnv) -> np.ndarray:
    """Ground truth about the next oncoming car and the truck."""
    car = env.hidden
    eta = max(0.0, env.truck.depart_time - env.time) / 20.0
    if car is None:
        return np.array([0, 1, 0, 0.5, 0, eta], np.float32)
    seen = float(any(v is car for v in env.visible_vehicles))
    return np.array([1, np.clip(to_stop_line(car) / 60.0, -0.25, 1), car.speed / 12.0,
                     float(car.yields), seen, eta], np.float32)


def record_episode(env: BlindTurnEnv, policy, seed: int, p_req: float, p_drive: float) -> dict:
    """Run one episode with the policy plus random actions mixed in, and return its rows."""
    rng = np.random.default_rng([seed, 1])     # exploration noise, separate from the env's RNG
    obs, _ = env.reset(seed=seed)
    policy.reset(env)
    rows = {"grid": [], "vec": [], "label": [], "action": [], "reward": []}
    done = False
    while True:
        rows["grid"].append(obs["grid"].astype(np.float16))
        rows["vec"].append(obs["vec"])
        rows["label"].append(hidden_label(env))
        if done:
            rows["action"].append((-1, -1))
            rows["reward"].append(0.0)
            break
        drive, req = policy.act(env)
        if rng.uniform() < p_drive:
            drive = int(rng.integers(3))
        if rng.uniform() < p_req:
            req = int(rng.integers(1, 6))
        obs, r, term, trunc, info = env.step((drive, req))
        rows["action"].append((drive, req))
        rows["reward"].append(r)
        done = term or trunc
    ep = {k: np.stack(v) if k in ("grid", "vec", "label") else np.array(v) for k, v in rows.items()}
    ep["action"] = ep["action"].astype(np.int8)
    ep["reward"] = ep["reward"].astype(np.float32)
    ep["info"] = info
    return ep


def save_shard(path: str, episodes: list[dict], meta: dict[str, list]):
    """Concatenate episodes into one compressed file; ``start`` marks where each begins."""
    lengths = [len(e["reward"]) for e in episodes]
    keys = ROWS + (("cf",) if "cf" in episodes[0] else ())      # cf: go-now labels (scripts/collect_turn.py)
    np.savez_compressed(
        path, **{k: np.concatenate([e[k] for e in episodes]) for k in keys},
        start=np.cumsum([0] + lengths[:-1]), length=np.array(lengths), **{k: np.array(v) for k, v in meta.items()})


def load(data_dir: str) -> list[dict]:
    """Load every shard in a folder as a list of episodes."""
    eps = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.npz"))):
        with np.load(path) as f:
            z = {k: f[k] for k in f.files}      # each f[k] decompresses, so read every array once
        rows = ROWS + (("cf",) if "cf" in z else ())
        per_ep = [k for k in z if k not in rows + ("start", "length")]
        for i, (s, n) in enumerate(zip(z["start"], z["length"])):
            ep = {k: z[k][s:s + n] for k in rows}
            ep.update({k: z[k][i] for k in per_ep})
            eps.append(ep)
    return eps
