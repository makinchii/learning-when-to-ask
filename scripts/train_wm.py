"""Train one world-model ensemble member. The last data shard (250 episodes) is held out.

Usage: python scripts/train_wm.py [member] [epochs] [threads] [data_dir] [out_dir]
"""

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from lwta.data import load  # noqa: E402
from lwta.world_model import WorldModel, loss_fn, pad_batch  # noqa: E402

BATCH = 16


def main():
    member = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    torch.manual_seed(member)
    rng = np.random.default_rng(member)
    data = sys.argv[4] if len(sys.argv) > 4 else "runs/data"
    out = sys.argv[5] if len(sys.argv) > 5 else "runs/wm"
    os.makedirs(out, exist_ok=True)
    eps = load(data)
    train, val = eps[:-250], eps[-250:]
    model = WorldModel()
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    best = np.inf
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(train))
        parts = []
        for i in range(0, len(order), BATCH):
            loss, part = loss_fn(model, pad_batch([train[j] for j in order[i:i + BATCH]]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            parts.append(part)
        model.eval()
        with torch.no_grad():
            vparts = [loss_fn(model, pad_batch(val[i:i + BATCH]))[1] for i in range(0, len(val), BATCH)]
        tr = {k: np.mean([p[k] for p in parts]) for k in parts[0]}
        va = {k: np.mean([p[k] for p in vparts]) for k in vparts[0]}
        vtot = sum(va.values())
        print(f"member {member} epoch {epoch:2d} {time.time() - t0:4.0f}s  train "
              + " ".join(f"{k} {v:.3f}" for k, v in tr.items()) + "  | val "
              + " ".join(f"{k} {v:.3f}" for k, v in va.items()), flush=True)
        if vtot < best:
            best = vtot
            torch.save(model.state_dict(), f"{out}/wm_{member}.pt")


if __name__ == "__main__":
    main()
