"""Train the PPO request policy on the turn lane, with the hand-written window driver driving.

Usage: python scripts/train_lane_ppo.py <run_name> [iterations] [seed]
A run name containing "learnercall" lets the learner make the back-or-window call itself.
"""

import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from lwta.lane_ppo import RequestNet, call_of, collect, init_worker  # noqa: E402
from lwta.ppo import gae  # noqa: E402

WORKERS, STEPS = 16, 2048
EPOCHS, MINIBATCH, CLIP, ENT, LR = 4, 2048, 0.2, 0.001, 3e-4
SEED0 = 6_000_000          # training seeds, apart from everything used for data, checks and tests


def main():
    name = sys.argv[1]
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    os.makedirs("runs/lane_ppo", exist_ok=True)
    net = RequestNet()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    log = []
    with mp.Pool(WORKERS, initializer=init_worker) as pool:
        for it in range(iters):
            t0 = time.time()
            state = {k: v.clone() for k, v in net.state_dict().items()}
            base = SEED0 + seed * 10_000_000 + it * WORKERS * 10_000
            res = pool.map(collect, [(state, base + w * 10_000, STEPS, call_of(name)) for w in range(WORKERS)])
            eps = [e for _, es in res for e in es]
            cat = lambda k: np.concatenate([b[k] for b, _ in res])  # noqa: E731
            targets = [gae(b["r"], b["v"], b["done"], gamma=1.0) for b, _ in res]
            x, mask = torch.from_numpy(cat("x")).float(), torch.from_numpy(cat("mask"))
            a, old = torch.from_numpy(cat("a")).long(), torch.from_numpy(cat("logp")).float()
            adv = torch.from_numpy(np.concatenate([t[0] for t in targets])).float()
            ret = torch.from_numpy(np.concatenate([t[1] for t in targets])).float()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            for _ in range(EPOCHS):
                for idx in torch.randperm(len(a)).split(MINIBATCH):
                    logits, v = net(x[idx], mask[idx])
                    dist = torch.distributions.Categorical(logits=logits)
                    ratio = (dist.log_prob(a[idx]) - old[idx]).exp()
                    pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - CLIP, 1 + CLIP) * adv[idx]).mean()
                    loss = pg + 0.5 * ((v - ret[idx]) ** 2).mean() - ENT * dist.entropy().mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
            row = {"iter": it, "episodes": len(eps), "return": float(np.mean([e["return"] for e in eps])),
                   "gain": float(np.mean([e["gain"] for e in eps])),
                   "questions": float(np.mean([e["requests"] for e in eps])),
                   "delay_caused": float(np.mean([e["caused"] for e in eps])),
                   "ask_rate": float((a > 0).float().mean()), "secs": time.time() - t0}
            for c in sorted({e["cost"] for e in eps}):
                row[f"q@{c}"] = float(np.mean([e["requests"] for e in eps if e["cost"] == c]))
            log.append(row)
            if it % 10 == 0 or it == iters - 1:
                print(" ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
            torch.save(net.state_dict(), f"runs/lane_ppo/{name}.pt")
            json.dump(log, open(f"runs/lane_ppo/{name}_log.json", "w"))


if __name__ == "__main__":
    main()
