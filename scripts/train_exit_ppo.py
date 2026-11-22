"""Train PPO on the backed-up exit lane. Costs are mixed across episodes.

Usage: python scripts/train_exit_ppo.py <run_name> [iterations] [seed] [ask|noask]
"""

import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from lwta.exit_ppo import ExitNet, collect, init_worker  # noqa: E402
from lwta.ppo import gae  # noqa: E402

WORKERS, STEPS = 8, 2048
EPOCHS, MINIBATCH, CLIP, ENT, LR = 4, 2048, 0.2, 0.01, 3e-4
SEED0 = 3_000_000          # training seeds, apart from everything used for checks and evaluation


def main():
    name = sys.argv[1]
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    ask = (sys.argv[4] if len(sys.argv) > 4 else "ask") == "ask"
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    os.makedirs("runs/exit_ppo", exist_ok=True)
    net = ExitNet(ask)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    log = []
    with mp.Pool(WORKERS, initializer=init_worker) as pool:
        for it in range(iters):
            t0 = time.time()
            state = {k: v.clone() for k, v in net.state_dict().items()}
            base = SEED0 + seed * 10_000_000 + it * WORKERS * 10_000
            res = pool.map(collect, [(state, ask, base + w * 10_000, STEPS) for w in range(WORKERS)])
            eps = [e for _, es in res for e in es]
            cat = lambda k: np.concatenate([b[k] for b, _ in res])  # noqa: E731
            targets = [gae(b["r"], b["v"], b["done"]) for b, _ in res]
            x = torch.from_numpy(cat("x")).float()
            drive, request = torch.from_numpy(cat("drive")).long(), torch.from_numpy(cat("request")).long()
            old = torch.from_numpy(cat("logp")).float()
            adv = torch.from_numpy(np.concatenate([t[0] for t in targets])).float()
            ret = torch.from_numpy(np.concatenate([t[1] for t in targets])).float()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            for _ in range(EPOCHS):
                for idx in torch.randperm(len(x)).split(MINIBATCH):
                    dd, dr, v = net.dists(x[idx])
                    logp, ent = dd.log_prob(drive[idx]), dd.entropy()
                    if ask:
                        logp, ent = logp + dr.log_prob(request[idx]), ent + dr.entropy()
                    ratio = (logp - old[idx]).exp()
                    pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - CLIP, 1 + CLIP) * adv[idx]).mean()
                    loss = pg + 0.5 * ((v - ret[idx]) ** 2).mean() - ENT * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
            reasons = [e["reason"] for e in eps]
            row = {"iter": it, "steps": len(x), "return": float(np.mean([e["return"] for e in eps])),
                   "got_in": reasons.count("arrive") / len(eps), "crash": reasons.count("crash") / len(eps),
                   "missed": (reasons.count("missed") + reasons.count("timeout")) / len(eps),
                   "questions": float(np.mean([e["requests"] for e in eps])), "secs": time.time() - t0}
            log.append(row)
            if it % 5 == 0 or it == iters - 1:
                print(" ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
                      flush=True)
            torch.save(net.state_dict(), f"runs/exit_ppo/{name}.pt")
            json.dump(log, open(f"runs/exit_ppo/{name}_log.json", "w"))


if __name__ == "__main__":
    main()
