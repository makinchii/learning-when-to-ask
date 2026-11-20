"""Train the PPO request policy with the planner driving. Costs are mixed across episodes.

Usage: python scripts/train_ppo.py <run_name> [iterations] [seed]
"""

import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from lwta.ppo import RequestNet, _init_worker, collect, gae  # noqa: E402

WORKERS, STEPS = 8, 512
EPOCHS, MINIBATCH, CLIP, ENT, LR = 4, 512, 0.2, 0.01, 3e-4
SEED0 = 2_000_000          # training seeds, apart from data (1,000,000+) and evaluation (0+)


def main():
    name = sys.argv[1]
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    os.makedirs("runs/ppo", exist_ok=True)
    net = RequestNet()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    log = []
    with mp.Pool(WORKERS, initializer=_init_worker) as pool:
        for it in range(iters):
            t0 = time.time()
            state = {k: v.clone() for k, v in net.state_dict().items()}
            base = SEED0 + seed * 10_000_000 + it * WORKERS * 1000
            res = pool.map(collect, [(state, base + w * 1000, STEPS) for w in range(WORKERS)])
            xs, acts, logps, advs, rets, eps = [], [], [], [], [], []
            for buf, e in res:
                adv, ret = gae(buf["r"], buf["v"], buf["done"])
                xs.append(buf["x"]); acts.append(buf["a"]); logps.append(buf["logp"])
                advs.append(adv); rets.append(ret); eps += e
            x = torch.from_numpy(np.concatenate(xs)).float()
            a = torch.from_numpy(np.concatenate(acts)).long()
            old = torch.from_numpy(np.concatenate(logps)).float()
            adv = torch.from_numpy(np.concatenate(advs)).float()
            ret = torch.from_numpy(np.concatenate(rets)).float()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            for _ in range(EPOCHS):
                for idx in torch.randperm(len(a)).split(MINIBATCH):
                    logits, v = net(x[idx])
                    dist = torch.distributions.Categorical(logits=logits)
                    ratio = (dist.log_prob(a[idx]) - old[idx]).exp()
                    pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - CLIP, 1 + CLIP) * adv[idx]).mean()
                    loss = pg + 0.5 * ((v - ret[idx]) ** 2).mean() - ENT * dist.entropy().mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
            row = {"iter": it, "steps": len(a), "return": float(np.mean([e["return"] for e in eps])),
                   "success": float(np.mean([e["reason"] == "arrive" for e in eps])),
                   "crash": float(np.mean([e["reason"] == "crash" for e in eps])),
                   "requests": float(np.mean([e["requests"] for e in eps])),
                   "ask_rate": float((a > 0).float().mean()), "secs": time.time() - t0}
            log.append(row)
            print(" ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
                  flush=True)
            torch.save(net.state_dict(), f"runs/ppo/{name}.pt")
            with open(f"runs/ppo/{name}_log.json", "w") as f:
                json.dump(log, f)


if __name__ == "__main__":
    main()
