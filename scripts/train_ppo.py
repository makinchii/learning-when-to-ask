"""Train the PPO request policy with the informed driver driving. Costs are mixed across episodes.

The policy only chooses while the driver is waiting (not committed, lane not known clear);
other steps are forced to "no request" but still count for the value targets.

Usage: python scripts/train_ppo.py <run_name> [iterations] [seed] [wide|fine|connected]
"connected" trains on the Dec 2 blind turn (every car connected, careful driver). PPO_WORKERS sets
the rollout workers (default 8). PPO_RELATIVE=1 (connected only) scores each episode against the same
road with no questions, undiscounted (docs/DECISIONS.md, Dec 2 retry). For the Dec 4 search
(scripts/night.py): PPO_STEPS steps per worker, PPO_ENT the bonus for random behaviour, PPO_ENT_FADE=1
fades it to zero over training, PPO_SCENE config changes as JSON, PPO_LEVELS six prices.
For teaching from the peeking rule (scripts/teach_turn.py, Dec 6): PPO_INIT a saved policy to start from,
PPO_TEACH the rule's records; its pull (weight PPO_TEACH_W) fades to zero by update PPO_TEACH_UNTIL.
"""

import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from lwta.ppo import GRIDS, RequestNet, _init_worker, collect, gae  # noqa: E402

WORKERS, STEPS = int(os.environ.get("PPO_WORKERS", 8)), int(os.environ.get("PPO_STEPS", 512))
EPOCHS, MINIBATCH, CLIP, ENT, LR = 4, 512, 0.2, float(os.environ.get("PPO_ENT", 0.03)), 3e-4
FADE = os.environ.get("PPO_ENT_FADE") == "1"
RELATIVE = os.environ.get("PPO_RELATIVE") == "1"
SCENE = json.loads(os.environ.get("PPO_SCENE", "{}"))
INIT, TEACH = os.environ.get("PPO_INIT"), os.environ.get("PPO_TEACH")
TEACH_W, TEACH_UNTIL = float(os.environ.get("PPO_TEACH_W", 1.0)), int(os.environ.get("PPO_TEACH_UNTIL", 100))
SEED0 = 2_000_000          # training seeds, apart from data (1,000,000+) and evaluation (0+)


def main():
    name = sys.argv[1]
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    grid = sys.argv[4] if len(sys.argv) > 4 else "wide"
    levels = tuple(float(x) for x in os.environ["PPO_LEVELS"].split(",")) if "PPO_LEVELS" in os.environ else GRIDS[grid]
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    os.makedirs("runs/ppo", exist_ok=True)
    net = RequestNet(levels)
    if INIT:
        net.load_state_dict(torch.load(INIT))
    if TEACH:
        tx, tok = (torch.from_numpy(np.load(TEACH)[k]) for k in ("x", "ok"))     # input, accepted questions
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    log = []
    with mp.Pool(WORKERS, initializer=_init_worker, initargs=(levels, grid == "connected", RELATIVE, SCENE)) as pool:
        for it in range(iters):
            t0 = time.time()
            bonus = ENT * (1 - it / iters) if FADE else ENT
            pull = TEACH_W * max(0.0, 1 - it / TEACH_UNTIL) if TEACH else 0.0
            state = {k: v.clone() for k, v in net.state_dict().items()}
            base = SEED0 + seed * 10_000_000 + it * WORKERS * 1000
            res = pool.map(collect, [(state, base + w * 1000, STEPS) for w in range(WORKERS)])
            xs, acts, logps, advs, rets, decs, eps = [], [], [], [], [], [], []
            for buf, e in res:
                adv, ret = gae(buf["r"], buf["v"], buf["done"], gamma=1.0 if RELATIVE else 0.99)
                xs.append(buf["x"]); acts.append(buf["a"]); logps.append(buf["logp"])
                advs.append(adv); rets.append(ret); decs.append(buf["decide"]); eps += e
            x = torch.from_numpy(np.concatenate(xs)).float()
            a = torch.from_numpy(np.concatenate(acts)).long()
            old = torch.from_numpy(np.concatenate(logps)).float()
            adv = torch.from_numpy(np.concatenate(advs)).float()
            ret = torch.from_numpy(np.concatenate(rets)).float()
            dec = torch.from_numpy(np.concatenate(decs))       # steps where the policy chose
            adv = (adv - adv[dec].mean()) / (adv[dec].std() + 1e-8)
            decf = dec.float()
            for _ in range(EPOCHS):
                for idx in torch.randperm(len(a)).split(MINIBATCH):
                    logits, v = net(x[idx])
                    dist = torch.distributions.Categorical(logits=logits)
                    ratio = (dist.log_prob(a[idx]) - old[idx]).exp()
                    m = decf[idx]
                    n = m.sum().clamp(min=1)
                    pg = -(torch.min(ratio * adv[idx], ratio.clamp(1 - CLIP, 1 + CLIP) * adv[idx]) * m).sum() / n
                    ent = (dist.entropy() * m).sum() / n
                    loss = pg + 0.5 * ((v - ret[idx]) ** 2).mean() - bonus * ent
                    if pull:        # the chance put on any question the rule accepts there (silence where none)
                        j = torch.randint(len(tx), (MINIBATCH,))
                        logp = net(tx[j])[0].log_softmax(-1).masked_fill(~tok[j], -1e9)
                        loss = loss - pull * torch.logsumexp(logp, -1).mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
            row = {"iter": it, "steps": len(a), "return": float(np.mean([e["return"] for e in eps])),
                   "train_return": float(np.mean([e["train_return"] for e in eps])),
                   "success": float(np.mean([e["reason"] == "arrive" for e in eps])),
                   "crash": float(np.mean([e["reason"] == "crash" for e in eps])),
                   "requests": float(np.mean([e["requests"] for e in eps])),
                   "decide_share": float(decf.mean()),
                   "ask_rate": float((a[dec] > 0).float().mean()), "pull": pull, "secs": time.time() - t0}
            log.append(row)
            print(" ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
                  flush=True)
            torch.save(net.state_dict(), f"runs/ppo/{name}.pt")
            with open(f"runs/ppo/{name}_log.json", "w") as f:
                json.dump(log, f)


if __name__ == "__main__":
    main()
