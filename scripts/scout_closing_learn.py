"""The request learner on the blocked lane (plan and pass/fail: docs/DECISIONS.md, Nov 27).

    python scripts/scout_closing_learn.py refs                          # never-asking score of every training road
    python scripts/scout_closing_learn.py ppo <run> <seed> [episodes]   # default 20,000 episodes
    python scripts/scout_closing_learn.py dqn <run> <seed> [episodes]
    python scripts/scout_closing_learn.py eval <run,run,...> <first seed> <episodes> <ask_wm json of the same seeds>

Training roads: seeds 20,000,000 to 20,009,999; the price is drawn per episode. Reward: the
price of each question at once; at the end, the episode's score minus the planner's score with
no questions on the same road. Undiscounted. Runs and readings go to runs/scout_learn/.
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lwta.scout_closing_learn import N_ACT, N_FEAT, PRICES, chooser, run_episode  # noqa: E402
from lwta.scout_pool import LoadPool, _low_priority, imap  # noqa: E402

OUT = os.environ.get("LEARN_OUT", "runs/scout_learn")     # the smoke test writes elsewhere
ROADS = np.arange(20_000_000, 20_010_000)
ROUND = 200                                   # episodes between updates
EPOCHS, MINIBATCH, CLIP, ENT, LR = 4, 2048, 0.2, 0.001, 3e-4          # PPO, as on the commute lane
N_STEP, BUFFER, BATCH, UPDATES, LR_Q = 10, 200_000, 256, 400, 1e-4    # DQN
EPS = (0.2, 0.02)                             # DQN exploration, down over the first half of training


def make_net():
    """Torch is imported only here and in train, so the workers (which re-import this file) never load it."""
    import torch.nn as nn

    class RequestNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(N_FEAT, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
            self.pi = nn.Linear(128, N_ACT)       # PPO: choice logits; DQN: the value of each choice
            self.v = nn.Linear(128, 1)            # PPO only
            nn.init.zeros_(self.pi.weight)
            nn.init.zeros_(self.pi.bias)

        def forward(self, x, mask):
            y = self.body(x)
            return self.pi(y).masked_fill(~mask, -1e9), self.v(y)[..., 0]

    return RequestNet()


def weights(net):
    return {k: v.detach().numpy().astype(np.float64) for k, v in net.state_dict().items()}


def rewards(res, steps, ref, price_i):
    r = np.array([-PRICES[price_i] * (a > 0) for _, _, a, _ in steps])
    r[-1] += res["score"] - ref
    return r


def ref_work(seed):
    res, _ = run_episode(int(seed), chooser("none"), 0)
    return int(seed), res["score"], res["crashed"]


def episode_work(args):
    kind, w, seed, price_i, rs, eps = args
    res, steps = run_episode(seed, chooser(kind, w, np.random.default_rng(rs), eps=eps), price_i)
    return seed, price_i, res, steps


def load_refs():
    return {int(k): v for k, v in json.load(open(f"{OUT}/refs.json")).items()}


def train(kind, name, seed, episodes):
    import torch
    import torch.nn as nn

    from lwta.ppo import gae
    _low_priority()
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    refs = load_refs()
    net = make_net()
    if kind == "ppo":
        with torch.no_grad():
            net.pi.bias[0] = 4.0              # start out asking on a few percent of steps
    target = make_net()
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=LR if kind == "ppo" else LR_Q)
    buf, log, rounds = None, [], episodes // ROUND
    with LoadPool() as pool:
        for it in range(rounds):
            t0 = time.time()
            eps = max(EPS[1], EPS[0] - (EPS[0] - EPS[1]) * it / (rounds / 2)) if kind == "dqn" else 0.0
            w = weights(net)
            tasks = [(kind, w, int(rng.choice(ROADS)), int(rng.integers(len(PRICES))), int(rng.integers(2**31)), eps)
                     for _ in range(ROUND)]
            eps_out = list(pool.imap(episode_work, tasks))
            x = np.concatenate([[s[0] for s in st] for _, _, _, st in eps_out]).astype(np.float32)
            m = np.concatenate([[s[1] for s in st] for _, _, _, st in eps_out])
            a = np.concatenate([[s[2] for s in st] for _, _, _, st in eps_out])
            rs = [rewards(res, st, refs[sd], p) for sd, p, res, st in eps_out]
            done = np.concatenate([np.arange(len(r)) == len(r) - 1 for r in rs])
            X, M, A = torch.from_numpy(x), torch.from_numpy(m), torch.from_numpy(a).long()
            if kind == "ppo":
                old = torch.tensor(np.concatenate([[s[3][0] for s in st] for _, _, _, st in eps_out])).float()
                v = np.concatenate([[s[3][1] for s in st] for _, _, _, st in eps_out])
                adv, ret = gae(np.concatenate(rs), v, done, gamma=1.0)
                adv, ret = torch.from_numpy((adv - adv.mean()) / (adv.std() + 1e-8)).float(), torch.from_numpy(ret).float()
                for _ in range(EPOCHS):
                    for idx in torch.randperm(len(A)).split(MINIBATCH):
                        logits, vv = net(X[idx], M[idx])
                        dist = torch.distributions.Categorical(logits=logits)
                        ratio = (dist.log_prob(A[idx]) - old[idx]).exp()
                        pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - CLIP, 1 + CLIP) * adv[idx]).mean()
                        loss = pg + 0.5 * ((vv - ret[idx]) ** 2).mean() - ENT * dist.entropy().mean()
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                        opt.step()
            else:                                 # double DQN on 10-step returns
                new = {"x": [], "a": [], "R": [], "x2": [], "m2": [], "end": []}
                k = 0
                for r in rs:
                    n = len(r)
                    for t in range(n):
                        t2 = t + N_STEP
                        new["x"].append(k + t)
                        new["a"].append(k + t)
                        new["R"].append(r[t:t2].sum())
                        new["x2"].append(k + min(t2, n - 1))
                        new["end"].append(t2 >= n)
                    k += n
                idx, idx2 = np.array(new["x"]), np.array(new["x2"])
                part = dict(x=x[idx], a=a[idx], R=np.array(new["R"], np.float32), x2=x[idx2], m2=m[idx2],
                            end=np.array(new["end"]))
                buf = part if buf is None else {key: np.concatenate([buf[key], part[key]])[-BUFFER:] for key in part}
                B = {key: torch.from_numpy(val) for key, val in buf.items()}
                for _ in range(UPDATES):
                    j = torch.randint(len(B["a"]), (BATCH,))
                    q = net(B["x"][j], torch.ones(BATCH, N_ACT, dtype=torch.bool))[0].gather(1, B["a"][j].long()[:, None])[:, 0]
                    with torch.no_grad():
                        best = net(B["x2"][j], B["m2"][j])[0].argmax(1, keepdim=True)
                        q2 = target(B["x2"][j], B["m2"][j])[0].gather(1, best)[:, 0]
                        y = B["R"][j] + (~B["end"][j]).float() * q2
                    loss = nn.functional.smooth_l1_loss(q, y)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                target.load_state_dict(net.state_dict())
            row = {"iter": it, "gain": float(np.mean([res["score"] - refs[sd] for sd, _, res, _ in eps_out])),
                   "return": float(np.mean([r.sum() for r in rs])),
                   "questions": float(np.mean([res["asked"] for _, _, res, _ in eps_out])),
                   "crashes": int(sum(res["crashed"] for _, _, res, _ in eps_out)), "eps": eps, "secs": time.time() - t0}
            for p in range(len(PRICES)):
                row[f"q@{PRICES[p]}"] = float(np.mean([res["asked"] for _, pi, res, _ in eps_out if pi == p] or [np.nan]))
            log.append(row)
            print(" ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
            np.savez(f"{OUT}/{name}.npz", kind=kind, **weights(net))
            json.dump(log, open(f"{OUT}/{name}_log.json", "w"))


_runs = {}


def eval_work(args):
    seed, what, run, price_i, rate = args
    if run not in _runs:
        z = np.load(f"{OUT}/{run}.npz")
        _runs[run] = (str(z["kind"]), {k: z[k] for k in z.files if k != "kind"})
    kind, w = _runs[run]
    rng = np.random.default_rng([seed, price_i, sum(map(ord, run)), int(what == "random")])
    res, _ = run_episode(seed, chooser("random" if what == "random" else kind, w, rng, rate=rate), price_i)
    return (seed, what, run, price_i), res


def ci(d):
    d = np.asarray(d, float)
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))


def evaluate(runs, first, n, ask_path):
    path = f"{OUT}/eval_{'+'.join(runs)}_{first}_{n}.json"
    seeds = list(range(first, first + n))
    if os.path.exists(path):
        rows = {tuple(json.loads(k)): v for k, v in json.load(open(path)).items()}
    else:
        rows = dict(imap(eval_work, [(s, "learner", r, p, 0.0) for s in seeds for r in runs for p in range(len(PRICES))]))
        rate = {(r, p): sum(rows[(s, "learner", r, p)]["asked"] for s in seeds) /
                max(1, sum(rows[(s, "learner", r, p)]["open_steps"] for s in seeds)) for r in runs for p in range(1, len(PRICES))}
        rows.update(imap(eval_work, [(s, "random", r, p, rate[(r, p)]) for s in seeds for r in runs for p in range(1, len(PRICES))]))
        json.dump({json.dumps(list(k)): v for k, v in rows.items()}, open(path, "w"))
    ask = {int(k): v for k, v in json.load(open(ask_path)).items()}
    simple = ("ahead1", "ahead3", "behind1", "behind3", "near2", "near4", "everyone")
    net = lambda s, what, r, p: rows[(s, what, r, p)]["score"] - PRICES[p] * rows[(s, what, r, p)]["asked"]  # noqa: E731
    rule = lambda k, p: np.array([ask[s][k][0] - PRICES[p] * ask[s][k][1] for s in seeds])  # noqa: E731
    crashes = sum(v["crashed"] for v in rows.values())
    print(f"{'+'.join(runs)}: {n} episodes from seed {first}; crashes with the learner or random asking: {crashes}")
    print(f"{'price':>7s} {'questions':>9s}  {'yes':>4s}   minus never asking   minus random (own rate)   minus best simple rule")
    passes = {"never": 0, "random": 0, "rule": 0}
    for p in range(len(PRICES)):
        L = np.array([np.mean([net(s, "learner", r, p) for r in runs]) for s in seeds])
        q = np.mean([rows[(s, "learner", r, p)]["asked"] for s in seeds for r in runs])
        yes = sum(rows[(s, "learner", r, p)]["yes"] for s in seeds for r in runs) / max(1, q * n * len(runs))
        best = max(simple, key=lambda k: rule(k, p).mean())
        d_never, d_rule = ci(L - rule("none", p)), ci(L - rule(best, p))
        cells = ["%+.3f +- %.3f" % d_never, " " * 15, "%+.3f +- %.3f (%s)" % (*d_rule, best)]
        if p:
            R = np.array([np.mean([net(s, "random", r, p) for r in runs]) for s in seeds])
            d_rand = ci(L - R)
            cells[1] = "%+.3f +- %.3f" % d_rand
            for key, d in (("never", d_never), ("random", d_rand), ("rule", d_rule)):
                passes[key] += d[0] - d[1] > 0
        print(f"{PRICES[p]:7.4f} {q:9.1f}  {100 * yes:3.0f}%   {cells[0]:>18s}   {cells[1]:>23s}   {cells[2]}")
    for r in runs:
        d = [np.mean([net(s, "learner", r, p) for s in seeds]) - max(rule(k, p).mean() for k in simple)
             for p in range(1, len(PRICES))]
        slots = np.sum([rows[(s, "learner", r, p)]["slots"] for s in seeds for p in range(1, len(PRICES))], axis=0)
        print(f"  {r}: minus best simple rule at the three prices " + "   ".join("%+.3f" % v for v in d)
              + f" (mean {np.mean(d):+.3f});  questions by slot (4 ahead, then 4 behind) "
              + " ".join(f"{100 * c / max(1, slots.sum()):.0f}%" for c in slots))
    print("at 2 of 3 prices, interval above 0: never asking %d/3, random at own rate %d/3, best simple rule %d/3; crashes %d"
          % (passes["never"], passes["random"], passes["rule"], crashes))


def main():
    os.makedirs(OUT, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "refs":
        rows = {s: (sc, cr) for s, sc, cr in imap(ref_work, ROADS)}
        json.dump({s: sc for s, (sc, _) in rows.items()}, open(f"{OUT}/refs.json", "w"))
        print(f"{len(rows)} training roads, never asking: mean {np.mean([sc for sc, _ in rows.values()]):.3f}, "
              f"crashes {sum(cr for _, cr in rows.values())}")
    elif cmd in ("ppo", "dqn"):
        train(cmd, sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 20_000)
    elif cmd == "eval":
        evaluate(sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])


if __name__ == "__main__":
    main()
