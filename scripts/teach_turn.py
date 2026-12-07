"""Teaching the request policy when to ask, from the peeking rule (docs/DECISIONS.md, Dec 6, newest entry).

  python scripts/teach_turn.py verify                       the loop below replays saved episodes exactly (run first)
  python scripts/teach_turn.py when [episodes] [workers]    step 1: the trained policies' questions against the peeking rule's
  python scripts/teach_turn.py record [episodes] [workers]  step 2: the peeking rule's choice at every waiting step
  python scripts/teach_turn.py gate                         step 3: can those choices be learned from the policy's input?
  python scripts/teach_turn.py clone [workers]              the fitted copy run as a policy on the tuning episodes (a reading)
  python scripts/teach_turn.py train [workers a run]        step 4: three runs from the copy, the rule's pull fading out
  python scripts/teach_turn.py tune [workers]               step 5: those runs on the tuning episodes, four bars
  python scripts/teach_turn.py test [episodes] [workers]    the real test, once, on unused seeds 48,000,000+
  python scripts/teach_turn.py report                       prints what is saved
  TEACH_SMOKE=1 ...                                         a few episodes on smoke seeds, own files, bugs only

Road: blind turn A7 with the risk-line driver (scripts/risk_learner.py). "Waiting step": the driver has not gone
and would not go now, which is when the request policy decides. Seeds: step 1 on the room check's tuning episodes
(7,906,000+), the teacher's records on 4,000,000+ (training side, not used before).
"""

import json
import multiprocessing as mp
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import check_turn as ct  # noqa: E402
import night as nt  # noqa: E402
import risk_learner as rl  # noqa: E402
import room_turn as rt  # noqa: E402
from lwta.planner import Planner, PlannerAgent, RiskLineDriver  # noqa: E402
from lwta.ppo import RequestNet, load_request_fn  # noqa: E402
from lwta.turn import TurnEnv  # noqa: E402
from lwta.turn_policies import TARGETS, Asker, car_unknown  # noqa: E402

SMOKE = os.environ.get("TEACH_SMOKE") == "1"
OUT = "runs/turn_teach" + ("_smoke" if SMOKE else "")
SCENE = {k: v for k, v in rl.PLAN["scenes"][rl.SCENE].items() if k not in ("risk_driver", "gap_driver")}
LEVELS = rl.PLAN["levels"][rl.SCENE]
PRICES = LEVELS[2:5]                                    # 2, 4 and 8 units, as tested on Dec 6
RUNS = [nt.run_name(rl.SCENE, rl.SETUP, s) for s in range(3)]
SEED_WHEN, SEED_REC = (7_901_500, 7_901_600) if SMOKE else (7_906_000, 4_000_000)
SEED_TEST = 7_901_700 if SMOKE else 48_000_000
CLONE = "teach_A7R_clone" + ("_smoke" if SMOKE else "")
TAUGHT = [("smoke_" if SMOKE else "") + f"teach_A7R_s{s}" for s in range(3)]
ITERS = 2 if SMOKE else 150            # the Dec 6 runs were level by update 100 to 150 of 300
pm = "{:+.3f} ± {:.3f}".format


def make_env(price=None):
    """The learner's road. ``price`` None: drawn from the six training prices in reset, as in training."""
    cfg = {**ct.CONNECTED, **SCENE, "cost_levels": list(LEVELS)}
    return TurnEnv(cfg if price is None else {**cfg, "cost": price})


def choices(asker, env, drive):
    """Every question the peeking rule would accept at this step, and the one it sends (``Asker.request``,
    "cheat", with the same random numbers in the same order: ``verify`` checks the episodes come out equal)."""
    d = asker.driver
    if d.committed or d.safe_with(env, env.messages) or env.pending:
        return [], 0
    go, right = asker.would_go(env, drive, 0)
    if go or not right():
        return [], 0                    # it will go anyway, or going then would be wrong
    order = [1 + int(i) for i in asker.rng.permutation(len(TARGETS))]
    ok = [i for i in order if not (TARGETS[i - 1] == "car" and car_unknown(env))]
    ok = [i for i in ok if (lambda go, right: go and right())(*asker.would_go(env, drive, i))]
    return sorted(ok), ok[0] if ok else 0


def episode(env, planner, seed, request):
    """One episode with the risk-line driver, stepped as ``PlannerAgent.act`` steps it.

    ``request(feat, env, ok, pick) -> question`` chooses at each waiting step; ``ok`` and ``pick`` are the peeking
    rule's accepted questions and its own choice there. Returns the result and one row per waiting step."""
    asker = Asker("cheat", when="cheat", driver=RiskLineDriver)
    env.reset(seed=seed)
    asker.reset(env, seed)
    d, agent = asker.driver, PlannerAgent(planner, "policy", driver=asker.driver)
    planner.reset()
    rows, ret, done, asked = [], 0.0, False, []
    while not done:
        planner.observe(env.last_obs, plan=False)
        drive, a = d.act(env)[0], 0
        if not (d.committed or d.safe_with(env, env.messages)):
            feat = agent.features(env)
            ok, pick = choices(asker, env, drive)
            a = int(request(feat, env, ok, pick))
            rows.append((env.steps, feat, ok, a, bool(env.pending)))
            if a:
                asked.append((env.steps, a))
        planner.record((drive, a))
        _, r, term, trunc, info = env.step((drive, a))
        ret, done = ret + r, term or trunc
    return {"seed": seed, "return": ret, "reason": info["reason"], "steps": env.steps, "requests": info["requests"],
            "bits": info["bits"], "asked": asked}, rows


def pack(eps):
    """Episodes -> (results, arrays): one array row per waiting step."""
    res = [dict(r, waiting=len(rows)) for r, rows in eps]
    flat = [(r["seed"], r.get("price", -1.0), r.get("run", -1), *row) for r, rows in eps for row in rows]
    ok = np.zeros((len(flat), 6), bool)
    for i, f in enumerate(flat):
        ok[i, f[5] or [0]] = True       # column 0: the rule asks nobody here
    return res, {"seed": np.array([f[0] for f in flat]), "price": np.array([f[1] for f in flat]),
                 "run": np.array([f[2] for f in flat]), "step": np.array([f[3] for f in flat]),
                 "x": np.stack([f[4] for f in flat]).astype(np.float32), "ok": ok,
                 "a": np.array([f[6] for f in flat]), "pending": np.array([f[7] for f in flat])}


def save(name, eps):
    os.makedirs(OUT, exist_ok=True)
    res, arr = pack(eps)
    json.dump(res, open(f"{OUT}/{name}.json", "w"))
    np.savez_compressed(f"{OUT}/{name}.npz", **arr)
    print(f"{len(res)} episodes, {len(arr['a'])} waiting steps -> {OUT}/{name}.json, .npz", flush=True)


# ------------------------------------------------------------------ jobs
def teacher_job(args):
    seeds, price = args
    torch.set_num_threads(1)
    env, planner = make_env(price), Planner(RiskLineDriver.WM)
    return [episode(env, planner, s, lambda feat, env, ok, pick: pick) for s in seeds]


def when_job(args):
    k, price, seeds = args
    torch.set_num_threads(1)
    fn, env, planner, out = load_request_fn(f"runs/ppo/{RUNS[k]}.pt"), make_env(price), Planner(RiskLineDriver.WM), []
    for s in seeds:
        torch.manual_seed(s)            # as scripts/eval_turn_ppo.py does, so the saved episodes come back
        res, rows = episode(env, planner, s, lambda feat, env, ok, pick: fn(feat, env))
        out.append((dict(res, run=k, price=price), rows))
    return out


def spread(seed0, n, k):
    return [list(range(seed0 + i, seed0 + n, k)) for i in range(k)]


def verify():
    """Could fail: the teacher loop at price 0 must give the room check's saved peeking-rule episodes, and the
    learner loop the Dec 6 tuning score's saved episodes (same seeds, same returns, same questions)."""
    seeds = list(range(7_906_000, 7_906_012))
    saved = {r["seed"]: r for r in json.load(open(rl.ROOM)) if r["rule"] == "cheat"}
    with mp.Pool(12) as pool:
        mine = [e for c in pool.map(teacher_job, [([s], 0.0) for s in seeds]) for e in c]
        mine2 = [e for c in pool.map(when_job, [(0, PRICES[0], [s]) for s in seeds]) for e in c]
    bad = [s for (r, _), s in zip(mine, seeds) if abs(r["return"] - saved[s]["return"]) > 1e-9
           or [list(x) for x in r["asked"]] != [list(x) for x in saved[s]["asked"]]]
    print(f"teacher loop against {rl.ROOM}: {len(seeds) - len(bad)} of {len(seeds)} episodes equal", bad)
    tuned = {(r["rule"], r["price"], r["seed"]): r for r in json.load(open(nt.path(f"B_{rl.SCENE}_{rl.SETUP}")))["learner"]}
    bad2 = [s for (r, _), s in zip(mine2, seeds) if abs(r["return"] - tuned[(RUNS[0], PRICES[0], s)]["return"]) > 1e-9]
    print(f"learner loop against the Dec 6 tuning score: {len(seeds) - len(bad2)} of {len(seeds)} episodes equal", bad2)
    return not bad and not bad2


def when(n, k):
    jobs = [(r, p, s) for r in range(3) for p in PRICES[:2] for s in spread(SEED_WHEN, n, max(1, k // 6) * 2)]
    with mp.Pool(k) as pool:
        save("when", [e for chunk in pool.map(when_job, jobs, chunksize=1) for e in chunk])


def record(n, k):
    with mp.Pool(k) as pool:
        save("teacher", [e for chunk in pool.map(teacher_job, [(s, None) for s in spread(SEED_REC, n, 4 * k)],
                                                 chunksize=1) for e in chunk])


# ------------------------------------------------------------------ step 3
def nll(logits, ok):
    """Minus the log of the chance put on any question the rule accepts (or on silence where it accepts none)."""
    return -torch.logsumexp(logits.log_softmax(-1).masked_fill(~ok, -1e9), -1)


def fit(make, x, ok, xv, okv, epochs=60, lr=1e-3):
    torch.manual_seed(0)
    model = make()
    opt, best, state = torch.optim.Adam(model.parameters(), lr=lr), 1e9, None
    for _ in range(epochs):
        for idx in torch.randperm(len(x)).split(512):
            opt.zero_grad()
            nll(model(x[idx]), ok[idx]).mean().backward()
            opt.step()
        with torch.no_grad():
            v = float(nll(model(xv), okv).mean())
        if v < best:
            best, state = v, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(state)
    return model


class Rates(torch.nn.Module):
    """Knows how often the rule asks each car, not when."""
    def __init__(self):
        super().__init__()
        self.b = torch.nn.Parameter(torch.zeros(6))

    def forward(self, x):
        return self.b.expand(len(x), 6)


class Copy(RequestNet):
    def forward(self, x):
        return super().forward(x)[0]


def gate():
    d = np.load(f"{OUT}/teacher.npz")
    seeds = np.unique(d["seed"])
    cut = [seeds[int(len(seeds) * f)] for f in (0.7, 0.8)]          # fit / pick the epoch / held out, by episode
    part = [d["seed"] < cut[0], (d["seed"] >= cut[0]) & (d["seed"] < cut[1]), d["seed"] >= cut[1]]
    x, ok = torch.from_numpy(d["x"]), torch.from_numpy(d["ok"])
    net = fit(lambda: Copy(tuple(LEVELS)), x[part[0]], ok[part[0]], x[part[1]], ok[part[1]])
    base = fit(Rates, x[part[0]], ok[part[0]], x[part[1]], ok[part[1]], epochs=30, lr=0.05)   # six numbers: a large step, so it settles
    h = part[2]
    with torch.no_grad():
        logits = net(x[h])
        ln, lb, ask = nll(logits, ok[h]).numpy(), nll(base(x[h]), ok[h]).numpy(), 1 - logits.softmax(-1)[:, 0].numpy()
    truth, ep = ~d["ok"][h][:, 0], d["seed"][h]
    per = np.array([(lb[ep == s] - ln[ep == s]).sum() for s in np.unique(ep)])      # per held-out episode
    diff = [float(per.mean()), float(1.96 * per.std() / np.sqrt(len(per)))]
    top = np.argsort(-ask)[:int(truth.sum())]                   # as many steps flagged as the rule asks at
    rank = np.argsort(np.argsort(ask))
    auc = (rank[truth].mean() - (truth.sum() - 1) / 2) / (~truth).sum()
    out = {"episodes": [int(len(np.unique(d["seed"][p]))) for p in part], "steps": [int(p.sum()) for p in part],
           "ask_steps_held_out": int(truth.sum()), "base_rate": float(truth.mean()),
           "loss_copy": float(ln.mean()), "loss_rates": float(lb.mean()), "per_episode_gain": diff,
           "passed": diff[0] - diff[1] > 0, "precision_at_rule_rate": float(truth[top].mean()), "auc": float(auc),
           "ask_chance_at_ask_steps": float(ask[truth].mean()), "ask_chance_elsewhere": float(ask[~truth].mean()),
           "not_pending": {"base_rate": float(truth[~d["pending"][h]].mean())}}
    json.dump(out, open(f"{OUT}/gate.json", "w"), indent=1)
    os.makedirs("runs/ppo", exist_ok=True)
    torch.save(RequestNet.state_dict(net), f"runs/ppo/{CLONE}.pt")
    print(json.dumps(out, indent=1))


def clone(k):
    """The fitted copy run as a policy on the tuning episodes at 2, 4 and 8 units, against the same seeds' never asking."""
    n = 16 if SMOKE else 1000
    with mp.Pool(k) as pool:
        rows = nt.learner_rows(pool, [CLONE], PRICES, SEED_WHEN, n, rl.PLAN["scenes"][rl.SCENE], k)
        never = [r for c in pool.map(rt.run, [("never", s, rt.config(), 0.0) for s in spread(SEED_WHEN, n, k)]) for r in c] \
            if SMOKE else [r for r in json.load(open(rl.ROOM)) if r["rule"] == "never"]
    json.dump({"clone": rows, "never": never}, open(f"{OUT}/clone.json", "w"))


# ------------------------------------------------------------------ steps 4 and 5
def train(per_run):
    """Three runs of the Dec 6 setup (same steps an update, same bonus), started from the copy, with the rule's
    pull fading to zero two thirds of the way through."""
    env = {**os.environ, "PPO_RELATIVE": "1", "PPO_WORKERS": str(per_run),
           "PPO_STEPS": str(600 if SMOKE else round(5 * 2458 / per_run)), "PPO_ENT": "0.01", "PPO_ENT_FADE": "0",
           "PPO_SCENE": json.dumps(rl.PLAN["scenes"][rl.SCENE]), "PPO_LEVELS": ",".join(repr(x) for x in LEVELS),
           "PPO_INIT": f"runs/ppo/{CLONE}.pt", "PPO_TEACH": f"{OUT}/teacher.npz", "PPO_TEACH_UNTIL": str(round(ITERS * 2 / 3))}
    procs = [subprocess.Popen([sys.executable, "scripts/train_ppo.py", n, str(ITERS), str(s), "connected"], env=env,
                              stdout=open(f"runs/ppo/{n}.out", "w"), stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) for s, n in enumerate(TAUGHT)]
    failed = [n for n, p in zip(TAUGHT, procs) if p.wait()]
    nt.stamp("trained", TAUGHT, "FAILED: %s" % failed if failed else "")
    return not failed


def tune(k):
    """The Dec 6 three bars on the room check's tuning episodes, and a fourth: beats the Dec 6 runs (no teacher)."""
    n, cfg = (16 if SMOKE else 1000), rt.config()
    with mp.Pool(k) as pool:
        rows = lambda names, p=0.0: [r for c in pool.map(rt.run, [(name, s, cfg, p) for name in names  # noqa: E731
                                                                  for s in spread(SEED_WHEN, n, k)], chunksize=1) for r in c]
        mine = nt.learner_rows(pool, TAUGHT, [0.0] + PRICES, SEED_WHEN, n, rl.PLAN["scenes"][rl.SCENE], k)
        base = rows(nt.SIMPLE + ("cheat",)) if SMOKE else [r for r in json.load(open(rl.ROOM)) if r["rule"] != "random"]
        for p in PRICES:
            at = [r for r in mine if r["price"] == p]
            rate = sum(r["requests"] for r in at) / sum(r["steps"] for r in at)
            base += [dict(r, rule=f"random_{p}", rate=rate) for r in rows(["random"], rate)]
    out = nt.verdict(mine, base, PRICES, TAUGHT)
    if not SMOKE:           # bar 4: against the Dec 6 runs on the same episodes, each side the mean of its three runs
        old = json.load(open(nt.path(f"B_{rl.SCENE}_{rl.SETUP}")))["learner"]
        def mean(rs, p):
            d = {}
            for r in rs:
                if r["price"] == p:
                    d.setdefault(r["seed"], []).append(r["return"])
            return np.array([np.mean(d[s]) for s in sorted(d)])
        out["old"] = [ct.ci(mean(mine, p) - mean(old, p)) for p in PRICES]
        out["bars"].append(sum(d[0] - d[1] > 0 for d in out["old"]) >= 2)
        out["passed"] = bool(all(out["bars"]))
    json.dump({"verdict": out, "learner": mine}, open(f"{OUT}/tune.json", "w"))


def test(n, k):
    """The real test, once: ``n`` unused episodes, every rule run fresh, the taught runs and the Dec 6 runs on the
    same episodes, the tuning score's four bars. The peeking rule (slow, no bar hangs on it) runs on the first 1,000."""
    path = f"{OUT}/test.json"
    if os.path.exists(path) and not SMOKE:
        sys.exit(f"{path} already exists: this test runs once.")
    cfg, m = rt.config(), min(n, 1000)
    with mp.Pool(k) as pool:
        def rows(names, count, p=0.0):
            jobs = [(name, s, cfg, p) for name in names for s in spread(SEED_TEST, count, 4 * k)]
            return [r for c in pool.map(rt.run, jobs, chunksize=1) for r in c]
        mine = nt.learner_rows(pool, TAUGHT + RUNS, PRICES, SEED_TEST, n, rl.PLAN["scenes"][rl.SCENE], k)
        base = rows(nt.SIMPLE, n)
        for p in PRICES:
            at = [r for r in mine if r["price"] == p and r["rule"] in TAUGHT]
            rate = sum(r["requests"] for r in at) / sum(r["steps"] for r in at)
            base += [dict(r, rule=f"random_{p}", rate=rate) for r in rows(["random"], n, rate)]
        peek = rows(["cheat"], m)
    out = nt.verdict(mine, base + peek, PRICES, TAUGHT)
    by, first = ct.group(base), set(range(SEED_TEST, SEED_TEST + m))
    for x in out["prices"]:             # the peeking rule's lead, on the episodes it ran on
        p = x["price"]
        best = max(nt.SIMPLE + (f"random_{p}",), key=lambda key: ct.ret(by[key], p).mean())
        x["cheat"] = float(ct.ret(peek, p).mean() - ct.ret([r for r in by[best] if r["seed"] in first], p).mean())
    out["old"] = [ct.ci(by_seed(mine, TAUGHT, p) - by_seed(mine, RUNS, p)) for p in PRICES]      # bar 4, as in tune
    out["bars"].append(sum(d[0] - d[1] > 0 for d in out["old"]) >= 2)
    out["passed"], out["n"] = bool(all(out["bars"])), n
    json.dump({"verdict": out, "learner": mine, "rules": base + peek}, open(path, "w"))


def by_seed(rows, runs, p):
    """Each episode's score at price ``p``, the mean over ``runs``."""
    d = {}
    for r in rows:
        if r["price"] == p and r["rule"] in runs:
            d.setdefault(r["seed"], []).append(r["return"])
    return np.array([np.mean(d[s]) for s in sorted(d)])


def table(title, v):
    print(f"\n## {title}: {'PASS' if v['passed'] else 'NOT passed'} (bars {v['bars']}); crashes per crossing "
          f"{v['crash_l']:.1%} against never asking's {v['crash_n']:.1%}")
    print("| Price | Over never asking | Over random at its rate | Over the best simple rule | Peeking rule over it "
          "| Questions | Over the Dec 6 runs |\n|---|---|---|---|---|---|---|")
    for i, x in enumerate(v["prices"]):
        old = pm(*v["old"][i]) if "old" in v else ""
        print(f"| {x['price'] / rl.UNIT:.0f}× | {pm(*x['never'])} | {pm(*x['random'])} | {pm(*x['best'])} ({x['best_rule']}) "
              f"| {x['cheat']:+.2f} | {x['q']:.1f} | {old} |")
    print("Whom it asks: " + ", ".join(f"{k} {s:.0%}" for k, s in v["share"].items()))


def report():
    if os.path.exists(f"{OUT}/when.npz"):
        d, res = np.load(f"{OUT}/when.npz"), json.load(open(f"{OUT}/when.json"))
        print("## Step 1: when the Dec 6 policies ask, against the peeking rule on the same steps")
        print("| Price | Episodes | Questions an episode | Waiting steps the rule would ask at | Policy's questions on such a step "
              "| ...and to a car the rule accepts | Such steps the policy asks at | Episodes with such a step | ...where the policy "
              "put an accepted question on one |")
        print("|---|---|---|---|---|---|---|---|---|")
        for p in PRICES[:2]:
            m = d["price"] == p
            a, ok = d["a"][m], d["ok"][m]
            good, asked = ~ok[:, 0], a > 0
            right = ok[np.arange(len(a)), a] & asked
            eps = [r for r in res if r["price"] == p]
            key = d["seed"][m] * 10 + d["run"][m]
            has, hit = np.unique(key[good]), np.unique(key[right])
            print(f"| {p / rl.UNIT:.0f}× | {len(eps)} | {np.mean([r['requests'] for r in eps]):.1f} | {good.mean():.1%} "
                  f"| {good[asked].mean():.1%} | {right.sum() / asked.sum():.1%} | {asked[good].mean():.1%} "
                  f"| {len(has) / len(eps):.0%} | {len(hit) / max(1, len(has)):.0%} |")
        np_ = ~d["pending"]
        print(f"Leaving out steps with a reply on its way: the rule would ask at {(~d['ok'][np_][:, 0]).mean():.1%} of "
              f"waiting steps, and {(~d['ok'][np_ & (d['a'] > 0)][:, 0]).mean():.1%} of the policy's questions are on one.")
    if os.path.exists(f"{OUT}/teacher.json"):
        res = json.load(open(f"{OUT}/teacher.json"))
        why = [r["reason"] for r in res]
        print(f"\n## Step 2: the peeking rule recorded, seeds {SEED_REC:,}+\n{len(res)} episodes, "
              f"{np.mean([r['requests'] for r in res]):.2f} questions an episode, {np.mean([r['waiting'] for r in res]):.0f} "
              f"waiting steps an episode, across {why.count('arrive') / len(res):.1%}, crashes {why.count('crash') / len(res):.1%}")
    if os.path.exists(f"{OUT}/gate.json"):
        g = json.load(open(f"{OUT}/gate.json"))
        print(f"\n## Step 3, the gate: {'PASS' if g['passed'] else 'FAIL'}\nHeld out: {g['episodes'][2]} episodes, "
              f"{g['steps'][2]} waiting steps, the rule asks at {g['ask_steps_held_out']} ({g['base_rate']:.1%}). "
              f"Loss a step: copy {g['loss_copy']:.4f}, how-often predictor {g['loss_rates']:.4f}; gain an episode "
              f"{pm(*g['per_episode_gain'])}.\nReadings: of the steps the copy ranks highest (as many as the rule asks at), "
              f"{g['precision_at_rule_rate']:.0%} are steps the rule asks at; ranking score {g['auc']:.3f} (0.5 is chance); "
              f"its chance of asking is {g['ask_chance_at_ask_steps']:.1%} at those steps and "
              f"{g['ask_chance_elsewhere']:.1%} elsewhere.")
    if os.path.exists(f"{OUT}/clone.json"):
        c = json.load(open(f"{OUT}/clone.json"))
        never = {r["seed"]: r for r in c["never"]}
        tuned = json.load(open(nt.path(f"B_{rl.SCENE}_verdict")))["prices"] if not SMOKE else None
        print("\n## The copy run as a policy, tuning seeds (a reading, no bar)\n| Price | Over never asking | Questions | "
              "Dec 6 learner over never asking | its questions |\n|---|---|---|---|---|")
        for i, p in enumerate(PRICES):
            rows = [r for r in c["clone"] if r["price"] == p]
            diff = np.array([r["return"] - never[r["seed"]]["return"] for r in rows])
            old = f"{pm(*tuned[i]['never'])} | {tuned[i]['q']:.1f}" if tuned else " | "
            print(f"| {p / rl.UNIT:.0f}× | {pm(diff.mean(), 1.96 * diff.std() / np.sqrt(len(diff)))} "
                  f"| {np.mean([r['requests'] for r in rows]):.1f} | {old} |")


    if os.path.exists(f"{OUT}/tune.json"):
        v = json.load(open(f"{OUT}/tune.json"))["verdict"]
        print(f"\n## Step 5: the taught runs on tuning seeds {SEED_WHEN:,}+: {'PASS' if v['passed'] else 'NOT passed'} "
              f"(bars {v['bars']}); crashes per crossing {v['crash_l']:.1%} against never asking's {v['crash_n']:.1%}")
        print("| Price | Over never asking | Over random at its rate | Over the best simple rule | Peeking rule over it "
              "| Questions | Over the Dec 6 runs |\n|---|---|---|---|---|---|---|")
        for i, x in enumerate(v["prices"]):
            old = pm(*v["old"][i]) if "old" in v else ""
            print(f"| {x['price'] / rl.UNIT:.0f}× | {pm(*x['never'])} | {pm(*x['random'])} | {pm(*x['best'])} ({x['best_rule']}) "
                  f"| {x['cheat']:+.2f} | {x['q']:.1f} | {old} |")
        print("Whom it asks: " + ", ".join(f"{k} {s:.0%}" for k, s in v["share"].items()))


    if os.path.exists(f"{OUT}/test.json"):
        v = json.load(open(f"{OUT}/test.json"))["verdict"]
        table(f"The real test, {v['n']:,} episodes, seeds {SEED_TEST:,}+", v)


if __name__ == "__main__":
    cmd = sys.argv[1]
    sys.stdout.reconfigure(encoding="utf-8")
    num = lambda i, default: int(sys.argv[i]) if len(sys.argv) > i else default  # noqa: E731
    if cmd == "verify":
        sys.exit(0 if verify() else 1)
    elif cmd == "when":
        when(num(2, 12 if SMOKE else 150), num(3, 16))
    elif cmd == "record":
        record(num(2, 24 if SMOKE else 2000), num(3, 16))
    elif cmd == "gate":
        gate()
    elif cmd == "train":
        sys.exit(0 if train(num(2, 5)) else 1)
    elif cmd == "tune":
        tune(num(2, 16))
    elif cmd == "test":
        test(num(2, 16 if SMOKE else 4000), num(3, 16))
    elif cmd == "clone":
        clone(num(2, 16))
    report() if cmd != "verify" else None
