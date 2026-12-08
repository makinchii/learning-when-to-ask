"""Test of the request learner on the connected blind turn (docs/DECISIONS.md, Dec 2). The test runs once.

  python scripts/eval_turn_ppo.py smoke [risk]                            the learner's loop with no
         questions must score exactly like never asking (seeds 7,900,000+); "risk": on scene A7 with
         the risk-line driver, also at a price above zero
  python scripts/eval_turn_ppo.py test conn_s0,conn_s1,conn_s2 720000 1000
  python scripts/eval_turn_ppo.py report 720000 1000 [out.md]             writes docs/RESULTS_turn_learner.md
"""

import json
import multiprocessing as mp
import os
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import check_turn as ct  # noqa: E402
from lwta.planner import Planner, PlannerAgent, RiskLineDriver  # noqa: E402
from lwta.policies import GapDriver, LineDriver  # noqa: E402
from lwta.ppo import GRIDS, load_request_fn  # noqa: E402
from lwta.turn import CONNECTED, TurnEnv  # noqa: E402

PRICES = (0.0, 0.0057, 0.0115, 0.0172)       # free (reported only) and the check's three formula prices
WORKERS = int(os.environ.get("EVAL_WORKERS", 16))
RULES = ct.NEVER + ct.SIMPLE_ASKING + ("oracle", "cheat", "cheat_go")


def learner(args):
    """Episodes of one learner run at one price (``run`` None: the same loop, never asking).

    An optional fourth item holds a scene's config changes (scripts/night.py)."""
    run, price, seeds, *scene = args
    torch.set_num_threads(1)
    fn = load_request_fn(f"runs/ppo/{run}.pt") if run else (lambda feat, env: 0)
    levels = fn.levels if run else GRIDS["connected"]       # the prices the run was trained on
    config = {**CONNECTED, **(scene[0] if scene else {}), "cost_levels": list(levels), "cost": price}
    gap, risk = config.pop("gap_driver", False), config.pop("risk_driver", False)       # Dec 4 long road; Dec 6
    driver = RiskLineDriver if risk else GapDriver if gap else LineDriver
    env = TurnEnv(config)
    planner, rows = Planner(RiskLineDriver.WM) if risk else Planner(), []
    for s in seeds:
        torch.manual_seed(s)
        agent = PlannerAgent(planner, "policy", request_fn=fn, driver=driver())
        env.reset(seed=s)
        agent.reset(env)
        ret, done, steps = 0.0, False, 0
        while not done:
            _, r, term, trunc, info = env.step(agent.act(env))
            ret, steps, done = ret + r, steps + 1, term or trunc
        rows.append({"rule": run or "loop_never", "price": price, "seed": s, "return": ret, "reason": info["reason"],
                     "steps": steps, "requests": info["requests"], "bits": info["bits"],
                     "by_target": info["by_target"], "density": info["density"], "waiting": sorted(env.waiting)})
    return rows


def chunks(seed0, n, k=8):
    return [list(range(seed0 + i, seed0 + n, k)) for i in range(k)]


def test(runs, seed0, n):
    path = f"{ct.OUT}/learner_test_{seed0}_{n}.json"
    if os.path.exists(path):
        sys.exit(f"{path} already exists: this test runs once.")
    with mp.Pool(WORKERS) as pool:
        rows = [r for c in pool.map(learner, [(run, p, s) for run in runs for p in PRICES for s in chunks(seed0, n)],
                                    chunksize=1) for r in c]
        rules = ct.run_rules(pool, RULES, seed0, n, ct.CONNECTED)
        for p in PRICES[1:]:                       # random asking at the learner's own rate at each price
            mine = [r for r in rows if r["price"] == p]
            rate = sum(r["requests"] for r in mine) / sum(r["steps"] for r in mine)
            rules += [dict(r, rule=f"random_{p}", rate=rate) for r in ct.run_rules(pool, ["random"], seed0, n, ct.CONNECTED, rate)]
    json.dump({"learner": rows, "rules": rules}, open(path, "w"))
    print(len(rows), "learner episodes,", len(rules), "rule episodes ->", path)


def report(seed0, n, out="docs/RESULTS_turn_learner.md"):
    data = json.load(open(f"{ct.OUT}/learner_test_{seed0}_{n}.json"))
    by = ct.group(data["rules"])
    seeds = [r["seed"] for r in by["never"]]
    runs = sorted({r["rule"] for r in data["learner"]})
    mine = {(r["rule"], r["price"], r["seed"]): r for r in data["learner"]}

    def learn(p):                        # per-episode score, mean over the runs (cost already in the return)
        return np.mean([[mine[(run, p, s)]["return"] for s in seeds] for run in runs], axis=0)

    pm = "{:+.3f} ± {:.3f}".format
    yn = lambda b: "**pass**" if b else "**fail**"  # noqa: E731
    crash_l = np.mean([mine[(run, p, s)]["reason"] == "crash" for run in runs for p in PRICES[1:] for s in seeds])
    crash_n = np.mean([r["reason"] == "crash" for r in by["never"]])
    rows, w2, w3 = [], 0, 0
    for p in PRICES[1:]:
        L = learn(p)
        never = max(ct.NEVER, key=lambda k: ct.ret(by[k], p).mean())
        rnd = f"random_{p}"
        pool = ct.NEVER + ct.SIMPLE_ASKING + (rnd,)
        best = max(pool, key=lambda k: ct.ret(by[k], p).mean())
        d_never, d_rnd, d_best = (ct.ci(L - ct.ret(by[k], p)) for k in (never, rnd, best))
        ok2 = d_never[0] - d_never[1] > 0 and d_rnd[0] - d_rnd[1] > 0
        ok3 = d_best[0] - d_best[1] > 0
        w2, w3 = w2 + ok2, w3 + ok3
        q = np.mean([mine[(run, p, s)]["requests"] for run in runs for s in seeds])
        rows.append(f"| {p:.4f} | {L.mean():+.3f} | {pm(*d_never)} vs {ct.LABEL[never]} | {pm(*d_rnd)} "
                    f"(rate {by[rnd][0]['rate']:.3f}) | {pm(*d_best)} vs {ct.LABEL.get(best, 'random at its rate')} | "
                    f"{ct.ret(by['cheat'], p).mean() - ct.ret(by[best], p).mean():+.3f} | {q:.2f} |")
    passed = (crash_l <= crash_n, w2 >= 2, w3 >= 2)
    asks = {t: sum(mine[(run, p, s)]["by_target"][t] for run in runs for p in PRICES[1:] for s in seeds) for t in ct.TARGETS}
    total = sum(asks.values()) or 1
    L0 = learn(0.0)
    t = ["# Request learner on the connected blind turn", "",
         f"Made by `scripts/eval_turn_ppo.py`: {len(seeds):,} new episodes (seeds {seed0:,}+), crash −5, runs "
         f"{', '.join(runs)} (score = mean over the runs), run once. Pass/fail written in `docs/DECISIONS.md` (Dec 2) "
         "before training. Differences are paired on the same episodes, mean ± 95% interval.", "",
         f"## Verdict: {'PASS' if all(passed) else 'FAIL'}", "",
         "| Bar | Result | |", "|---|---|---|",
         f"| 1. Crashes no more than the careful driver that never asks | learner {crash_l:.1%}, never asking {crash_n:.1%} | {yn(passed[0])} |",
         f"| 2. Beats never asking and random asking at its own rate, 2 of 3 prices | {w2} of 3 | {yn(passed[1])} |",
         f"| 3. Beats the best simple rule, 2 of 3 prices | {w3} of 3 | {yn(passed[2])} |", "",
         "| Price | Learner return | Minus never asking | Minus random at its rate | Minus best simple rule | "
         "Cheating rule minus best simple (reported) | Questions |", "|---|---|---|---|---|---|---|", *rows, "",
         f"Free asking (reported): learner {L0.mean():+.3f}, minus asking everyone {pm(*ct.ci(L0 - ct.ret(by['everyone'])))}, "
         f"free full information {ct.ret(by['oracle']).mean():+.3f}.", "",
         "Whom it asks (three prices, all runs): " + ", ".join(f"{k} {v / total:.0%}" for k, v in asks.items()) + "."]
    text = "\n".join(t) + "\n"
    open(out, "w", encoding="utf-8").write(text)
    sys.stdout.buffer.write(text.encode("utf-8"))


def smoke(risk=False):
    seeds = list(range(7_900_000, 7_900_016))
    scene = [{**json.load(open(f"{ct.OUT}/night_plan.json"))["scenes"]["A7"], "risk_driver": True}] if risk else []
    b = ct.run(("never", seeds, {**ct.CONNECTED, **(scene[0] if risk else {})}, 0.0))
    for price in (0.0, 0.1298) if risk else (0.0,):     # the risk-line driver must not drive by the price
        a = learner((None, price, seeds, *scene))
        same = sum((x["return"], x["reason"]) == (y["return"], y["reason"]) for x, y in zip(a, b))
        print(f"price {price}: learner loop with no questions = never asking on {same} of {len(seeds)} seeds")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "smoke":
        smoke(sys.argv[2:] == ["risk"])
    elif mode == "test":
        test(sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4]))
    else:
        report(int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:5])
