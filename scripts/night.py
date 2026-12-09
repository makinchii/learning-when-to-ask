"""Dec 4 overnight search (docs/DECISIONS.md): find a blind turn on which a request learner passes.

  python scripts/night.py run       the whole night; picks up where it stopped if run again
  python scripts/night.py report    prints the tables from what is saved so far
  NIGHT_SMOKE=1 python scripts/night.py run    a few episodes and updates on smoke seeds, own files

Stage A  hand-written rules on changed scenes (tuning seeds 15,000,000+); two scenes go on.
Stage B  three training setups, three runs each, on those scenes; scored on tuning seeds 14,000,000+.
Test     if a scene-and-setup pair meets all three bars, the best one is tested once on 740,000+.
"""

import json
import multiprocessing as mp
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import check_turn as ct  # noqa: E402
import eval_turn_ppo as ev  # noqa: E402
from lwta.turn_policies import SHORT  # noqa: E402

SMOKE = os.environ.get("NIGHT_SMOKE") == "1"
WORKERS = int(os.environ.get("NIGHT_WORKERS", 30))
PRE = "smoke_" if SMOKE else "night_"
N_A, N_B, N_TEST, ITERS = (16, 16, 16, 2) if SMOKE else (500, 1000, 1000, int(os.environ.get("NIGHT_ITERS", 300)))
SEED_A, SEED_B, SEED_TEST = (7_900_300, 7_900_400, 7_900_500) if SMOKE else (15_000_000, 14_000_000, 740_000)
RESULTS = f"runs/turn/{PRE}results.md" if SMOKE else "docs/RESULTS_turn_night.md"

HEAVY = {"densities": {"light": {"oncoming_rate": 0.15, "cross_rate": 0.04, "weight": 1 / 3},
                       "medium": {"oncoming_rate": 0.30, "cross_rate": 0.08, "weight": 1 / 3},
                       "heavy": {"oncoming_rate": 0.45, "cross_rate": 0.12, "weight": 1 / 3}}}
SINGLE = {"A0": {},
          "A1": HEAVY,                                                                      # 1.5x hidden-lane traffic
          "A2": {"rewards": {"arrive": 1.0, "crash": -5.0, "timeout": -1.0, "step": -0.03}},  # waiting costs 3x
          "A3": {"p_switch": 0.0},                                                          # nobody changes their mind
          "A4": {"truck_depart": [40.0, 40.0], "p_second_occluder": 1.0},                   # always blind
          "A5": {"p_yield": 0.6}}                                                           # twice the polite cars
CHANGE = {"A0": "none", "A1": "1.5x hidden-lane traffic", "A2": "waiting costs 3x", "A3": "nobody changes their mind",
          "A4": "always blind", "A5": "twice the polite cars"}
SIMPLE = ct.NEVER + ct.SIMPLE_ASKING + SHORT
SCREEN = SIMPLE + ("oracle", "cheat", "cheat_go")
LABEL = {**ct.LABEL, "truck_lane": "truck and first car in line, kept fresh",
         "truck_then_lane": "truck, then the first car in line"}
SETUPS = {"T1": {"workers": 2, "steps": 1536, "fade": "0"},      # higher prices, bonus 0.01
          "T2": {"workers": int(os.environ.get("PPO_T2_WORKERS", 5)), "steps": int(os.environ.get("PPO_T2_STEPS", 2458)), "fade": "0"},
          "T3": {"workers": 2, "steps": 1536, "fade": "1"}}      # T1 with the bonus fading to zero
PRIZE, HONEST = 0.8, 0.5        # stage A: prize at least this; the honest rule keeps this share of the cheating rule's gain


def path(name):
    return f"{ct.OUT}/{PRE}{name}.json"


def saved(name, make):
    if os.path.exists(path(name)):
        return json.load(open(path(name)))
    out = make()
    json.dump(out, open(path(name), "w"))
    return out


def stamp(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rules(pool, names, seed0, n, scene, p=0.0, k=WORKERS):
    cfg = {**ct.CONNECTED, **scene}
    jobs = [(name, list(range(seed0 + i, seed0 + n, k)), cfg, p) for name in names for i in range(k)]
    return [r for chunk in pool.map(ct.run, jobs, chunksize=1) for r in chunk]


# ------------------------------------------------------------------ stage A
def facts(rows) -> dict:
    by = ct.group(rows)
    never = max(ct.NEVER, key=lambda k: ct.ret(by[k]).mean())
    gain = lambda k, c=0.0: float(ct.ret(by[k], c).mean() - ct.ret(by[never], c).mean())  # noqa: E731
    be = lambda k: gain(k) / (np.mean([r["bits"] for r in by[k]]) / 100.0)  # noqa: E731
    be_all, be_cheat = float(be("everyone")), float(be("cheat"))
    unit = be_all if be_all > 0.002 else be_cheat / 20      # the price where asking everyone stops paying
    out = {"never": never, "prize": ct.ci(ct.ret(by["oracle"]) - ct.ret(by[never])), "be_all": be_all,
           "be_cheat": be_cheat, "unit": unit, "everyone": gain("everyone"),
           "crash": {k: float(np.mean([r["reason"] == "crash" for r in by[k]])) for k in (never, "everyone", "oracle")},
           "share": ct.shares(by["cheat"]), "q": float(np.mean([r["requests"] for r in by["cheat"]]))}
    if unit <= 0:
        return {**out, "ok": False}
    mid = 4 * unit
    best = max(SIMPLE, key=lambda k: ct.ret(by[k], mid).mean())
    out.update(mid=mid, cheat=gain("cheat", mid), honest=gain("cheat_go", mid), best=best,
               short=max(gain(k, mid) for k in SHORT), who=ct.ci(ct.ret(by["cheat"], mid) - ct.ret(by[best], mid)))
    out["ok"] = bool(out["prize"][0] >= PRIZE and be_all > 0.002 and out["cheat"] > 0
                     and out["honest"] >= HONEST * out["cheat"])
    return out


def stage_a(pool) -> dict:
    scenes = dict(SINGLE)
    f = {}

    def screen(name):
        f[name] = facts(saved(f"A_{name}", lambda: rules(pool, SCREEN, SEED_A, N_A, scenes[name])))
        stamp("stage A", name, "prize %+.2f" % f[name]["prize"][0], "goes on" if f[name]["ok"] else "")

    for name in SINGLE:
        screen(name)
    top = sorted((k for k in SINGLE if k != "A0"), key=lambda k: -f[k]["prize"][0])
    combos = {"A6": top[:2], "A7": top[:3]}
    for name, parts in combos.items():
        scenes[name] = {k: v for part in parts for k, v in SINGLE[part].items()}
        screen(name)
    usable = [k for k in scenes if f[k]["unit"] > 0]
    order = sorted(usable, key=lambda k: (not f[k]["ok"], -f[k]["prize"][0]))
    chosen = order[:1 if SMOKE else 2]
    return {"scenes": scenes, "combos": combos, "facts": f, "chosen": chosen,
            "levels": {k: [0.0] + [m * f[k]["unit"] for m in (1, 2, 4, 8, 16)] for k in chosen}}


# ------------------------------------------------------------------ stage B
def run_name(scene, setup, seed):
    return f"{PRE}{scene}_{setup}_s{seed}"


def trained(name) -> bool:
    log = f"runs/ppo/{name}_log.json"
    return os.path.exists(log) and len(json.load(open(log))) >= ITERS


def train(plan, setups):
    procs = []
    for scene in plan["chosen"]:
        for setup in setups:
            for seed in range(3):
                name = run_name(scene, setup, seed)
                if trained(name):
                    continue
                s = SETUPS[setup]
                env = {**os.environ, "PPO_RELATIVE": "1", "PPO_WORKERS": str(s["workers"]), "PPO_STEPS": str(s["steps"]),
                       "PPO_ENT": "0.01", "PPO_ENT_FADE": s["fade"], "PPO_SCENE": json.dumps(plan["scenes"][scene]),
                       "PPO_LEVELS": ",".join(repr(x) for x in plan["levels"][scene])}
                procs.append((name, subprocess.Popen(
                    [sys.executable, "scripts/train_ppo.py", name, str(ITERS), str(seed), "connected"], env=env,
                    stdout=open(f"runs/ppo/{name}.out", "w"), stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))))
    stamp("training", [n for n, _ in procs])
    for name, p in procs:
        if p.wait():
            stamp("TRAINING FAILED", name, "see runs/ppo/%s.out" % name)


def learner_rows(pool, runs, prices, seed0, n, scene, k=WORKERS):
    jobs = [(run, p, list(range(seed0 + i, seed0 + n, k)), scene) for run in runs for p in prices for i in range(k)]
    return [r for c in pool.map(ev.learner, jobs, chunksize=1) for r in c]


def score(pool, plan, scene, setup, seed0, n, tag) -> dict:
    """One scene-and-setup pair on ``n`` episodes: the learner's three runs, the rules, random at its rate."""
    cfg, prices = plan["scenes"][scene], plan["levels"][scene][2:5]         # 2x, 4x, 8x the unit price
    runs = [r for r in (run_name(scene, setup, s) for s in range(3)) if os.path.exists(f"runs/ppo/{r}.pt")]
    base = saved(f"{tag}_{scene}_rules", lambda: rules(pool, SIMPLE + ("oracle", "cheat"), seed0, n, cfg))

    def pair():
        mine = learner_rows(pool, runs, [0.0] + prices, seed0, n, cfg)
        rnd = []
        for p in prices:
            at = [r for r in mine if r["price"] == p]
            rate = sum(r["requests"] for r in at) / sum(r["steps"] for r in at)
            rnd += [dict(r, rule=f"random_{p}", rate=rate) for r in rules(pool, ["random"], seed0, n, cfg, rate)]
        return {"learner": mine, "random": rnd}

    data = saved(f"{tag}_{scene}_{setup}", pair)
    return verdict(data["learner"], base + data["random"], prices, runs)


def verdict(mine_rows, rule_rows, prices, runs) -> dict:
    by = ct.group(rule_rows)
    seeds = [r["seed"] for r in by["never"]]
    mine = {(r["rule"], r["price"], r["seed"]): r for r in mine_rows}
    learn = lambda p: np.mean([[mine[(run, p, s)]["return"] for s in seeds] for run in runs], axis=0)  # noqa: E731
    every = [mine[(run, p, s)] for run in runs for p in prices for s in seeds]
    # bar 1 (restated Dec 4): crashes per crossing attempted, an episode that timed out is no attempt
    went = lambda rows: [r["reason"] == "crash" for r in rows if r["reason"] != "timeout"]  # noqa: E731
    cl, cn = went(every), went(by["never"])
    out = {"runs": runs, "crash_l": float(np.mean(cl)), "crash_n": float(np.mean(cn)), "prices": []}
    out["crash_se"] = float(np.sqrt(np.var(cl) / len(cl) + np.var(cn) / len(cn)))
    for p in prices:
        L = learn(p)
        never = max(ct.NEVER, key=lambda k: ct.ret(by[k], p).mean())
        rnd = f"random_{p}"
        best = max(SIMPLE + (rnd,), key=lambda k: ct.ret(by[k], p).mean())
        d = {k: ct.ci(L - ct.ret(by[v], p)) for k, v in (("never", never), ("random", rnd), ("best", best))}
        out["prices"].append({
            "price": p, "learner": float(L.mean()), **d, "best_rule": LABEL.get(best, "random at its rate"),
            "ok2": d["never"][0] - d["never"][1] > 0 and d["random"][0] - d["random"][1] > 0,
            "ok3": d["best"][0] - d["best"][1] > 0,
            "q": float(np.mean([mine[(run, p, s)]["requests"] for run in runs for s in seeds]))})
        if "cheat" in by:
            out["prices"][-1]["cheat"] = float(ct.ret(by["cheat"], p).mean() - ct.ret(by[best], p).mean())
    asks = {t: sum(r["by_target"][t] for r in every) for t in ct.TARGETS}
    total = sum(asks.values()) or 1
    out["share"] = {t: v / total for t, v in asks.items()}
    out["bars"] = [out["crash_l"] - out["crash_n"] - 1.96 * out["crash_se"] <= 0, sum(x["ok2"] for x in out["prices"]) >= 2,
                   sum(x["ok3"] for x in out["prices"]) >= 2]
    out["passed"] = bool(len(runs) == 3 and all(out["bars"]))
    out["margin"] = float(np.mean([x["best"][0] for x in out["prices"]]))
    return json.loads(json.dumps(out, default=bool))


# ------------------------------------------------------------------ tables
pm = "{:+.2f} ± {:.2f}".format
pct = lambda s: ", ".join(f"{k} {v:.0%}" for k, v in s.items() if v >= 0.05) or "none"  # noqa: E731


def table_a(plan) -> list:
    t = ["| Scene | Change | Knowing everything minus never asking | Asking everyone, free | Price where asking everyone "
         "stops paying | ...where the cheating rule stops | Gain at the middle price: cheating / honest who-aware / best "
         "two-line | Cheating rule minus best simple rule | Cheating rule's questions | Crashes never / everyone | |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, f in plan["facts"].items():
        change = " + ".join(plan["combos"][k]) if k in plan["combos"] else CHANGE[k]
        mid = (f"{f['cheat']:+.2f} / {f['honest']:+.2f} / {f['short']:+.2f} at {f['mid']:.3f} | "
               f"{pm(*f['who'])} vs {LABEL[f['best']]}") if "mid" in f else "no price to test | "
        note = "chosen" + ("" if f["ok"] else " (as a fill: did not qualify)") if k in plan["chosen"] else \
            "qualified" if f["ok"] else ""
        t.append(f"| {k} | {change} | {pm(*f['prize'])} | {f['everyone']:+.2f} | {f['be_all']:.4f} | {f['be_cheat']:.3f} | "
                 f"{mid} | {f['q']:.1f} an episode: {pct(f['share'])} | {f['crash'][f['never']]:.1%} / "
                 f"{f['crash']['everyone']:.1%} | {note} |")
    return t


def table_b(scores) -> list:
    yn = lambda b: "pass" if b else "FAIL"  # noqa: E731
    t = ["| Scene | Setup | Bar 1 crashes per crossing (learner / never) | Bar 2 | Bar 3 | Price | Minus never asking | Minus random "
         "at its rate | Minus best simple rule | Cheating rule minus it | Questions | Whom it asks |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, v in scores.items():
        scene, setup = key.split("/")
        for i, x in enumerate(v["prices"]):
            head = (f"| {scene} | {setup} | {yn(v['bars'][0])} ({v['crash_l']:.1%} / {v['crash_n']:.1%}) | "
                    f"{yn(v['bars'][1])} | {yn(v['bars'][2])} |") if i == 0 else "| | | | | |"
            t.append(f"{head} {x['price']:.4f} | {pm(*x['never'])} | {pm(*x['random'])} | {pm(*x['best'])} vs "
                     f"{x['best_rule']} | {format(x['cheat'], '+.2f') if 'cheat' in x else ''} | {x['q']:.1f} | {pct(v['share']) if i == 0 else ''} |")
    return t


def report():
    out = []
    if os.path.exists(path("plan")):
        plan = json.load(open(path("plan")))
        out += ["## Stage A: scenes, hand-written rules", "", *table_a(plan), ""]
    if os.path.exists(path("scores")):
        out += ["## Stage B: learners on tuning seeds", "", *table_b(json.load(open(path("scores")))), ""]
    if os.path.exists(path("test")):
        t = json.load(open(path("test")))
        out += [f"## Real test of {t['pair']} on seeds {SEED_TEST:,}+: {'PASS' if t['passed'] else 'FAIL'}", "",
                *table_b({t["pair"]: t}), ""]
    return "\n".join(out)


# ------------------------------------------------------------------ the night
def main():
    os.makedirs("runs/ppo", exist_ok=True)
    with mp.Pool(WORKERS) as pool:
        plan = saved("plan", lambda: stage_a(pool))
    stamp("stage A done; chosen", plan["chosen"], plan["levels"])
    train(plan, ("T1", "T3"))           # 12 runs, 2 rollout workers each
    train(plan, ("T2",))                # 6 runs, 5 rollout workers each
    with mp.Pool(WORKERS) as pool:
        scores = {}
        for scene in plan["chosen"]:
            for setup in SETUPS:
                scores[f"{scene}/{setup}"] = score(pool, plan, scene, setup, SEED_B, N_B, "B")
                stamp("scored", scene, setup, scores[f"{scene}/{setup}"]["bars"])
                json.dump(scores, open(path("scores"), "w"))
        passing = [k for k, v in scores.items() if v["passed"]]
        if SMOKE:                       # the test's code runs on smoke seeds whatever the scores say
            passing = list(scores)[:1]
        if passing and not os.path.exists(path("test")):
            pair = max(passing, key=lambda k: scores[k]["margin"])
            stamp("real test of", pair)
            scene, setup = pair.split("/")
            json.dump({"pair": pair, **score(pool, plan, scene, setup, SEED_TEST, N_TEST, "T")}, open(path("test"), "w"))
    text = report()
    open(RESULTS, "w", encoding="utf-8").write("# Dec 4 overnight search on the blind turn\n\n" + text + "\n")
    stamp("done ->", RESULTS)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        main()
    else:
        sys.stdout.buffer.write(report().encode("utf-8"))
