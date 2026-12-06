"""Run the written-down check on the blind turn with the truck connected half the time
(docs/DECISIONS.md, Nov 22). Hand-written rules only.

Every rule runs with free asking; its return at a cost is then return - cost x bits / 100,
which is exact because no rule here looks at the cost.

Usage:
  python scripts/check_turn.py dev       seeds 0-399, for finding bugs only
  python scripts/check_turn.py final     2,000 episodes per rule on seeds 300,000+ (runs once)
  python scripts/check_turn.py always    reported only: 500 episodes with the truck always connected
  python scripts/check_turn.py dev_fixed the Dec 1 re-check on seeds 0-399, for finding bugs only
  python scripts/check_turn.py fixed     the Dec 1 re-check: 2,000 episodes per rule on seeds 600,000+ (runs once)
  python scripts/check_turn.py connected the Dec 2 check, every car connected: 2,000 per rule on seeds 700,000+ (runs once)
  python scripts/check_turn.py report    rebuild docs/RESULTS_turn.md from the saved runs
"""

import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from lwta.planner import RiskLineDriver  # noqa: E402
from lwta.policies import GapDriver, InformedDriver, LineDriver, ViewDriver  # noqa: E402
from lwta.turn import CONNECTED as TURN_CONNECTED, TurnEnv  # noqa: E402
from lwta.turn_policies import NEVER, RULES, SIMPLE_ASKING, TARGETS, run_rule  # noqa: E402

# Dec 1 re-check (docs/DECISIONS.md): the careful driver waits at the line (LineDriver).
FIXED = {"line_driver": True}
# Dec 2 check (docs/DECISIONS.md): fixes to what an answer means, and every car and the truck connected
CONNECTED = {**FIXED, **TURN_CONNECTED}
MODES = {"dev": (0, 400, {}), "final": (300_000, 2000, {}), "always": (310_000, 500, {"p_truck_connected": 1.0}),
         "dev_fixed": (0, 400, FIXED), "fixed": (600_000, 2000, FIXED), "connected": (700_000, 2000, CONNECTED)}
RESULTS = {"final": "docs/RESULTS_turn.md", "fixed": "docs/RESULTS_turn_fixed.md",
           "connected": "docs/RESULTS_turn_connected.md"}
OUT = "runs/turn"
WORKERS = min(8, os.cpu_count() or 4)       # half the 60% machine cap: another session runs too
LABEL = {"bold": "never ask (bold)", "never": "never ask (cautious)", "truck": "ask the truck only",
         "lane": "ask the hidden lane only", "car": "ask the car it knows only", "west": "ask west cross cars only",
         "east": "ask east cross cars only", "everyone": "ask everyone", "random": "random asking (matched rate)",
         "oracle": "free full information", "cheat": "cheating rule (knows who is useful)",
         "cheat_early": "cheating rule, 2 s earlier", "cheat_go": "who-aware rule that cannot see the truth"}
ORDER = NEVER + SIMPLE_ASKING + ("random", "oracle", "cheat", "cheat_early", "cheat_go")


def run(args):
    name, seeds, config, p = args
    config = dict(config)
    driver = LineDriver if config.pop("line_driver", False) else InformedDriver
    driver = ViewDriver if config.pop("view_driver", False) else driver
    driver = GapDriver if config.pop("gap_driver", False) else driver
    driver = RiskLineDriver if config.pop("risk_driver", False) else driver     # Dec 6, model-based
    env = TurnEnv({"cost": 0.0, **config})
    return [dict(run_rule(env, name, s, p, driver), rule=name) for s in seeds]


def run_rules(pool, names, seed0, n, config, p=0.0):
    jobs = [(name, list(range(seed0 + k, seed0 + n, WORKERS)), config, p) for name in names for k in range(WORKERS)]
    return [r for chunk in pool.map(run, jobs, chunksize=1) for r in chunk]


def collect(mode: str) -> list:
    seed0, n, config = MODES[mode]
    with mp.Pool(WORKERS) as pool:
        records = run_rules(pool, RULES, seed0, n, config)
        cheat = [r for r in records if r["rule"] == "cheat"]
        p = sum(r["requests"] for r in cheat) / sum(r["steps"] for r in cheat)
        records += run_rules(pool, ["random"], seed0, n, config, p)
    return records


# ------------------------------------------------------------------ analysis
def group(records) -> dict:
    by = {}
    for r in records:
        by.setdefault(r["rule"], []).append(r)
    for rs in by.values():
        rs.sort(key=lambda r: r["seed"])
    return by


CRASH = -5.0            # the crash reward the episodes ran with (lwta/env.py)
crash_price = CRASH     # report() can rescore at another price exactly: no rule here looks at the reward


def ret(rs, cost: float = 0.0) -> np.ndarray:
    extra = crash_price - CRASH
    return np.array([r["return"] + extra * (r["reason"] == "crash") - cost * r["bits"] / 100.0 for r in rs])


def ci(d: np.ndarray) -> tuple[float, float]:
    return float(d.mean()), float(1.96 * d.std() / np.sqrt(len(d)))


def shares(rs) -> dict:
    asks = {t: sum(r["by_target"][t] for r in rs) for t in TARGETS}
    total = sum(asks.values())
    return {t: asks[t] / total for t in TARGETS} if total else {}


def versus_simple(by: dict, rule: str, costs, density, levels) -> list:
    out = []
    for c in costs:
        best = max(NEVER + SIMPLE_ASKING + ("random",), key=lambda k: ret(by[k], c).mean())
        d = ret(by[rule], c) - ret(by[best], c)
        out.append({"cost": c, "best": best, "diff": ci(d), "by_level": {lv: ci(d[density == lv]) for lv in levels}})
    return out


def check(by: dict) -> dict:
    """The four conditions of the Nov 22 check entry."""
    density = np.array([r["density"] for r in by["oracle"]])
    levels = sorted(set(density))
    never = max(NEVER, key=lambda k: ret(by[k]).mean())
    out = {"never": never, "levels": levels}

    d = ret(by["oracle"]) - ret(by[never])
    out["gap"] = ci(d)
    out["gap_by_level"] = {lv: ci(d[density == lv]) for lv in levels}
    out["pass1"] = out["gap"][0] >= 0.30 and all(m - h > 0 for m, h in out["gap_by_level"].values())

    out["recovered"] = float((ret(by["everyone"]).mean() - ret(by[never]).mean()) / out["gap"][0])
    out["pass2"] = out["recovered"] >= 2 / 3

    breakeven = {k: (ret(by[k]).mean() - ret(by[never]).mean()) / (np.mean([r["bits"] for r in by[k]]) / 100.0)
                 for k in SIMPLE_ASKING}
    out["breakeven_rule"] = max(breakeven, key=breakeven.get)
    out["breakeven"] = float(breakeven[out["breakeven_rule"]])
    out["share"] = shares(by["cheat"])
    out["costs"], out["who"], out["honest"], out["when"] = [], [], [], None
    if out["breakeven"] <= 0:
        out["pass3"] = out["pass4"] = False
        return out
    out["costs"] = [f * out["breakeven"] for f in (0.25, 0.5, 0.75)]

    out["who"] = versus_simple(by, "cheat", out["costs"], density, levels)
    out["honest"] = versus_simple(by, "cheat_go", out["costs"], density, levels)
    pooled = sum(w["diff"][0] - w["diff"][1] > 0.05 for w in out["who"]) >= 2
    in_levels = all(sum(w["by_level"][lv][0] - w["by_level"][lv][1] > 0 for w in out["who"]) >= 2 for lv in levels)
    out["pass3"] = bool(pooled and in_levels and out["share"] and max(out["share"].values()) <= 0.70)

    c = out["costs"][1]
    out["when"] = ci(ret(by["cheat"], c) - ret(by["cheat_early"], c))
    out["pass4"] = out["when"][0] - out["when"][1] > 0
    return out


def rule_table(by: dict, costs=()) -> str:
    head = "| Rule | Return, free asking | " + "".join(f"At cost {c:.4f} | " for c in costs) + \
        "Success | Crash | Timeout | Time to arrive | Requests | Bits |"
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for k in ORDER:
        if k not in by:
            continue
        rs = by[k]
        m, h = ci(ret(rs))
        reasons = [r["reason"] for r in rs]
        ok = [r["time"] for r in rs if r["reason"] == "arrive"]
        lines.append(
            f"| {LABEL[k]} | {m:.2f} ± {h:.2f} | " + "".join(f"{ret(rs, c).mean():.2f} | " for c in costs)
            + f"{reasons.count('arrive') / len(rs):.0%} | {reasons.count('crash') / len(rs):.0%} | "
            f"{reasons.count('timeout') / len(rs):.0%} | {np.mean(ok) if ok else float('nan'):.1f} s | "
            f"{np.mean([r['requests'] for r in rs]):.2f} | {np.mean([r['bits'] for r in rs]):.0f} |")
    return "\n".join(lines)


def yn(b) -> str:
    return "**pass**" if b else "**fail**"


def report(name: str = "final", crash: float = CRASH) -> str:
    global crash_price
    crash_price = crash
    by = group(json.load(open(f"{OUT}/{name}.json")))
    c = check(by)
    n = len(by["oracle"])
    pm = "{:+.2f} ± {:.2f}".format
    pct = lambda s: ", ".join(f"{k} {v:.0%}" for k, v in s.items()) or "it never asked"  # noqa: E731
    fixed = name.endswith(("fixed", "connected"))
    title = ("Blind turn, every car and the truck connected" if name.endswith("connected")
             else "Blind turn re-check: the careful driver waits at the line" if fixed
             else "Results, blind turn with the truck connected half the time")
    written = "Dec 2" if name.endswith("connected") else "Dec 1" if fixed else "Nov 22"
    t = [f"# {title}" + (f", a crash priced at {crash:g}" if crash != CRASH else ""), "",
         f"Made by `scripts/check_turn.py`: {n:,} new episodes per rule (seeds {MODES[name][0]:,}+), hand-written rules "
         f"only, run once. The check was written in `docs/DECISIONS.md` ({written}) before "
         f"the {'run' if fixed else 'code'}. Return is the mean "
         "± 95% interval; differences are paired on the same episodes.", "",
         f"## Verdict: {'PASS' if all(c[f'pass{i}'] for i in (1, 2, 3, 4)) else 'FAIL'}", "",
         "| Condition | Result | |", "|---|---|---|",
         f"| 1. Information is worth a lot (free full information beats the best never-ask rule by ≥ 0.30) | "
         f"{pm(*c['gap'])} over {LABEL[c['never']]} | {yn(c['pass1'])} |",
         f"| 2. The driver uses answers (asking everyone for free recovers ≥ 2/3 of that) | "
         f"{c['recovered']:.0%} | {yn(c['pass2'])} |"]
    if c["costs"]:
        who = "; ".join(f"{pm(*w['diff'])} at {w['cost']:.4f}" for w in c["who"])
        t += [f"| 3. Who matters (cheating rule beats the best simple rule, interval above +0.05 at 2 of 3 costs; "
              f"no neighbor gets over 70% of its questions) | {who}. Questions: {pct(c['share'])} | {yn(c['pass3'])} |",
              f"| 4. When matters (cheating rule beats its own questions sent 2 s earlier, middle cost) | "
              f"{pm(*c['when'])} | {yn(c['pass4'])} |"]
    else:
        t += [f"| 3. Who matters | cannot be tested: no simple asking rule beats never asking | {yn(False)} |",
              f"| 4. When matters | cannot be tested, same reason | {yn(False)} |"]
    t += ["", f"Costs come from the formula: 25%, 50% and 75% of {c['breakeven']:.4f}, the cost at which the best "
          f"simple asking rule ({LABEL[c['breakeven_rule']]}) stops beating never asking.", "",
          "## Every rule", "", rule_table(by, c["costs"]), "",
          "## Condition 1 inside each traffic level", "", "| Traffic | Free full information minus best never-ask |",
          "|---|---|"]
    t += [f"| {lv} | {pm(*v)} |" for lv, v in c["gap_by_level"].items()]
    for title, rows in (("Condition 3 in detail: the cheating rule", c["who"]),
                        ("Reported only: the who-aware rule that cannot see the truth", c["honest"])):
        if rows:
            t += ["", f"## {title}", "", "| Cost | Best simple rule | Minus it | " + " | ".join(c["levels"]) + " |",
                  "|---|---|---|" + "---|" * len(c["levels"])]
            t += [f"| {w['cost']:.4f} | {LABEL[w['best']]} | {pm(*w['diff'])} | "
                  + " | ".join(pm(*w["by_level"][lv]) for lv in c["levels"]) + " |" for w in rows]
    tc = np.array([r["truck_connected"] for r in by["cheat"]])
    t += ["", "## Who the cheating rule asks", "", "| Episodes | Share | Its questions |", "|---|---|---|"]
    split = [(label, mask) for label, mask in (("truck connected", tc), ("truck not connected", ~tc)) if mask.any()]
    for label, mask in split:
        t.append(f"| {label} | {mask.mean():.0%} | {pct(shares([r for r, m in zip(by['cheat'], mask) if m]))} |")
    t += ["", "Free full information minus never asking, and what asking everyone recovers of it: "
          + "; ".join(f"{label}: {(ret(by['oracle']) - ret(by[c['never']]))[mask].mean():+.2f}, "
                      f"{(ret(by['everyone']) - ret(by[c['never']]))[mask].mean() / (ret(by['oracle']) - ret(by[c['never']]))[mask].mean():.0%}"
                      for label, mask in split) + "."]
    if name == "final" and os.path.exists(f"{OUT}/always.json"):
        other = group(json.load(open(f"{OUT}/always.json")))
        o = check(other)
        t += ["", "## Reported only: the truck always connected (500 episodes, seeds 310,000+)", "",
              f"Information gap {pm(*o['gap'])}; asking everyone recovers {o['recovered']:.0%}; cheating rule minus "
              "best simple rule " + "; ".join(f"{pm(*w['diff'])} at {w['cost']:.4f}" for w in o["who"])
              + f"; its questions: {pct(o['share'])}."]
    return "\n".join(t) + "\n"


def main():
    mode = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if mode == "report":                 # "report dev" only prints, to test this script
        name = sys.argv[2] if len(sys.argv) > 2 else "final"
        text = report(name)
        if name.endswith(("fixed", "connected")):  # also scored at the higher crash price (Dec 1 entry)
            text += "\n" + report(name, crash=-50.0)
        if name in RESULTS:
            open(RESULTS[name], "w", encoding="utf-8").write(text)
        sys.stdout.buffer.write(text.encode("utf-8"))
        return
    path = f"{OUT}/{mode}.json"
    if not mode.startswith("dev") and os.path.exists(path):
        sys.exit(f"{path} already exists: this run happens once.")
    records = collect(mode)
    json.dump(records, open(path, "w"))
    sys.stdout.buffer.write((rule_table(group(records)) + "\n").encode("utf-8"))
    if mode.startswith("dev"):
        print("\ndev seeds: for finding bugs only, not for judging the situation")


if __name__ == "__main__":
    main()
