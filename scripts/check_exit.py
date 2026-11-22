"""Run the written-down check on the backed-up exit lane (docs/DECISIONS.md, Nov 22).

Hand-written rules only. Every rule runs with free asking; its return at a cost is then
return - cost x bits / 100, which is exact because no rule here looks at the cost.

Usage:
  python scripts/check_exit.py dev       seeds 0-399, for finding bugs only
  python scripts/check_exit.py final     first run, flat -1 for a missed exit (seeds 400,000+, already run;
                                         its code is commit d987f7c and it cannot be rerun from here)
  python scripts/check_exit.py detour    2,000 episodes per rule on seeds 410,000+ with the real detour and
                                         crash price (runs once)
  python scripts/check_exit.py report detour   rebuild docs/RESULTS_exit_detour.md from the saved run
"""

import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from lwta.exit import SLOTS, ExitEnv  # noqa: E402
from lwta.exit_policies import NEVER, RULES, SIMPLE_ASKING, run_rule  # noqa: E402

MODES = {"dev": (0, 400), "final": (400_000, 2000), "detour": (410_000, 2000), "intent": (420_000, 2000)}
OUT = "runs/exit"
WORKERS = min(16, os.cpu_count() or 4)
LABEL = {"tester": "never ask: test each gap in turn", "hint_tester": "never ask: test the roomiest gap first",
         "bold": "never ask: force the first gap", "waiter": "never ask: wait at the split",
         "beside": "ask the car beside me", "next": "ask the next car in turn",
         "next_timed": "ask the next car in turn, timed", "roomiest": "ask the roomiest gap first",
         "roomiest_timed": "ask the roomiest gap first, timed", "everyone": "ask everyone in range",
         "everyone_timed": "ask everyone in range, timed", "random": "random asking (matched rate)",
         "oracle": "everything known for free", "cheat": "cheating rule (knows who is useful)",
         "cheat_early": "cheating rule, 2 s earlier", "hint": "who-aware rule that sees only the hint"}
ORDER = NEVER + SIMPLE_ASKING + ("random", "oracle", "cheat", "cheat_early", "hint")
BANDS = (("slow crawl, 0.5-1.0 m/s", 0.5, 1.0), ("middle, 1.0-1.5 m/s", 1.0, 1.5), ("faster, 1.5-2.0 m/s", 1.5, 2.01))


def run(args):
    name, seeds, p = args
    env = ExitEnv({"cost": 0.0})
    return [dict(run_rule(env, name, s, p), rule=name) for s in seeds]


def run_rules(pool, names, seed0, n, p=0.0):
    jobs = [(name, list(range(seed0 + k, seed0 + n, WORKERS)), p) for name in names for k in range(WORKERS)]
    return [r for chunk in pool.map(run, jobs, chunksize=1) for r in chunk]


def collect(mode: str) -> list:
    seed0, n = MODES[mode]
    with mp.Pool(WORKERS) as pool:
        records = run_rules(pool, RULES, seed0, n)
        cheat = [r for r in records if r["rule"] == "cheat"]
        p = sum(r["requests"] for r in cheat) / sum(r["steps"] for r in cheat)
        records += run_rules(pool, ["random"], seed0, n, p)
    return records


# ------------------------------------------------------------------ analysis
def group(records) -> dict:
    by = {}
    for r in records:
        by.setdefault(r["rule"], []).append(r)
    for rs in by.values():
        rs.sort(key=lambda r: r["seed"])
    return by


def ret(rs, cost: float = 0.0) -> np.ndarray:
    return np.array([r["return"] - cost * r["bits"] / 100.0 for r in rs])


def ci(d: np.ndarray) -> tuple[float, float]:
    return float(d.mean()), float(1.96 * d.std() / np.sqrt(len(d)))


def shares(rs) -> dict:
    asks = np.sum([r["by_slot"] for r in rs], axis=0)
    names = ["beside"] + [f"{k} ahead" for k in range(1, SLOTS)]
    return {names[k]: asks[k] / asks.sum() for k in range(SLOTS) if asks[k]} if asks.sum() else {}


def versus_simple(by: dict, rule: str, costs, masks: dict) -> list:
    out = []
    for c in costs:
        best = max(NEVER + SIMPLE_ASKING + ("random",), key=lambda k: ret(by[k], c).mean())
        d = ret(by[rule], c) - ret(by[best], c)
        out.append({"cost": c, "best": best, "diff": ci(d), "by_level": {lv: ci(d[m]) for lv, m in masks.items()}})
    return out


def check(by: dict) -> dict:
    """The four conditions of the Nov 22 check entry; crawl-speed bands stand in for traffic levels."""
    crawl = np.array([r["crawl"] for r in by["oracle"]])
    masks = {label: (crawl >= lo) & (crawl < hi) for label, lo, hi in BANDS}
    never = max(NEVER, key=lambda k: ret(by[k]).mean())
    out = {"never": never, "levels": list(masks)}

    d = ret(by["oracle"]) - ret(by[never])
    out["gap"] = ci(d)
    out["gap_by_level"] = {lv: ci(d[m]) for lv, m in masks.items()}
    out["pass1"] = out["gap"][0] >= 0.30 and all(m - h > 0 for m, h in out["gap_by_level"].values())

    everyone = max(("everyone", "everyone_timed"), key=lambda k: ret(by[k]).mean())
    out["everyone"] = everyone
    out["recovered"] = float((ret(by[everyone]).mean() - ret(by[never]).mean()) / out["gap"][0])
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

    out["who"] = versus_simple(by, "cheat", out["costs"], masks)
    out["honest"] = versus_simple(by, "hint", out["costs"], masks)
    pooled = sum(w["diff"][0] - w["diff"][1] > 0.05 for w in out["who"]) >= 2
    in_levels = all(sum(w["by_level"][lv][0] - w["by_level"][lv][1] > 0 for w in out["who"]) >= 2 for lv in masks)
    out["pass3"] = bool(pooled and in_levels and out["share"] and max(out["share"].values()) <= 0.70)

    c = out["costs"][1]
    out["when"] = ci(ret(by["cheat"], c) - ret(by["cheat_early"], c))
    out["pass4"] = out["when"][0] - out["when"][1] > 0
    return out


def rule_table(by: dict, costs=()) -> str:
    head = "| Rule | Return, free asking | " + "".join(f"At cost {c:.4f} | " for c in costs) + \
        "Got in | Crash | Missed or timed out | Time to get in | Questions | Answers | Bits |"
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
            f"{(reasons.count('missed') + reasons.count('timeout')) / len(rs):.0%} | "
            f"{np.mean(ok) if ok else float('nan'):.1f} s | {np.mean([r['requests'] for r in rs]):.2f} | "
            f"{np.mean([r['replies'] for r in rs]):.2f} | {np.mean([r['bits'] for r in rs]):.0f} |")
    return "\n".join(lines)


def yn(b) -> str:
    return "**pass**" if b else "**fail**"


def report(name: str = "final") -> str:
    by = group(json.load(open(f"{OUT}/{name}.json")))
    c = check(by)
    n = len(by["oracle"])
    pm = "{:+.2f} ± {:.2f}".format
    pct = lambda s: ", ".join(f"{k} {v:.0%}" for k, v in s.items()) or "it never asked"  # noqa: E731
    t = ["# Results, backed-up exit lane" + {"detour": ", with the real detour",
                                                  "intent": ", real detour, a yes only informs"}.get(name, ""), "",
         f"Made by `scripts/check_exit.py`: {n:,} new episodes per rule (seeds {MODES[name][0]:,}+), hand-written rules only, "
         "run once. The situation, its numbers and the check were written in `docs/DECISIONS.md` (Nov 22) before "
         "the code. Return is the mean ± 95% interval; differences are paired on the same episodes.", "",
         f"## Verdict: {'PASS' if all(c[f'pass{i}'] for i in (1, 2, 3, 4)) else 'FAIL'}", "",
         "| Condition | Result | |", "|---|---|---|",
         f"| 1. Information is worth a lot (everything known for free beats the best never-ask rule by ≥ 0.30) | "
         f"{pm(*c['gap'])} over \"{LABEL[c['never']]}\" | {yn(c['pass1'])} |",
         f"| 2. The driver uses answers (asking everyone for free recovers ≥ 2/3 of that) | "
         f"{c['recovered']:.0%} | {yn(c['pass2'])} |"]
    if c["costs"]:
        who = "; ".join(f"{pm(*w['diff'])} at {w['cost']:.4f}" for w in c["who"])
        t += [f"| 3. Who matters (cheating rule beats the best simple rule, interval above +0.05 at 2 of 3 costs; "
              f"no position gets over 70% of its questions) | {who}. Questions: {pct(c['share'])} | {yn(c['pass3'])} |",
              f"| 4. When matters (cheating rule beats its own questions sent 2 s earlier, middle cost) | "
              f"{pm(*c['when'])} | {yn(c['pass4'])} |"]
    else:
        t += [f"| 3. Who matters | cannot be tested: no simple asking rule beats never asking | {yn(False)} |",
              f"| 4. When matters | cannot be tested, same reason | {yn(False)} |"]
    t += ["", f"Costs come from the formula: 25%, 50% and 75% of {c['breakeven']:.4f}, the cost at which the best "
          f"simple asking rule ({LABEL[c['breakeven_rule']]}) stops beating never asking.", "",
          "## Every rule", "", rule_table(by, c["costs"]), "",
          "## Condition 1 inside each crawl-speed band", "",
          "| Queue speed | Everything known for free minus best never-ask |", "|---|---|"]
    t += [f"| {lv} | {pm(*v)} |" for lv, v in c["gap_by_level"].items()]
    for title, rows in (("Condition 3 in detail: the cheating rule", c["who"]),
                        ("Reported only: the who-aware rule that sees only the hint", c["honest"])):
        if rows:
            t += ["", f"## {title}", "", "| Cost | Best simple rule | Minus it | " + " | ".join(c["levels"]) + " |",
                  "|---|---|---|" + "---|" * len(c["levels"])]
            t += [f"| {w['cost']:.4f} | {LABEL[w['best']]} | {pm(*w['diff'])} | "
                  + " | ".join(pm(*w["by_level"][lv]) for lv in c["levels"]) + " |" for w in rows]
    return "\n".join(t) + "\n"


def main():
    mode = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if mode == "report":                 # "report dev" only prints, to test this script
        name = sys.argv[2] if len(sys.argv) > 2 else "final"
        text = report(name)
        if name in ("detour", "intent"):
            open(f"docs/RESULTS_exit_{name}.md", "w", encoding="utf-8").write(text)
        sys.stdout.buffer.write(text.encode("utf-8"))
        return
    path = f"{OUT}/{mode}.json"
    if mode != "dev" and os.path.exists(path):
        sys.exit(f"{path} already exists: this run happens once.")
    records = collect(mode)
    json.dump(records, open(path, "w"))
    sys.stdout.buffer.write((rule_table(group(records)) + "\n").encode("utf-8"))
    if mode == "dev":
        print("\ndev seeds: for finding bugs only, not for judging the situation")


if __name__ == "__main__":
    main()
