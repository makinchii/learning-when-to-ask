"""Run the written-down check for the city-corner prototype (docs/DECISIONS.md, Nov 22).

Hand-written rules only. Every rule runs with free asking; its return at a cost is then
return - cost x bits / 100, which is exact because no rule here looks at the cost.

Usage:
  python scripts/check_corner.py dev           seeds 0-399, for finding bugs only
  python scripts/check_corner.py final         2,000 episodes per rule on seeds 200,000+ (runs once)
  python scripts/check_corner.py connected30   reported only: 500 episodes, 30% of cars connected
  python scripts/check_corner.py connected70   reported only: 500 episodes, 70% of cars connected
  python scripts/check_corner.py report        rebuild docs/RESULTS_corner.md from the saved runs
"""

import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from lwta.corner import TARGETS, CornerEnv  # noqa: E402
from lwta.corner_policies import NEVER, RULES, SIMPLE_ASKING, make, run_episode  # noqa: E402

MODES = {"dev": (0, 400, {}), "final": (200_000, 2000, {}),
         "connected30": (210_000, 500, {"p_cross_connected": 0.3}),
         "connected70": (220_000, 500, {"p_cross_connected": 0.7})}
OUT = "runs/corner"
WORKERS = min(16, os.cpu_count() or 4)
LABEL = {"bold": "never ask (bold)", "cautious": "never ask (cautious)", "oracle": "free full information",
         "cheat": "cheating rule (knows who is useful)", "cheat_early": "cheating rule, 2 s earlier",
         "random": "random asking (matched rate)"}
for _who, _text in (("west", "west street only"), ("east", "east street only"), ("opposite", "car opposite only"),
                    ("both", "both side streets"), ("everyone", "everyone")):
    LABEL[f"{_who}_stale"] = f"ask {_text}, when stale"
    LABEL[f"{_who}_timed"] = f"ask {_text}, timed for the brake point"


def run(args):
    name, seeds, config, p = args
    env = CornerEnv({"cost": 0.0, **config})
    rule = make(name, p)
    return [dict(run_episode(env, rule, s), rule=name) for s in seeds]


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


def ret(rs, cost: float = 0.0) -> np.ndarray:
    return np.array([r["return"] - cost * r["bits"] / 100.0 for r in rs])


def ci(d: np.ndarray) -> tuple[float, float]:
    return float(d.mean()), float(1.96 * d.std() / np.sqrt(len(d)))


def check(by: dict) -> dict:
    """The four conditions, exactly as written down before the run."""
    density = np.array([r["density"] for r in by["oracle"]])
    levels = sorted(set(density))
    never = max(NEVER, key=lambda k: ret(by[k]).mean())
    out = {"never": never}

    # 1. Information is worth a lot
    d = ret(by["oracle"]) - ret(by[never])
    out["gap"] = ci(d)
    out["gap_by_level"] = {lv: ci(d[density == lv]) for lv in levels}
    out["pass1"] = out["gap"][0] >= 0.30 and all(m - h > 0 for m, h in out["gap_by_level"].values())

    # 2. The driver uses answers
    everyone = max(("everyone_stale", "everyone_timed"), key=lambda k: ret(by[k]).mean())
    out["everyone"] = everyone
    out["recovered"] = float((ret(by[everyone]).mean() - ret(by[never]).mean()) / out["gap"][0])
    out["pass2"] = out["recovered"] >= 2 / 3

    # Costs: 25%, 50%, 75% of the cost at which the best simple asking rule stops beating never asking
    breakeven = {k: (ret(by[k]).mean() - ret(by[never]).mean()) / (np.mean([r["bits"] for r in by[k]]) / 100.0)
                 for k in SIMPLE_ASKING}
    out["breakeven_rule"] = max(breakeven, key=breakeven.get)
    out["breakeven"] = float(breakeven[out["breakeven_rule"]])
    asks = {t: sum(r["by_target"][t] for r in by["cheat"]) for t in TARGETS}
    total = sum(asks.values())
    out["share"] = {t: asks[t] / total for t in TARGETS} if total else {}
    settled = [r["would_settle"] for r in by["cheat"] if r["would_settle"]]
    out["would_settle"] = {t: float(np.mean([t in s for s in settled])) for t in TARGETS} if settled else {}
    out["costs"], out["who"], out["when"] = [], [], None
    if out["breakeven"] <= 0:
        out["pass3"] = out["pass4"] = False
        return out
    out["costs"] = [f * out["breakeven"] for f in (0.25, 0.5, 0.75)]

    # 3. Who matters
    simple = NEVER + SIMPLE_ASKING + ("random",)
    for c in out["costs"]:
        best = max(simple, key=lambda k: ret(by[k], c).mean())
        d = ret(by["cheat"], c) - ret(by[best], c)
        out["who"].append({"cost": c, "best": best, "diff": ci(d),
                           "by_level": {lv: ci(d[density == lv]) for lv in levels}})
    pooled = sum(w["diff"][0] - w["diff"][1] > 0.05 for w in out["who"]) >= 2
    in_levels = all(sum(w["by_level"][lv][0] - w["by_level"][lv][1] > 0 for w in out["who"]) >= 2 for lv in levels)
    out["pass3"] = bool(pooled and in_levels and total > 0 and max(out["share"].values()) <= 0.70)

    # 4. When matters
    c = out["costs"][1]
    out["when"] = ci(ret(by["cheat"], c) - ret(by["cheat_early"], c))
    out["pass4"] = out["when"][0] - out["when"][1] > 0
    return out


def rule_table(by: dict, costs=()) -> str:
    head = "| Rule | Return, free asking | " + "".join(f"At cost {c:.3f} | " for c in costs) + \
        "Success | Crash | Timeout | Time to arrive | Requests | Replies | Bits |"
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for k in NEVER + SIMPLE_ASKING + ("random", "oracle", "cheat", "cheat_early"):
        rs = by[k]
        m, h = ci(ret(rs))
        reasons = [r["reason"] for r in rs]
        ok = [r["time"] for r in rs if r["reason"] == "arrive"]
        lines.append(
            f"| {LABEL[k]} | {m:.2f} ± {h:.2f} | " + "".join(f"{ret(rs, c).mean():.2f} | " for c in costs)
            + f"{reasons.count('arrive') / len(rs):.0%} | {reasons.count('crash') / len(rs):.0%} | "
            f"{reasons.count('timeout') / len(rs):.0%} | {np.mean(ok) if ok else float('nan'):.1f} s | "
            f"{np.mean([r['requests'] for r in rs]):.2f} | {np.mean([r['replies'] for r in rs]):.2f} | "
            f"{np.mean([r['bits'] for r in rs]):.0f} |")
    return "\n".join(lines)


def yn(b) -> str:
    return "**pass**" if b else "**fail**"


def report(name: str = "final") -> str:
    by = group(json.load(open(f"{OUT}/{name}.json")))
    c = check(by)
    n = len(by["oracle"])
    pm = "{:+.2f} ± {:.2f}".format
    t = ["# Results, city-corner prototype", "",
         f"Made by `scripts/check_corner.py`: {n:,} new episodes per rule (seeds 200,000+), hand-written rules "
         "only, run once. The check and its pass marks were written in `docs/DECISIONS.md` (Nov 22) before the "
         "code. Return is the mean ± 95% interval; differences are paired on the same episodes.", "",
         f"## Verdict: {'PASS' if all(c[f'pass{i}'] for i in (1, 2, 3, 4)) else 'FAIL'}", "",
         "| Condition | Result | |", "|---|---|---|",
         f"| 1. Information is worth a lot (free full information beats the best never-ask rule by ≥ 0.30) | "
         f"{pm(*c['gap'])} over {LABEL[c['never']]} | {yn(c['pass1'])} |",
         f"| 2. The driver uses answers (asking everyone for free recovers ≥ 2/3 of that) | "
         f"{c['recovered']:.0%} | {yn(c['pass2'])} |"]
    if c["costs"]:
        who = "; ".join(f"{pm(*w['diff'])} at {w['cost']:.3f}" for w in c["who"])
        share = ", ".join(f"{k} {v:.0%}" for k, v in c["share"].items()) or "it never asked"
        t += [f"| 3. Who matters (cheating rule beats the best simple rule, interval above +0.05 at 2 of 3 costs; "
              f"no neighbor gets over 70% of its questions) | {who}. Questions: {share} | {yn(c['pass3'])} |",
              f"| 4. When matters (cheating rule beats itself asking 2 s earlier at the middle cost) | "
              f"{pm(*c['when'])} | {yn(c['pass4'])} |"]
    else:
        t += ["| 3. Who matters | cannot be tested: no simple asking rule beats never asking even when asking "
              f"is free | {yn(False)} |", f"| 4. When matters | cannot be tested, same reason | {yn(False)} |"]
    t += ["", f"Costs come from the formula: 25%, 50% and 75% of {c['breakeven']:.3f}, the cost at which the best "
          f"simple asking rule ({LABEL[c['breakeven_rule']]}) stops beating never asking.", "",
          "## Every rule", "", rule_table(by, c["costs"]), "",
          "## Condition 1 inside each traffic level", "", "| Traffic | Free full information minus best never-ask |",
          "|---|---|"]
    t += [f"| {lv} | {pm(*v)} |" for lv, v in c["gap_by_level"].items()]
    if c["who"]:
        t += ["", "## Condition 3 in detail", "", "| Cost | Best simple rule | Cheating rule minus it | "
              + " | ".join(c["gap_by_level"]) + " |", "|---|---|---|" + "---|" * len(c["gap_by_level"])]
        t += [f"| {w['cost']:.3f} | {LABEL[w['best']]} | {pm(*w['diff'])} | "
              + " | ".join(pm(*w["by_level"][lv]) for lv in c["gap_by_level"]) + " |" for w in c["who"]]
    if c["would_settle"]:
        t += ["", "When one answer was enough to let the car keep rolling, how often each neighbor alone would "
              "have done it: " + ", ".join(f"{k} {v:.0%}" for k, v in c["would_settle"].items()) + "."]

    # Reported only: reply delay and share of connected cars
    delay = np.array([r["delay"] for r in by["oracle"]])
    keys = (c["never"], c["breakeven_rule"], "cheat", "oracle")
    t += ["", "## Reported only (not part of pass or fail)", "",
          "Return with free asking, by reply delay (same run) and by share of connected cars (500 extra "
          "episodes each).", "", "| Setting | " + " | ".join(LABEL[k] for k in keys) + " |",
          "|---|" + "---|" * len(keys)]
    for label, mask in (("reply delay 0.6–0.8 s", delay <= 4), ("reply delay 1.0–1.4 s", delay >= 5)):
        t.append(f"| {label} | " + " | ".join(f"{ret(by[k])[mask].mean():.2f}" for k in keys) + " |")
    for mode, label in (("connected30", "30% of cars connected"), ("connected70", "70% of cars connected")):
        if os.path.exists(f"{OUT}/{mode}.json"):
            other = group(json.load(open(f"{OUT}/{mode}.json")))
            t.append(f"| {label} | " + " | ".join(f"{ret(other[k]).mean():.2f}" for k in keys) + " |")
    return "\n".join(t) + "\n"


def main():
    mode = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if mode == "report":                 # "report dev" only prints, to test this script
        name = sys.argv[2] if len(sys.argv) > 2 else "final"
        text = report(name)
        if name == "final":
            open("docs/RESULTS_corner.md", "w", encoding="utf-8").write(text)
        sys.stdout.buffer.write(text.encode("utf-8"))
        return
    path = f"{OUT}/{mode}.json"
    if mode != "dev" and os.path.exists(path):
        sys.exit(f"{path} already exists: this run happens once.")
    records = collect(mode)
    json.dump(records, open(path, "w"))
    by = group(records)
    print(rule_table(by))
    if mode == "dev":
        print("\ndev seeds: for finding bugs only, not for judging the situation")


if __name__ == "__main__":
    main()
