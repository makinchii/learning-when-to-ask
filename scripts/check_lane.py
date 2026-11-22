"""Run the written-down check on the right-turn lane, second version (docs/DECISIONS.md, Nov 22).

Hand-written rules only. Every rule runs with free asking; its return at a cost is then
return - cost x bits / 100, which is exact because no rule here looks at the cost.

Usage:
  python scripts/check_lane.py dev       seeds 0-399, for finding bugs only
  python scripts/check_lane.py final     2,000 episodes per rule on seeds 430,000+ (runs once)
  python scripts/check_lane.py report [dev]   rebuild docs/RESULTS_lane.md from the saved run
"""

import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from lwta.lane import SLOTS, LaneEnv  # noqa: E402
from lwta.lane_policies import NEVER, RULES, SIMPLE_ASKING, run_rule  # noqa: E402

MODES = {"dev": (0, 400), "final": (430_000, 2000)}
OUT = "runs/lane"
WORKERS = min(16, os.cpu_count() or 4)
LABEL = {"back": "never ask: join the back early", "window_turn": "never ask: window, test each gap in turn",
         "window_hint": "never ask: window, roomiest gap first",
         "choose_hint": "never ask: join the back if the queue reaches the window", "force": "never ask: force a gap",
         "next": "ask the next car in turn", "roomiest": "ask the roomiest gap first", "everyone": "ask everyone in range",
         "random": "random asking (matched rate)", "oracle": "everything known for free",
         "cheat": "cheating rule (knows who is useful)", "cheat_early": "cheating rule, 2 s earlier"}
ORDER = NEVER + SIMPLE_ASKING + ("random", "oracle", "cheat", "cheat_early")
BANDS = (("short queue, under 25 cars", 0, 25), ("middle, 25-41 cars", 25, 42), ("long, 42 or more", 42, 999))


def run(args):
    name, seeds, p = args
    env = LaneEnv({"cost": 0.0})
    return [dict(run_rule(env, name, s, p), rule=name) for s in seeds]


def collect(mode: str) -> list:
    seed0, n = MODES[mode]
    jobs = lambda names, p: [(k, list(range(seed0 + w, seed0 + n, WORKERS)), p) for k in names for w in range(WORKERS)]  # noqa: E731
    with mp.Pool(WORKERS) as pool:
        records = [r for chunk in pool.map(run, jobs(RULES, 0.0), chunksize=1) for r in chunk]
        cheat = [r for r in records if r["rule"] == "cheat"]
        p = sum(r["requests"] for r in cheat) / sum(r["steps"] for r in cheat)
        records += [r for chunk in pool.map(run, jobs(["random"], p), chunksize=1) for r in chunk]
    return records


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
    """The four conditions of the Nov 22 check entry; queue-length bands stand in for traffic levels."""
    cars = np.array([r["cars"] for r in by["oracle"]])
    masks = {label: (cars >= lo) & (cars < hi) for label, lo, hi in BANDS}
    never = max(NEVER, key=lambda k: ret(by[k]).mean())
    out = {"never": never, "levels": list(masks)}
    d = ret(by["oracle"]) - ret(by[never])
    out["gap"], out["gap_by_level"] = ci(d), {lv: ci(d[m]) for lv, m in masks.items()}
    out["pass1"] = out["gap"][0] >= 0.30 and all(m - h > 0 for m, h in out["gap_by_level"].values())
    out["recovered"] = float((ret(by["everyone"]).mean() - ret(by[never]).mean()) / out["gap"][0])
    out["pass2"] = out["recovered"] >= 2 / 3
    be = {k: (ret(by[k]).mean() - ret(by[never]).mean()) / (np.mean([r["bits"] for r in by[k]]) / 100.0) for k in SIMPLE_ASKING}
    out["breakeven_rule"] = max(be, key=be.get)
    out["breakeven"] = float(be[out["breakeven_rule"]])
    asks = np.sum([r["by_slot"] for r in by["cheat"]], axis=0)
    names = ["beside"] + [f"{k} ahead" for k in range(1, SLOTS)]
    out["share"] = {names[k]: asks[k] / asks.sum() for k in range(SLOTS) if asks[k]} if asks.sum() else {}
    out["costs"], out["who"], out["when"], out["pass3"], out["pass4"] = [], [], None, False, False
    if out["breakeven"] <= 0:
        return out
    out["costs"] = [f * out["breakeven"] for f in (0.25, 0.5, 0.75)]
    for c in out["costs"]:
        best = max(NEVER + SIMPLE_ASKING + ("random",), key=lambda k: ret(by[k], c).mean())
        d = ret(by["cheat"], c) - ret(by[best], c)
        out["who"].append({"cost": c, "best": best, "diff": ci(d), "by_level": {lv: ci(d[m]) for lv, m in masks.items()}})
    pooled = sum(w["diff"][0] - w["diff"][1] > 0.05 for w in out["who"]) >= 2
    in_levels = all(sum(w["by_level"][lv][0] - w["by_level"][lv][1] > 0 for w in out["who"]) >= 2 for lv in masks)
    out["pass3"] = bool(pooled and in_levels and out["share"] and max(out["share"].values()) <= 0.70)
    c = out["costs"][1]
    out["when"] = ci(ret(by["cheat"], c) - ret(by["cheat_early"], c))
    out["pass4"] = out["when"][0] - out["when"][1] > 0
    return out


def report(name: str = "final") -> str:
    by = group(json.load(open(f"{OUT}/{name}.json")))
    c = check(by)
    n = len(by["oracle"])
    pm = "{:+.2f} ± {:.2f}".format
    yn = lambda b: "**pass**" if b else "**fail**"  # noqa: E731
    t = ["# Results, right-turn lane, second version", "",
         f"Made by `scripts/check_lane.py`: {n:,} new episodes per rule (seeds {MODES[name][0]:,}+), hand-written rules "
         "only, run once. Return is the mean ± 95% interval; differences are paired on the same episodes.", "",
         f"## Verdict: {'PASS' if all(c[f'pass{i}'] for i in (1, 2, 3, 4)) else 'FAIL'}", "",
         "| Condition | Result | |", "|---|---|---|",
         f"| 1. Information is worth a lot (everything known for free beats the best never-ask rule by ≥ 0.30) | "
         f"{pm(*c['gap'])} over \"{LABEL[c['never']]}\" | {yn(c['pass1'])} |",
         f"| 2. Asking everyone for free recovers ≥ 2/3 of that | {c['recovered']:.0%} | {yn(c['pass2'])} |"]
    if c["costs"]:
        t += [f"| 3. Who matters (cheating rule beats the best simple rule, interval above +0.05 at 2 of 3 costs; no "
              f"position over 70% of its questions) | " + "; ".join(f"{pm(*w['diff'])} at {w['cost']:.4f}" for w in c["who"])
              + ". Questions: " + ", ".join(f"{k} {v:.0%}" for k, v in c["share"].items()) + f" | {yn(c['pass3'])} |",
              f"| 4. When matters (cheating rule beats its own questions sent 2 s earlier, middle cost) | "
              f"{pm(*c['when'])} | {yn(c['pass4'])} |"]
    else:
        t += [f"| 3. Who matters | cannot be tested: no simple asking rule beats never asking | {yn(False)} |",
              f"| 4. When matters | cannot be tested, same reason | {yn(False)} |"]
    t += ["", f"Costs: 25%, 50% and 75% of {c['breakeven']:.4f}, where the best simple asking rule "
          f"({LABEL[c['breakeven_rule']]}) stops beating never asking.", "", "## Every rule", "",
          "| Rule | Return, free asking | Made the turn | Crash | Missed | Time to the turn | Delay caused to others | "
          "Got in early / at the window | Questions | Bits |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ORDER:
        rs = by[k]
        m, h = ci(ret(rs))
        reasons = [r["reason"] for r in rs]
        ok = [r["time"] for r in rs if r["reason"] == "arrive"]
        t.append(f"| {LABEL[k]} | {m:.2f} ± {h:.2f} | {reasons.count('arrive') / n:.0%} | {reasons.count('crash') / n:.0%} | "
                 f"{(reasons.count('missed') + reasons.count('timeout')) / n:.0%} | {np.mean(ok) if ok else float('nan'):.0f} s | "
                 f"{np.mean([r['caused'] for r in rs]):.0f} s | {np.mean([r['entered'] == 'early' for r in rs]):.0%} / "
                 f"{np.mean([r['entered'] == 'window' for r in rs]):.0%} | {np.mean([r['requests'] for r in rs]):.1f} | "
                 f"{np.mean([r['bits'] for r in rs]):.0f} |")
    t += ["", "## By queue length", "", "| Queue | Condition 1 gap | " + " | ".join(
        f"Who matters at {w['cost']:.4f}" for w in c["who"]) + " |", "|---|---|" + "---|" * len(c["who"])]
    t += [f"| {lv} | {pm(*c['gap_by_level'][lv])} | " + " | ".join(pm(*w["by_level"][lv]) for w in c["who"]) + " |"
          for lv in c["levels"]]
    return "\n".join(t) + "\n"


def main():
    mode = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if mode == "report":
        name = sys.argv[2] if len(sys.argv) > 2 else "final"
        text = report(name)
        if name == "final":
            open("docs/RESULTS_lane.md", "w", encoding="utf-8").write(text)
        sys.stdout.buffer.write(text.encode("utf-8"))
        return
    path = f"{OUT}/{mode}.json"
    if mode != "dev" and os.path.exists(path):
        sys.exit(f"{path} already exists: this run happens once.")
    json.dump(collect(mode), open(path, "w"))
    print("saved", path)


if __name__ == "__main__":
    main()
