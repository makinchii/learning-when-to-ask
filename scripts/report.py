"""Turn a sweep into tables and figures in docs/ (RESULTS.md, results.csv, fig_*.png; "_fine" names
for the second grid, which also gets the pre-registered pass/fail check).

Usage: python scripts/report.py [wide|fine]
"""

import collections
import csv
import glob
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GRID = sys.argv[1] if len(sys.argv) > 1 else "wide"
COSTS = {"wide": [0.0, 0.05, 0.1, 0.2, 0.5, 1.0], "fine": [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]}[GRID]
PRE, OUT = ("final", "") if GRID == "wide" else ("fine", "_fine")    # input file prefix, output suffix
NAMES = {"bold": "never ask (bold)", "cautious": "never ask (cautious)", "rule": "hand-written rule",
         "oracle": "free full information", "planner:none": "world-model planner, never asks",
         "driver:none": "driver, never asks", "driver:all": "driver, ask everyone",
         "driver:truck": "driver, truck only", "driver:random": "driver, random (matched rate)",
         "driver:voi": "driver, one-step world-model rule", "driver:ppo": "driver, PPO (3 seeds)"}
ORDER = list(NAMES)


def key(policy):
    if policy.startswith("driver:ppo"):
        return "driver:ppo"
    if policy.startswith("driver:random"):
        return "driver:random"
    return policy


def load():
    """records[(policy key, cost)] -> list of episodes with return at that cost."""
    out = collections.defaultdict(list)
    for r in json.load(open("runs/eval/final_fixed.json")):
        drive = r["return"]                     # recorded at cost 0, so no request cost included
        for c in COSTS:
            out[(key(r["policy"]), c)].append(dict(r, cost=c, ret=drive - c * r["bits"] / 100.0))
    for path in glob.glob(f"runs/eval/{PRE}_c*.json") + glob.glob(f"runs/eval/{PRE}_random_c*.json"):
        c = float(path.rsplit("_c", 1)[1][:-5])     # cost level from the file name ("final_c0.05.json")
        for r in json.load(open(path)):
            out[(key(r["policy"]), c)].append(dict(r, cost=c, ret=r["return"]))
    return out


def stats(rs):
    ret = np.array([r["ret"] for r in rs])
    reason = [r["reason"] for r in rs]
    ok = [r["time"] for r in rs if r["reason"] == "arrive"]
    return {"return": ret.mean(), "ci": 1.96 * ret.std() / np.sqrt(len(ret)),
            "success": reason.count("arrive") / len(rs), "crash": reason.count("crash") / len(rs),
            "timeout": reason.count("timeout") / len(rs), "time": np.mean(ok) if ok else np.nan,
            "requests": np.mean([r["requests"] for r in rs]), "bits": np.mean([r["bits"] for r in rs]),
            "n": len(rs)}


def seed_spread(rs):
    by = collections.defaultdict(list)
    for r in rs:
        by[r["policy"]].append(r["ret"])
    means = [np.mean(v) for v in by.values()]
    return np.std(means) if len(means) > 1 else 0.0


def by_seed(rs):
    out = collections.defaultdict(list)
    for r in rs:
        out[r["seed"]].append(r["ret"])
    return {s: np.mean(v) for s, v in out.items()}       # PPO: mean over its 3 training seeds


def pass_fail(rec):
    """The rule fixed in docs/DECISIONS.md before training: at each of 0.01, 0.02, 0.03, PPO passes
    if the 95% interval of the paired per-episode difference is above 0 against both truck-only
    and random at PPO's rate; it passes overall at 2 of the 3."""
    lines = ["\n### Pre-registered check: PPO minus baseline, same test episodes (mean ± 95% interval)\n",
             "| Cost | vs. truck only | vs. random at PPO's rate | Pass | vs. one-step rule | vs. never ask |",
             "|---|---|---|---|---|---|"]
    passes = 0
    for c in (0.01, 0.02, 0.03):
        ppo = by_seed(rec[("driver:ppo", c)])
        cells, ok = [], True
        for b in ("driver:truck", "driver:random", "driver:voi", "driver:none"):
            base = by_seed(rec[(b, c)])
            d = np.array([ppo[s] - base[s] for s in ppo if s in base])
            m, ci = d.mean(), 1.96 * d.std() / np.sqrt(len(d))
            cells.append(f"{m:+.2f} ± {ci:.2f}")
            if b in ("driver:truck", "driver:random"):
                ok &= m - ci > 0
        passes += ok
        lines.append(f"| {c} | {cells[0]} | {cells[1]} | {'yes' if ok else 'no'} | {cells[2]} | {cells[3]} |")
    lines.append(f"\nPPO passes at {passes} of 3 costs: **{'pass' if passes >= 2 else 'fail'}** overall.")
    return lines


def main():
    rec = load()
    title = "# Results" if GRID == "wide" else "# Results, second cost grid"
    lines = [title, "", f"Made by `scripts/report.py {GRID}`: 1,000 new episodes (seeds 100,000+) "
             "per policy and cost level. Return is the mean ± 95% interval."]
    rows = []
    for c in COSTS:
        lines += [f"\n### Cost {c}\n", "| Policy | Return | Success | Crash | Timeout | Time to arrive | Requests | Bits |",
                  "|---|---|---|---|---|---|---|---|"]
        for p in ORDER:
            if (p, c) not in rec:
                continue
            s = stats(rec[(p, c)])
            spread = f", seed sd {seed_spread(rec[(p, c)]):.2f}" if p == "driver:ppo" else ""
            lines.append(f"| {NAMES[p]} | {s['return']:.2f} ± {s['ci']:.2f}{spread} | {s['success']:.0%} | "
                         f"{s['crash']:.0%} | {s['timeout']:.0%} | {s['time']:.1f} s | {s['requests']:.1f} | "
                         f"{s['bits']:.0f} |")
            rows.append({"policy": NAMES[p], "cost": c, **{k: round(float(v), 4) for k, v in s.items()}})
    with open(f"docs/results{OUT}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # who is asked, and when relative to committing ("commit" = start of the final unbroken run of
    # "go"; the first sweep was re-run at costs 0 and 0.05 for this). Control: the share within 2 s
    # if each episode's requests were spread evenly over its wait before committing.
    lines += ["\n### Who is asked (share of requests) and when (seconds before committing)\n",
              "| Policy | Cost | truck | lane | car | west | east | Median s before commit | Within 2 s before "
              "| Within 2 s if spread evenly |", "|---|---|---|---|---|---|---|---|---|---|"]
    timing = {}
    for c, path in ([(c, f"runs/eval/timing_c{c}.json") for c in (0.0, 0.05)] if GRID == "wide" else
                    [(c, f"runs/eval/fine_c{c}.json") for c in (0.01, 0.02, 0.03)]):
        tim = collections.defaultdict(list)
        for r in json.load(open(path)):
            tim[key(r["policy"])].append(r)
        for p in ("driver:voi", "driver:ppo"):
            tot, rel, even = collections.Counter(), [], []
            for r in tim[p]:
                tot.update(r["by_target"])
                if r["commit"] is not None:
                    t0 = r["commit"]
                    rel += [t0 - t for t, _ in r["request_times"]]
                    even += [min(2.0, t0) / t0 if t0 > 0 else 1.0 for _ in r["request_times"]]
            n = sum(tot.values())
            if not n:
                continue
            rel = np.array(rel)
            timing[(p, c)] = rel
            share = " | ".join(f"{tot[t] / n:.0%}" for t in ("truck", "lane", "car", "west", "east"))
            lines.append(f"| {NAMES[p]} | {c} | {share} | {np.median(rel):.1f} | "
                         f"{np.mean((rel >= 0) & (rel <= 2)):.0%} | {np.mean(even):.0%} |")

    # stress tests: traffic density and reply delay
    c = 0.05 if GRID == "wide" else 0.02
    lines += [f"\n### Stress tests at cost {c}: return by traffic density and reply delay\n",
              "| Policy | light | medium | heavy | delay 0.6–0.8 s | delay 1.0–1.4 s |", "|---|---|---|---|---|---|"]
    for p in ORDER:
        rs = rec.get((p, c), [])
        if not rs:
            continue
        cells = [np.mean([r["ret"] for r in rs if r["density"] == d]) for d in ("light", "medium", "heavy")]
        cells += [np.mean([r["ret"] for r in rs if r["delay"] <= 4]), np.mean([r["ret"] for r in rs if r["delay"] >= 5])]
        lines.append(f"| {NAMES[p]} | " + " | ".join(f"{x:.2f}" for x in cells) + " |")
    if GRID == "fine":
        lines += pass_fail(rec)
    open(f"docs/RESULTS{OUT}.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # figure 1: return vs cost
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for p in ("oracle", "driver:ppo", "driver:voi", "driver:random", "driver:truck", "driver:none", "rule",
              "planner:none"):
        xs = [c for c in COSTS if (p, c) in rec]
        if not xs:
            continue
        ys = [stats(rec[(p, c)])["return"] for c in xs]
        ax.plot(range(len(xs)), ys, marker="o", label=NAMES[p], lw=1.5)
    ax.set_xticks(range(len(COSTS)), [str(c) for c in COSTS])
    ax.set_xlabel("request cost level")
    ax.set_ylabel("mean return")
    ax.set_ylim(bottom=-3)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"docs/fig_return_vs_cost{OUT}.png", dpi=160)

    # figure 2: request timing relative to commit
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for (p, c), rel in sorted(timing.items()):
        if len(rel) >= 50:             # skip near-empty series (the rule asks once in 1,000 episodes at 0.05)
            ax.hist(np.clip(rel, -2, 12), bins=np.arange(-2, 12.5, 0.5), histtype="step", lw=1.5,
                    density=True, label=f"{NAMES[p]}, cost {c}")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("seconds before committing to the turn (0 = commit, last bin = 12 or more)")
    ax.set_ylabel("share of requests per second")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"docs/fig_request_timing{OUT}.png", dpi=160)


if __name__ == "__main__":
    main()
