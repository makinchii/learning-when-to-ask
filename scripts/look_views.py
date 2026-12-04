"""Dec 3 look (docs/DECISIONS.md): does sharing views make asking pay on the blind turn, and at which
share of connected cars? Hand-written rules on tuning seeds; a diagnosis, not a check.

  python scripts/look_views.py smoke          switch off = the Dec 2 connected check, on its first seeds
  python scripts/look_views.py run [episodes] 500 episodes per rule, seeds 13,000,000+ -> runs/turn/look_views.json
  python scripts/look_views.py report         prints the table

Modes: "replies" as built on Dec 2; "views" replies carry the answering car's view and a "no car"
answer no longer clears the lane by itself (ViewDriver); "both" views on top of the Dec 2 replies.
"""

import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import check_turn as ct  # noqa: E402

SEED0, WORKERS = 13_000_000, int(os.environ.get("LOOK_WORKERS", 18))
RATES = (0.5, 0.8, 1.0)
MODES = {"replies": {}, "views": {"share_views": True, "view_driver": True}, "both": {"share_views": True}}
QUIET = ("bold", "never", "oracle")                 # no questions: the same in every mode
ASKING = ct.SIMPLE_ASKING + ("cheat", "cheat_go")
PATH = f"{ct.OUT}/look_views.json"


def config(rate, mode):
    return {**ct.CONNECTED, "p_oncoming_connected": rate, "p_cross_connected": rate, "p_truck_connected": rate,
            **MODES[mode]}


def jobs(names, n, cfg, p=0.0):
    return [(name, list(range(SEED0 + k, SEED0 + n, WORKERS)), cfg, p) for name in names for k in range(WORKERS)]


def run(n):
    out = {}
    with mp.Pool(WORKERS) as pool:
        go = lambda js: [r for chunk in pool.map(ct.run, js, chunksize=1) for r in chunk]  # noqa: E731
        for rate in RATES:
            quiet = go(jobs(QUIET, n, config(rate, "replies")))
            for mode in MODES:
                rows = go(jobs(ASKING, n, config(rate, mode)))
                cheat = [r for r in rows if r["rule"] == "cheat"]
                p = sum(r["requests"] for r in cheat) / sum(r["steps"] for r in cheat)
                rows += go(jobs(["random"], n, config(rate, mode), p))
                out[f"{rate}/{mode}"] = quiet + rows
                print(rate, mode, "done", flush=True)
                json.dump(out, open(PATH, "w"))


def report():
    data = json.load(open(PATH))
    pm = "{:+.2f} ± {:.2f}".format
    print("| Connected | Mode | Knowing everything minus never asking | Asking everyone recovers | Crashes: never / everyone / "
          "knowing everything | Cheating rule minus best simple rule, middle price | Best simple rule | "
          "Who-aware rule minus it | Cheating rule's questions |")
    print("|---|---|---|---|---|---|---|---|---|")
    for key, rows in data.items():
        rate, mode = key.split("/")
        by = ct.group(rows)
        never = max(ct.NEVER, key=lambda k: ct.ret(by[k]).mean())
        gap = ct.ci(ct.ret(by["oracle"]) - ct.ret(by[never]))
        rec = (ct.ret(by["everyone"]).mean() - ct.ret(by[never]).mean()) / gap[0]
        crash = lambda k: np.mean([r["reason"] == "crash" for r in by[k]])  # noqa: E731
        be = max((ct.ret(by[k]).mean() - ct.ret(by[never]).mean()) / (np.mean([r["bits"] for r in by[k]]) / 100.0)
                 for k in ct.SIMPLE_ASKING)
        if be > 0:
            c = 0.5 * be
            best = max(ct.NEVER + ct.SIMPLE_ASKING + ("random",), key=lambda k: ct.ret(by[k], c).mean())
            who = pm(*ct.ci(ct.ret(by["cheat"], c) - ct.ret(by[best], c)))
            honest = pm(*ct.ci(ct.ret(by["cheat_go"], c) - ct.ret(by[best], c)))
            best = f"{ct.LABEL[best]} (price {c:.4f})"
        else:
            who = honest = best = "no asking rule beats never asking"
        share = ", ".join(f"{k} {v:.0%}" for k, v in ct.shares(by["cheat"]).items() if v >= 0.05)
        q = np.mean([r["requests"] for r in by["cheat"]])
        print(f"| {float(rate):.0%} | {mode} | {pm(*gap)} | {rec:.0%} | {crash(never):.1%} / {crash('everyone'):.1%} / "
              f"{crash('oracle'):.1%} | {who} | {best} | {honest} | {q:.1f} an episode: {share} |")


def smoke():
    """With the switch off, the first seeds of the Dec 2 connected check come out the same."""
    old = ct.group(json.load(open(f"{ct.OUT}/connected.json")))
    for rule in ("everyone", "cheat"):
        seeds = [r["seed"] for r in old[rule][:8]]
        new = ct.run((rule, seeds, config(1.0, "replies"), 0.0))
        same = sum((a["return"], a["requests"]) == (b["return"], b["requests"]) for a, b in zip(new, old[rule]))
        print(f"{rule}: {same} of {len(seeds)} match the Dec 2 check")
    for mode in ("views", "both"):
        rows = ct.run(("everyone", list(range(7_900_200, 7_900_216)), config(1.0, mode), 0.0))
        print(mode, "everyone: mean return", round(float(np.mean([r["return"] for r in rows])), 3),
              "crashes", sum(r["reason"] == "crash" for r in rows), "requests", np.mean([r["requests"] for r in rows]))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "smoke":
        smoke()
    elif mode == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 500)
    else:
        report()
