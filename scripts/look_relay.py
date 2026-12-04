"""Dec 4 look (docs/DECISIONS.md): on a hidden lane twice as long (160 m), does it help when the car
behind reports the car in front, and does that spread the questions beyond the truck? Hand-written
rules on tuning seeds; a diagnosis, not a check.

  python scripts/look_relay.py smoke          switches off = last night's A0 screen, on its first seeds
  python scripts/look_relay.py run [episodes] 500 per rule, seeds 16,000,000+ -> runs/turn/look_relay.json
  python scripts/look_relay.py report         prints the table

Both modes drive with GapDriver, which goes when the reported nearest car is far enough away.
"first": only the first car in line answers for the lane. "relay": the second car in line can
report the first as well.
"""

import json
import multiprocessing as mp
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import check_turn as ct  # noqa: E402
import night as nt  # noqa: E402

SEED0 = 16_000_000
LONG = {"hidden_extra": 80.0, "lane_query_range": 200.0, "far_reports": True, "gap_driver": True}
ROADS = {"long": LONG, "long, always blind": {**LONG, **nt.SINGLE["A4"]}}
RADIOS = {"50%": (0.5, 0.5), "80%": (0.8, 0.8), "100%": (1.0, 1.0)}      # cars, truck
MODES = {"first": {}, "relay": {"relay": True}}
SIMPLE = nt.SIMPLE + ("lane_car",)
PATH = f"{ct.OUT}/look_relay.json"


def scene(road, radios, mode):
    cars, truck = RADIOS[radios]
    return {**ROADS[road], "p_oncoming_connected": cars, "p_cross_connected": cars, "p_truck_connected": truck,
            **MODES[mode]}


def run(n):
    out = {}
    with mp.Pool(nt.WORKERS) as pool:
        for road in ROADS:
            quiet = nt.rules(pool, ct.NEVER + ("oracle",), SEED0, n, ROADS[road])
            for radios in RADIOS:
                for mode in MODES:
                    out[f"{road}|{radios}|{mode}"] = quiet + nt.rules(
                        pool, ct.SIMPLE_ASKING + nt.SHORT + ("lane_car", "cheat"), SEED0, n, scene(road, radios, mode))
                    nt.stamp(road, radios, mode, "done")
                    json.dump(out, open(PATH, "w"))


def report():
    data = json.load(open(PATH))
    pm = "{:+.2f} ± {:.2f}".format
    print("| Road | Radios | Mode | Knowing everything minus never asking | Asking everyone recovers | Asking everyone, "
          "relay minus first (same episodes) | Crashes per crossing: never / everyone | Cheating rule minus best simple "
          "rule at 4 units | Cheating rule's questions |")
    print("|---|---|---|---|---|---|---|---|---|")
    before = None
    for key, rows in data.items():
        road, radios, mode = key.split("|")
        by = ct.group(rows)
        never = max(ct.NEVER, key=lambda k: ct.ret(by[k]).mean())
        prize = ct.ci(ct.ret(by["oracle"]) - ct.ret(by[never]))
        gain = ct.ret(by["everyone"]).mean() - ct.ret(by[never]).mean()
        step = pm(*ct.ci(ct.ret(by["everyone"]) - before)) if mode == "relay" else ""
        before = ct.ret(by["everyone"])
        went = lambda k: np.mean([r["reason"] == "crash" for r in by[k] if r["reason"] != "timeout"])  # noqa: E731
        unit = gain / (np.mean([r["bits"] for r in by["everyone"]]) / 100.0)
        if unit > 0.002:
            best = max(SIMPLE, key=lambda k: ct.ret(by[k], 4 * unit).mean())
            who = f"{pm(*ct.ci(ct.ret(by['cheat'], 4 * unit) - ct.ret(by[best], 4 * unit)))} vs " \
                  f"{nt.LABEL.get(best, 'first and second car in line')} (price {4 * unit:.3f})"
        else:
            who = "asking everyone does not pay"
        share = ", ".join(f"{k} {v:.0%}" for k, v in ct.shares(by["cheat"]).items() if v >= 0.05)
        q = np.mean([r["requests"] for r in by["cheat"]])
        print(f"| {road} | {radios} | {mode} | {pm(*prize)} | {gain / prize[0]:.0%} | {step} | {went('never'):.1%} / "
              f"{went('everyone'):.1%} | {who} | {q:.1f} an episode: {share} |")


def smoke():
    old = ct.group(json.load(open(f"{ct.OUT}/night_A_A0.json")))
    for rule in ("everyone", "cheat"):
        seeds = [r["seed"] for r in old[rule][:8]]
        new = ct.run((rule, seeds, {**ct.CONNECTED}, 0.0))
        same = sum((a["return"], a["requests"]) == (b["return"], b["requests"]) for a, b in zip(new, old[rule]))
        print(f"{rule}: {same} of {len(seeds)} match last night's A0 screen")
    seeds = list(range(7_900_700, 7_900_732))
    for mode in MODES:
        cfg = {**ct.CONNECTED, **scene("long", "50%", mode)}
        for rule in ("never", "oracle", "everyone", "lane_car", "cheat"):
            rows = ct.run((rule, seeds, cfg, 0.0))
            asks = {t: sum(r["by_target"][t] for r in rows) for t in ct.TARGETS}
            ends = {k: sum(r["reason"] == k for r in rows) for k in ("arrive", "crash", "timeout")}
            print(mode, rule, "return", round(float(np.mean([r["return"] for r in rows])), 2), ends,
                  "bits", int(np.mean([r["bits"] for r in rows])), asks, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        smoke()
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 500)
    else:
        report()
