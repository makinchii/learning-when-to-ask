"""Dec 4 overnight run (docs/DECISIONS.md): a request learner on the long, always-blind hidden lane.

  python scripts/night_long.py run       trains, scores, tests if a setup passes; resumes if run again
  python scripts/night_long.py report    prints the tables from what is saved so far
  NIGHT_SMOKE=1 python scripts/night_long.py run    a few episodes and updates on smoke seeds, own files

Road L1: the hidden lane is 160 m, the truck never leaves and the second blocker is always there,
every car and the truck connected, only the first car in line answers for the lane (no relay).
Same three training setups and the same three bars as scripts/night.py. Scored on tuning seeds
17,000,000+; if a setup meets all three bars, the best one is tested once on 750,000+.
"""

import json
import multiprocessing as mp
import os
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import look_relay as lr  # noqa: E402
import night as nt  # noqa: E402

nt.PRE = "smokelong_" if nt.SMOKE else "long_"
nt.SIMPLE = nt.SIMPLE + ("lane_car",)
nt.LABEL["lane_car"] = "first car in line and the car it knows, kept fresh"
SEED_B, SEED_TEST = (7_900_900, 7_900_950) if nt.SMOKE else (17_000_000, 750_000)
nt.SEED_TEST = SEED_TEST
RESULTS = f"runs/turn/{nt.PRE}results.md" if nt.SMOKE else "docs/RESULTS_turn_long.md"
UNIT = 0.0156       # the price where asking everyone stops paying, from the look (seeds 16,000,000+)
PLAN = {"scenes": {"L1": lr.ROADS["long, always blind"]}, "chosen": ["L1"],
        "levels": {"L1": [0.0] + [m * UNIT for m in (1, 2, 4, 8, 16)]}}


def main():
    os.makedirs("runs/ppo", exist_ok=True)
    nt.train(PLAN, tuple(nt.SETUPS))        # 9 runs at once: 27 rollout workers
    with mp.Pool(nt.WORKERS) as pool:
        scores = {}
        for setup in nt.SETUPS:
            scores[f"L1/{setup}"] = nt.score(pool, PLAN, "L1", setup, SEED_B, nt.N_B, "B")
            nt.stamp("scored", setup, scores[f"L1/{setup}"]["bars"])
            json.dump(scores, open(nt.path("scores"), "w"))
        passing = list(scores)[:1] if nt.SMOKE else [k for k, v in scores.items() if v["passed"]]
        if passing and not os.path.exists(nt.path("test")):
            pair = max(passing, key=lambda k: scores[k]["margin"])
            nt.stamp("real test of", pair)
            json.dump({"pair": pair, **nt.score(pool, PLAN, "L1", pair.split("/")[1], SEED_TEST, nt.N_TEST, "T")},
                      open(nt.path("test"), "w"))
    open(RESULTS, "w", encoding="utf-8").write("# Dec 4 overnight run on the long, always-blind hidden lane\n\n"
                                               + nt.report() + "\n")
    nt.stamp("done ->", RESULTS)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        main()
    else:
        sys.stdout.buffer.write(nt.report().encode("utf-8"))
