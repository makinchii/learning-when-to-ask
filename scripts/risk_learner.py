"""Request learner against the risk-line driver on blind-turn scene A7 (docs/DECISIONS.md, Dec 6).

The Dec 4 training setup T2 and its three bars (scripts/night.py), with ``RiskLineDriver`` driving.

  python scripts/risk_learner.py run [chain] [workers]   train, then score on tuning seeds; with "chain",
                                                         a pass there starts the real test
  python scripts/risk_learner.py train                   three runs, 300 updates each (5 workers a run)
  python scripts/risk_learner.py tune [workers]          scores them on the room check's 1,000 episodes
  python scripts/risk_learner.py test [workers]          the real test, once: 1,000 episodes, seeds 47,000,000+
  python scripts/risk_learner.py retest [workers]        Dec 7: the same three runs once more, 4,000 episodes, seeds
                                                         48,000,000+, the same three bars (docs/DECISIONS.md)
  python scripts/risk_learner.py report                  prints what is saved
  python scripts/risk_learner.py zero [workers]          road A8 only, a look: A7's three runs as they are, 500 tuning episodes
  LWTA_ROAD=A8 ...                                       the same on road A8 (scripts/road_a8.py sets the model, the line,
                                                         the unit price and the size of the test)
  NIGHT_SMOKE=1 ...                                      2 updates and 16 episodes on smoke seeds, own files
"""

import json
import multiprocessing as mp
import os
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import check_turn as ct  # noqa: E402
import night as nt  # noqa: E402
import room_turn as rt  # noqa: E402
from lwta.turn import road  # noqa: E402

ROAD = os.environ.get("LWTA_ROAD", "A7")
SCENE, SETUP = f"{ROAD}R", "T2"
# where asking everyone stops paying with this driver: A7's from its room check (seeds 7,906,000+); another road's
# comes from its own room check through LWTA_UNIT
UNIT = float(os.environ.get("LWTA_UNIT", 0.0067887))
RUNS = os.environ.get("LWTA_RUNS", SCENE)       # whose trained runs are scored ("A7R" on road A8: the zero-shot look)
PLAN = {"chosen": [SCENE],
        "scenes": {SCENE: {**json.load(open(f"{ct.OUT}/night_plan.json"))["scenes"]["A7"], **road(), "risk_driver": True}},
        "levels": {SCENE: [0.0] + [m * UNIT for m in (1, 2, 4, 8, 16)]}}       # tested at 2, 4 and 8 units
SEEDS = {"A7": (7_906_000, 47_000_000), "A8": (7_911_000, 63_000_000), "A8b": (7_921_000, 63_000_000), "A9": (7_914_000, 67_000_000),
         "A10": (7_920_000, 67_000_000), "A11": (7_923_000, 73_000_000), "A11b": (7_923_000, 73_000_000)}          # tuning (the room check's), the test
SEED_TUNE, SEED_TEST, N = (nt.SEED_B, nt.SEED_TEST, 16) if nt.SMOKE else (*SEEDS[ROAD], 1000)
N_TEST = int(os.environ.get("LWTA_TEST_N", 0)) or None      # set: the test has this many episodes, scored as the second test was
SEED_AGAIN, N_AGAIN = (nt.SEED_TEST + 100, 16) if nt.SMOKE else (48_000_000, 4000)      # the second test (Dec 7)
SEED_ZERO, N_ZERO = (nt.SEED_TEST + 200, 16) if nt.SMOKE else (7_912_000, 500)          # the zero-shot look on road A8
ROOM = f"{ct.OUT}/room_{ROAD.lower()}.json"


def rules(pool, names, seed0, cfg, k, p=0.0, n=None):
    jobs = [(name, list(range(seed0 + i, seed0 + (n or N), k)), cfg, p) for name in names for i in range(k)]
    return [r for chunk in pool.map(rt.run, jobs, chunksize=1) for r in chunk]


def score(tag, seed0, k, base=None, n=None) -> dict:
    """The three runs at 2, 4 and 8 units against the rules on the same episodes, and random at their rate.

    With ``n`` (the second test): that many episodes, and neither the free price nor the peeking rule, which is slow and
    has no bar on it."""
    first, n = n is None, n or N
    cfg = {**ct.CONNECTED, **PLAN["scenes"][SCENE]}
    prices = PLAN["levels"][SCENE][2:5]
    runs = [r for r in (nt.run_name(RUNS, SETUP, s) for s in range(3)) if os.path.exists(f"runs/ppo/{r}.pt")]
    with mp.Pool(k) as pool:
        base = base or nt.saved(f"{tag}_{SCENE}_rules", lambda: rules(pool, nt.SIMPLE + (("cheat",) if first else ()), seed0, cfg, k, n=n))

        def pair():
            mine = nt.learner_rows(pool, runs, ([0.0] if first else []) + prices, seed0, n, PLAN["scenes"][SCENE], k)
            rnd = []
            for p in prices:
                at = [r for r in mine if r["price"] == p]
                rate = sum(r["requests"] for r in at) / sum(r["steps"] for r in at)
                rnd += [dict(r, rule=f"random_{p}", rate=rate) for r in rules(pool, ["random"], seed0, cfg, k, rate, n)]
            return {"learner": mine, "random": rnd}

        data = nt.saved(f"{tag}_{SCENE}_{SETUP}", pair)
    out = nt.verdict(data["learner"], base + data["random"], prices, runs)
    json.dump(out, open(nt.path(f"{tag}_{SCENE}_verdict"), "w"))
    return out


def tune(k):
    base = None if nt.SMOKE else [r for r in json.load(open(ROOM)) if r["rule"] != "random"]
    return score("B", SEED_TUNE, k, base)


def report():
    out = []
    for tag, title in (("Z", f"a look: A7's runs as they are on road {ROAD}, {N_ZERO:,} episodes, tuning seeds {SEED_ZERO:,}+"),
                       ("B", f"tuning seeds {SEED_TUNE:,}+"),
                       ("T", f"the real test, {N_TEST or N:,} episodes, seeds {SEED_TEST:,}+"),
                       ("R", f"the second test, {N_AGAIN:,} episodes, seeds {SEED_AGAIN:,}+")):
        if os.path.exists(nt.path(f"{tag}_{SCENE}_verdict")):
            v = json.load(open(nt.path(f"{tag}_{SCENE}_verdict")))
            out += [f"## {title}: {'PASS' if v['passed'] else 'FAIL'} ({sum(v['bars'])} of 3 bars, {len(v['runs'])} runs)",
                    "", *nt.table_b({f"{SCENE}/{SETUP}": v}), ""]
    sys.stdout.buffer.write(("\n".join(out) or "nothing saved yet").encode("utf-8") + b"\n")


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    k = int(next((a for a in rest if a.isdigit()), 16))
    if mode in ("run", "train"):
        os.makedirs("runs/ppo", exist_ok=True)
        nt.train(PLAN, (SETUP,))
    if mode in ("run", "tune"):
        passed = tune(k)["passed"]
        nt.stamp("tuning seeds:", "passed" if passed else "not passed")
    if mode == "test" or (mode == "run" and "chain" in rest and (passed or nt.SMOKE)):
        nt.stamp("the real test:", "passed" if score("T", SEED_TEST, k, n=N_TEST)["passed"] else "not passed")
    if mode == "zero":
        nt.stamp("zero-shot look, bars met:", score("Z", SEED_ZERO, k, n=N_ZERO)["bars"])
    if mode == "retest":
        if os.path.exists(nt.path(f"R_{SCENE}_verdict")) and not nt.SMOKE:
            sys.exit("the second test has been run: it runs once")
        nt.stamp("the second test:", "passed" if score("R", SEED_AGAIN, k, n=N_AGAIN)["passed"] else "not passed")
    report()
