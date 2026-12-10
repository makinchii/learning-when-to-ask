"""Numbers for the talk page (docs/talk/results.js), read from the saved runs so none is typed by hand.

  python scripts/talk_data.py

driver   the risk-line driver's passing run on fresh seeds (runs/turn/risk_a7_worst.json, 46,000,000+)
room     the room check's rules on tuning seeds (runs/turn/room_a7.json, 7,906,000+)
learner  every learner result that exists, newest last: the Dec 4 test with the hand-written driver
         (740,000+), then with the risk-line driver the tuning score, the real test (47,000,000+) and the
         second, larger test of the same runs (48,000,000+), which is always shown with the first
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import check_turn as ct  # noqa: E402
import risk_learner as rl  # noqa: E402

T = ct.OUT
A7 = rl.ROAD == "A7"            # another road (LWTA_ROAD=A11b): its own files and seeds, and no Dec 4 test
TUNE, TEST = (f"{s:,}+" for s in rl.SEEDS[rl.ROAD])
r4 = lambda x: round(float(x), 4)  # noqa: E731
ci = lambda d: [r4(d.mean()), r4(1.96 * d.std() / np.sqrt(len(d)))]  # noqa: E731


def summary(rows) -> dict:
    why = [r["reason"] for r in rows]
    went = [w == "crash" for w in why if w != "timeout"]
    return {"score": r4(np.mean([r["return"] for r in rows])), "across": r4(why.count("arrive") / len(rows)),
            "crash": r4(why.count("crash") / len(rows)), "timeout": r4(why.count("timeout") / len(rows)),
            "crossing": r4(np.mean(went)), "questions": r4(np.mean([r["requests"] for r in rows])),
            "bits": r4(np.mean([r.get("bits", 0) for r in rows]))}


def driver() -> dict:
    by = {}
    for r in json.load(open(f"{T}/risk_a7_worst.json" if A7 else f"{T}/risk_{rl.ROAD.lower()}.json")):
        by.setdefault(r["cond"], {})[r["seed"]] = r
    seeds = sorted(by["hand/never"])
    ret = lambda c: np.array([by[c][s]["return"] for s in seeds])  # noqa: E731
    return {"n": len(seeds), "seeds": "46,000,000+" if A7 else os.environ["LWTA_DRIVER_SEEDS"], "rows": {c: summary([by[c][s] for s in seeds]) for c in by},
            "over_bold": ci(ret("risk/none") - ret("hand/bold")), "from_asking": ci(ret("risk/ask") - ret("risk/none")),
            "hand_from_asking": ci(ret("hand/everyone") - ret("hand/never")),
            "behind_hand": ci(ret("risk/ask") - ret("hand/everyone"))}


def lines(rows, names) -> dict:
    """Each rule's free score and bits: its score at a price is score - price x bits / 100."""
    by = ct.group(rows)
    return {k: summary(by[k]) for k in names if k in by}


def room() -> dict:
    rows = json.load(open(rl.ROOM))
    by = ct.group(rows)
    return {"n": len(by["never"]), "seeds": TUNE, "unit": rl.UNIT,
            "rules": lines(rows, ("never", "everyone", "truck_lane", "random", "cheat")),
            "cheat_over_never": ci(ct.ret(by["cheat"]) - ct.ret(by["never"])),
            "cheat_over_everyone": ci(ct.ret(by["cheat"]) - ct.ret(by["everyone"]))}


def learner(key, verdict, rules, unit, **about) -> dict:
    v = json.load(open(verdict))
    never = "never" if "risk" in key else "bold"        # the better never-asking driver on that road
    names = (never, "everyone", "truck_lane", "truck_then_lane", "cheat")
    for x in v["prices"]:
        x.setdefault("cheat", None)                     # the second test left the peeking rule out
    return {"id": key, "unit": unit, "never": never, "rules": lines(rules, names), "passed": v["passed"], "bars": v["bars"],
            "runs": len(v["runs"]), "crash_l": round(v["crash_l"], 5), "crash_n": round(v["crash_n"], 5), "share": v["share"],
            "prices": [{k: (r4(x[k]) if isinstance(x[k], float) else x[k]) for k in
                        ("price", "learner", "never", "random", "best", "best_rule", "cheat", "q", "ok2", "ok3")}
                       for x in v["prices"]], **about}


def main():
    out = {"driver": driver(), "room": room(), "learner": []}
    old = json.load(open(f"{T}/night_plan.json"))["levels"]["A7"][1]
    if A7:
        out["learner"].append(learner("hand_test", f"{T}/night_test.json", json.load(open(f"{T}/night_T_A7_rules.json")), old,
                                      driver="hand-written careful driver", seeds="740,000+", fresh=True, n=1000))
    tune, test = (nt_path(f"{t}_{rl.SCENE}_verdict") for t in "BT")
    if os.path.exists(tune):
        out["learner"].append(learner("risk_tune", tune, json.load(open(rl.ROOM)), rl.UNIT,
                                      driver="world-model driver", seeds=TUNE, fresh=False, n=1000))
    if os.path.exists(test):
        out["learner"].append(learner("risk_test", test, json.load(open(nt_path(f"T_{rl.SCENE}_rules"))), rl.UNIT,
                                      driver="world-model driver", seeds=TEST, fresh=True, n=rl.N_TEST or 1000))
    again = nt_path(f"R_{rl.SCENE}_verdict")
    if os.path.exists(again):
        out["learner"].append(learner("risk_retest", again, json.load(open(nt_path(f"R_{rl.SCENE}_rules"))), rl.UNIT,
                                      driver="world-model driver", seeds="48,000,000+", fresh=True, n=rl.N_AGAIN))
    with open("docs/talk/results.js", "w") as f:
        print(f"window.RESULTS = {json.dumps(out, separators=(',', ':'))};", file=f)
    print("docs/talk/results.js:", [x["id"] for x in out["learner"]])


def nt_path(name):
    return f"{T}/night_{name}.json"


if __name__ == "__main__":
    main()
