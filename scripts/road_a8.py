"""Road A8 (docs/DECISIONS.md, Dec 7): blind-turn scene A7 with no cross traffic and the parked truck and van
held still. The stages A7 went through, one after another, each with its bar written before the run. The chain
stops at the first bar that is missed.

  python scripts/road_a8.py run      the whole chain; run again, it picks up where it stopped
  python scripts/road_a8.py zero     a look that runs beside it: A7's model, driver and request policy on A8 as they are
  python scripts/road_a8.py look     after the gate was missed (Dec 7, second entry): the stages on tuning seeds only, as
                                     looks; the driver's test and the request policy's test are not run
  python scripts/road_a8.py tests    after the looks, on An's word (Dec 8): the two held fresh-seed tests, once each; the
                                     request policy's only if the driver's three bars are met
  python scripts/road_a8.py report   what is saved so far
  ROAD_SMOKE=1 ...                   tiny sizes on smoke seeds, own files, goes on whatever the bars say
  LWTA_ROAD=A9 ...                   the same chain on road A9 (Dec 8: A8 plus cars waiting at the cross street), its own
                                     seeds and files (a9_*); no zero-shot look; if the gate is missed it goes on as a look
  LWTA_ROAD=A8b ... run              road A8, the second try (Dec 8): A8's model, the 4% line, its own files (a8b_*); the
                                     driver's test on a new seed block, the room check, the request policy trained with
                                     this driver, and on a tuning pass its test on A8's unused block
  LWTA_ROAD=A10 ... look             road A10 (Dec 8: A9 with the truck's message at three times the bits): A9's model and
                                     line as they are, then the room check, a price check, and the request policy with a
                                     fourth bar on whom it asks; A9's two unused test blocks are its tests, held

Stages: data with go-now labels (seeds 60,000,000+), three world-model copies, the gate (61,000,000+), the risk
line picked on tuning seeds 7,910,000+, the driver's test (62,000,000+), room for a good asker on tuning seeds
7,911,000+, then the request policy: trained, scored on the room check's episodes, and on a pass tested once on
4,000 episodes (63,000,000+). Log: runs/turn/a8_chain.log; each stage's own output: runs/turn/a8_<stage>.log.
"""

import contextlib
import glob
import io
import json
import os
import shutil
import subprocess
import sys
import time

SMOKE = os.environ.get("ROAD_SMOKE") == "1"
ROAD = os.environ.get("LWTA_ROAD") if os.environ.get("LWTA_ROAD") in ("A8b", "A9", "A10", "A11", "A11b") else "A8"
PRE = f"smoke_{ROAD.lower()}" if SMOKE else ROAD.lower()
DATA, WM, OUT = f"runs/turn_{PRE}_data_cf", f"runs/wm_{PRE.replace('a10', 'a9').replace('a8b', 'a8')}", "runs/turn"     # A10: A9's model; A8b: A8's
LOG, STATE = f"{OUT}/{PRE}_chain.log", f"{OUT}/{PRE}_state.json"
ALL, BESIDE = (4, 2) if SMOKE else (30, 18)         # workers: alone, and while the zero-shot look runs (it takes 12)
LINES = (0.04, 0.06, 0.08, 0.10, 0.12, 0.16) if ROAD == "A11b" else \
        (0.04, 0.06, 0.08, 0.10, 0.12) if ROAD == "A11" else (0.06, 0.08, 0.10, 0.12)
AUC = 0.80                                          # the gate's bar
# episodes and first seeds; the smoke seeds are for finding bugs only
N = dict(data=500, epochs=1, gate=16, line=8, driver=8, room=8, zero=8, test=16) if SMOKE else \
    dict(data=2500, epochs=14, gate=1000, line=1000, driver=1000, room=1000, zero=0, test=2000) if ROAD == "A11" else \
    dict(data=4000, epochs=20, gate=1000, line=1000, driver=1000, room=1000, zero=0, test=2000) if ROAD == "A11b" else \
    dict(data=4000, epochs=20, gate=1000, line=1000, driver=1000, room=1000, zero=1000, test=4000)
SEED = dict(data=7_901_600, gate=7_902_200, line=7_902_300, driver=7_902_400, room=7_902_500, zero=7_902_600) if SMOKE else \
    dict(data=60_000_000, gate=61_000_000, line=7_910_000, driver=62_000_000, room=7_911_000, zero=7_912_000) if ROAD == "A8" else \
    dict(data=64_000_000, gate=65_000_000, line=7_913_000, driver=66_000_000, room=7_914_000) if ROAD == "A9" else \
    dict(driver=66_000_000, room=7_920_000) if ROAD == "A10" else \
    dict(data=70_000_000, gate=71_000_000, line=7_922_000, driver=72_000_000, room=7_923_000) if ROAD == "A11" else \
    dict(data=74_000_000, gate=75_000_000, line=7_924_000, driver=76_000_000, room=7_923_000) if ROAD == "A11b" else \
    dict(driver=68_000_000, room=7_921_000)
PY = sys.executable

os.environ["LWTA_ROAD"] = ROAD
if SMOKE:
    os.environ["NIGHT_SMOKE"] = "1"
if len(sys.argv) > 1 and sys.argv[1] != "zero":     # the zero-shot look keeps A7's model
    os.environ["LWTA_WM"] = f"{WM}/wm_*.pt"
sys.path.insert(0, ".")
sys.path.insert(0, "scripts")


def env(**extra) -> dict:
    """The environment a stage runs in: road A8, and only the model, line and unit price it is handed."""
    base = {k: v for k, v in os.environ.items() if k not in ("LWTA_WM", "LWTA_LINE", "LWTA_UNIT", "LWTA_RUNS", "LWTA_TEST_N")}
    return {**base, **{k: str(v) for k, v in extra.items()}}


def say(*a):
    line = " ".join(str(x) for x in (time.strftime("%m-%d %H:%M:%S"), *a))
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def start(stage, args, **extra):
    return subprocess.Popen([PY, *[str(a) for a in args]], env=env(**extra), stdout=open(f"{OUT}/{PRE}_{stage}.log", "w"),
                            stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def wait(stage, procs):
    for p in procs:
        if p.wait():
            say(f"{stage}: a process FAILED, see {OUT}/{PRE}_{stage}*.log")
            sys.exit(1)


def quiet(fn, *a):
    """A script's report() for its numbers; its text is already in the stage's own log."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


def stop(state, why):
    state["stopped"] = why
    json.dump(state, open(STATE, "w"), indent=1)
    say("STOPPED:", why)
    sys.exit(0)


def zero():
    """A7's world model, 10% line and three request policies on road A8, nothing retrained. Tuning seeds: a look."""
    wait("zero_driver", [start("zero_driver", ["scripts/risk_turn.py", "run", N["zero"], SEED["zero"],
                                               f"{OUT}/{PRE}_zero_driver.json", 4 if SMOKE else 12])])
    wait("zero_learner", [start("zero_learner", ["scripts/risk_learner.py", "zero", 4 if SMOKE else 12], LWTA_RUNS="A7R")])


def run(look=False):
    state = json.load(open(STATE)) if os.path.exists(STATE) else {"done": []}
    if ROAD == "A10" and not state["done"]:     # A9's model, gate and line as they are; its gate was missed, so a look
        a9 = json.load(open(STATE.replace("a10", "a9")))
        state = {"done": ["zero", "data", "world model", "gate", "line"], "gate": a9["gate"], "line": a9["line"], "look": True}
    if ROAD == "A8b" and not state["done"]:     # A8's model and gate as they are; the 4% line from the look of Dec 8
        a8 = json.load(open(STATE.replace("a8b", "a8")))
        state = {"done": ["zero", "data", "world model", "gate", "line"], "gate": a8["gate"], "line": 0.04}
    if (ROAD != "A8" or os.path.exists(f"{OUT}/{'smoke' if SMOKE else 'night'}_Z_A8R_verdict.json")) and "zero" not in state["done"]:
        state["done"].append("zero")            # the zero-shot look finished before the chain stopped (road A8 only)
    look = look or state.get("look", False)
    wm = {"LWTA_WM": f"{WM}/wm_*.pt"}

    def stage(name, fn):
        if name in state["done"]:
            return
        say("start:", name)
        fn()
        state["done"].append(name)
        json.dump(state, open(STATE, "w"), indent=1)

    beside = None if "zero" in state["done"] else start("zero", ["scripts/road_a8.py", "zero"])
    k = ALL if beside is None else BESIDE

    stage("data", lambda: wait("data", [start("data", ["scripts/collect_turn.py", N["data"], DATA, SEED["data"], k, "cf"])]))
    stage("world model", lambda: wait("wm", [start(f"wm_{m}", ["scripts/train_wm.py", m, N["epochs"], max(k // 3, 1), DATA, WM])
                                             for m in range(3)]))

    def gate():
        import gate_turn_wm as g
        path = f"{OUT}/{PRE}_gate.json"
        wait("gate", [start("gate", ["scripts/gate_turn_wm.py", "run", N["gate"], SEED["gate"], path, k], **wm)])
        state["gate"] = quiet(g.report, path)
        if ROAD in ("A11", "A11b"):
            say(f"gate: ranking AUC, hidden-lane steps: new model {state['gate']['new_hidden']:.3f}, A7's model "
                f"{state['gate']['a7b_hidden']:.3f} (bar: at least {AUC}); all sampled steps: {state['gate']['new']:.3f}")
        else:
            say(f"gate: ranking AUC, all sampled steps: new model {state['gate']['new']:.3f}, A7's model on this road "
                f"{state['gate']['a7b']:.3f} (bar: new model at least {AUC})")
    stage("gate", gate)
    gate_val = state["gate"]["new_hidden"] if ROAD in ("A11", "A11b") else state["gate"]["new"]
    if not gate_val >= AUC and not SMOKE and not look and ROAD != "A8b":   # A8b: An's call, past the missed gate
        if ROAD in ("A8", "A11", "A11b"):
            stop(state, "the world model missed its gate")
        look = state["look"] = True     # road A9, written before the run: on as a look, the two fresh-seed tests held
        say("the world model MISSED its gate: from here the tuning-seed stages run as looks, both tests are held")

    if beside is not None:
        wait("zero", [beside])
        state["done"].append("zero")
        say("the zero-shot look is done:", f"{OUT}/{PRE}_zero_driver.log, {OUT}/{PRE}_zero_learner.log")

    import risk_turn as rk

    def pick():
        paths = {ln: f"{OUT}/{PRE}_line_{round(ln * 100):02d}.json" for ln in LINES}
        wait("line", [start(f"line_{round(ln * 100):02d}", ["scripts/risk_turn.py", "run", N["line"], SEED["line"], paths[ln],
                                                           max(ALL // len(LINES), 1)], LWTA_LINE=ln, **wm) for ln in LINES])
        res = {ln: quiet(rk.report, paths[ln]) for ln in LINES}
        for ln in LINES:
            say(f"line {ln:.0%}: three bars {'met' if res[ln]['met'] else 'NOT met'}, never asking {res[ln]['never']:+.3f}, "
                f"asking everyone {res[ln]['asking']:+.3f}")
        ok = [ln for ln in LINES if res[ln]["met"]] or ([0.10] if SMOKE else [])
        state["line"] = max(ok, key=lambda ln: res[ln]["asking"]) if ok else None
    stage("line", pick)
    if state["line"] is None:
        stop(state, "no risk line met the driver's three bars on tuning seeds")
    drv = {**wm, "LWTA_LINE": state["line"]}

    def driver():
        path = f"{OUT}/risk_{PRE}.json"
        wait("driver", [start("driver", ["scripts/risk_turn.py", "run", N["driver"], SEED["driver"], path, ALL], **drv)])
        state["driver"] = quiet(rk.report, path)
        say(f"driver's test at the {state['line']:.0%} line: three bars {'MET' if state['driver']['met'] else 'NOT met'} "
            f"({OUT}/{PRE}_driver.log)")
    if not look:
        stage("driver", driver)
        if not state["driver"]["met"] and not SMOKE:
            stop(state, "the driver missed a bar on fresh seeds")

    def room():
        import room_turn as rt
        path = f"{OUT}/{'smoke_' if SMOKE else ''}room_{ROAD.lower()}.json"
        if not os.path.exists(path):        # saved by an earlier start of this stage: read it, do not run it again
            wait("room", [start("room", ["scripts/room_turn.py", "run", N["room"], SEED["room"], path, ALL], **drv)])
        state["room"] = quiet(rt.report, path)
        if SMOKE and not state["room"]["unit"] > 0:
            state["room"]["unit"] = 0.0067887
        say(f"room check: bar {'MET' if state['room']['met'] else 'NOT met'}, unit price {state['room']['unit']:.5f} "
            f"({OUT}/{PRE}_room.log)")
    stage("room", room)
    if not (state["room"]["met"] and state["room"]["unit"] > 0) and not SMOKE:
        stop(state, "no room for a good asker on tuning seeds")

    def waiting():
        """Road A9 (Dec 8, second entry): with this driver, are the waiting cars worth asking? The room check's rows."""
        import check_turn as ct
        by = ct.group(json.load(open(f"{OUT}/{'smoke_' if SMOKE else ''}room_{ROAD.lower()}.json")))
        share = ct.shares(by["cheat"])
        to_waiting = share.get("west", 0.0) + share.get("east", 0.0)
        west = [i for i, r in enumerate(by["never"]) if "west" in r["waiting"]]
        d_west = ct.ci((ct.ret(by["west"]) - ct.ret(by["truck"]))[west])
        d_all = ct.ci(ct.ret(by["everyone"]) - ct.ret(by["truck_lane"]))
        met = bool(to_waiting >= 0.15 and (d_west[0] - d_west[1] > 0 or d_all[0] - d_all[1] > 0))
        state["waiting"] = {"met": met, "share": to_waiting, "west_minus_truck": d_west, "everyone_minus_truck_lane": d_all}
        say(f"waiting cars: bar {'MET' if met else 'NOT met'}; the peeking rule sends them {to_waiting:.0%} of its questions "
            f"(bar 15%); west car alone minus truck alone, the {len(west)} episodes with a west car, {d_west[0]:+.2f} +/- {d_west[1]:.2f}; "
            f"everyone minus truck and hidden lane {d_all[0]:+.2f} +/- {d_all[1]:.2f} (bar: one of the two above zero)")
    if ROAD == "A9":
        stage("waiting cars", waiting)
        if not state["waiting"]["met"] and not SMOKE:
            stop(state, "the waiting cars are not worth asking with this driver")

    def dearer():
        """Road A10: with the truck's message at three times the bits, is the west car the one to ask at some price?"""
        import check_turn as ct
        by = ct.group(json.load(open(f"{OUT}/{'smoke_' if SMOKE else ''}room_{ROAD.lower()}.json")))
        west = [i for i, r in enumerate(by["never"]) if "west" in r["waiting"]]
        rows = []
        for m in (2, 4, 8):
            p = m * state["room"]["unit"]
            d_truck = ct.ci((ct.ret(by["west"], p) - ct.ret(by["truck"], p))[west])
            d_never = ct.ci((ct.ret(by["west"], p) - ct.ret(by["never"], p))[west])
            rows.append({"units": m, "price": p, "west_minus_truck": d_truck, "west_minus_never": d_never,
                         "ok": bool(d_truck[0] - d_truck[1] > 0 and d_never[0] - d_never[1] > 0)})
        state["dearer"] = {"met": any(r["ok"] for r in rows), "episodes": len(west), "prices": rows}
        say(f"price check: bar {'MET' if state['dearer']['met'] else 'NOT met'}; the {len(west)} episodes with a west car, west car "
            "alone minus truck alone / minus never asking: " + "; ".join(
                f"{r['units']} units {r['west_minus_truck'][0]:+.2f} +/- {r['west_minus_truck'][1]:.2f} / "
                f"{r['west_minus_never'][0]:+.2f} +/- {r['west_minus_never'][1]:.2f}" for r in rows) + " (bar: both above zero at one price)")
    if ROAD == "A10":
        stage("price check", dearer)
        if not state["dearer"]["met"] and not SMOKE:
            stop(state, "the west car is not the one to ask at any of the three prices")

    def learner():
        ppo_cfg = {"NIGHT_ITERS": 180, "PPO_T2_WORKERS": 10, "PPO_T2_STEPS": 1229} if (ROAD in ("A11", "A11b") and not SMOKE) else {}
        wait("learner", [start("learner", ["scripts/risk_learner.py", "run", *([] if look else ["chain"]), ALL], LWTA_UNIT=repr(state["room"]["unit"]),
                               LWTA_TEST_N=N["test"], **ppo_cfg, **drv)])
        for tag, title in (("B", "tuning seeds"), ("T", "the real test")):
            path = f"{OUT}/{'smoke' if SMOKE else 'night'}_{tag}_{ROAD}R_verdict.json"
            if os.path.exists(path):
                v = json.load(open(path))
                state[tag] = v["bars"]
                say(f"request policy, {title}: {'PASS' if v['passed'] else 'NOT passed'}, bars {v['bars']} ({OUT}/{PRE}_learner.log)")
                if ROAD == "A10":
                    which(state, tag)
    stage("request policy (look, tuning seeds only)" if look else "request policy", learner)
    say("done")


def which(state, tag):
    """Road A10's fourth bar: the request policy asks the west car when there is one, and not when there is none."""
    name = f"{OUT}/{'smoke' if SMOKE else 'night'}_{tag}_{ROAD}R"
    rows, v = json.load(open(f"{name}_T2.json"))["learner"], json.load(open(f"{name}_verdict.json"))
    price = next((x["price"] for x in v["prices"] if x["q"] >= 0.3), None)      # the lowest price at which it asks at all

    def share(present):
        at = [r for r in rows if r["price"] == price and ("west" in r["waiting"]) == present]
        asked = sum(r["requests"] for r in at)
        return sum(r["by_target"]["west"] for r in at) / asked if asked else 0.0
    here, away = share(True), share(False)
    met = bool(price is not None and here >= 0.30 and here - away >= 0.20)
    state[f"which_{tag}"] = {"met": met, "price": price, "west_share_with": here, "west_share_without": away}
    say(f"whom it asks: bar {'MET' if met else 'NOT met'}; at a price of {price}, the west car gets {here:.0%} of its questions in "
        f"episodes with a west car and {away:.0%} in episodes without (bar: at least 30%, and 20 points apart)")


def tests():
    """The two held tests, each once: the driver's (1,000 episodes), and if its three bars are met the request
    policy's (4,000). The line and the unit price are the ones the looks picked on tuning seeds."""
    import risk_turn as rk
    state = json.load(open(STATE))
    drv = {"LWTA_WM": f"{WM}/wm_*.pt", "LWTA_LINE": state["line"]}
    path, verdict = f"{OUT}/risk_{PRE}.json", f"{OUT}/{'smoke' if SMOKE else 'night'}_T_{ROAD}R_verdict.json"
    if not os.path.exists(path):
        say("start: the driver's test")
        wait("driver", [start("driver", ["scripts/risk_turn.py", "run", N["driver"], SEED["driver"], path, ALL], **drv)])
    state["driver"] = quiet(rk.report, path)
    json.dump(state, open(STATE, "w"), indent=1)
    say(f"driver's test at the {state['line']:.0%} line: three bars {'MET' if state['driver']['met'] else 'NOT met'} "
        f"({OUT}/{PRE}_driver.log)")
    if not state["driver"]["met"] and not SMOKE:
        stop(state, "the driver missed a bar on fresh seeds")
    if os.path.exists(verdict) and not SMOKE:
        sys.exit("the request policy's test has been run: it runs once")
    say("start: the request policy's test")
    wait("learner_test", [start("learner_test", ["scripts/risk_learner.py", "test", ALL], LWTA_UNIT=repr(state["room"]["unit"]),
                                LWTA_TEST_N=N["test"], **drv)])
    v = json.load(open(verdict))
    state["T"] = v["bars"]
    if ROAD == "A10":
        which(state, "T")
    json.dump(state, open(STATE, "w"), indent=1)
    say(f"request policy, the real test: {'PASS' if v['passed'] else 'NOT passed'}, bars {v['bars']} ({OUT}/{PRE}_learner_test.log)")
    say("done")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "zero":
        zero()
    elif mode == "run":
        if SMOKE:           # a smoke run starts clean
            for p in glob.glob(f"{OUT}/{PRE}*") + glob.glob(f"{OUT}/smoke_*{ROAD}R*") + glob.glob(f"runs/ppo/smoke_{ROAD}R*") \
                    + [f"{OUT}/risk_{PRE}.json", f"{OUT}/smoke_room_{ROAD.lower()}.json"]:
                if os.path.exists(p):
                    os.remove(p)
            for d in (DATA, WM) if ROAD in ("A8", "A9", "A11", "A11b") else ():      # the other two borrow a model: it is not theirs to delete
                shutil.rmtree(d, ignore_errors=True)
        run()
    elif mode == "look":
        run(look=True)
    elif mode == "tests":
        tests()
    else:
        print(open(LOG, encoding="utf-8").read() if os.path.exists(LOG) else "nothing saved yet")
        if os.path.exists(STATE):
            print(json.dumps(json.load(open(STATE)), indent=1))
