"""Rules-only check for the busy turn lane against a fair never-asking car: one that joins the
back when it can see the queue is short (see docs/DECISIONS.md, "Real check for the busy turn
lane"). Every rule uses the same short-queue rule. Everything is run at cost 0 and priced
afterwards, since no hand-written rule looks at the cost.

Usage: python scripts/check_lane_busy.py [seed0] [episodes] [hw]   (the real run: 480000 2000)
With "hw" the lane is the one built on HighwayEnv (lwta/lane_hw.py); its real run: 450000 2000 hw.
"""

import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from lwta.lane import BUSY_CONFIG, SHORT, LaneEnv  # noqa: E402
from lwta.lane_hw import HwLaneEnv  # noqa: E402
from lwta.lane_policies import make, run_episode  # noqa: E402

WORKERS = 16
COSTS = (0.0211, 0.0422, 0.0633)
CUT = 0.10                      # the driver that knows everything joins the back below this friendliness
Q = f"q{SHORT}_"
NEVER = ("back", "window_hint") + tuple(f"q{n}_window_hint" for n in (35, 40, 45, 50))
SIMPLE = tuple(Q + who for who in ("everyone", "roomiest", "next")) + tuple(
    f"{Q}sample_{who}_{n}_1" for who in ("everyone", "roomiest", "next") for n in (5, 9))
ASKS, KNOWS_WHO, KNOWS_ALL = Q + "everyone", Q + "cheat", Q + "oracle"


def run(args):
    name, seeds, hw = args
    env = (HwLaneEnv if hw else LaneEnv)({"cost": 0.0, **BUSY_CONFIG})
    out = []
    for s in seeds:
        e = run_episode(env, make(name), s)
        out.append([s, e["return"], e["bits"], e["requests"], e["reason"] == "arrive", e["reason"] == "crash",
                    env.p_yield] + list(e["by_slot"]))
    return out


def ci(d):
    return f"{d.mean():+.2f} +- {1.96 * d.std() / np.sqrt(len(d)):.2f}"


def low(d):
    return d.mean() - 1.96 * d.std() / np.sqrt(len(d))


def priced(r, cost):
    return r[:, 1] - cost * r[:, 2] / 100.0


def main():
    seed0 = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    seeds = list(range(seed0, seed0 + n))
    hw = len(sys.argv) > 3 and sys.argv[3] == "hw"
    out = "runs/lane_hw" if hw else "runs/lane_busy"
    names = NEVER + SIMPLE + (KNOWS_ALL, KNOWS_WHO)
    with mp.Pool(WORKERS) as pool:
        r = {k: np.array(sorted(x for ch in pool.map(run, [(k, seeds[w::WORKERS], hw) for w in range(WORKERS)]) for x in ch))
             for k in names}
    os.makedirs(out, exist_ok=True)
    json.dump({k: v.tolist() for k, v in r.items()}, open(f"{out}/check_{seed0}.json", "w"))

    for k in names:
        print(f"{k:28s} {r[k][:, 1].mean():7.2f}  {r[k][:, 3].mean():5.1f} q  made the turn {r[k][:, 4].mean():4.0%}  crash {r[k][:, 5].mean():.1%}")
    nv = max(NEVER, key=lambda k: r[k][:, 1].mean())
    base, friendly = r[nv][:, 1], r["back"][:, 6]
    full = np.where(friendly < CUT, r["back"][:, 1], r[KNOWS_ALL][:, 1]) - base
    ask = r[ASKS][:, 1] - base
    print(f"\nnever asking: {nv} ({base.mean():.2f})")
    ok1 = full.mean() >= 1.0 and low(full) > 0.5
    print(f"1. knowing everything gains {ci(full)}: {'pass' if ok1 else 'fail'}")
    ok2 = ask.mean() / full.mean() >= 2 / 3
    print(f"2. asking gains {ci(ask)}, {ask.mean() / full.mean():.0%} recovered: {'pass' if ok2 else 'fail'}")
    wins = 0
    for c in COSTS:
        best = max(SIMPLE, key=lambda k: priced(r[k], c).mean())
        d = priced(r[KNOWS_WHO], c) - priced(r[best], c)
        wins += low(d) > 0
        print(f"3. cost {c}: knowing who minus best simple ({best}) {ci(d)};  best simple minus never asking "
              f"{ci(priced(r[best], c) - base)};  knowing who minus never asking {ci(priced(r[KNOWS_WHO], c) - base)}")
    slots = r[KNOWS_WHO][:, 7:].sum(0)
    share = slots / max(slots.sum(), 1)
    ok3 = wins >= 2 and share.max() <= 0.7
    print(f"   questions by position {share.round(2).tolist()}: {'pass' if ok3 else 'fail'}")
    print(f"\n{'PASS' if ok1 and ok2 and ok3 else 'FAIL'} ({int(ok1) + int(ok2) + int(ok3)} of 3)")


if __name__ == "__main__":
    main()
