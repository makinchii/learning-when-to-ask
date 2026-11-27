"""Log driving data on the right-turn lane (second version) for the world model.

Each episode is driven by one hand-written rule picked at random. To cover what the rules never
do, 15% of steps swap the question for a random one and 3% swap the drive action for a random
one, and in 5% of episodes the car simply drives past the window, so the model sees what a
missed turn costs. Half of the episodes are "clean": no random drive actions and no driving
past, so their returns are what a sensible driver gets. Only those train the return estimate. Hidden truth (would the car in each slot let the ego in) is saved as a training target
only. Seeds start at 5,000,000, apart from everything used for checks, tests and training.

Usage: python scripts/collect_lane.py [episodes]            -> runs/lane_data/shard_*.npz
       python scripts/collect_lane.py [episodes] friendly   -> runs/lane_friendly_data/ (the friendly-or-not
       queue: its own rules, costs and seeds from 8,000,000)
       python scripts/collect_lane.py [episodes] busy       -> runs/lane_busy_data/ (the busy turn lane,
       every rule with the short-queue rule, seeds from 9,000,000)
       python scripts/collect_lane.py [episodes] man [round] -> runs/lane_man_data/ (busy turn lane, for the
       planner's world model: the manoeuvre is logged, the back-or-window call is flipped at random in half the
       episodes and a random manoeuvre is held for 1-10 s now and then; from round 1 on the planner with the
       current model drives three episodes in four; seeds from 11,000,000 + 100,000 per round)
"""

import multiprocessing as mp
import os
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from lwta.lane import BUSY_CONFIG, FRIENDLY_CONFIG, SHORT, SLOTS, LaneEnv  # noqa: E402
from lwta.lane_planner import ON, Controller, Planner, deciding, manoeuvre_of  # noqa: E402
from lwta.lane_policies import make  # noqa: E402

RULES = ("back", "window_turn", "window_hint", "choose_hint", "next", "roomiest", "everyone")
COSTS = [0.0, 0.0246, 0.0492, 0.0738]       # 0 and the three costs from the check
P_ASK, P_DRIVE, P_PASS = 0.15, 0.03, 0.05
SEED0, WORKERS = 5_000_000, 16
OUT, NAME = "runs/lane_data", "shard"
CONFIG = {}
MAN, P_PLANNER = False, 0.0
P_SHOWN = 0.5                                   # man mode, rounds 6+: share of episodes where some cars' answers are shown for free
P_FLIP, P_HOLD, HOLD = 0.5, 0.03, (5, 50)       # man mode: flip back-or-window; start a random manoeuvre; hold it this many steps
if sys.argv[2:] == ["friendly"]:
    RULES = ("back", "window_hint", "next", "roomiest", "everyone", "sample_everyone_9_1", "sample_everyone_5_2",
             "sample_roomiest_5_1", "sample_next_3_1")
    COSTS = [0.0, 0.0211, 0.0422, 0.0633]
    SEED0, OUT, CONFIG = 8_000_000, "runs/lane_friendly_data", FRIENDLY_CONFIG


if sys.argv[2:] == ["busy"]:
    RULES = ("back",) + tuple(f"q{SHORT}_{k}" for k in ("window_hint", "window_hint", "next", "roomiest", "everyone"))
    COSTS = [0.0, 0.0211, 0.0422, 0.0633]
    SEED0, OUT, CONFIG = 9_000_000, "runs/lane_busy_data", BUSY_CONFIG
if sys.argv[2:3] == ["man"]:
    ROUND = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    RULES = ("back",) + tuple(f"q{SHORT}_{k}" for k in ("window_hint", "window_hint", "next", "roomiest", "everyone"))
    COSTS = [0.0, 0.0211, 0.0422, 0.0633]
    SEED0, OUT, NAME, CONFIG = 11_000_000 + 100_000 * ROUND, "runs/lane_man_data", f"shard_r{ROUND}", BUSY_CONFIG
    MAN, P_PLANNER = True, 0.75 if ROUND else 0.0


def run(args):
    worker, seeds = args
    env = LaneEnv({"cost_levels": COSTS, **CONFIG})
    rng = np.random.default_rng(SEED0 + 999_983 * (worker + 1))
    torch.set_num_threads(1)
    planner = Planner() if P_PLANNER else None
    ctl = (planner or Controller()) if MAN else None
    rows = {k: [] for k in ("obs", "drive", "man", "request", "reward", "paid", "done", "truth", "seed", "clean")}
    ends = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        rule = make(RULES[rng.integers(len(RULES))])
        rule.reset(env, seed)
        clean = MAN or rng.uniform() < 0.5
        drive_past = not clean and rng.uniform() < 2 * P_PASS
        driven = planner is not None and rng.uniform() < P_PLANNER      # the planner drives; the rule only asks
        if MAN:
            ctl.reset(env, seed)
            if rng.uniform() < P_FLIP:
                rule.back = bool(rng.uniform() < 0.5)
            hold = (0, None)                               # until this step, go for this car's gap (None: drive on)
            shown = np.zeros(len(env.x), bool)             # cars whose answer is in view without asking (training data only)
            if ROUND >= 6 and rng.uniform() < P_SHOWN:
                shown = rng.uniform(size=len(env.x)) < rng.uniform()
                shown[0] = False
        done, paid = False, 0.0
        while not done:
            if MAN and shown.any():
                env.answers.update({int(car): (bool(env.willing[car]), env.steps) for car in np.flatnonzero(shown)})
                obs = env._observe()
            drive, request = rule.act(env)
            man = ON
            if MAN and deciding(env):
                opts = ctl.options(env)
                man = planner.choose(env, obs, opts) if driven else manoeuvre_of(rule, opts)
                if hold[0] <= env.steps and rng.uniform() < P_HOLD:
                    hold = (env.steps + int(rng.integers(*HOLD)), opts[int(rng.choice([m for m in opts if m >= ON]))])
                if hold[0] > env.steps:
                    man = next((m for m, car in opts.items() if m >= ON and car == hold[1]), man)
                drive = ctl.drive(env, man, opts)
                rule.target = opts.get(man)                # the rule carries on from what was actually done
            if drive_past:
                drive = 2                      # keep going: never moves over
            if rng.uniform() < P_ASK:
                request = int(rng.integers(0, SLOTS + 1))
            if not clean and rng.uniform() < 2 * P_DRIVE:
                drive = int(rng.integers(0, 4))
            truth = [(-1 if env.mode != "left" or env.slot_car(s) is None else int(env.willing[env.slot_car(s)]))
                     for s in range(SLOTS)]
            if driven:
                planner.saw(obs, man, request)
            nxt, reward, term, trunc, info = env.step((drive, request))
            done = term or trunc
            for k, val in (("obs", obs), ("drive", drive), ("man", man), ("request", request), ("reward", reward),
                           ("paid", info["paid"] - paid), ("done", done),
                           ("truth", truth), ("seed", seed), ("clean", clean)):
                rows[k].append(val)
            obs, paid = nxt, info["paid"]
        ends.append(info["reason"])
    np.savez_compressed(f"{OUT}/{NAME}_{worker:02d}.npz", **{k: np.array(v) for k, v in rows.items()},
                        final_obs=obs, ends=np.array(ends))
    return len(rows["reward"]), ends


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    os.makedirs(OUT, exist_ok=True)
    jobs = [(w, list(range(SEED0 + w, SEED0 + n, WORKERS))) for w in range(WORKERS)]
    with mp.Pool(WORKERS) as pool:
        res = pool.map(run, jobs)
    ends = [e for _, es in res for e in es]
    print("episodes", len(ends), "steps", sum(s for s, _ in res), {k: ends.count(k) for k in sorted(set(ends))})
