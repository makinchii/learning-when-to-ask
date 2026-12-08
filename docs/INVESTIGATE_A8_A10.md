# Handoff: why roads A8, A9 and A10 fell short

Written Dec 8, 2026, for a fresh session with no memory of the earlier ones. It is a brief for
an investigation, not a result. Owner: An Ngo. The project's own rules are in `CLAUDE.md`; read
that first, then this, then the entries of `docs/DECISIONS.md` named below.

**Your first reply restates the state in a few lines for An to confirm. Start nothing before An
answers.**

## The job

Find out, with evidence, why each of roads A8, A9 and A10 missed a bar, and whether the misses
share one cause. Then give An a short list of options. An decides what happens next.

- **In scope:** reading code, reading saved rows, replaying episodes on tuning seeds that are
  already used, small measurements on a new tuning block.
- **Out of scope unless An says so:** training anything, changing a road, changing a bar,
  spending a fresh seed block, touching a deliverable (`README.md`, `out/submit/`, `docs/talk/`),
  pushing.
- **Done looks like:** one new entry at the top of `docs/DECISIONS.md` that gives, for each
  failure below, the cause, the evidence, and whether it was checked or is still a guess; then
  options for An with their costs. Committed locally.
- **Why now:** the paper is due Wednesday night, Dec 9. It leads with road A7, the only road
  with a passed test. An finds A7's traffic unrealistic and wanted A8 instead. This investigation
  runs beside the paper; it does not hold it up.

## The roads

All are the blind left turn in `lwta/env.py` (`BlindTurnEnv`) and `lwta/turn.py` (`TurnEnv`).
The car turns left across a lane it cannot see, because a truck and a van are parked in the way.

| Road | What it is | Setting |
|---|---|---|
| A7 | The reported road: cars in the hidden lane, cross traffic, truck and van parked | `LWTA_ROAD` unset |
| A8 | A7 with no cross traffic, truck and van held still | `LWTA_ROAD=A8` (`NO_CROSS`) |
| A8b | Road A8 again. The name only keeps the second try's files apart | `LWTA_ROAD=A8b` |
| A9 | A8 plus a car standing at the west and at the east stop line, each in half the episodes | `LWTA_ROAD=A9` (`WAITING`) |
| A10 | A9 with the truck's question and answer at three times the bits | `LWTA_ROAD=A10` (`DEAR_TRUCK`) |

Facts about the scene that matter here (from `lwta/env.py` and `runs/turn/night_plan.json`):

- An episode lasts 30 s. The truck is set to leave at 40 s, so it never leaves. The van is
  always there, 3 m behind the truck. Every car and the truck are connected.
- Hidden-lane cars drive 12 to 16.5 m/s. 30% of their drivers slow down to let the turning car
  through.
- Four things can be asked. Replies come 0.6 to 1.4 s later. Cost = price x bits / 100.

| Asked | Bits (question + answer) | What it reports | Can it say "no car"? |
|---|---|---|---|
| Truck | 100 + 64 | Nearest hidden-lane car it sees within 60 m of itself, distance with a little jitter | Yes |
| Hidden lane (broadcast) | 200 + 32 | The nearest car within 90 m of its stop line answers for itself, exact, and says whether it will slow | **No reply at all if no car is within 90 m** (read from the code, not measured) |
| Next car (directed) | 100 + 32 | The same, from a car already known | As above |
| West / east car | 100 + 64 | Nearest hidden-lane car it sees, exact, no range limit | Yes |

- Rewards: +1 arrive, -5 crash, -1 time-out, -0.01 a step.
- The driver (`RiskLineDriver`, `lwta/planner.py`) goes when the world model puts the crash risk
  of going now under a line. It never asks. The request policy (PPO, setup T2) decides the
  questions. The careful hand-written driver (`LineDriver`) only goes on a "no car".

## What failed, in order

Each line names its entry in `docs/DECISIONS.md`. The numbers below are copied from those entries.

| When | Road | Stage | Result |
|---|---|---|---|
| Dec 7, 11:41 | A8 | World-model gate | Missed: AUC 0.783, bar 0.80. A7's own model had 0.868 on A7 |
| Dec 7, 16:43 | A8 | Looks on tuning seeds, 6% line | All met. Policy +0.37 / +0.13 / 0.00 over never asking, every question to the truck |
| Dec 8, 01:04 | A9 | Look, careful hand-written driver | 1 of 2. West car alone minus truck alone: -0.35 +/- 0.08 |
| Dec 8, 03:20 | A9 | Model-based driver, 12% line | Gate missed (0.786). Waiting-car bar missed: west alone minus truck alone -0.08 +/- 0.05; the peeking rule sends waiting cars 6% of its questions (bar 15%) |
| Dec 8, 03:23 | A8 | Driver's test, 6% line, fresh seeds | 2 of 3. Crash bar missed: 6 crashes in 966 crossings against the careful driver's 0 in 981 |
| Dec 8, 04:03 | A8 | Look at lower lines, 4,000 episodes each | 6%: 0.5% crashes. 4%: 0.1%, three bars met, asking everyone returns 0.18 less |
| Dec 8, 04:19 | A10 | Price check | Missed. At no price does the west car alone clearly beat both the truck alone and never asking |
| Dec 8, 04:34 | A8b | Driver's test, 4% line, fresh seeds | Met, 3 of 3. No crashes in 1,000 episodes |
| Dec 8, 10:57 | A8b | Request policy, tuning score | 2 of 3. **Crash bar missed: 0.59% of crossings (50 of 8,412) against never asking's 0.12% (1 of 818).** Gains +0.37 / +0.30 / +0.11 over never asking; 93% of questions to the truck |

Nothing was trained on A9 or A10. No request policy has had a fresh-seed test on any of these roads.

## Checked so far (rerun these before you rely on them)

1. **The truck has a blind spot.** The van behind it blocks its view up the lane. Of 148 cars
   within 60 m of the truck at the start of 200 episodes it sees 85 (23 to 48 m away) and misses
   63 (38 to 59 m away); it would see all 63 with the van gone. So its "no car" covers about
   45 m, not 60. `LWTA_ROAD=A8b python scripts/look_a8b_truck_view.py`
2. **The A8b policy's crashes follow a truck "no car".** Its 50 crashes are 14 of the 1,000
   episodes. In 13, the truck said "no car" while a car was 54 to 63 m from the stop line, inside
   the truck's range but hidden by the van. The answer was 0.2 to 1.2 s old when the driver went,
   and the turn took 3 to 4 s more. The world model's risk at the go was 3.3 to 4.0%, just under
   the 4% line. The 14th crash: the driver went with the truck reporting a car at 36 m.
   `scripts/look_a8b_crashes.py`, saved in `runs/turn/a8b_crash_replay.json`.
3. **Never asking is safe because it waits to be waved through.** From the stop line the car
   sees nothing further than 30 m up the lane. In 162 of the 175 episodes (of 200) where the
   never-asking driver went, the nearest car was a driver slowing to let it through. It times
   out in 18% of episodes. `scripts/look_a8b_never.py`
4. **The truck does not randomly miss cars on these roads** (`truck_misses` is off in
   `CONNECTED`, `lwta/turn.py`). Older log entries call the truck's report "noisy"; the only
   noise is distance jitter. Where an entry blames a noisy truck for a crash, treat it as a guess
   that was wrong.
5. **Arithmetic, not a run:** on A8b at the lowest price a hidden-lane question costs about 0.13
   (232 bits at 0.0548). The crash risk it would remove is worth about 0.03 (0.5% x 6 points).
   If that holds, the reward itself says "ask the truck only" and no way of training fixes it.
6. **The crash bar's interval** counts the 8,412 crossings as separate; they are 1,000 episodes
   seen nine times. By episode the difference is +0.47 +/- 0.48 points. The bar stays as written.

The commands for 2 and 3 need `LWTA_ROAD=A8b LWTA_WM='runs/wm_a8/wm_*.pt' LWTA_LINE=0.04`.

## Where earlier sessions were wrong

So you do not inherit the same mistakes:

- Four predictions in a row were wrong: A8's gate would pass, A8's driver's test at 6% would
  pass, A10's price check would pass, A8b's tuning score would pass.
- A cause was written into the log before anything was replayed (the "noisy truck"). The
  replay took ten minutes and showed something else.
- "Wide margins" were read off two bars without looking at the third.

Replay before you name a cause. Say "guess" when it is one.

## Open questions

Ordered by how much I think each explains. All are unchecked unless it says otherwise.

1. **Is there one cause under all three roads?** A guess that fits what is known: the truck is
   the cheapest source that can say "no car", it only sees about 45 m, and the turn needs about
   4 s of clear lane (about 60 m). So its "no car" is never quite enough, the sources that see
   further either cannot say "no car" (hidden lane) or rarely do (west car), and nothing but the
   truck is worth its price. A table would test it: for each source, on each road, while the car
   waits at the line, how often it would say "no car", and how often going on that answer
   crashes. Ground truth for "would going now crash" exists: `fork_go` in
   `scripts/collect_turn.py`, `RiskLineDriver.right_to_go` in `lwta/planner.py`.
2. **A8's driver at the 6% line: what were its crashes when asking everyone?** Unknown. Only the
   A8b policy's crashes were replayed. Rows with seeds: `runs/turn/a8_low_line_06.json` (tuning
   7,916,000+), `runs/turn/risk_a8.json` (the test; replaying used test seeds is fine, they are
   spent).
3. **Why did the world model miss its gate on A8 (0.783) and A9 (0.786)?** Never looked at.
   Is 0.80 reachable on a road where the deciding car is often hidden from everybody? What
   is the best possible ranking from what the car can know? `scripts/gate_turn_wm.py`,
   `runs/turn/a8_gate.json`, `runs/turn/a9_gate.json`. One reading already there: on A8, with
   the lane hidden and no car in view, AUC is 0.825.
4. **A9: why is the west car worth less than the truck to the model-based driver?** It sees
   the whole lane and reports exactly, yet asking it alone returns +0.17 against the truck's
   +0.40 (arrives 92% against 97%). Partly checked for the careful driver only: while waiting,
   the truck would say "no car" at 20% of moments, the west car at 13%. Not checked for the
   model-based driver. The world model saw a west car in half its training episodes.
5. **Why is asking the hidden lane alone worth so little?** Asking free, A8b: -0.14 with 6
   questions against never asking's -0.23. A9: -0.13 against -0.01, so worse than not asking. If the broadcast gets no reply
   from an empty lane, the driver may never learn the lane is clear from it. Check what the
   driver's input looks like after an unanswered broadcast.
6. **Is "truck only" the best the reward allows, or did training miss "truck, then hidden
   lane"?** Item 5 of the checked list is arithmetic. Check it on rows: at each price, the
   policy against the truck-alone rule, the truck-then-lane rule and the peeking rule
   (`runs/turn/room_a8b.json`, `runs/turn/night_B_A8bR_T2.json`).
7. **Does the blind spot exist on A7, and does it touch A7's result?** On A7 the van also
   drifted backwards about 2 m over an episode (Dec 7 entry on road A8). Measure only. Do not
   edit any deliverable; tell An what you find.
8. **What the crash bar compares.** On A7 never asking crashed in 4.9% of crossings, so asking
   made the turn safer. On A8b with the 4% driver never asking only takes sure things (0.1%).
   Lay out what each baseline would say (never asking, the truck-alone rule at 1.9%, asking
   everyone at 0.0%). Do not pick one: a bar changed after the result is An's call and the
   paper would have to say so.
9. **Only after the above: which change to the road would make it both realistic and
   learnable?** Options for An, each with a reason that stands without the result. Do not build
   one.

## Files

Everything under `runs/` is ignored by git and exists only on this machine.

- **Log entries (`docs/DECISIONS.md`, newest first):** "Road A8, a second try with the 4% line"
  (top; its Hindsight has the corrections and the replays), "Road A10, the truck's message
  costs three times as much", "After A8's driver missed its crash bar, a look at lower risk
  lines", "Road A8's two held tests", "Road A9 again, with the model-based driver", "Road A9,
  cars waiting at the cross street", "Road A8 after the missed gate", "Road A8, the blind turn
  with no cross traffic".
- **Chain logs:** `runs/turn/a8_chain.log`, `a8b_chain.log`, `a9_chain.log`, `a10_chain.log`;
  per stage `runs/turn/<road>_driver.log`, `_room.log`, `_learner.log`, `_gate.log`.
- **Per-episode rows:** rules on the room check's episodes `runs/turn/room_a8.json`,
  `room_a8b.json`, `room_a9.json`, `room_a10.json`; request policies
  `runs/turn/night_B_A8R_T2.json` (6%) and `night_B_A8bR_T2.json` (4%); driver's tests
  `runs/turn/risk_a8.json`, `risk_a8b.json`; lines `runs/turn/a8_line_*.json`,
  `a8_low_line_*.json`, `a9_line_*.json`; the first A9 look `runs/turn/look_a9.json`.
- **Models:** world models `runs/wm_a8` (A8, A8b) and `runs/wm_a9` (A9, A10); request policies
  `runs/ppo/night_A8R_T2_s0,s1,s2.pt` (trained with the 6% driver) and
  `night_A8bR_T2_s0,s1,s2.pt` (4%). Lines: A8 6%, A8b 4%, A9 and A10 12%.
- **Code:** the chain `scripts/road_a8.py`; driver's bars `scripts/risk_turn.py`; room check
  `scripts/room_turn.py`; request policy `scripts/risk_learner.py`; the three policy bars
  `verdict` in `scripts/night.py`; one learner episode `learner` in `scripts/eval_turn_ppo.py`.
- **Tables again without a run:** `LWTA_ROAD=A8b python scripts/risk_learner.py report`,
  `python scripts/road_a8.py report`.

## Rules for this work

- **Seeds.** Free for replays: tuning blocks 7,910,000 to 7,921,999 (all used) and spent test
  blocks. For a new measurement take a new tuning block from 7,922,000 up and write it in the
  log. **Never touch 63,000,000+, 66,000,000+ or 67,000,000+**: they are unused test blocks
  held for An. No other block from 40,000,000 up without asking An.
- **Bars** are written and committed before a run, and never changed after it.
- **No negative-result write-up** in any deliverable; the log is the place for this.
- Commit after each step with a plain message. Never add a "Co-Authored-By" or "Generated with"
  line. Push nothing.
- Use `.venv/Scripts/python.exe`. On Windows, run anything with multiprocessing from a script
  file, not from stdin. Shell heredocs eat backslashes: write edit scripts to a file and check
  each replacement happened once.
- Do not open windows or tabs on An's desktop. Send An files with the app's file tool.
- An likes the answer first, short, in plain words, with options and a recommendation, and
  decides themself. A question from An is not a request to build.
- `scripts/voi_turn.py` is another session's uncommitted file. Leave it alone.
