# Learning When to Ask — project context

CS272 (graduate RL) final project at SJSU. Owner: An Ngo (GitHub: makinchii). Solo project.
Decisions and their tradeoffs go in `docs/DECISIONS.md` (newest first).
Deliverables due **Dec 1**: code + README (environment, agent, trained models, raw data) on GitHub,
and a 2-page LaTeX paper. In-class presentation Dec 7: a booth with a laptop, 5-minute pitch
(`docs/SLIDES.md`).

## Working style
- An likes to stay involved: explain plans before big changes, check in at decision points,
  don't run off and do everything autonomously.
- Commit after each meaningful step with clear messages.
- Write in plain language; avoid jargon in anything user-facing (README, slides, paper drafts).

## The research question
Can a connected car learn **which neighbor to ask, and when**, if every question costs? The
driver uses what it is told; a separate learned policy decides the questions.

Assignment (pasted by An on Nov 22): a model-based driver plus an RL request policy, extending
HighwayEnv; replies are truthful and do not change the asked car's behavior; baselines are no
communication, full communication, random requests and the RL policy, over a range of prices.

## Second road: the busy right-turn lane (An's commute; not the main road, see the status below)
`lwta/lane_hw.py` (`HwLaneEnv`), built on HighwayEnv 1.12.1: its road network, lanes and
`IDMVehicle` for every queue car and for the ego once it is in the queue. Ours on top: who lets
the ego in, the window, pedestrians, questions and prices. `lwta/lane.py` (`LaneEnv`) is the fast
twin with the same rules (about 50x faster): train on it, **report only HighwayEnv-lane numbers**.

- The ego comes on at a signal in the faster lane. The right-turn lane beside it is a long queue
  (35 to 57 cars, `BUSY_CONFIG`). It can join the back early (always works, slow) or drive to a
  short dashed window near the turn and get in there, if somebody leaves room.
- Each queue driver is willing or not (hidden, can change); 80% of cars are connected. A question
  asks one nearby car whether it would let the ego in; the reply arrives after a delay.
- Missing the window means a long detour; sitting in the faster lane costs the cars behind.
- Action `MultiDiscrete([4, 10])`: drive {stop, creep, go, move over} x request {none, one of nine
  nearby cars}. Observation: 74 numbers (ego, queue, nine car slots with any answers).
- Driver: hand-written (`lwta/lane_policies.py`, `q40_*`: join the back if fewer than 40 cars are
  queued, else go to the window). Learner: PPO request policy (`lwta/lane_ppo.py`), three runs
  `busyw_s0,s1,s2` in `runs/lane_ppo/`; its input includes the world model's state
  (`lwta/lane_wm.py`, `runs/lane_busy_wm/`).

Earlier scenarios (corner, exit lane, the blocked lane in `lwta/scout_closing*.py`) are in the repo and
the decision log; none is reported. The blocked lane came out of every deliverable on Dec 7 (An).

## Status (as of Dec 7): the blind turn, scene A7, is the main road
- **Where it stands: both learned parts work together on A7.** The model-based driver passed
  (Dec 6). The request policy trained with it met 1 of 3 bars on its first test (1,000 episodes)
  and 3 of 3 on a second, larger test of the same runs (4,000 episodes, Dec 7). **Always report
  the two tests together**, and say the gain is small (+0.13 ± 0.04 at the lowest price, where
  free answers are worth +0.31). Every deliverable leads with this: `README.md`,
  `out/submit/paper.tex`, the talk page and slides in `docs/talk/`, and the phone pitch script
  `docs/talk/pitch.html` (also a private artifact on claude.ai). The Dec 4 result with the
  hand-written careful driver is supporting evidence.
An wants blind-turn scene A7 (`lwta/turn.py`, `scene_config()` in `scripts/collect_turn.py`) as the
main road, not the commute lane described above. **Read `docs/HANDOFF.md` first**; it has the
state, the next steps, the seeds used and the commands.
- **Model-based driver for A7: PASS on fresh seeds** (46,000,000+, 1,000 episodes, asking free).
  The risk-line driver goes when the world model (`runs/wm_a7b`) puts the crash risk of going now
  under 10%; its approach to the line is hand-written (`scripts/risk_turn.py`). Never asking it
  beats the bold driver by +0.30; it gains +0.31 from asking; 0.5% crashes per crossing against
  the careful hand-written driver's 2.4%. It trails that driver by 0.21 when both ask.
- **The full planner fails as a driver on A7** (crashes more with answers, gains nothing).
- **Room for a good asker: PASS on tuning seeds** (7,906,000+). With the risk-line driver
  (`RiskLineDriver`, `lwta/planner.py`) the cheating rule beats never asking by +0.44 with 0.7
  questions an episode (`scripts/room_turn.py`).
- **Talk page (Dec 7 talk), on disk only, ignored by git since Dec 7:** `docs/talk/index.html`, a recorded A7 episode replayed three ways and
  the research below it; numbers come from the saved runs (`scripts/talk_data.py`). The wording is
  a draft for An to rewrite. How to regenerate it is in `docs/HANDOFF.md`.
- **Request policy with the risk-line driver: tuning PASS, real test NOT passed** (Dec 6, seeds
  47,000,000+, 1 of 3 bars; `scripts/risk_learner.py report`). At 2 / 4 / 8 units it beats never
  asking by +0.09 ± 0.07 / +0.05 ± 0.07 / 0.00 and random asking at its rate by +0.19 / +0.16 /
  0.00, with 6.4 / 3.0 / 0.0 questions; no extra crashes. A second, larger test of the same
  runs passed on Dec 7 (below).

- **Second test of the Dec 6 request policy (Dec 7 morning): PASS, 3 of 3 bars** on 4,000 unused
  episodes (seeds 48,000,000+, now used; bars committed before the run; `scripts/risk_learner.py
  report`). Over never asking +0.13 ± 0.04 / +0.07 ± 0.04 / 0.00 at 2 / 4 / 8 units; over random
  asking +0.21 / +0.18 / 0.00; over the best simple rule +0.11 ± 0.03 / +0.07 ± 0.04 / 0.00;
  6.5 / 3.1 / 0.0 questions; crashes 4.7% against 4.9%. **Always report both tests together**
  (first: 1,000 episodes, 1 of 3 bars), never the pass alone.

- **Taught request policy (Dec 7 night): tuning NOT passed, 1 of 4 bars, no real test run.** Started
  from a copy of the peeking rule, then PPO (`scripts/teach_turn.py`, runs `teach_A7R_s0,s1,s2`):
  +0.08 / +0.05 / -0.01 over never asking, no better than the Dec 6 runs. A third try in another
  session (`scripts/voi_turn.py`, uncommitted) lands in the same place. Seeds 48,000,000+ unused.
  Hindsight is in the three teaching entries of `docs/DECISIONS.md`.
- **Road A8 (started Dec 7, about 10:30, on An's request; unattended):** scene A7 with no cross
  traffic and the parked truck and van held still (`NO_CROSS` in `lwta/turn.py`, `LWTA_ROAD=A8`).
  The whole chain A7 went through, same bars, written in the newest entry of `docs/DECISIONS.md`
  before the run: `python scripts/road_a8.py run` (stops at the first bar missed; picks up where
  it stopped), progress with `python scripts/road_a8.py report`. Seeds 60 to 63,000,000+ and
  tuning 7,910,000 to 7,912,999. Not in any deliverable. Results go in that entry's Hindsight.
  **It stopped at the world-model gate at 11:41 (AUC 0.783, bar 0.80).** `python
  scripts/road_a8.py look` then ran the tuning-seed stages as looks; the driver's test and the
  request policy's test are held for An's decision (seeds 62 and 63,000,000+ unused).
  **The looks ended at 16:43, nothing is running:** the 6% line met the driver's bars, the room
  check's bar was met, and the request policy met its three tuning bars (+0.37 / +0.13 / 0.00
  over never asking, 1.6 / 1.3 / 0.0 questions, all to the truck). Tuning seeds after a missed
  gate: not a result, in no deliverable.
- **Road A9 (Dec 8): A8 plus cars waiting at the cross street's stop lines that can be asked**
  (`LWTA_ROAD=A9`), for An's paper extension (Wednesday night, Dec 9). Its look with hand-written
  rules missed its bar (1 of 2; `scripts/look_a9.py`). On An's call it ran once more with the
  model-based driver and **stopped at its waiting-car bar (03:20, NOT met): A9 is dropped**, no
  request policy was trained on it, its test seeds (66 and 67,000,000+) are unused. With that
  driver the west car is nearly as good as the truck (-0.08 +/- 0.05) but never better, so
  there is no reason to ask anybody but the truck. On A7 and A8 every car and the truck are
  connected (the truck always answers).
- **Road A8's driver's test (Dec 8, 03:23, An: "Yes, run A8"): NOT met, 2 of 3 bars.** The
  crash bar failed (6 crashes in 966 crossings against the careful driver's 0 in 981); the other
  two passed with room. **The request policy's test was not run** (seeds 63,000,000+ unused;
  62,000,000+ used). A8 is in no deliverable. A look at lower risk lines (tuning seeds 7,916,000
  to 7,919,999, used): the 4% line would hold all three bars but gains less; not acted on.
- **Road A11b (Dec 8 night): PASS end to end, the request policy's test 3 of 3 bars** (2,000
  episodes, seeds 73,000,000+, used, once). A8 with no van, uncut distances and an empty lane
  that answers "no car" (`CLEAN_TURN`, `LWTA_ROAD=A11b`, model `runs/wm_a11b`, 8% line). Over
  never asking +0.45 +/- 0.05 / +0.34 +/- 0.04 / +0.12 +/- 0.02 at 2 / 4 / 8 units, 1.0 / 0.6 /
  0.2 questions, 84% to the truck; crashes 0.8% against 1.1%. **Report with it:** A11's first
  try stopped at its driver's test, the gate's bar was moved to hidden-lane steps before A11,
  and it is the sixth road tried after A7. **An, Dec 9: A11b replaces A7 as the one road the deliverables report;** `README.md` and `out/submit/paper.tex` (draft, with a new `fig_turn.png` from `scripts/fig_turn.py`) were rewritten for A11b on Dec 9, with A7 and the roads between kept as a short history; A11b's models and saved episodes are force-added to git. The slides were rebuilt for A11b on Dec 9 for the Canvas upload (`out/submit/slides.pdf`; the deck as presented is `slides_a7_as_presented.pdf`); the talk page and pitch still show A7. Seeds 70 to 76,000,000+ and tuning 7,922,000 to 7,924,999 are
  used. Top entry of `docs/DECISIONS.md`. The investigation below ran and is logged there too.
- **Why A8 to A10 fell short is an open investigation (Dec 8, An's request): read
  `docs/INVESTIGATE_A8_A10.md`.** Checked so far: the van hides cars 38 to 59 m away from the
  truck, so the truck's "no car" covers about 45 m; never asking crosses almost only when an
  oncoming driver slows for it. Not started beyond that.
- **Road A8, second try with the 4% line (Dec 8, An: "Yes, run it all"; An finds A7's traffic
  unrealistic and wants A8 without the extras): STOPPED at 10:57 at the request policy's tuning
  score, NOT passed (2 of 3 bars); nothing is running.** `LWTA_ROAD=A8b python
  scripts/road_a8.py run`, log `runs/turn/a8b_chain.log`. The driver's test passed (seeds
  68,000,000+, used) and the room check's bar was met. The request policy beats never asking
  by +0.37 / +0.30 / +0.11 and the best simple rule at all three prices, 93% of questions to
  the truck, but **misses the crash bar: 0.6% of crossings against never asking's 0.1%**. Its
  test was not run (seeds 63,000,000+ unused). Tuning seeds only: not a result, in no
  deliverable. Top entry of `docs/DECISIONS.md`. What is done next is An's decision.
- **Road A10 stopped at its price check (Dec 8, 04:19, NOT met), nothing trained:** at no price
  does asking the west car alone clearly beat both the truck alone and never asking. The room
  check's bar was met. Training past the check is An's call; nothing is running.
- **Road A10 (Dec 8, started 04:03; An's idea, An picked "3 times"):** road A9 with the truck's
  message at three times the bits (`LWTA_ROAD=A10`), A9's model and 12% line, a look on tuning
  seeds 7,920,000+. `LWTA_ROAD=A10 python scripts/road_a8.py look` (log
  `runs/turn/a10_chain.log`): room check, a price check, then the request policy with a fourth
  bar on whom it asks. Bars in the "Road A10" entry of `docs/DECISIONS.md`. Both fresh-seed
  tests (66 and 67,000,000+) are held for An. The paper would need a reason for the price that
  stands without the result.
- **Slides:** `docs/talk/slides.html` (on disk only), PDF at `out/submit/slides.pdf`; paper draft
  `out/submit/paper.tex` (never compiled; An compiles in Overleaf).

## Status of the commute lane (as of Nov 26)
Results and every failed attempt are in `docs/DECISIONS.md` (newest first). `docs/RESULTS.md`
and `docs/RESULTS_lane_friendly.md` are out of date.
- **Road check on the HighwayEnv lane: PASS** (seeds 450,000+). Knowing everything gains +1.70
  over never asking; free asking recovers 80% of it; knowing who to ask beats the best simple rule.
- **Learner on the HighwayEnv lane: PASS** (seeds 490,000+, 2,000 episodes per price, three runs).
  Over never asking +1.11 / +0.94 / +0.78; over random asking at its own rate +0.33 / +0.44 /
  +0.44; over the best simple rule +0.21 / +0.18 / +0.16. No crashes. Same result earlier on the
  fast lane (seeds 470,000+).
- **Weak spot:** 86-90% of its questions go to the next car ahead. It learned when to ask more
  than whom. It is still behind the rule that is told who will say yes.
- **Driver gap, open:** the assignment wants a model-based driver; ours is hand-written. Tried
  with gates written first: a pedal-level planner (2 to 4 points behind) and a manoeuvre planner
  (0.7 behind, `lwta/lane_planner.py`); neither crashes, neither passed, so neither drives.
- Seeds used for checks and tests: 430,000 to 490,000 blocks. Tuning: 7,000,000+.

Standing rules from An: no negative-result write-up; write pass/fail and commit before a run;
real tests run once on unused seeds; nothing pushed unless asked.

## Next steps
1. An rewrites the drafts in their own words: the paper (compile in Overleaf, check the two
   pages), the pitch script, the talk page.
2. Push when An says so (9+ commits were local on Dec 7).
3. Open research question: the request policy learned how much to ask more than when. Three
   ways of training it reached the same gain, so the next idea is to change the prices or the
   road, with bars written first.

## Commands
```
pip install -r requirements.txt
python scripts/check_lane_busy.py 450000 2000 hw      # road check, rules only (HighwayEnv lane)
python scripts/collect_lane.py <episodes> busy        # world-model data to runs/lane_busy_data/
python scripts/train_lane_wm.py 0 3000 busy           # world model the learner reads
python scripts/train_lane_ppo.py busyw_s0 300 0       # request policy (also s1 1, s2 2)
python scripts/eval_lane_ppo.py busyw_s0,busyw_s1,busyw_s2 2000 490000 hw   # the learner's test (~6 h)
python scripts/gate_lane_planner.py 7000000 480       # manoeuvre planner against the driver (tuning seeds)
```
