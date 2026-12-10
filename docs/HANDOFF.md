# Handoff: blind turn (updated Dec 9, 2026)

## State on Dec 9 (read this first; everything below it is the Dec 7 state, kept for the record)
- **Road A11b is the one road every deliverable reports** (An, Dec 9). It replaced A7. A11b is the
  blind turn with no cross traffic, no van, uncut distances and an empty lane that answers "no
  car" (`CLEAN_TURN` in `lwta/turn.py`, `LWTA_ROAD=A11b`, model `runs/wm_a11b`, 8% line).
- **It passed end to end on Dec 8**: gate, driver's test (seeds 76,000,000+), room check, request
  policy tuning and test (2,000 episodes, seeds 73,000,000+): +0.45 ± 0.05 / +0.34 ± 0.04 /
  +0.12 ± 0.02 over never asking, 1.0 / 0.6 / 0.2 questions, 84% to the truck. Numbers, limits
  and the decision are the top entries of `docs/DECISIONS.md`.
- **Always say with it:** it is the fifth version of the road (A7, A8, A9, A10 before it), A11's
  first run stopped at its driver's test, the world-model gate was narrowed to hidden-lane steps
  before A11, and the policy learned when to ask more than whom.
- **Deliverables:** `README.md` (pushed Dec 9, with A11b's models, saved episodes and
  `docs/fig_turn.png`); `out/submit/paper.tex` and `fig_turn.png` (ignored by git; a draft for An
  to rewrite and compile in Overleaf; two pages plus Appendices A to D). The slides, talk page
  and pitch still show A7 and were left alone.
- **Seeds used:** 60 to 62, 64, 65, 68 and 70 to 76,000,000+; tuning 7,906,000+ and 7,910,000 to
  7,924,999. **Unused and held: 63, 66 and 67,000,000+.**
- **Print the tables:** the four `report` commands in the README, with `LWTA_ROAD=A11b`.
  The figure: `scripts/fig_turn.py`.
- Nothing is running.

# The Dec 7 handoff: blind turn A7

## State on Dec 7 (read this first)
- **Both learned parts work together on A7.** Driver: PASS (Dec 6, below). Request policy with
  the risk-line driver: first test 1 of 3 bars (1,000 episodes, seeds 47,000,000+), second test
  of the same three runs 3 of 3 (4,000 episodes, seeds 48,000,000+, bars committed before the
  run). Over never asking +0.13 ± 0.04 / +0.07 ± 0.04 / 0.00 at 2 / 4 / 8 units.
  `python scripts/risk_learner.py report` prints all of it.
- **Rule:** the two tests are reported together everywhere, and the gain is called small.
- **Every deliverable leads with that result:** `README.md`; `out/submit/paper.tex` (never
  compiled, An compiles in Overleaf); the talk page `docs/talk/index.html`; the 12 slides
  `docs/talk/slides.html` and `out/submit/slides.pdf`; the phone pitch script
  `docs/talk/pitch.html` (private artifact on claude.ai, graduate tone, about 620 spoken words, 4:45 at 150 words a minute).
  After a change to the saved runs: `python scripts/talk_data.py`, then rebuild the PDF (below).
- **Not reported any more:** the blocked lane (An, Dec 7). The taught policy and the
  value-of-a-question try did not pass tuning and were never tested.
- **Left:** An rewrites the drafts in their own words; push when An says so; the open question
  is the policy's timing (it learned how much to ask more than when).
- **Running since Dec 7, about 10:30: road A8** (scene A7 with no cross traffic and the parked
  truck and van held still), the whole chain A7 went through, unattended, started on An's request.
  Bars, seeds and the prediction: newest entry of `docs/DECISIONS.md`. Progress:
  `python scripts/road_a8.py report` (or `runs/turn/a8_chain.log`); it stops at the first bar
  missed, and `python scripts/road_a8.py run` picks up where it stopped (after a reboot too).
  Nothing in the talk, the paper or the README depends on it. When it ends: fill the entry's
  Hindsight, and decide with An whether any of it is reported.
  **Dec 7, 11:41: it stopped at the world-model gate** (AUC 0.783, bar 0.80). Since then
  `python scripts/road_a8.py look` runs the tuning-seed stages as looks (line, room check,
  request policy trained and scored on tuning seeds). **Held for An's decision:** the driver's
  test (seeds 62,000,000+) and the request policy's test (63,000,000+); both unused.
  **Dec 7, 16:43: the looks are done, nothing is running.** The 6% line met the driver's three
  bars, the room check's bar was met (unit price 0.0481), and the request policy met its three
  tuning bars: +0.37 +/- 0.08 / +0.13 +/- 0.07 / 0.00 over never asking at 0.096 / 0.192 / 0.385,
  with 1.6 / 1.3 / 0.0 questions, all to the truck. Looks on tuning seeds after a missed gate,
  not results. Tables: Hindsight of the newest entry of `docs/DECISIONS.md`.
- **Road A9 (Dec 8, 01:00): A8 plus cars waiting at the cross street's stop lines** (`WAITING`
  in `lwta/turn.py`, `LWTA_ROAD=A9`), built on An's "Go train it" for the paper extension
  (Wednesday night, Dec 9). Its look with hand-written rules (`scripts/look_a9.py`, seeds
  7,915,000+, used) **missed its bar, 1 of 2**, so by the rule committed before the run nothing
  was trained. An chose to try it once more with the model-based driver
  (`LWTA_ROAD=A9 python scripts/road_a8.py look`, 01:45 to 03:20). **It stopped at its
  waiting-car bar, NOT met, and A9 is dropped:** the rule that knows the answers sends waiting
  cars 6% of its questions (bar 15%), and the west car alone is not better than the truck alone
  (-0.08 +/- 0.05). No request policy was trained on A9. Model `runs/wm_a9` (gate AUC 0.786,
  missed), line 12%, room check met; test seeds 66 and 67,000,000+ unused, tuning 7,913,000 to
  7,914,999 used. Table and a what-if for a pricier truck message (arithmetic only, An's
  question): Hindsight of the "Road A9 again" entry of `docs/DECISIONS.md`.
- **Road A8's driver's test (Dec 8, 03:23, on An's "Yes, run A8"): NOT met, 2 of 3 bars**
  (`python scripts/road_a8.py tests`, log `runs/turn/a8_chain.log`, seeds 62,000,000+, used).
  Never asking beats the bold driver by +0.74 +/- 0.18 and asking gains +0.63 +/- 0.08, but
  the crash bar failed: 6 crashes in 966 crossings (0.6%) against the careful driver's 0 in
  981. **The request policy's test was not run** (seeds 63,000,000+ unused); A8's request
  policy stays a tuning-seed look. Hindsight of the "A8's two held tests" entry.
- **A look at lower risk lines on A8 (Dec 8, 04:03, tuning seeds 7,916,000 to 7,919,999, used;
  no test):** 4,000 episodes a line, files `runs/turn/a8_low_line_*.json` and `.log`. The 6%
  line crashes in 0.5% of crossings when asking (so the test's miss was real); the 4% line
  holds all three bars (0.1%) but gains 0.18 less from asking. Not acted on.
- **Investigating why roads A8 to A10 fell short (An asked for it on Dec 8):** the brief for a
  fresh session is `docs/INVESTIGATE_A8_A10.md`: what failed, what is checked, what is still a
  guess, the open questions and the rules. Three small replay scripts back its checked claims
  (`scripts/look_a8b_crashes.py`, `look_a8b_truck_view.py`, `look_a8b_never.py`). Not started.
- **Road A8, the second try with the 4% line (An: "Yes, run it all"), STOPPED at 10:57 on
  Dec 8 at the request policy's tuning score: NOT passed, 2 of 3 bars; nothing is running.**
  `LWTA_ROAD=A8b python scripts/road_a8.py run`; log `runs/turn/a8b_chain.log`, tables with
  `LWTA_ROAD=A8b python scripts/risk_learner.py report`. The driver's test met its three bars
  (seeds 68,000,000+, used: no crashes, asking gains +0.46 +/- 0.06). The room check met its
  bar (tuning 7,921,000+, used; unit price 0.0274). The request policy (runs
  `night_A8bR_T2_s0,s1,s2`) beats never asking by +0.37 / +0.30 / +0.11 and the best simple
  rule by +0.10 / +0.23 / +0.11 at 2 / 4 / 8 units, with 1.7 / 1.1 / 0.9 questions, 93% to the
  truck. **It missed the crash bar: 0.6% of crossings against never asking's 0.1%** (a wrong
  "clear" from the truck in about 1 episode in 100; it did not learn to check with the hidden
  lane). **Its test was not run; seeds 63,000,000+ are unused.** A8 is in no deliverable; the
  passed result is still A7's. Top entry of `docs/DECISIONS.md`. An said A7's traffic is not
  realistic; A9 and A10 are set aside. What is done next is An's decision.
- **Road A10 STOPPED at its price check at 04:19, NOT met; nothing was trained.** At no price
  does asking the west car alone clearly beat both asking the truck alone and never asking
  (2 units: +0.07 +/- 0.09 and +0.14 +/- 0.11). The room check's bar was met. Tuning seeds
  7,920,000+ used. Whether to train past the check is An's decision; to do it, the chain needs
  the stop lifted by hand (it stops at the same check again). Hindsight of the "Road A10" entry.
- **Road A10 (started 04:03; An's idea, An picked "3 times"):** road A9 with the truck's
  message at three times the bits (`DEAR_TRUCK` in `lwta/turn.py`, `LWTA_ROAD=A10`). It drives
  with A9's model and 12% line, so it is a look on tuning seeds (7,920,000+).
  `LWTA_ROAD=A10 python scripts/road_a8.py look`; log `runs/turn/a10_chain.log`, state
  `runs/turn/a10_state.json`. Stages: room check, a price check (missed: stop), the request
  policy (three runs, about 4 h 40), scored with the Dec 4 three bars and a fourth on whom it
  asks. Bars and their reasons: the "Road A10" entry of `docs/DECISIONS.md`; the result goes in
  its Hindsight. The driver's test (66,000,000+) and the request policy's test (67,000,000+)
  are held for An: `LWTA_ROAD=A10 python scripts/road_a8.py tests`.


## Goal
The assignment wants a model-based driver plus an RL request policy, with baselines (never ask,
ask everyone, random, learned) over a range of prices. An wants blind-turn scene **A7** as the main
road. Until Dec 6 its driver was hand-written (`LineDriver`), which does not meet the assignment.

## Where it stands
As of Dec 6, everything was committed on `main` and nothing was pushed. Numbers and
reasons for every step are in the nine newest entries of `docs/DECISIONS.md`.

- **A7** = the connected blind turn with 1.5x hidden-lane traffic, no willingness switching, always
  blind. Config: `scene_config()` in `scripts/collect_turn.py` (reads `runs/turn/night_plan.json`).
- **World model for A7:** `runs/wm_a7b/wm_{0,1,2}.pt`, trained on 4,000 episodes with 26,785
  "go now" labels (`runs/turn_a7_data_cf`). Its gate stood at 3 of 4 (ranks risky moments well,
  AUC 0.868; too cautious at a 5% line).
- **The full planner fails as a driver.** It crept past the line into the road (44% crashes). With
  a rule against that it matches the hand-written never-asker but crashes more with answers and
  gains nothing. Its scoring of "wait, then go" plans is the weak part; nothing taught it that.
- **The risk-line driver passes (Dec 6, seeds 46,000,000+, 1,000 episodes, asking free).** It
  approaches like the hand-written driver (go to 8 m before the line, creep to 1 m before it, then
  stop) and goes when the model's imagined crash risk for going now, read from the most worried of
  the three copies, is under 10%. Code: `scripts/risk_turn.py`, `go_risk(..., worst=True)` in
  `scripts/gate_turn_wm.py`.

  | driver | score | arrive | crash | timeout |
  |---|---|---|---|---|
  | hand, bold, never asks | -0.71 | 78% | 21.3% | 1% |
  | hand, careful, never asks | -1.07 | 56% | 0.8% | 43% |
  | hand, careful, asks everyone | +0.11 | 92% | 2.3% | 6% |
  | risk-line, never asks | -0.41 | 79% | 3.1% | 18% |
  | risk-line, asks everyone | -0.10 | 84% | 0.4% | 16% |

  Bars: never asking minus bold +0.30 +/- 0.17 (pass); gain from asking +0.31 +/- 0.08 (pass);
  crashes per crossing 0.5% against 2.4% (pass). Asking, it trails the careful driver by 0.21 +/- 0.08.
- **Limits to state wherever it is described:** only the decision to go is the model's, the
  approach is hand-written; the line and "most worried copy" were picked on tuning seeds; one
  fresh run; asking was free and followed the hand rule; asking is worth +0.31 to it, about a
  quarter of what it is worth to the careful driver (+1.18).

## Next: a request policy trained against the risk-line driver (An approved the three-part plan on Dec 6)
1. **Driver class: DONE (Dec 6, newest DECISIONS entry).** `RiskLineDriver` in `lwta/planner.py`
   keeps its own model state and always shows its model a price of 0 (the price is in the
   observation and does move this model: 4 of 16 control episodes changed). Switch it on with
   `"risk_driver": true` in the scene (`PPO_SCENE` for training; `scripts/check_turn.py` and
   `scripts/eval_turn_ppo.py` read the same key). It reproduces the saved passing run row for row
   (240 of 240), and `python scripts/eval_turn_ppo.py smoke risk` gives 16 of 16 at two prices.
   Training costs 98 s an update in setup T2 (5 workers): 300 updates is about 8 hours a run.
2. **Room at a price: DONE, bar MET 3 of 3 (Dec 6, tuning seeds 7,906,000+; newest DECISIONS entry).**
   With the risk-line driver the cheating rule beats never asking by +0.44 +/- 0.06 with 0.7
   questions an episode, and stops paying only at a price of 0.34. Asking everyone stops paying at
   0.0068. Lead over never asking at 2 / 4 / 8 times that: +0.43 / +0.41 / +0.37; at the old A7
   test prices (0.065 / 0.13 / 0.26): +0.36 / +0.27 / +0.10. Read it again with
   `python scripts/room_turn.py report runs/turn/room_a7.json`. Tuning seeds: not a paper result.
   An chose 2, 4 and 8 units (0.0136 / 0.0272 / 0.0543) and said to chain the real test.
   Background: asking is worth +0.31 free. The A7 prices
   (`levels["A7"]`: 0, 0.0325, 0.0649, 0.1298, 0.2597, 0.5194; the learner was tested at the
   middle three) were set for the hand-written drivers. Before any
   training, run the rules (never, everyone, truck then lane, random, the cheating rule) with the
   risk-line driver over prices on tuning seeds, as `scripts/check_turn.py` does for the hand
   driver, and set prices where a good asker beats never asking. If no price leaves room, say so
   to An before training anything.
3. **Train and test: DONE Dec 6. Tuning passed (3 of 3 bars); the one real test did NOT pass
   (1 of 3, seeds 47,000,000+, now used).** On the test the learner beats never asking by
   +0.09 ± 0.07 / +0.05 ± 0.07 / 0.00 at 2 / 4 / 8 units and random asking at its rate by +0.19 /
   +0.16 / 0.00, with 6.4 / 3.0 / 0.0 questions an episode; the cheating rule gets +0.45 with 0.7.
   No more crashes than never asking (3.8% against 3.6% per crossing). It learned to ask often
   when asking is cheap, not to time one question. Numbers and the prediction check are in the
   hindsight of the Dec 6 learner entry in `docs/DECISIONS.md`. **The next try is not started: it
   is decided with An** (no negative-result write-up). The talk page shows the Dec 4 result first
   and this test second, marked as not met. How it was run:
   `python scripts/risk_learner.py run chain` trains three runs (`runs/ppo/night_A7R_T2_s0,s1,s2`,
   300 updates, logs in `runs/ppo/night_A7R_T2_s*.out`, 5 to 8 hours), scores them on the room
   check's episodes (tuning seeds 7,906,000+, about 1 hour), and on a pass there runs the real
   test once on seeds 47,000,000+ (about 2 hours). Output: `runs/turn/risk_learner.log`. Read the
   tables with `python scripts/risk_learner.py report`. Run again after a reboot: it skips
   finished runs and saved scores, but a half-trained run starts over.
   **No pass on tuning seeds:** no real test; An sees the table and the next try is decided with An.
4. Then README, 2-page paper, slides. **An presents Dec 7 at 12:00**, science-fair style: a booth with a
   laptop for 25 minutes and a 5-minute pitch for the professor (outline: `docs/SLIDES.md`).

## The talk page (`docs/talk/`, built Dec 6 for the Dec 7 talk)
**Kept out of the repo since Dec 7** (An: not part of the assignment), with `docs/SLIDES.md`: both
are on An's disk only, ignored by git. The scripts that feed the page stay in the repo.

One static page An presents from: open `docs/talk/index.html` in a browser (works from disk, no
server, no network). Top screen: one recorded A7 episode (tuning seed 7906151, the middle price)
replayed three ways side by side. Below: the research sections. **All the wording is a draft for
An to rewrite.**
- `scripts/demo_turn.py 7906151 never,everyone,cheat[,learner] [run]` records the episode and
  writes `docs/talk/episodes.js`. Adding `learner` gives a fourth pane with a trained request
  policy (default run `night_A7R_T2_s0`). The `gif` argument is the older GIF output, unused.
- `scripts/talk_data.py` writes `docs/talk/results.js` from the saved runs: no number in the
  research sections is typed by hand. Run it again when the learner's scores exist
  (`runs/turn/night_B_A7R_verdict.json`, `night_T_A7R_verdict.json`) and the page shows them: the
  tuning score second and marked as tuning, a passed real test first.
- `stage.js` draws the replay, `paper.js` the tables and charts, `talk.css` the look. Keys on the
  top screen: Space pause, R restart, S speed. `?t=12` opens it paused at 12 s.
- `.claude/launch.json` (not in git) serves the folder for the app's preview pane.
- **Slides** (Dec 7, replaces the screenshots of the page): `docs/talk/slides.html`, 12 slides
  from the same `results.js` (`slides.js`, `slides.css`; `charts.js` holds the chart and number
  code both pages share; `turn.png` is the road picture on slide 2). Arrow keys move a slide at a
  time. The PDF for Canvas is `out/submit/slides.pdf`; to rebuild it, serve the folder and run
  `node docs/talk/print.mjs deck "http://localhost:8765/slides.html?t=40" out/deck out/submit/slides.pdf`
  (it also saves a picture of every slide to check), or open the page in Edge and print to PDF.

Open questions for An: whether the hand-written approach to the line is acceptable as
"model-based" to the professor; whether to confirm the driver once more on fresh seeds.

## Rules and gotchas
- Write the pass/fail and commit it before any run. Real tests run once, on unused seeds.
- Before a long run, ask An whether to chain the next step after a pass, and write its bar too.
- Nothing is pushed unless An asks. No "Co-Authored-By" or "Generated with" lines in commits.
- No negative-result write-up; the deadline is not a reason to stop looking.
- Use 50 to 60% of the machine (32 threads): 12 to 16 workers. (The road A8 chain uses 30: An
  said to use all the cores for it.)
- Use `.venv/Scripts/python.exe`. On Windows, run multiprocessing from a script file, never stdin.
- A reboot kills background runs; the reading scripts save only at the end.
- Seeds used:
  - 40,000,000+ world-model data; 41,000,000+ and 43,000,000+ gates
  - 42,000,000+ and 44,000,000+ planner readings; 45,000,000+ and 46,000,000+ risk-line readings
  - 7,901,000+ smoke; 7,903,000 to 7,905,999 tuning looks; 7,906,000 to 7,906,999 the room check
  - 47,000,000 to 47,000,999 the learner's real test (only runs after a tuning pass)
  - 48,000,000 to 48,003,999 the second test of the Dec 6 request policy (Dec 7: PASS, 3 of 3;
    report it together with the first test, never alone)
  - 30,000,000+ another worktree. Unused: 750,000+ and 49,000,000+.
  - 51,000,000 to 53,999,999: `scripts/voi_turn.py` (another session, uncommitted)
  - Road A8 (Dec 7): 60,000,000+ data, 61,000,000+ gate, 62,000,000+ the driver's test,
    63,000,000 to 63,003,999 the request policy's test (only runs after a tuning pass);
    tuning 7,910,000+ the line, 7,911,000+ the room check, 7,912,000+ the zero-shot look
- Timing: data with labels 8 min; world model 70 min (3 copies x 5 threads); gate 2 min; a
  1,000-episode reading 10 to 25 min.
- The Dec 6 tuning looks' scripts and rows are in `runs/turn/dec6_looks/` (not in git).
- The laptop (dual boot, see An's devices note) has no repo or packages; setting it up needs An's
  go-ahead and a 16-episode match check before mixing results.

## Commands
```
python scripts/collect_turn.py 4000 runs/turn_a7_data_cf 40000000 16 cf     # data with go-now labels
python scripts/train_wm.py 0 20 5 runs/turn_a7_data_cf runs/wm_a7b          # one model copy (also 1, 2)
python scripts/gate_turn_wm.py report runs/turn/gate_a7b_wm.json            # the world-model gate
python scripts/risk_turn.py report runs/turn/risk_a7_worst.json             # the passing reading
python scripts/risk_turn.py run 1000 <unused seed> <out.json> 12            # a new reading
python scripts/road_a8.py report                                            # road A8: where the chain is
python scripts/road_a8.py run                                               # road A8: start it, or pick up where it stopped
LWTA_ROAD=A8 python scripts/risk_learner.py report                          # road A8: the request policy's tables
python scripts/talk_data.py                                                 # the talk page's numbers
python scripts/demo_turn.py 7906151 never,everyone,cheat                    # the talk page's replay
PLAN_WM="runs/wm_a7b/wm_*.pt" python scripts/plan_turn.py report runs/turn/plan_a7_nocreep.json   # the full planner
```
