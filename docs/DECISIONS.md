# Decisions

Newest first.

## 2026-12-09: The truck is described as waiting to turn left, not parked (An)
- **Context:** the paper, README and figure said "a parked truck". An: proposing a truck parked
  in a turn lane as a scenario is a bit silly; it should be a truck that is also waiting.
- **Choice (An):** wording only. The truck already stands in the opposite left-turn lane facing
  the crossing, as the Nov 2 proposal described it. No code or result changes.
- **Cost:** the truck never goes in the 30 s episode, so the text says it hides the lane "for
  the whole episode" and does not imply it moves. A truck that really turns would be a new road.

## 2026-12-09: The presentation slides are rebuilt for road A11b before the Canvas upload (An)
- **Context:** Canvas wants the presentation slides as a PDF. The deck presented on Dec 7 shows
  A7; the paper and README now report A11b. An: "adjust the slides to be accurate with the project".
- **Options:** (1) upload the deck as presented; (2) the same deck with A11b's numbers, replay and
  wording, and a line on the cover saying it was updated after the talk.
- **Choice (An):** (2).
- **Why:** the grader reads the slides next to the paper; two roads with different numbers would
  look like an error.
- **Cost:** the uploaded deck is not the one shown in class. The cover says so, and the deck as
  presented is kept (`out/submit/slides_a7_as_presented.pdf`; `docs/talk/*_a7.*`).
- **How:** `scripts/talk_data.py` reads another road's files when `LWTA_ROAD` is set
  (`LWTA_ROAD=A11b LWTA_UNIT=0.061168771898831104 LWTA_TEST_N=2000 LWTA_DRIVER_SEEDS="76,000,000+"`,
  plus `LWTA_WM` and `LWTA_LINE=0.08` for `scripts/demo_turn.py 7923661 never,everyone,cheat`).
  Hand-edited wording: the message table, the 8% line, the driver slide's headline (the driver
  no longer gets across as often as the bold one: 72% against 81%), and the conclusions' limits
  (when not whom; fifth version of the road; one check narrowed).
- **Evidence:** 10 slides exported and each looked at; no overflow reported by `print.mjs`.

## 2026-12-09: Road A11b replaces A7 as the one road the deliverables report (An)
- **Context:** A11b passed end to end on Dec 8 (entry below). A7 had a small gain (+0.13) and
  An finds its traffic unrealistic. The paper is due tonight.
- **Options:** (1) A11b leads and A7 is the second road; (2) A7 leads and A11b supports it;
  (3) A11b alone.
- **Choice (An):** (3). "A11b should replace A7 as we should primarily focus on one road."
- **Why:** one road fits two pages; A11b is the cleaner road and the larger effect.
- **Cost:** the paper, README and any reused talk material are rewritten around A11b. A7's two
  tests stop being the headline. The route to A11b (A7, then five roads that missed) still has
  to be stated wherever A11b is reported, because the road was picked after seeing the misses.
- **Hindsight:** pending.

## 2026-12-08: Road A11b, full 4,000-episode / 20-epoch world model after the bolder-cutoff look failed (An: "do B, and if that fails, then do A")
- **Context:** After A11 stopped at Bar 1 of its driver test (entry below), An asked to first
  check bolder cutoffs (16 / 20 / 24%) on the existing 14-epoch world model (`runs/wm_a11`) on
  already-used tuning seeds `7,922,000+` (option B), and if that failed, retrain A11's world
  model to full convergence (4,000 episodes × 20 epochs, option A).
- **Result of option B (tuning look, 1,000 eps each, seeds 7,922,000+, used; 5m 49s) — FAILED:**
  | cutoff | never asking | asking everyone | crashes/crossing (ask) | Bar 1 (vs bold) | Bar 2 (ask-never) | Bar 3 (crashes) |
  |---|---|---|---|---|---|---|
  | 16% | -0.515 (29% TO) | +0.255 (4% TO) | 0.5% | +0.07 +/- 0.16 (pass) | +0.77 +/- 0.08 (pass) | FAIL (0.5% vs 0.0%) |
  | 20% | -0.411 (6% TO) | +0.321 (2% TO) | 1.4% | +0.17 +/- 0.17 (pass) | +0.73 +/- 0.12 (pass) | FAIL (1.4% vs 0.0%) |
  | 24% | -0.606 (3% TO) | +0.029 (1% TO) | 8.2% | -0.02 +/- 0.17 (pass) | +0.64 +/- 0.13 (pass) | FAIL (8.2% vs 0.0%) |
  The under-trained 14-epoch model's safe and unsafe risk distributions overlapped between 12%
  and 16%, so no cutoff on it held all three bars with margin.
- **Choice (option A, per An's instruction):** `LWTA_ROAD=A11b python scripts/road_a8.py run`.
  Identical road (`CLEAN_TURN`), with the full **4,000 episodes × 20 epochs** world model
  (`runs/wm_a11b`) and line grid `4 / 6 / 8 / 10 / 12 / 16%`.
- **Stages, bars and seeds (same bars as A11, none loosened, stops at first bar missed):**
  1. *Data and world model:* 4,000 episodes (seeds 74,000,000+), three copies, 20 epochs.
  2. *Gate:* 1,000 episodes (seeds 75,000,000+), hidden-lane AUC >= 0.80 (overall AUC reported).
  3. *Line pick:* 1,000 episodes (new tuning seeds 7,924,000+), lines 4 / 6 / 8 / 10 / 12 / 16%.
  4. *Driver's test:* 1,000 episodes (fresh seeds 76,000,000+), Dec 6 three bars.
  5. *Room check:* 1,000 episodes (unused tuning seeds 7,923,000+), Dec 6 bar.
  6. *Request policy, tuning:* 3 runs, T2 (10 workers/run = 30 cores, 180 updates), Dec 4 three
     bars on the room check's 1,000 episodes.
  7. *Request policy, fresh test:* 2,000 episodes (unused fresh seeds 73,000,000+), Dec 4 three
     bars, once.
  Held blocks 63, 66 and 67,000,000+ remain untouched.
- **Cost:** ~3.5 to 4 hours total (~65 min WM, ~20 min gate/line/driver/room, ~2 h PPO, ~25 min
  test). If it passes, it is a second-try pass on A11 and reported alongside the first try's
  under-trained-model stop.
- **Prediction:** Full 20-epoch training sharpens calibration (`val go` ~0.055 like A8), letting
  a 6–10% line hold 0.0% crashes while cutting timeouts enough to clear Bar 1 cleanly.
- **Hindsight (Dec 8, 23:15): PASS — ALL SEVEN STAGES AND EVERY BAR MET END TO END.** Numbers
  from `runs/turn/a11b_*.log` and `runs/turn/night_{B,T}_A11bR_verdict.json`.
  - *Gate (seeds 75,000,000+, used):* **MET.** Hidden-lane AUC **0.888** (bar 0.80; A7's model
    0.828). On all sampled steps 0.788, which is under the 0.80 the gate asked for on A8 (0.783
    there); the bar was moved to hidden-lane steps before A11 ran (entry below). Of 1,501 steps
    called safe, 0.0% crash; it calls safe 61.8% of the careful driver's safe goes (49.3% on A11).
  - *Line pick (tuning 7,924,000+, used):* 4 / 6 / 8% met the three bars, 10 / 12 / 16% did not;
    8% picked (asking everyone +0.276).
  - *Driver's test (seeds 76,000,000+, used, 8% line):* **MET, 3 of 3.** Never asking minus the
    bold driver +0.07 +/- 0.15; asking everyone minus never asking +0.73 +/- 0.08; crashes per
    crossing asking everyone 0.0% against the careful driver's 0.0%. Never asking times out in
    28% of episodes. It trails the careful driver by 0.07 +/- 0.03 when both ask.
  - *Room check (tuning 7,923,000+, used):* **MET, 3 of 3 prices**, unit price 0.06117. The
    peeking rule minus never asking +0.87 / +0.82 / +0.77, minus the best simple rule +0.34 /
    +0.49 / +0.60, with 0.7 questions: truck 41%, hidden lane 57%, car 3%.
  - *The run died at 19:39, as training started:* no error in `a11b_learner.log`, three empty
    training files, no process left. Cause not known. **Restarted at 20:15 on An's word ("Can you
    restart it?")** with the same command; it picked up at the request policy. Nothing changed
    in the code, the bars or the seeds. The first update took 60 s, so 180 updates are about 3 h.
  - *Request policy, tuning (Dec 8, 22:47; 1,000 episodes, seeds 7,923,000+, 3 runs × 180
    updates):* **PASS, 3 of 3 bars.** Crashes per crossing 0.45% learner vs 0.44% never asking
    (SE 0.26%). At 2 / 4 / 8 units (0.1223 / 0.2447 / 0.4894): over never asking `+0.50 +/-
    0.07` / `+0.37 +/- 0.06` / `+0.12 +/- 0.03`; over random at its rate `+0.43` / `+0.46` /
    `+0.23`; over best simple rule `+0.43` (random) / `+0.37` (never) / `+0.12` (never); 1.0 /
    0.6 / 0.2 questions (truck 86%, west 6%, lane 4%, east 4%, car 1%).
  - *Request policy, REAL TEST (Dec 8, 23:15; 2,000 fresh episodes, seeds 73,000,000+, now
    used, 3 runs, once):* **PASS, 3 of 3 BARS — every price passes every bar with wide margin:**
    | price | minus never asking | minus random at its rate | minus best simple rule | questions |
    |---|---|---|---|---|
    | 2 units, 0.1223 | **+0.45 +/- 0.05** | **+0.40 +/- 0.04** | **+0.37 +/- 0.05** (truck alone) | 1.0 |
    | 4 units, 0.2447 | **+0.34 +/- 0.04** | **+0.42 +/- 0.04** | **+0.34 +/- 0.04** (never asking) | 0.6 |
    | 8 units, 0.4894 | **+0.12 +/- 0.02** | **+0.22 +/- 0.03** | **+0.12 +/- 0.02** (never asking) | 0.2 |
    - **Bar 1 (crashes per crossing):** learner **0.76%** vs never asking **1.14%** (SE 0.29%) —
      asking makes the turn *safer* than never asking.
    - **Whom it asks:** truck 84%, west 6%, east 5%, lane 4%, car 1%. Even without being told
      the cross street is empty, it directs 84% of questions to the truck and beats "ask the
      truck only" by **+0.37** at 2 units by learning **when** to ask (1.0 vs 3.0 questions).
  - *Honest reporting note:* This is a second-try pass on road A11 after the first try stopped
    at Bar 1 of its driver test with a shorter-trained (2,500 eps × 14 epochs) world model, and
    the world-model gate was defined on hidden-lane steps before running (overall AUC 0.788
    reported beside 0.888). The finding on A11b is primarily **when** to ask (84% to the truck).
    Nothing in `README.md`, `out/submit/`, or `docs/talk/` has been changed; An decides whether
    A11b replaces A7 in the paper or supports it.
  - *A second read of the saved rows (Dec 9, another session; the numbers above recompute
    exactly):* four limits on the pass.
    1. "Safer than never asking" is too strong: 0.76% against 1.14% with an SE of 0.29% is no
       difference either way. The bar says not worse, and that is what was shown.
    2. At 4 and 8 units no simple asking rule pays, so the best simple rule there is never
       asking and bar 3 repeats bar 2. Only the 2-unit price sets it against a real asking rule.
    3. It gets about two thirds of the peeking rule's gain on tuning seeds (+0.50 of +0.74 at
       2 units; +0.37 of +0.57; +0.12 of +0.22), and the peeking rule asks the hidden lane 57%
       of the time where the policy asks it 4%. About 10% of its questions go to the two stop
       lines, where nobody is on this road. *Correction, Dec 9:* this item first said 43%
       (+0.50 of +1.17). That added the report's "cheating rule minus it" column to the
       policy's gain, but the column is the peeking rule minus the best simple rule
       (`night.py` line 201), not minus the policy. The room log gives +0.74 directly.
    4. A11b is the sixth road tried after A7 (A8, A8b, A9, A10, A11, A11b). The test is clean
       (fresh seeds, once, bars first), but the road was picked after seeing why the others
       failed, and whatever is written about it says so.

## 2026-12-08: Road A11 (B1), blind turn with no cross traffic and three defect fixes (every bar written before the run)
- **Context:** After the A8–A10 investigation (entry below), An chose option B1: fix the three
  environment/protocol defects found on A8 (the parked van blocking the truck's own view, the
  60 m distance clip, and silent empty hidden-lane broadcasts) and run the full chain end to end
  within ~3 to 4 hours.
- **The road (`CLEAN_TURN` in `lwta/turn.py`, `LWTA_ROAD=A11`):** road A8 (`NO_CROSS`: no cross
  traffic, parked truck held still, hand-written rules told the cross street is empty) plus:
  1. `p_second_occluder: 0.0` — no second parked van behind the truck, so the truck sees 100% of
     cars within its 60 m range (65 to 71 m from the stop line).
  2. `far_reports: True` — reported distances past 60 m are not clipped to 60 m.
  3. `lane_empty_reply: True` — a hidden-lane broadcast when no car is within 90 m replies
     "no car" (`EMPTY_REPORT`, 32-bit payload) instead of dropping the reply and leaving a stale
     car in the slot. `InformedDriver.reply_clear` reads a fresh empty lane reply as clear.
  - All three flags are off by default so earlier roads reproduce identically (checked before
    the run: 20/20 exact matches on A8b, 80/80 exact matches on A9; on 200 A11 smoke episodes,
    truck sees 209/209 cars within 60 m, 36 empty lane replies and 37 unclipped >60 m replies
    at t=0). Full smoke run of `scripts/road_a8.py` passed clean (`ROAD_SMOKE=1 LWTA_ROAD=A11`).
- **Speed adjustments (approved by An to fit ~3–3.5 h without weakening evaluation bars):**
  - Data: 2,500 episodes (down from 4,000), world model: 14 epochs (down from 20; A8 validation
    `go` loss flattened by epoch 12).
  - PPO request policy: 10 rollout workers per run (30 cores total instead of 15, keeping the
    exact same 12,290 steps per update) for 180 updates (down from 300).
  - Final fresh-seed test: 2,000 episodes (down from 4,000; twice A7's first test).
- **Stages and bars (`LWTA_ROAD=A11 python scripts/road_a8.py run`; stops at the first bar
  missed, each test once):**
  1. *Data and world model:* 2,500 episodes with go-now labels (seeds 70,000,000+), three copies,
     14 epochs, into `runs/wm_a11`.
  2. *World-model gate:* 1,000 episodes (seeds 71,000,000+). **Bar:** ranking AUC on hidden-lane
     steps (`~threat & ~sees_lane`) at least **0.80** (overall AUC reported beside it; justified
     by the investigation below showing `threat=True` crashes are 96.7% unobservable second
     cars). Missed: stop.
  3. *Risk line pick:* tuning seeds 7,922,000+ (1,000 episodes), lines 4 / 6 / 8 / 10 / 12%
     (most worried copy). Highest asking-everyone return among lines meeting all three driver
     bars. None kept: stop.
  4. *Driver's test:* 1,000 episodes, fresh seeds 72,000,000+, asking free. **Bars (Dec 6
     three):** never asking minus better hand-written never-asker > -0.25 (low end of 95% CI);
     asking everyone minus never asking > 0 (95% CI); crashes per crossing asking everyone not
     above careful driver's by more than 95% CI. Missed: stop.
  5. *Room check:* 1,000 episodes, tuning seeds 7,923,000+. **Bar (Dec 6):** at 2 of 3 prices
     (25 / 50 / 75% of best simple rule's break-even) the peeking rule beats never asking (low
     end > +0.10) and best simple rule (interval > 0). Missed: stop.
  6. *Request policy, tuning:* three runs, setup T2 (10 workers/run, 180 updates), scored on the
     room check's 1,000 episodes at 2 / 4 / 8 units. **Bars (Dec 4 three):** crashes per
     crossing not above never asking's by more than 95% CI; beats never asking and random at its
     rate at 2 of 3 prices; beats best simple rule at 2 of 3 prices. Missed: stop.
  7. *Request policy, fresh test:* 2,000 episodes, fresh seeds 73,000,000+, same three Dec 4 bars,
     once.
- **Seeds:** New blocks 70 to 73,000,000+ and tuning 7,922,000 to 7,923,999. Held blocks 63, 66
  and 67,000,000+ remain untouched.
- **Cost:** ~3 to 3.5 hours of machine time and the four fresh seed blocks. If it passes, An
  decides whether A11 replaces A7 in the paper or supports it.
- **Prediction:** Gate passes comfortably (~0.83–0.86 on hidden-lane steps). Driver's test
  passes (likely at 4% or 6% with near-zero crashes because the van blind spot is gone). Room
  check passes. Request policy tuning and test: likely pass on bars 2 and 3; bar 1 (crashes vs
  never asking) is the main watchpoint, now much more favorable because the truck's "no car"
  covers 65–71 m instead of 45 m.
- **Hindsight (Dec 8, 17:31; 51 min total): STOPPED at the driver's test, NOT met (2 of 3 bars).
  Nothing was trained on PPO; seeds 73,000,000+ and tuning 7,923,000+ remain unused.**
  - *World model (2,500 eps, 14 epochs, 32 min):* validation `go` loss was still falling at epoch
    13 (`0.071–0.073` across the 3 copies, vs `0.055` on A8's 4,000 eps × 20 epochs, which had
    2.3× as many gradient steps).
  - *Gate (1,000 eps, seeds 71,000,000+, used):* **MET.** Hidden-lane AUC **0.884** (bar 0.80;
    A7's model 0.861; up from A8's 0.825 and A7's 0.791). Overall AUC 0.758. Of 1,429 steps
    called safe (<5%), **0.0%** truly crashed, though it only called 49.3% of safe careful-driver
    goes safe (mean risk on non-crash steps 19.8%, under-converged).
  - *Line pick (1,000 eps, tuning 7,922,000+, used):* all five lines (4–12%) met all three bars,
    climbing monotonically to the top of the grid (`asking everyone`: -0.370 at 4% to -0.021 at
    12%, crashes 0.0–0.2%), so the chain picked 12%.
  - *Driver's test (1,000 eps, seeds 72,000,000+, used, 12% line, asking free):* **NOT met (2 of
    3 bars).**
    | | return | arrives | crashes | timeouts | crashes/crossing |
    |---|---|---|---|---|---|
    | bold hand-written driver | -0.525 | 81% | 19.0% | 0% | 19.0% |
    | careful driver, never asking | -1.417 | 39% | 0.0% | 61% | 0.0% |
    | careful driver, asking everyone | +0.329 | 97% | 0.0% | 3% | 0.0% |
    | risk-line driver (12%), never asking | -0.722 | 62% | 0.0% | 38% | 0.0% |
    | risk-line driver (12%), asking everyone | -0.093 | 86% | 0.0% | 14% | 0.0% |
    - **Bar 1 (FAIL):** never asking minus `hand/bold` `-0.20 +/- 0.16` (low end `-0.36`, needed
      `> -0.25`).
    - **Bar 2 (PASS):** asking everyone minus never asking `+0.63 +/- 0.07`.
    - **Bar 3 (PASS):** crashes per crossing `0.0%` vs `0.0%` (zero crashes in 860 crossings).
  - *Why bar 1 missed (checked on the logs):* two things combined. First, removing the van let
    the ego see further on its own, lifting `hand/bold` from `-1.05` (29% crashes on A8) to
    `-0.525` (19% crashes). Second, with half the gradient steps (2,500 eps × 14 epochs), the
    world model's predicted risks were still smeared high (19.8% mean risk on non-crash steps),
    so even the highest grid line (12%) was overly cautious (0.0% crashes, 38% timeouts never
    asking, 14% timeouts asking everyone — trailing the careful driver by 0.42).
  - *Where it stands:* stopped as written; room check and PPO did not run (seeds 73,000,000+
    and tuning 7,923,000+ unused). Next step is An's decision.

## 2026-12-08: Investigation — why roads A8, A8b, A9 and A10 fell short
- **Context:** An asked for a clean investigation (`docs/INVESTIGATE_A8_A10.md`) of why roads A8,
  A8b, A9 and A10 each missed a bar, whether they share one cause, and what options exist next.
  No models were trained, no roads or bars were changed, no deliverables were touched, and **no
  new seed blocks were spent** (all replays used already-spent tuning blocks 7,906,000+,
  7,914,000+, 7,916,000+, 7,921,000+ and spent gate/test blocks 47,000,000+, 61,000,000+,
  62,000,000+; held test blocks 63, 66 and 67,000,000+ remain untouched).
- **Is there one shared cause? (Checked.)** Two environment defects work together under all
  four roads, plus a third defect that specifically hit the world-model gate:
  1. **The truck's blind spot vs handicapped longer-range sources.** The van parked 3 m behind
     the truck hides oncoming cars 38 to 59 m from the truck, cutting its effective "no car"
     view from 60 m to ~45 m. After a 0.6 to 1.4 s reply delay, a 3 to 4 s turn needs ~60 to
     70 m of clear lane, so going 0.8 s after a truck "no car" truly crashes in **6.0%** of
     waiting moments on A8b and **6.2%** on A9 (against 0.6% / 0.0% if going instantaneously;
     200 episodes each, `fork_go` truth). Meanwhile, every source that *does* see past 45 m is
     handicapped by two settings in `lwta/env.py`:
     - **`far_reports` is `False` by default**, which clips every reported distance above 60 m
       to `dist = 1.0` (60 m). When the west car or hidden-lane broadcast sees a safe car 65 to
       80 m out, it reports it as a 60 m car, which the world model treats as unsafe (0.0%
       chance of going).
     - **A hidden-lane broadcast returns no reply at all (`None`) when no car is within 90 m**,
       leaving the lane slot empty or holding a stale prior car (43.5% of unanswered broadcasts
       on A8b, 58.6% on A9). The driver goes **0.0%** of the time when a broadcast goes
       unanswered (0 of 524 on A8b, 0 of 350 on A9).
     Together these make the truck the only source that regularly says "clear", so every road
     leans on the truck — causing blind-spot crashes on A8/A8b and starving the west car and
     hidden lane of value on A9/A10.
  2. **Only the first car in line is ever reported (`oncoming()[0]`), exposed once cross traffic
     was removed.** Whenever a visible oncoming car is within 20 m of the stop line, almost
     every crash on a go-now step comes from a *second* hidden car behind the truck/van that no
     neighbor can report.
- **Failure-by-failure findings (all checked on saved rows and replays; nothing left as a guess):**
  1. **A8 and A9 world-model gates missed (AUC 0.783 and 0.786 vs bar 0.80; A7 had 0.868) —
     CHECKED.**
     - *Not weaker models:* on the hidden-lane slice (`~threat & ~sees_lane`), A8 (**0.825**;
       **0.912** with fresh answers) and A9 (**0.826**; **0.928** with fresh answers) *beat* A7
       (**0.791**; **0.897** with fresh answers).
     - *Cause:* composition shift plus the unobservable second car. On A7 (`gate_a7b_wm.json`,
       300 episodes replayed), **53.5%** of sampled steps have a visible cross-traffic car
       (`threat & vis_cross`, AUC **0.885**), pulling total AUC to 0.868. On A8 and A9 moving
       cross traffic is gone, so the remaining `threat=True` slice (**33.4%** of A8 steps,
       **31.9%** of A9 steps) consists of visible oncoming cars only — where AUC is **0.668** on
       A8 and **0.674** on A9 (nearly identical to A7's **0.698** on that same slice, which was
       only 4.7% of A7's steps). Replaying 80 A8 gate episodes shows **176 of 182 (96.7%)**
       crashes on `threat=True` steps are caused by a hidden second/third car (`car[1]` or
       `car[2]`) behind the visible first car (`car[0]`). Because every neighbor only reports
       `car[0]`, those crashes cannot be observed even when asking everyone.
  2. **A8 driver test at the 6% line missed the crash bar (6 crashes in 966 crossings vs careful
     driver's 0 in 981; `runs/turn/risk_a8.json`) — CHECKED.**
     - Replaying all 6 crashes (and all 18 in `a8_low_line_06.json` plus 3 in
       `a8_low_line_04.json`):
       - **4 of 6 crashes** (`62000003`, `62000280`, `62000904`, `62000942`; 10/18 at 6% and
         2/3 at 4% in the 4,000-episode look): the truck reported "no car" while `car[0]` was
         58.5 to 68.1 m from the stop line (49.3 to 63.0 m from the truck: 3 hidden by the van
         within 60 m, 1 just past 60 m). Even though `ask_everyone` also queried the hidden
         lane, the driver went (risk 5.3 to 6.0%) **0.2 to 0.4 s before the pending lane reply
         arrived**.
       - **2 of 6 crashes** (`62000276`, `62000588`; 8/18 at 6% and 1/3 at 4% in the look): the
         driver went early on a **visible non-yielding car 22.5 to 26.2 m away going 13.3 to
         13.4 m/s** (risk 5.5 to 5.9%) **0.2 to 1.0 s before the pending lane reply arrived**
         with `yields=0`.
       - Because the careful driver never crashes on A8 (0.0% vs 2.4% on A7), the bar allows at
         most ~3 crashes in 1,000 crossings.
  3. **A8b request policy tuning score missed the crash bar (0.59% vs never asking's 0.12%;
     `room_a8b.json`, `night_B_A8bR_T2.json`) — CHECKED.**
     - *Crash replay (re-verified):* `look_a8b_truck_view.py` (63 of 148 cars within 60 m hidden
       by the van, 63/63 visible without it), `look_a8b_crashes.py` (50 crashes = 14 unique
       episodes; 13/14 after truck "no car" with `car[0]` 54 to 63 m from stop line hidden by
       the van, risk 3.3 to 4.0%; 14th on a 36 m truck report), and `look_a8b_never.py` (162 of
       175 never-asking goes had a yielding car waving it through, 18% timeouts).
     - *Reward economics (checked on saved rows):* not a training failure. Under the reward
       (-5 crash, bit cost), asking the truck only is nearly optimal. At 2 / 4 / 8 units
       (0.055 / 0.110 / 0.219), the trained policy beats `truck` alone by `+0.10 / +0.23 /
       +0.46`, beats `truck_then_lane` by `+0.31 / +0.70 / +1.44`, beats `truck_lane` by
       `+0.64 / +1.26 / +2.46`, and sits within **0.05 to 0.07** of the omniscient peeking rule
       (`cheat`) at every price. Even at price 0, `truck_lane` (+0.195, 0.0% crashes) earns less
       than `truck` (+0.253) because lane answers raise timeouts from 4.6% to 8.7%, and
       `truck_then_lane` (+0.304) still crashes **0.53%** because it only queries the lane when
       the truck *reports* a car. Removing 0.5% crashes saves ~0.03 return, while a single lane
       broadcast costs 0.13 / 0.25 / 0.51.
     - *Why asking the hidden lane alone is worth so little (-0.136 on A8b, -0.131 on A9, worse
       than never asking's -0.006 on A9) — CHECKED:* unanswered broadcasts never tell the driver
       the lane is clear (`p(risk < line) = 0.0%` on 524 A8b / 350 A9 instances; stale message
       left in slot 43.5% / 58.6% of the time), while non-yielding cars at 60 to 90 m clip to
       60 m (`mean_risk` 54.3% on A8b, 72.3% on A9; `p(go) = 0.0%`). On A9 this pushes timeouts
       from 9.9% (`never`) to 17.7% (`lane`), making `lane` alone worse than not asking.
     - *What the crash bar compares (checked):* lowering the line from 6% to 4% pushed `never`
       down to 0.12% crashes/crossing (1/818, only taking sure wave-throughs) while leaving
       `truck` at 1.89%, `truck_then_lane` at 0.53%, `policy` at 0.59% (cutting `truck` crashes
       by two-thirds while arriving 93% vs 82%), and `truck_lane`/`everyone`/`cheat` at 0.00%.
       For comparison, on A7 (10% line, 2nd test): `never` 4.90%, `truck` 5.18%, `policy`
       4.66%, `everyone` 1.14%. On A8 (6% line, tuning): `never` 2.05%, `truck` 1.64%, `policy`
       1.55%, `everyone` 1.14%.
  4. **A9 waiting-car bar missed (west alone minus truck alone: -0.08 +/- 0.05 on A9, -0.18 on
     A10; peeking rule 6% to waiting cars) — CHECKED.**
     - Three compounded reasons, all checked (300 tuning episodes, 141 with a west car; plus 98
       identical-state counterfactuals and `runs/turn_a9_data_cf`):
       1. *Longer view + 60 m clip (`far_reports=False`):* because `west` sees the full 80 m
          lane, it says "no car" far less often than the truck (**10.9%** vs **17.9%** of
          waiting moments; 0.0% crash even after 0.8 s delay). When a safe car is 60 to 80 m
          out (10.5% of fresh west steps in replay), `far_reports=False` clips it to 60 m, where
          the model gives **43.3% risk (0.0% chance of going)** (counterfactual on identical
          states: 31.1% risk vs 31.4% with no message).
       2. *Less training exposure & higher model risk on `west=empty`:* in `runs/turn_a9_data_cf`
          (first 4 shards), `west` is fresh in **15.9%** of steps vs `truck`'s **39.5%** (only
          present in half of episodes, and omitted from `truck_then_lane`). On 98 identical
          states, A9's model rates `west=empty` riskier than `truck=empty` (**19.2%** vs
          **17.2%**); in replay, fresh `west=empty` triggers `risk < 12%` less than half as
          often (**10.9%** vs **24.7%**), raising median go time from **3.2 s** to **4.8 s**,
          timeouts from 1.4% to 3.5%, and questions from 1.9 to 2.5.
       3. *Half-time availability:* the truck is always present and connected, while `west` is
          present in 50% of episodes. (Meanwhile `east` looks past the truck/van, clipping 10.1%
          and missing cars close behind the truck, crashing 1.2 to 2.0%.)
  5. **A10 price check missed (west alone never beats both truck alone and never asking at any
     price) — CHECKED.**
     - Direct consequence of (4): on A10's 494 west-present episodes, `west` alone earns less
       than `truck` alone even for free (+0.34 vs +0.52 over `never`) and spends more questions
       (2.6 vs 2.0; 432 vs 968 bits at 3x). By the price where 3x-cost `truck` drops below
       `west`, `west`'s 432 bits consume almost all of its +0.34 lead over `never`.
  6. **Does the van blind spot exist on A7, and does it touch A7's result? — CHECKED.**
     - Yes: on 200 A7 tuning episodes (7,906,000+), at t=0 s the van hides **56 of 161** cars
       within 60 m of the truck (38 to 60 m; 56/56 visible without it); at t=15 s (even after
       the van drifts ~2 m) it hides **105 of 455** (16 to 60 m; 104/105 visible without it).
     - Replaying all 79 unique crash episodes from A7's first test (`night_T_A7R_T2.json`): 71
       hit an oncoming car (7 cross traffic, 1 truck), 10 followed a fresh truck "no car", and
       **7 of 79** (~9% of unique crash episodes) involved a car within 60 m hidden behind the
       van.
     - It does **not** overturn A7's passed tests: both baselines and the learner share the same
       scene, and because A7's never-asking baseline crashes in 4.90% of crossings (2nd test),
       the learner's crash rate (4.66%) still stays below it.
- **Options for An (nothing built or started; An decides):**
  - **(a) Keep the paper on A7 (recommended before tomorrow night's Dec 9 deadline).**
    - *Reason:* A7 is the only road with a passed fresh-seed test (both tests reported together),
      and none of the A8–A10 defects invalidate A7's result.
    - *Cost:* 0 machine hours, 0 seeds spent; leaves full time to write and compile the 2-page
      paper in Overleaf.
  - **(b) Fix the geometry and message-protocol defects on a new road (A11) — only if An wants
    to spend another ~10 to 12 hours and fresh seeds (better suited after the paper deadline,
    unless An wants an overnight run tonight).**
    - *Changes, each justified purely on realism (standing without the result):*
      1. **Remove the second parked van (`p_second_occluder: 0.0`)** so the parked truck is the
         sole occluder (matching a real blind left turn without the truck's own sensor being
         blocked by a van behind it).
      2. **Turn on `far_reports: True`** (do not clip distances past 60 m to 60 m) and **let an
         empty hidden-lane broadcast reply "no car"** (instead of dropping the reply and leaving
         a stale car in the slot).
      3. *(Optional, to restore a genuine "which neighbor" choice without artificial 3x pricing):*
         set **`p_truck_connected: 0.5`** (matching `TurnEnv`'s own design: not every truck is
         connected) alongside waiting cross-street cars (`p_waiting: 0.5` or `1.0`) with
         `far_reports: True`, so the car genuinely has to pick between truck, waiting car, and
         hidden lane depending on who is present/connected.
      4. *(Gate note):* if gating on a no-cross-traffic road, gate the world model on
         hidden-lane steps (`~threat & ~sees_lane`, where A8/A9 already hit 0.825/0.826) rather
         than mixing in the unobservable-second-car `threat=True` steps, OR report both with the
         bar written first.
    - *Cost:* ~10 to 12 hours compute (data, 3 world models, driver test, room check, 3 PPO
      runs, 4,000-episode test) and fresh seed blocks; tight against a Dec 9 night deadline.
  - **(c) Run A8b's existing 4% policy on held test seeds (63,000,000+), or change the crash
    bar.**
    - *Not recommended:* on 4,000 episodes, a ~0.6% vs ~0.1% crash rate will fail the written
      bar clearly, wasting the seed block; loosening the bar post-hoc would have to be disclosed
      as such.
- **Choice:** pending An's decision.

## 2026-12-08: Road A8, a second try with the 4% line, end to end (An: "Yes, run it all")
- **Context:** 04:35. A9 and A10 both stopped at their checks (entries below). I proposed ending
  on A7; An: "I think A7 is not a realistic road though. We might not need all of the extras,
  but the fact still remains that the traffic doesn't make much sense here." So the road to
  report is A8, A7 without cross traffic and with the parked truck and van held still. On A8
  the 6% driver missed its crash bar on fresh seeds (6 crashes in 966 crossings against none),
  and the look that followed (4,000 tuning episodes a line) found the 4% line holding all three
  bars. I laid out the second try and what the paper must say about it; An: "Yes, run it all",
  the request policy's test included.
- **Options:** (a) the paper on A7 with a sentence on why A8 is the more realistic road; (b) A8
  with the 6% driver and the missed bar reported as missed; (c) a second try at 4%: a new
  driver's test, and the request policy trained again because it was trained with the 6%
  driver; (d) the request policy's test with the policies trained at 6% and the driver swapped.
- **Choice:** (c), An's. Not (d): a policy scored with a driver it was not trained with is a
  different experiment. `LWTA_ROAD=A8b python scripts/road_a8.py run` ("A8b" is road A8; the
  name keeps this try's files apart). A8's world model as it is (`runs/wm_a8`, gate AUC 0.783
  against 0.80, missed: An goes past it knowingly, as on A7).
- **Stages and bars, none loosened, each stage once:**
  1. *The driver's test:* 1,000 episodes, new seeds 68,000,000+, the 4% line, asking free. The
     Dec 6 three: never asking minus the better hand-written never-asker, low end of the 95%
     interval above -0.25; asking everyone minus never asking, interval above 0; crashes per
     crossing when asking everyone not above the careful driver's by more than the interval.
     Missed: stop, nothing is trained, the paper stays on A7.
  2. *Room check:* 1,000 episodes, new tuning seeds 7,921,000+, its Dec 6 bar. Missed: stop.
  3. *Request policy, tuning:* three runs, setup T2, trained with the 4% driver, scored on the
     room check's episodes at 2 / 4 / 8 units of the new unit price. The Dec 4 three: crashes
     per crossing not above never asking's by more than the interval; at 2 of 3 prices it beats
     never asking and random asking at its own rate; at 2 of 3 prices it beats the best simple
     rule. Missed: stop, the test is not run.
  4. *The request policy's test:* 4,000 episodes, seeds 63,000,000+ (A8's block, unused), the
     same three bars, once.
- **What a pass is and is not:** a pass of these bars on a second try. The paper has to say the
  6% driver failed its crash bar on a first test and the 4% line was picked afterwards on
  tuning episodes; that the world model missed its accuracy gate; that the cautious driver gains
  less from asking than the 6% one did (+0.46 against +0.60 on tuning episodes) and trails the
  careful hand-written driver; and, if the policy asks only the truck as it did at 6%, that the
  finding on this road is when to ask, not whom. If it passes, A8 leads and A7 supports.
- **Cost:** about 6 to 7 hours of the machine; seeds 68,000,000+ and 63,000,000+ are spent
  whatever comes out. This is the last experiment before the paper (my recommendation; the
  paper is due Wednesday night).
- **Prediction:** the driver's test passes (about one crash expected, three allowed). The room
  check is met. Tuning: 2 of 3 or 3 of 3, with smaller gains than at 6% because the cautious
  driver leaves less for a question to add. The test: passes at the lowest price; the middle
  price decides it, and I put that near even.
- **Hindsight:**
  - *Stage 1, the driver's test, Dec 8, 04:34: MET, 3 of 3 bars* (1,000 episodes, seeds
    68,000,000+, now used; the 4% line; asking free). Started 04:31.
    | | return | arrives | crashes | timeouts | crashes per crossing |
    |---|---|---|---|---|---|
    | bold hand-written driver | -0.949 | 72% | 27.5% | 0% | 27.5% |
    | careful driver, never asking | -1.400 | 40% | 0.0% | 60% | 0.0% |
    | careful driver, asking everyone | +0.428 | 98% | 0.0% | 2% | 0.0% |
    | risk-line driver (4%), never asking | -0.279 | 81% | 0.0% | 19% | 0.0% |
    | risk-line driver (4%), asking everyone | +0.180 | 92% | 0.0% | 8% | 0.0% |
    Bar 1, never asking minus the bold driver: +0.67 +/- 0.17. Bar 2, asking everyone minus
    never asking: +0.46 +/- 0.06. Bar 3, crashes per crossing when asking: 0.0% against 0.0%.
    Reported: asking everyone, it trails the careful driver by 0.25 +/- 0.05. Prediction (pass,
    about one crash): right, with none.
  - *Stage 2, the room check, 04:50: bar MET, 3 of 3 prices* (1,000 episodes, tuning seeds
    7,921,000+, now used). Asking everyone stops paying at 0.0274, so the prices are 0.055 /
    0.110 / 0.219.
    | rule (risk-line driver, 4%) | return | arrives | crashes per crossing | questions | stops paying at |
    |---|---|---|---|---|---|
    | never asking | -0.231 | 82% | 0.1% | 0 | |
    | truck alone | +0.253 | 94% | 1.9% | 2.3 | 0.128 |
    | hidden lane alone | -0.136 | 84% | 0.0% | 6.0 | 0.007 |
    | truck and hidden lane | +0.195 | 91% | 0.0% | 6.5 | 0.034 |
    | truck, then hidden lane | +0.304 | 94% | 0.5% | 4.4 | 0.063 |
    | everyone | +0.193 | 91% | 0.0% | 8.9 | 0.027 |
    | peeking rule | +0.286 | 93% | 0.0% | 0.8 | 0.333 |
    The peeking rule asks the hidden lane in 59% of its questions and the truck in 41%. At
    2 / 4 / 8 units it beats never asking by +0.43 / +0.35 / +0.18 and the best simple rule by
    +0.16 / +0.28 / +0.18.
  - *A worry, written 04:55 while the policy trains.* With this driver never asking crashes in
    0.1% of crossings, and asking the truck alone crashes in 1.9%: the truck's report is noisy
    and stops at 60 m, and a line this strict only goes when told the lane is clear, so a wrong
    "clear" from the truck is now where the crashes come from. The 6% policy sent every
    question to the truck. If this one does the same, it can miss the first Dec 4 bar (crashes
    not above never asking's) however much it gains. The bar stands as written; a policy that
    passes has to do what "truck, then hidden lane" does, or better. This moves my guess for
    stage 3 from likely to about even.
  - *Stage 3, the request policy's tuning score (10:57): NOT passed, 2 of 3 bars. The crash bar
    was missed. Stage 4, the test, was not run; seeds 63,000,000+ are still unused.* Training
    and scoring took 6 h 07, not the 4 h 40 I gave An.
    | price | minus never asking | minus random at its rate | minus the best simple rule | questions |
    |---|---|---|---|---|
    | 2 units, 0.055 | +0.37 +/- 0.07 | +0.51 +/- 0.07 | +0.10 +/- 0.04 (truck alone) | 1.7 |
    | 4 units, 0.110 | +0.30 +/- 0.07 | +0.53 +/- 0.07 | +0.23 +/- 0.05 (truck alone) | 1.1 |
    | 8 units, 0.219 | +0.11 +/- 0.06 | +0.53 +/- 0.07 | +0.11 +/- 0.06 (never asking) | 0.9 |
    Bars 2 and 3 pass at all three prices. Whom it asks: the truck 93%, the east car 5%, the
    hidden lane 1%. It arrives in 93% of episodes against never asking's 82%.
  - *Bar 1:* the policy crashes in 0.59% of crossings (50 of 8,412, three runs and three
    prices), never asking in 0.12% (1 of 818); the difference is above the interval the bar
    allows (0.47 against 0.29 points). By run and price (2 / 4 / 8 units): s0 1.4 / 0.6 / 0.5%,
    s1 0.6 / 0.5 / 0.4%, s2 0.5 / 0.5 / 0.1%. Eight of nine are above never asking's rate.
  - *Where the crashes are.* The 50 crashes are 14 of the 1,000 episodes, met again and again:
    five of them crash in 7 or 8 of the nine run-and-price pairs. 38 of the 50 followed a single
    question, 39 followed questions to the truck only. So it is the worry of 04:55: in about 1
    episode in 100 the truck says clear when it is not, the 4% driver goes on that, and the
    policy did not learn to check with the hidden lane first (1% of its questions).
  - *Correction, 11:40 (An asked why the truck says clear when it is not).* My reason above and
    in the 04:55 worry, a noisy report, was a guess and it is wrong: on these roads the truck
    never randomly misses a car (`truck_misses` is off). I replayed the 14 crash episodes
    (`runs/turn/a8b_crash_replay.json`). In 13 the truck answered "no car" while a car was 54 to
    63 m from the stop line, and in all 13 it was inside the truck's 60 m range (49 to 58 m from
    the truck) but hidden from it: the van parked 3 m behind the truck blocks the truck's view up the lane. At the
    start of 200 episodes, of 148 cars within 60 m of the truck it sees 85 (23 to 48 m away) and
    not 63 (38 to 59 m away), and it would see all 63 with the van gone. So the truck sees about
    45 m, not 60. Cars come at 14 to 16 m/s, the answer is 0.2 to 1.2 s old when the driver
    goes, and the turn takes 3 to 4 s from there, so a car 55 m out when the truck answered
    arrives while the ego is across its lane. Even a full 60 m would be about 4 s of traffic
    for a manoeuvre that needs a little more than 4 s. The world model knows it: its risk at the go was 3.3
    to 4.0% in all 14, just under the 4% line. The 14th crash is the driver's: it went with the
    truck reporting a car at 36 m.
  - *What never asking's 0.1% is, 12:10 (An: "are we not accounting for attempted crossings?").*
    The bar does count crashes per crossing attempted, with time-outs left out. But the two
    sets of crossings are not alike. From the line the ego sees no car further than 30 m up the
    lane. I replayed 200 never-asking episodes: in 162 of the 175 where it went, the nearest car
    was a driver slowing to let it through (30% of drivers do), about 21 m out and in view. So
    never asking crosses almost only when it is waved through, and waits out the rest: 18% of
    episodes time out. The request policy crosses in 93% of episodes, and the crossings it adds
    are the ones made on the truck's word. Per episode: never asking 82% arrive, 18% time out,
    0.1% crash, return -0.23; the policy over the three prices 93% arrive, 6.5% time out, 0.6%
    crash (return +0.14 at 2 units). The bar was written on A7, where never asking crashed in 4.9% of crossings; on
    this road, with this driver, it sets the policy against a car that only takes sure things.
    That is a fact about the bar, not a change to it: it stays missed as written.
  - *A caveat on the interval, not a change to the bar.* The bar's interval counts the 8,412
    crossings as separate, as it has since Dec 4. They are 1,000 episodes seen nine times. With
    the episode as the unit the difference is +0.47 +/- 0.48 points, so by that count it would
    sit on the edge. The bar is the one written, and it is missed. The rate itself (five times
    never asking's) is what a 4,000-episode test would be measuring, and at that size it would
    miss under either count if the rate holds.
  - *Predictions:* tuning 2 of 3 or 3 of 3: the count is right and the reading was wrong, I
    expected a pass. Smaller gains than at 6%: wrong, they are as large or larger (+0.37 /
    +0.30 / +0.11 against +0.37 / +0.13 / 0.00), because the cautious driver waits out more
    episodes without an answer, so an answer is worth more. The 04:55 worry: right.
  - *What it means.* On the plainer road the request policy is worth more than on A7 and it
    beats every simple rule at every price, but it buys that with about five more crashes in
    1,000 crossings than a car that never asks. By the bar written first, that is not a pass.
    The return already charges 5 for a crash, so the policy is doing what the reward asks; the
    bar is a second, stricter demand, that asking must not make the turn less safe.
  - *Where it stands:* stopped as written. A8 is in no deliverable. The paper's passed result
    is still A7's (both tests, reported together). What is done next is An's decision.

## 2026-12-08: Road A10, the truck's message costs three times as much (An's idea and An's number)
- **Context:** on road A9 the waiting cars were not worth asking (entry of 03:20 below): the west
  car is nearly as good as the truck, never better, and the truck is always there. An had asked
  "What if costs were different? If the truck was more expensive?"; I answered with arithmetic
  on saved episodes and built nothing, which An pointed out at 03:35 ("I thought we were going
  to experiment with different costs?"). Asked how much more, An picked 3 times.
- **Options:** (a) the truck at 2 times: easier to defend, but from the saved A9 episodes the
  west car only wins between prices of 0.037 and 0.091; (b) 3 times: it wins from 0.016 to
  0.091; (c) stay on A7 and run nothing.
- **Choice:** (b), An's. Road A10 = road A9 with `truck_bits_x: 3` (`DEAR_TRUCK` in
  `lwta/turn.py`, `LWTA_ROAD=A10`): a question to the truck costs 300 bits and its answer 192,
  against 100 and 64 for a car. Nothing else changes: the answers, the driver, the world model.
- **Why a look and what it reuses:** the driver never sees a price, so A10 drives with A9's
  model (`runs/wm_a9`, gate AUC 0.786, missed) and A9's 12% line. Because that gate was missed
  this is a look on tuning seeds, as A9 was. A9 is dropped, so its two unused test blocks pass
  to A10: the driver's test 66,000,000+ and the request policy's test 67,000,000+, both held for
  An. With asking free an A10 episode is an A9 episode, so that driver's test serves both.
- **Stages and bars** (`LWTA_ROAD=A10 python scripts/road_a8.py look`), written before the run:
  1. *Room check*, 1,000 episodes, new tuning seeds 7,920,000+, asking free: its Dec 6 bar.
     Missed: stop.
  2. *Price check, new, on those rows.* On the episodes with a west car, at one or more of the
     three training prices (2, 4, 8 units): asking the west car alone beats asking the truck
     alone **and** beats never asking, both 95% intervals above zero. Missed: stop; three times
     was not enough to make the west car the one to ask, and five hours of training would teach
     the policy what it learned on A8.
  3. *Request policy:* three runs, setup T2, trained on A10, scored on the room check's
     episodes. The Dec 4 three bars, unchanged: crashes per crossing not above never asking's by
     more than the interval; at 2 of 3 prices it beats never asking and random asking at its own
     rate; at 2 of 3 prices it beats the best simple rule (which can now be "ask the west car").
  4. *Whom it asks, new:* at the lowest of the three prices at which it asks 0.3 questions an
     episode or more, the west car gets at least 30% of its questions in episodes with a west
     car, and that share is at least 20 points above the share in episodes with none. The
     thresholds are mine, picked before any A10 policy exists. A pass of the look is 1 to 4
     together.
- **Cost:** about 5 hours of the machine. It shapes the result: the price was chosen after
  seeing that equal prices give the policy no reason to choose. The paper needs a reason for
  the price that stands without the result (my suggestion, An to decide: the truck sends a full
  sensor report where a car sends one tracked vehicle) and has to say the factor was picked this
  way. The policy is not told the truck costs more; it sees one price and has to learn the rest
  from what it is charged.
- **Prediction:** stages 1 and 2 are met (the arithmetic says the west car wins at 2 and 4
  units). The Dec 4 bars: met at the lowest price, uncertain at the second. Bar 4 is a coin
  flip: on A7 and A8 the policy learned how much to ask more than whom.
- **Hindsight:**
  - *Dec 8, 04:19: STOPPED at the price check, NOT met. Nothing was trained.* Started 04:03
    (the smoke run had finished every stage it shares with the real run; its last stage ended
    clean at 04:18). Tuning seeds 7,920,000+ are used; test seeds 66 and 67,000,000+ are unused.
  - *Stage 1, room check: bar met, 3 of 3 prices.* Asking everyone stops paying at 0.0232, so
    the training prices are 0.046 / 0.093 / 0.186. Never asking -0.128; truck alone +0.354
    (1,045 bits, stops paying at 0.046); west car alone +0.039 (213 bits, stops paying at
    0.079); peeking rule +0.479 with 0.8 questions (truck 53%, hidden lane 39%, west 4%).
  - *Stage 2, price check, the 494 episodes with a west car:*
    | price | west alone minus truck alone | west alone minus never asking | met |
    |---|---|---|---|
    | 2 units, 0.046 | +0.07 +/- 0.09 | +0.14 +/- 0.11 | no |
    | 4 units, 0.093 | +0.32 +/- 0.11 | -0.06 +/- 0.12 | no |
    | 8 units, 0.186 | +0.81 +/- 0.15 | -0.46 +/- 0.14 | no |
  - *Is it only the grid of prices? No.* The same rows at prices between the grid's: at 1.5
    units the two are level (+0.00 +/- 0.08); at 2.5 units the west car beats the truck (+0.13
    +/- 0.09) but no longer clearly beats never asking (+0.09 +/- 0.11); at 3 units +0.19 and
    +0.04. There is no price at which both intervals are above zero. Asking free, on these
    episodes the west car alone gains +0.34 and the truck alone +0.52: the truck is the better
    source by more than on A9's episodes (-0.18 against -0.08), and by the price that makes the
    truck too dear, the west car's own gain is nearly spent.
  - *Predictions:* stage 1 met, right. Stage 2 met, wrong. I took the unit price from A9's rows
    as about 0.017; it is 0.023, because asking everyone sends the truck more questions than I
    allowed for, so the grid sits higher than I planned. And the west car's lead on A9's
    episodes was within their noise.
  - *What it means.* Three times is not enough to make "ask the west car" a rule that clearly
    wins anywhere. A larger factor would get there only by pricing the truck out, which leaves
    "ask the west car or nobody" and is not a choice between neighbours. What the room check
    still shows is room for a well-timed question (the peeking rule, +0.48 over never asking at
    2 units, +0.41 over the best simple rule), which is "when", as on A7 and A8.
  - *Where it stands:* stopped as written. Training past this check is An's decision.

## 2026-12-08: After A8's driver missed its crash bar, a look at lower risk lines (tuning seeds, no test)
- **Context:** 03:30. A8's driver's test missed its third bar (entry below): 6 crashes in 966
  crossings with the 6% line when asking everyone, against none for the careful driver. Bars 1
  and 2 passed with room. An is away and the machine is idle.
- **Options:** (a) nothing until An answers; (b) a look on unused tuning seeds at lower lines,
  to see whether a line exists that would hold all three bars; (c) a second driver's test at a
  lower line on a fresh seed block; (d) the request policy's test anyway.
- **Choice:** (b). It spends no test seed and decides nothing. (c) is a second try after a miss
  and (d) goes past a stop written before the run: both are An's.
- **What runs:** `scripts/risk_turn.py` on road A8 with `runs/wm_a8`, lines 2%, 3%, 4% and 6%,
  4,000 episodes each, tuning seeds 7,916,000 to 7,919,999, asking free.
- **What I will read (a look cannot pass):** per line, the three bars' numbers. With 4,000
  episodes the crash rates are known four times better than in the test. The question is
  whether some line under 6% has a crash rate, asking everyone, inside the interval of the
  careful driver's, while never asking still beats the bold driver and asking still helps. If
  none does, the line is not the cause and the crashes come from answers that are late or
  wrong, which a lower line cannot fix.
- **Cost:** about 30 minutes and 4,000 tuning seeds. Picking a line after seeing a test fail is
  fitting to the miss: whatever this suggests needs a fresh seed block, bars written first and
  An's word, and a new line means the request policy trains again (about 5 hours), because it
  was trained with the 6% driver.
- **Prediction:** 4% roughly halves the crashes when asking and costs under 0.1 of return; 2%
  makes the car wait out the clock when it cannot ask and bar 1 gets close.
- **Hindsight:**
  - *Dec 8, 04:03 (4,000 episodes a line, tuning seeds 7,916,000+, now used; a look, no test).*
    The careful driver, asking everyone: +0.447, no crashes.
    | line | never asking | asking everyone | crashes per crossing, asking | asking minus never | behind the careful driver | three bars |
    |---|---|---|---|---|---|---|
    | 2% | -0.301 | -0.235 | 0.0% | +0.07 +/- 0.01 | 0.68 | met |
    | 3% | -0.294 | -0.046 | 0.0% | +0.25 +/- 0.02 | 0.49 | met |
    | 4% | -0.293 | +0.169 | 0.1% | +0.46 +/- 0.03 | 0.28 | met |
    | 6% | -0.260 | +0.344 | 0.5% | +0.60 +/- 0.04 | 0.10 | crash bar missed |
  - *What it says.* The 6% line's crash rate when asking is about 0.5% on 4,000 episodes, so
    the test's miss was the driver and not bad luck. The line is the cause: at 4% the crashes
    all but go (0.1%) and all three bars hold. It costs return: at 4% asking everyone gains 0.18
    less than at 6% and the driver trails the careful one by 0.28 instead of 0.10, because a
    stricter line waits out more episodes (9% time out against 3%).
  - *Predictions:* 4% halves the crashes: it cut them to a fifth. Cost under 0.1: right when
    never asking (0.03), wrong when asking (0.18). 2% close on bar 1: wrong, bar 1 holds at every
    line; what 2% loses is nearly all the gain from asking.
  - *Not acted on.* A second try at A8 would be the 4% line with a new driver's test on a fresh
    seed block and the request policy trained again. An chose the pricier-truck experiment
    instead (entry above), so this stays a look.

## 2026-12-08: Road A8's two held tests run if the A9 experiment stops (An: "Yes, run A8")
- **Context:** A8's looks all passed on tuning seeds (Dec 7 entries) after its world model
  missed the gate (0.783 against 0.80); its two fresh-seed tests were held for An. With the A9
  experiment running (entry below), I asked whether A8's tests should run in its place if A9
  stops at the waiting-car check. An, Dec 8 about 01:50: "Yes, run A8."
- **Choice:** `python scripts/road_a8.py tests`, started only if the A9 run stops. If A9 goes on
  to train, the machine is busy until about 08:00 and A8's tests wait for An.
- **Bars, unchanged from the A8 entry of Dec 7 (stages 3 and 5), each test once:**
  - *The driver's test:* 1,000 episodes, seeds 62,000,000+, the 6% line (picked on tuning
    seeds), asking free. The Dec 6 three: never asking minus the better hand-written
    never-asker, low end of the 95% interval above -0.25; asking everyone minus never asking,
    interval above 0; crashes per crossing when asking everyone not above the careful driver's
    by more than the interval. A bar missed: stop, the request policy's test is not run.
  - *The request policy's test:* 4,000 episodes, seeds 63,000,000+, prices 0.096 / 0.192 /
    0.385, the three runs `night_A8R_T2_s0,s1,s2` as trained. The Dec 4 three: crashes per
    crossing not above never asking's by more than the interval; at 2 of 3 prices it beats never
    asking and random asking at its own rate; at 2 of 3 prices it beats the best simple rule.
- **Cost:** both seed blocks are spent whatever comes out. A pass is a pass of these bars on a
  road whose world model missed its gate, and is reported that way, as A7's driver is.
- **Prediction:** the driver's test passes (its tuning margins were wide). The request policy's
  test passes at the lowest price and is close at the middle one (+0.13 +/- 0.07 on tuning).
- **Hindsight:**
  - *Dec 8, 03:23. The driver's test: NOT met, 2 of 3 bars. The request policy's test was not
    run.* Started 03:21 when the A9 run stopped. Seeds 62,000,000+ are used; 63,000,000+ are
    unused.
    | 1,000 episodes, asking free | return | arrives | crashes | timeouts | crashes per crossing |
    |---|---|---|---|---|---|
    | bold hand-written driver | -1.046 | 71% | 292 | 0 | 29.2% |
    | careful driver, never asking | -1.473 | 38% | 0 | 624 | 0.0% |
    | careful driver, asking everyone | +0.426 | 98% | 0 | 19 | 0.0% |
    | risk-line driver (6%), never asking | -0.310 | 81% | 19 | 170 | 2.3% |
    | risk-line driver (6%), asking everyone | +0.321 | 96% | 6 | 34 | 0.6% |
    Bar 1, never asking minus the bold driver: +0.74 +/- 0.18, pass. Bar 2, asking everyone minus
    never asking: +0.63 +/- 0.08, pass. **Bar 3, crashes per crossing when asking everyone:
    0.6% (6 of 966) against the careful driver's 0.0% (0 of 981), FAIL**: the interval is 0.5
    points, so it is over by 0.1. Reported: asking everyone, it trails the careful driver by
    0.11 +/- 0.04.
  - *How close.* With the careful driver at zero crashes the bar allows three crashes in about
    970 crossings. The tuning look had exactly three (0.3%); the test had six. That is within
    what chance does to a rate near 0.4%, which also means the tuning pass was luck as much as
    the test miss was: a driver whose true rate is near 0.4% misses this bar more often than not.
  - *Predictions:* the driver's test passes, wrong. I read "wide margins" off bars 1 and 2 and
    did not look at how little room bar 3 had (three crashes allowed, three seen).
  - *What it means for A8:* on this road the careful hand-written driver never crashes, so any
    crash by the model-based driver shows. On A7 the same bar was easy because the careful
    driver itself crashed in 2.4% of crossings. A8's request policy stays a tuning-seed look.
    What runs next is An's decision; a look at lower lines is the entry above.

## 2026-12-08: Road A9 again, with the model-based driver (An's call after the missed look)
- **Context:** the A9 look (entry below) missed its second bar with the careful hand-written
  driver, and by its rule nothing was trained. My reading was that the look measured that
  driver's way of reading an answer ("no car" or not) more than the road, and that the
  world-model driver, which reads the reported distance, might get more from a waiting car's
  exact report. I stopped and asked An. An, 01:40: "Why don't we experiment with this?"
- **Options:** (a) A8's two held tests and no A9; (b) the A9 chain as a look on tuning seeds,
  with a stop after the room check if the waiting cars are still not worth asking; (c) the whole
  A9 chain as first written, fresh-seed tests included.
- **Choice:** (b), `LWTA_ROAD=A9 python scripts/road_a8.py look`. Going past the look's stop is
  An's decision, made knowing the bar was missed; the bar stays missed. Not (c): after a missed
  bar the fresh seeds (66 and 67,000,000+) are not mine to spend.
- **Stages and bars (A8's, entry of Dec 7, plus one):** data (64,000,000+) and three world-model
  copies; the gate (65,000,000+), read and reported, not a stop in a look; the risk line on
  tuning 7,913,000+ (none meeting the driver's three bars: stop); the room check on tuning
  7,914,000+ with its Dec 6 bar (missed: stop). **New, on the room check's rows, asking free,
  the picked line:** the peeking rule sends at least 15% of its questions to waiting cars,
  **and** one of these has its 95% interval above zero: asking the west car alone minus asking
  the truck alone on the episodes with a west car, or asking everyone minus asking the truck
  and the hidden lane. Missed: stop, and A9 is dropped for good. Met: the request policy trains
  (three runs, T2) and is scored on the room check's episodes with the Dec 4 three bars.
  Nothing here spends a test seed; the driver's test and the request policy's test are held.
- **Why:** the first two hours answer the question An asked, with the driver that matters, and
  the 4 h 40 of training only starts if the answer is yes.
- **Cost:** up to 8 hours of the machine. Whatever comes out is a look on tuning seeds after a
  missed look, and would need both fresh-seed tests on Tuesday before it could be reported.
- **Prediction:** the gate is missed near 0.78. The waiting-car bar: more likely missed than
  met (the truck is always there and already good enough at the 6% line on A8); if it is met,
  it will be through the west car.
- **Hindsight:**
  - *Dec 8, 03:20: STOPPED at the waiting-car bar, NOT met. No request policy was trained and A9
    is dropped, as written above.* Test seeds 66 and 67,000,000+ are unused; tuning 7,913,000+
    and 7,914,000+ are used. Started 01:45: data 4 min, world model 67 min, the rest 24 min.
  - *Gate (65,000,000+, read, not a stop):* AUC 0.786 against the bar of 0.80, missed, as on A8
    (0.783). A7's model on this road: 0.561.
  - *Line (tuning 7,913,000+):* all four lines met the driver's three bars; the chain took 12%
    (never asking +0.071, asking everyone +0.360). On A8 it took 6%.
  - *Room check (1,000 episodes, tuning 7,914,000+, the 12% line, asking free): bar met, 3 of 3
    prices.* Asking everyone stops paying at 0.0252.
    | rule (risk-line driver) | return | arrives | crashes per crossing | questions | stops paying at |
    |---|---|---|---|---|---|
    | never asking | -0.006 | 88% | 0.9% | 0 | |
    | truck alone | +0.399 | 97% | 1.0% | 2.0 | 0.126 |
    | hidden lane alone | -0.131 | 84% | 0.6% | 6.0 | never pays |
    | west car alone | +0.173 | 92% | 0.5% | 1.2 | 0.091 |
    | east car alone | +0.080 | 90% | 1.2% | 1.4 | 0.039 |
    | truck and hidden lane | +0.344 | 96% | 0.5% | 5.0 | 0.036 |
    | everyone | +0.369 | 97% | 0.8% | 8.6 | 0.025 |
    | peeking rule | +0.521 | 99% | 0.3% | 0.8 | 0.365 |
  - *The waiting-car bar, both halves missed.* The peeking rule sends the waiting cars 6% of its
    questions (bar 15%; truck 55%, hidden lane 39%). Asking the west car alone minus asking the
    truck alone, on the 516 episodes with a west car: -0.08 +/- 0.05. Asking everyone minus
    asking the truck and the hidden lane: +0.03 +/- 0.03.
  - *What it says.* My reading after the first look was half right. With the driver that reads
    the reported distance the west car is close to the truck (-0.08, against -0.35 with the
    careful driver), but it is not better, and the truck is in every episode while the west car
    is in half. A rule that knows the answers almost never picks a waiting car. At equal prices
    this road gives no reason to ask anybody but the truck, so a policy trained here would have
    learned what A8's did.
  - *Predictions:* the gate near 0.78, right (0.786). The waiting-car bar more likely missed,
    right.
  - *A pricier truck (An's question, Dec 8; arithmetic on the room check's rows, not a run and
    not a bar).* On the episodes with a west car, asking free: truck alone gains +0.43 for 299
    bits, the west car alone +0.35 for 382 bits. If the truck's message cost twice its bits, the
    west car alone would be the better of the two from a price of 0.037 to 0.091; three times,
    from 0.016 to 0.091. The east car only wins from four times (0.028 to 0.039). So a truck
    that costs two to three times as much would give "which neighbour" something to decide, for
    hand-written rules. Not built: it changes the road to get a result, so it needs a reason
    that stands without the result, An's decision on the size, bars written first, and one more
    request-policy training (about 5 hours) plus fresh tests.
  - *Next, on An's word ("Yes, run A8"):* A8's two held tests started at 03:21 (entry above).

## 2026-12-08: Road A9, cars waiting at the cross street (every bar written before the run)
- **Context:** An has an extension on the paper to Wednesday night (Dec 9) and wants the scenario
  cleaned up and more realistic "without straying too far". Road A8 (entry below) is the cleaner
  road, but in its look the request policy sends every question to the truck: with the cross
  street empty there is nobody else worth asking, so "which neighbor" is gone and only "when" is
  left. An asked whether to try cars waiting at the cross street (An's second version of A8 on
  Dec 7: "no cross traffic, or at least none that is going"). I proposed a short look first and
  then the chain once; An: "Okay. Go train it."
- **Options:** (a) A8 as it is, run its two held tests; (b) A8 plus cars that stand at the cross
  street's stop lines and can be asked, the answers themselves unchanged; (c) the same, and also
  change what a waiting car's answer costs or how good it is so the sources differ more; (d)
  cross traffic that sometimes waits and sometimes goes.
- **Choice:** (b), as road A9 (`WAITING` in `lwta/turn.py`, `LWTA_ROAD=A9`). Not (c): tuning the
  answers until the result looks good is the thing the paper already has to admit about A7. Not
  (d): moving cross traffic is what A8 took out.
- **The road:** road A8, and at each of the west and the east stop line a car stands in half the
  episodes (drawn separately, so a quarter have neither), for the whole episode, held still like
  the truck. It answers the existing "west" / "east" question as a cross-street car did on A7:
  the nearest oncoming car it can see, exact distance and speed, 164 bits, nothing on whether
  that car will yield. The west car looks straight up the hidden lane; the east car looks past
  the truck and the van, so a car close behind them is hidden from it. Every car is connected, as
  since Dec 2. The hand-written asking rules are told which stop lines are empty in the episode
  (`env.absent()`), as A8's rules are told the street is empty; the request policy is not told,
  but the cars are in its picture of the road. Checked before the run: a waiting car moves
  0.0000 m in 60 episodes, the road's right-of-way rules never see a conflict with one (0 of
  18,738 pairs), 794 replies to 822 questions sent to an occupied stop line and none from an
  empty one, and A7's and A8's episodes come out identical with the new code (64 rows).
- **Bars.**
  - *The look (`scripts/look_a9.py`, 1,000 episodes, tuning seeds 7,915,000+, the careful
    hand-written driver, asking free).* Both: (1) the peeking rule sends at least 15% of its
    questions to waiting cars; (2) asking the west car alone, or the east car alone, beats asking
    the truck alone on the episodes where that car stands, 95% interval above zero. Missed: A9 is
    dropped and nothing is trained.
  - *The chain (`LWTA_ROAD=A9 python scripts/road_a8.py run`):* the five stages and the bars of
    the A8 entry below, word for word, on A9's seeds: data 64,000,000+, gate 65,000,000+, the
    line on tuning 7,913,000+, the driver's test 66,000,000+, the room check on tuning
    7,914,000+, the request policy's test 67,000,000+ (4,000 episodes). No zero-shot look.
  - *One rule that differs from A8, written now and not after the fact:* if the world model
    misses its gate (AUC under 0.80, as on A8), the chain goes on with the tuning-seed stages as
    looks and both fresh-seed tests (66 and 67,000,000+) are held for An. A8's model missed at
    0.783 and I expect the same here; stopping the machine for the night at a bar An has twice
    chosen to look past would cost the one night there is.
  - *Reported, not a bar:* the share of the policy's questions that go to a waiting car in
    episodes where one stands, against episodes where none does. That number is the "which
    neighbor" evidence.
- **Why:** it is the smallest change that gives the car a second kind of neighbour without
  bringing back moving cross traffic, and it uses a question and an answer that already exist.
- **Cost:** one night of the machine and the one cleanup round there is time for; if a bar is
  missed there is no second try before Wednesday, and the fallback is A8, whose two tests are
  still unrun. A waiting car that sits for 30 s with a clear view is a little odd; the story is
  that it is waiting to cross the same stream. **A correction to what I told An on Dec 7:** I
  said twice that the truck is connected in half the episodes. It is not: the scene sets every
  car and the truck connected (`CONNECTED`, Dec 2), on A7 and A8. So a waiting car does not fill
  a gap the truck leaves; what it adds is an exact report where the truck's is noisy and stops
  at 60 m.
- **Prediction:** the look's bar 1 is met (the peeking rule will like the exact report); bar 2
  is a coin flip, because the truck's noisy report may already be enough for the careful driver.
  If the chain runs: the gate is missed near 0.78, the tuning stages pass as on A8, and the
  policy splits its questions between the truck and the west car.
- **Hindsight:**
  - *The look, Dec 8, 01:04 (1,000 episodes, seeds 7,915,000+, now used): NOT met, 1 of 2 bars.
    Nothing was trained.* Bar 1 met: the peeking rule sends 20% of its questions to waiting cars
    (west 8%, east 12%; truck 30%, hidden lane 49%). Bar 2 missed on both sides: asking the west
    car alone minus asking the truck alone, -0.35 +/- 0.08 on the 491 episodes with a west car;
    the east car, -0.20 +/- 0.12 on 519.
    | rule (careful driver, asking free) | minus never asking | arrives | crashes per crossing | questions |
    |---|---|---|---|---|
    | truck alone | +1.17 +/- 0.09 | 76% | 0.0% | 3.8 |
    | hidden lane alone | +1.14 +/- 0.08 | 81% | 0.0% | 6.4 |
    | west car alone | +0.39 +/- 0.06 | 53% | 0.0% | 2.4 |
    | east car alone | +0.48 +/- 0.07 | 57% | 1.9% | 2.1 |
    | truck and hidden lane | +1.83 +/- 0.08 | 99% | 0.0% | 4.3 |
    | everyone | +1.79 +/- 0.09 | 98% | 0.9% | 7.4 |
    | peeking rule | +1.76 +/- 0.08 | 98% | 0.0% | 0.9 |
    Adding the waiting cars to the truck and the hidden lane adds nothing for this driver (+1.79
    against +1.83), and the east car's answers bring crashes: it cannot see a car close behind
    the truck and says the lane is empty.
  - *My reading, partly checked.* The careful driver goes on an answer only when it says "no
    car"; it does not use the reported distance. Measured on 200 smoke-seed episodes, while the
    car waits: the truck would say "no car" at 20% of moments, the west car at 13%, the east car
    at 24%. The west car sees the whole lane, so the lane is less often empty for it, and for a
    driver that only reads "empty or not" a longer view is a worse answer. A driver that reads
    the distance (the world-model driver) might get more from the exact report; this look cannot
    say. That is the look's weakness and I knew the two drivers differ when I wrote bar 2: with no
    A9 world model, the hand-written driver was the only one available without training.
  - *Where it stands.* By the rule written above A9 is dropped. I did not go past it: the bar is
    missed, and whether a look with the real driver is worth a night is An's call. Asked An.
    The chain script runs on A9 at smoke sizes; no A9 data, model or policy exists.

## 2026-12-07: Road A8 after the missed gate: looks on tuning seeds only, both tests held
- **Context:** the road A8 chain (entry below) stopped at its first bar at 11:41. The new world
  model's ranking AUC on all sampled steps was 0.783 against a bar of 0.80 (gate seeds
  61,000,000+, 1,000 episodes, now used). An was at the talk and had said not to ask follow-up
  questions and to use the machine.
- **Options:** (a) leave the machine idle until An decides; (b) go on with the stages that run on
  tuning seeds, as looks, and hold the two tests that spend fresh seeds; (c) run the whole chain
  on regardless; (d) retrain the world model another way and gate it again on new seeds.
- **Choice:** (b), `python scripts/road_a8.py look`. The line on tuning seeds 7,910,000+, the room
  check on 7,911,000+, then the request policy trained and scored on the room check's episodes,
  each stopping at its own bar as written below. **Not run:** the driver's test (62,000,000+) and
  the request policy's test (63,000,000+). Whether they run at all after a missed gate is An's
  call.
- **Why:** the bar was missed and stays missed; nothing here is a result. A7 went the same way:
  its gate was missed (3 of 4) and An chose to look at the driver anyway. The looks cost only
  machine time An had already given, and they tell An whether the two tests are worth their
  seeds. Not (c): it would spend test seeds on a decision that is An's. Not (d): choosing what to
  retrain needs a reason for the miss first, and that is a research step to talk through.
- **Cost:** about 8 hours of the machine. Anything that comes out carries "a look after a missed
  world-model gate" with it, as the A7 driver does. I am going past a stop I wrote myself, on
  tuning seeds only; if An reads that as moving the bar, the looks can be thrown away.
- **Prediction:** unchanged from the entry below for the line and the room check.
- **Hindsight (looks on tuning seeds, not results):**
  - *The line, 11:50 (1,000 episodes, seeds 7,910,000+, the new model, most worried copy):* only
    the 6% line met the three bars, so it is the line. Careful driver asking everyone on these
    episodes: +0.46, 0.0% crashes per crossing. Bold never asking: -0.75, 24.2% crashes.
    | line | never asking | asking everyone | crashes per crossing, asking | timeouts, asking | bars |
    |---|---|---|---|---|---|
    | 6% | -0.23 | +0.37 | 0.3% | 3% | 3 of 3 |
    | 8% | -0.24 | +0.38 | 0.7% | 2% | 2 of 3 (crashes) |
    | 10% | -0.23 | +0.35 | 1.4% | 2% | 2 of 3 (crashes) |
    | 12% | -0.28 | +0.30 | 2.7% | 1% | 2 of 3 (crashes) |
    At 6%: never asking minus the bold driver +0.52 +/- 0.17; gain from asking +0.60 +/- 0.07
    (A7: +0.31); asking everyone, minus the careful driver -0.10 +/- 0.03 (A7: -0.21). The line
    was picked on these episodes. Data: `runs/turn/a8_line_*.json`.
  - *Room for a good asker, 12:02 (1,000 episodes, seeds 7,911,000+, the 6% line, asking free):*
    bar MET, 3 of 3 prices. Never asking -0.29; asking everyone +0.29 (6.9 questions); the truck
    alone, kept fresh, +0.33 (2.2 questions); truck then first car +0.34; the peeking rule +0.42
    with 0.8 questions (truck 59%, hidden lane 41%). At 25 / 50 / 75% of where the best simple
    rule (the truck alone) stops paying, the peeking rule beats never asking by +0.64 / +0.57 /
    +0.50 (+/- 0.07) and the best simple rule by +0.18 / +0.26 / +0.35 (+/- 0.04 to 0.05).
    Unit price 0.0481, where asking everyone stops paying: seven times A7's 0.0068, because an
    answer is worth more on this road. Test prices 0.096 / 0.192 / 0.385. Data:
    `runs/turn/room_a8.json`.
  - A bug of mine stopped the run for 4 minutes here: `room_turn.report()` did not return its
    verdict on the path where the bar is met (an edit lost in a shell heredoc; the smoke run only
    took the other path). Fixed; the saved room rows were read again, not re-run.
  - *The request policy, 16:43 (three runs, 300 updates each, 4 h 40 min; scored on the room
    check's 1,000 episodes, seeds 7,911,000+):* tuning bars MET, 3 of 3.
    | price | minus never asking | minus random at its rate | minus best simple rule | peeking rule minus it | questions |
    |---|---|---|---|---|---|
    | 0.096 | +0.37 +/- 0.08 | +0.58 +/- 0.08 | +0.09 +/- 0.04 (truck alone) | +0.28 | 1.6 |
    | 0.192 | +0.13 +/- 0.07 | +0.63 +/- 0.08 | +0.13 +/- 0.07 (never asking) | +0.40 | 1.3 |
    | 0.385 | 0.00 | 0.00 | 0.00 | +0.10 | 0.0 |
    Crashes per crossing 1.5% against 2.0% never asking. Every question goes to the truck: none
    to the hidden lane (the peeking rule sends 41% there) and none to the empty cross street,
    which it was never told is empty. It beats the truck kept fresh (2.2 questions) with 1.6, so
    some of the gain is timing. For scale, A7's tuning score at its lowest price was +0.13 +/-
    0.07 with 6.6 questions; each road is priced in its own unit, so the two are not one
    measurement.
  - **What this is and is not.** A look on tuning seeds after a missed gate: the line, the unit
    price and this score all come from the same tuning blocks, and on A7 a tuning pass was
    followed by 1 of 3 bars on the first real test. It is not a result and goes in no
    deliverable. It does say the two held tests are worth their seeds if An wants A8 reported:
    the driver's test (62,000,000+, 1,000 episodes, about 10 minutes) and, on a pass, the request
    policy's test (63,000,000+, 4,000 episodes). Both still unused; the chain's own rule (stop at
    the gate) says not to run them, so it is An's call.

## 2026-12-07: Road A8, the blind turn with no cross traffic (every bar written before the run)
- **Context:** on the morning of the talk An saw the van behind the truck drift backwards in the
  replay (measured: about 2 m back and 25 degrees of turn over 30 s, in 200 tuning episodes; my
  reading is HighwayEnv's car-following at a target speed of zero, not isolated by a test) and
  asked whether the method carries over to a more realistic turn with no cross traffic. Leaving
  at 10:00, An asked for the tests to be set up and run unattended, on all the cores, without
  follow-up questions.
- **Options:** (a) only a look: A7's model, driver and request policies on the new road as they
  are; (b) the whole chain A7 went through, retrained on the new road, with A7's bars; (c) cross
  traffic present but stopped, which needs new code and changes what an answer from the cross
  street means.
- **Choice:** (b), with (a) run beside it as a look. Not (c): of An's two versions ("no cross
  traffic, or at least none that is going") I took the simpler one. An did not confirm this.
- **The road (`NO_CROSS` in `lwta/turn.py`, `LWTA_ROAD=A8`):** scene A7 with `cross_rate` 0 at
  every traffic level; the truck and the van held still while parked (`pin_parked`); and the
  hand-written asking rules told the cross street is empty (`absent`), so "ask everyone", random
  asking and the peeking rule only ask the truck, the hidden lane and the car. The request policy
  keeps all six actions and is not told: a question to the cross street gets no answer and costs
  its header (100 bits). Hidden-lane traffic, prices per bit, rewards, the driver's hand-written
  approach and the training setup (T2) are A7's. A7 itself is unchanged: with the new code its
  saved rows come out identical (60 of 60 driver rows, 48 of 48 room rows).
- **The chain (`python scripts/road_a8.py run`; it stops at the first bar missed):**
  1. *Data and world model.* 4,000 episodes with go-now labels (seeds 60,000,000+), three copies,
     20 epochs, as `runs/wm_a7b` was made; into `runs/wm_a8`. Gate on 1,000 episodes (seeds
     61,000,000+). **Bar:** ranking AUC of the go-now crash risk on all sampled steps at least
     0.80 (A7's model: 0.868). The gate's other three readings are reported, not judged: A7's
     driver passed with that gate at 3 of 4.
  2. *The risk line, on tuning seeds 7,910,000+ (1,000 episodes).* Lines 6 / 8 / 10 / 12%, most
     worried copy. Kept: lines that meet the driver's three bars there. Picked: the one with the
     highest score when asking everyone (how the 10% line was picked on A7). None kept: stop.
  3. *The driver's test, once, 1,000 episodes, seeds 62,000,000+, asking free.* **Bars (the Dec 6
     three):** never asking, minus the better hand-written never-asker: low end of the 95%
     interval above -0.25; asking everyone minus never asking: interval above 0; crashes per
     crossing when asking everyone not above the careful driver's by more than the interval.
  4. *Room for a good asker, tuning seeds 7,911,000+ (1,000 episodes).* **Bar (Dec 6):** at 2 of
     3 prices (25 / 50 / 75% of where the best simple rule stops paying) the peeking rule beats
     never asking with the low end above +0.10 and the best simple rule with the interval above 0.
     Unit price: where asking everyone stops paying, or a twentieth of where the peeking rule
     stops if that is under 0.002 (the Dec 4 rule).
  5. *Request policy.* Three runs, setup T2, 300 updates, prices 0 / 1 / 2 / 4 / 8 / 16 units.
     Scored on the room check's episodes at 2 / 4 / 8 units; on a pass there, **one test of 4,000
     episodes on seeds 63,000,000+** (no free price, no peeking rule, as the Dec 7 second test).
     **Bars for both (the Dec 4 three, `nt.verdict`):** crashes per crossing not above never
     asking's by more than the interval; at 2 of 3 prices it beats never asking and random asking
     at its own rate (random over the three neighbours that exist); at 2 of 3 prices it beats the
     best simple rule.
- **The look beside it (not a result):** A7's model at the 10% line on 1,000 A8 episodes, and
  A7's three request policies on 500, both on tuning seeds 7,912,000+ at A7's prices.
- **Why:** An's question is whether the method holds on a plainer road, and the honest answer is
  the same chain with the same bars. Telling the hand-written rules about the empty street keeps
  the baselines from being weak for a silly reason; not telling the learner keeps its job whole.
- **Cost:** about 12 hours of the machine at 30 workers. Seed blocks 60 to 63,000,000 and tuning
  blocks 7,910,000 to 7,912,999 are used by this. Two things changed at once (cross traffic and
  the pinned van), so a difference from A7 cannot be put on either alone. Scope: this is a new
  road on the day of the talk; nothing in the talk, the paper or the README depends on it.
- **Prediction:** gate about 9 in 10 (fewer kinds of crash to learn). Driver's test about 2 in 3,
  bar 3 the likeliest miss as on A7. Room about 3 in 4: the cross street took about a quarter of
  A7's learned questions, so less is hidden, but the lane is what matters. Request policy on
  tuning about 1 in 2, on the test about 1 in 3: A7's gain was small (+0.13) and needed 4,000
  episodes to show. The look: the driver carries over, the request policy wastes its
  cross-street questions and gains less than on A7.
- **Hindsight (Dec 7, 11:41, stage 1 and the look):**
  - *Gate: bar MISSED.* Ranking AUC on all sampled steps 0.783 (bar 0.80; A7's model on this
    road 0.754). Reported only: of the steps it calls safe (risk under 5%, 29% of all) 0.1% truly
    crash; it calls safe 77% of the careful driver's safe goes; AUC with the lane hidden and no
    car in view 0.825. The chain stopped there, as written. Prediction (9 in 10) was wrong.
    Data: `runs/turn/a8_gate.json`.
  - *The look, A7's driver on A8 as it is (1,000 tuning episodes):* 2 of 3 bars. Never asking,
    minus the bold driver +0.33 +/- 0.18; asking everyone minus never asking +0.42 +/- 0.09;
    crashes per crossing when asking 1.2% against the careful driver's 0.0%, which misses bar 3.
  - *The look, A7's three request policies on A8 as they are (500 tuning episodes, A7's
    prices):* 1 of 3 bars. Over never asking +0.17 +/- 0.11 / +0.09 +/- 0.11 / 0.00; over random
    asking +0.16 / +0.19 / -0.02; over the best simple rule -0.06 / +0.03 / -0.02. 6.0 / 3.1 /
    0.0 questions; 19% of them go to the empty cross street (truck 68%, car 9%).
  - What followed is in the entry above.

## 2026-12-07: Every write-up leads with the joint result
- **Context:** the second test of the request policy with the world-model driver passed at 07:45
  on the day of the talk. Until then the README, paper, talk page, slides and pitch led with the
  Dec 4 result (hand-written careful driver) and showed the world-model driver's test second, as
  the one that had not passed.
- **Options:** (a) keep the order and add the pass as a note; (b) lead with the world-model
  driver's two tests and move the hand-written driver's result behind them as supporting.
- **Choice:** (b), on An's request to redo all the material. Order everywhere: the driver, what
  an answer is worth, the request policy with the world-model driver (first test, then second),
  then the same method with the hand-written driver. The pitch gives the result in its opening.
- **Why:** the assignment asks for a model-based driver and a learned request policy together,
  and that is now what passed. The hand-written driver's result answers a different question.
- **Cost:** the lead result is the smaller one (+0.13 against +0.53) and it needed two tests, so
  every version has to say both in the same breath. The larger, cleaner number is now second.
- **Hindsight:** to fill in after the talk.

## 2026-12-07: The blocked lane is no longer reported
- **Context:** the README, the paper draft and the talk were written around two roads: the blind
  turn (the proposal's road) and the blocked lane, the one road where both learned parts passed
  together (Dec 1). On the morning of the talk An said the blocked lane makes no sense next to a
  proposal about the blind turn.
- **Options:** (a) keep it as a second road, to show both parts passing together; (b) take it out
  of everything a reader is given.
- **Choice:** (b), An's call. Out of the README (its section, table column, models and data rows,
  commands, layout lines), the paper draft (Section III-D, its appendix table, its seeds). The talk
  page and slides never had it. The code, models and test episodes stay in the repo, listed with
  the other unreported roads as the `scout_*` files. The same morning, the sentence that called the
  distance to the peeking rule "what a request policy can go after" came off the page and slide 6.
- **Why:** one story that matches the proposal. On the peeking sentence: that rule beats asking
  everyone for free (+0.44 against +0.27), so part of its lead is hindsight, not a reachable mark.
- **Cost:** nothing reported now shows a model-based driver and a learned request policy passing
  together, which is what the assignment asks for; the blind turn has each passing on its own.
- **Hindsight:** to fill in after the talk.

## 2026-12-07: A second, larger test of the Dec 6 request policy (bars written before the run)
- **Context:** the Dec 6 request policy with the risk-line driver passed on tuning seeds and met 1
  of 3 bars on its one test (1,000 episodes, seeds 47,000,000+): over never asking +0.09 ± 0.07 at
  2 units, +0.05 ± 0.07 at 4, 0.00 at 8, where it does not ask. The taught policy did no better
  (entry four below). At 06:15 on Dec 7 An was given three options and picked this one; An leaves
  at 10:00 for the talk at 12:00.
- **Options:** (a) stop for the day and prepare the talk (my pick); (b) test the same three runs
  once more on enough episodes to tell +0.05 from zero; (c) after the talk, change the prices or
  the road and write new bars.
- **Choice:** (b). `python scripts/risk_learner.py retest 19`: the same three trained runs
  (`night_A7R_T2_s0,s1,s2`, nothing retrained or changed), 4,000 episodes, seeds 48,000,000+
  (unused: the taught policy's test never ran), at 2, 4 and 8 units. Every rule run fresh on the
  same episodes, random asking at the runs' own rate. Left out: the free price and the peeking
  rule (slow; no bar uses either).
- **Bars (the Dec 6 three, measured by the same code, `nt.verdict`):**
  1. Crashes per crossing attempted not above never asking's by more than the 95% interval.
  2. At 2 of 3 prices it beats never asking and random asking at its own rate, interval above 0.
  3. At 2 of 3 prices it beats the best simple rule, interval above 0.
  - *Pass:* all three. It runs once.
- **Why:** 1,000 episodes gave ± 0.07, too wide to call a gain of +0.05 either way; 4,000 give
  about ± 0.035. The policy and the bars are fixed, so the only thing that changes is how well
  the test can see.
- **Cost:** this is a second test after the first did not pass. It is only honest if both are
  reported together wherever either is: "the first test (1,000 episodes) met 1 of 3 bars; a
  second, four times the size, met N of 3". A pass here does not erase the first. It changes
  nothing at 8 units, where the policy is silent, so 2 and 4 units both have to clear. About two
  hours of 19 workers on the morning of the talk.
- **Prediction:** more likely than not to pass, about 60%. 2 units should clear if the gain is
  near the +0.09 to +0.13 seen twice. 4 units is the risk: the two readings are +0.05 and +0.06,
  which is 3 standard errors at this size if true, but a true +0.03 would miss. Bar 1 gets
  tighter too: 3.8% against 3.6% passed on 1,000 episodes with room to spare.
- **Hindsight (Dec 7, 07:45):** **PASS, 3 of 3 bars** (`python scripts/risk_learner.py report`,
  files `runs/turn/night_R_A7R_*`). Over never asking +0.13 ± 0.04 at 2 units and +0.07 ± 0.04 at
  4; over random asking at its rate +0.21 ± 0.04 and +0.18 ± 0.04; over the best simple rule
  +0.11 ± 0.03 (that rule is "ask the truck only" at 2 units) and +0.07 ± 0.04; at 8 units it
  does not ask. 6.5 / 3.1 / 0.0 questions. Crashes per crossing 4.7% against 4.9% for never
  asking. The prediction held, and on the side it called the risk: 4 units cleared by 0.035.
  The two tests agree on size (+0.09 and +0.13, +0.05 and +0.07); the first could not see an
  effect this small. What it does not change: the policy still learned how much to ask more than
  when, and it keeps under half of the +0.31 that free answers are worth. Reported as two tests
  everywhere, never as "passed" alone. What I would do differently: size the first test from the
  tuning gain. +0.06 at 4 units with ± 0.07 was never going to clear on 1,000 episodes, and that
  was knowable before Dec 6's test ran.

## 2026-12-07: The slides are their own deck, not pictures of the talk page
- **Context:** the first slides PDF was the talk page cut into 17 screenshots. An's verdict:
  extremely dense, formatting inconsistent. The page is written to be scrolled and read; a slide
  is looked at for a few seconds from a metre away.
- **Options:** (a) keep cropping the page and tune the crops; (b) a separate deck that reads the
  same results file, one finding to a slide; (c) build the deck in PowerPoint or Google Slides by
  hand.
- **Choice:** (b). `docs/talk/slides.html` (11 slides): a headline that states the finding, one
  figure, a source line, the same frame on every slide. The chart and number code moved to
  `charts.js`, shared with the page, so the two cannot disagree. Printed to PDF by headless Edge.
  The page itself went down to four text sizes, five-column result tables (the other columns
  sit behind a toggle) and shorter captions.
- **Why:** crops inherit the page's density whatever the cut points are, which is what An saw.
  A hand-built deck would have numbers typed by hand, against the rule that every number on the
  page comes from a saved run. Checked by rendering all 11 slides and the PDF's own pages: no
  slide overflows its frame, the PDF has 11 pages at 16:9.
- **Cost:** a second layout to keep in step with the page; slide headlines are new wording, a
  draft for An like the rest. The deck drops detail the page keeps (the three checks one by one,
  the best simple rule's line on the charts, two of the six limits).
- **Hindsight:** to fill in after the talk.

## 2026-12-07: What goes in the repo, and the three things owed (README, paper, slides PDF)
- **Context:** the professor's email (Dec 6) sets a booth with a laptop and a 5-minute pitch. An
  pasted the deliverables again: a README that identifies environment code, agent code, trained
  models and raw data; a 2-page IEEE LaTeX report with the repo link in its references; slides as
  a PDF. An asked for the push so the talk page would reach the laptop, then said the talk page is
  not part of the assignment and should stay out of the repo. `main` had never been pushed before,
  so that push put the whole history on the public repo.
- **Options:**
  - *Talk page and pitch outline:* (a) a commit that removes them and ignores them from now on;
    (b) rewrite the history and force-push. Chose (a): the grader checks the commit history, and a
    rewrite changes every commit. They stay visible in commits before the removal.
  - *Models and raw data* (`runs/` is 5.5 GB and ignored): (a) commit the small blind-turn set;
    (b) a release zip; (c) commands only. An chose (a): 37 MB of world models, request policies
    and every test episode the tables are built from. The world model's training data (33 MB) is
    left to its command.
  - *README:* it already documented the blocked lane in full (the Dec 1 version). (a) Replace it
    with the blind turn; (b) add the blind turn and keep the rest. Chose (b), blind turn first
    because it is the road presented, with a line at the top saying which road has both learned
    parts passing together. An has not confirmed the order.
  - *Slides PDF:* An chose the talk page as a PDF. Printing the page splits sections mid-chart, so
    each section is captured whole and cut just before a small heading (17 pages).
  - *Paper:* An compiles in Overleaf; no LaTeX was installed here.
- **Choice:** removal commit pushed (`3375cd7`); README and the 37 MB committed, not pushed;
  `out/submit/` (ignored by git) holds `paper.tex`, `fig_turn.png` and `slides.pdf`;
  `out/talk_page.zip` is the page for the laptop.
- **Why:** the repo is graded on what the assignment lists; the page is An's presentation aid.
- **Cost:** the talk page and the pitch are no longer under version control. The paper and the
  slides are drafts outside the repo. The paper was never compiled here, so its length is an
  estimate (about 1,200 words of main text, one figure, two tables).
- **Check:** in a fresh clone, the README's three report commands print the saved tables.
- **Hindsight:** (to fill in once An has read the three drafts)

## 2026-12-07: The taught policy's real test: size, seeds and bars (written while the teacher is still being recorded)
- **Context:** An said just after midnight on Dec 7: start the real test whenever the chain
  finishes. An leaves at 10:00 for a talk at 12:00; the chain should end between 04:30 and 05:30.
  The Dec 6 test missed at 4 units with +0.05 ± 0.07: 1,000 episodes could not see that gain.
- **Options:**
  - *Size:* (a) 1,000 episodes as before (± 0.07, about 55 minutes); (b) 4,000 (about ± 0.035,
    2.5 to 3.5 hours on 16 workers); (c) pick the size from the tuning gain. Chose (b), with a
    clock rule and no look at the data: 4,000 if it starts before 05:30, else 2,000 (about
    ± 0.05), so the result is in before An leaves.
  - *The peeking rule on the new episodes:* it is the slow rule and no bar hangs on it. It runs on
    the first 1,000 only; its column compares it with the best simple rule on those 1,000.
  - *The free price:* left out for the learner rows (reported only on Dec 6, no bar).
- **Choice:** `python scripts/teach_turn.py test`, started by a watcher **only if the tuning
  score (entry below) passes all four bars.** No pass on tuning seeds: no real test.
  Seeds 48,000,000+ (unused). Every rule run fresh; random asking at the taught runs' own rate;
  the three taught runs and the three Dec 6 runs on the same episodes, at 2, 4 and 8 units.
- **Bars (the tuning score's four, measured the same way):**
  1. Crashes per crossing attempted not above never asking's by more than the 95% interval.
  2. At 2 of 3 prices it beats never asking and random asking at its own rate, interval above 0.
  3. At 2 of 3 prices it beats the best simple rule, interval above 0.
  4. At 2 of 3 prices it beats the Dec 6 runs (no teacher), interval above 0.
  - *Pass:* all four. It runs once.
- **Cost:** 2.5 to 3.5 hours of the machine. Four times the episodes makes a small gain easier to
  call clear: the size is stated with the result. The policy was trained with a teacher that sees
  the future and is tested without one; say so wherever it is reported.
- **Prediction:** if tuning passes (one chance in three, entry below), the test is somewhat more
  likely than not to pass too: at this size a gain of +0.07 is clear, and a tuning pass needs
  about that at two prices. If it misses, bar 4 at 4 units is the likeliest place.
- **Hindsight (Dec 7, 06:15):** never ran. The tuning score (entry below) met 1 of 4 bars at
  03:51, so by the rule above no test started and seeds 48,000,000+ are still unused. The first
  half of the prediction held: a tuning pass was put at one in three.

## 2026-12-06: Training from the copy of the peeking rule, its pull fading out (step 4), and the bars for its tuning score
- **Context:** the entry below sets a gate on whether the peeking rule's choices can be learned
  from the request policy's input. An said on Dec 6, before the gate was read: if it passes, start
  the training run by itself that night. This entry is written before step 1 has reported.
- **Options:**
  - *How the teacher is used:* (a) fit once, then plain PPO, which can forget the fit in a few
    updates; (b) start from the fit and keep the rule's pull as a loss term that fades to zero,
    so the policy can end up different from the rule (Schmitt et al. 2018, "Kickstarting").
    Chose (b): weight 1.0 at the start, zero from update 100 of 150, 50 updates of PPO alone.
    The weight and the fade are set here once, not tuned.
  - *Length:* (a) 300 updates as on Dec 6; (b) 150. Chose (b): the gain over never asking in the
    three Dec 6 runs was level by update 100 to 150 (run 2 by 50), and a start from the fit should
    need less.
  - *Workers a run:* 5 as on Dec 6 (78 to 101 s an update in three timings on Dec 6) or 9 (57 to
    65 s; above An's usual share of the machine). Same steps an update either way; An's call.
- **Run:** `python scripts/teach_turn.py train`: three runs `teach_A7R_s0,s1,s2`, the Dec 6 setup
  (T2's steps an update, bonus 0.01, the six prices, scored against the same road with no
  questions), started from `runs/ppo/teach_A7R_clone.pt`, the pull from all 2,000 recorded
  episodes. Then `... tune`: the room check's 1,000 tuning episodes (7,906,000+).
- **Bars on tuning seeds (written before training):** the Dec 6 three, measured the same way
  (`nt.verdict`), and a fourth.
  1. Crashes per crossing attempted not above never asking's by more than the 95% interval.
  2. At 2 of 3 prices it beats never asking and random asking at its own rate, interval above 0.
  3. At 2 of 3 prices it beats the best simple rule, interval above 0.
  4. At 2 of 3 prices it beats the Dec 6 runs (no teacher) on the same episodes, each side the
     mean of its three runs, interval above 0.
  - *Pass:* all four, three runs trained. **The real test does not start by itself:** An decides,
    and its size and bars are written then (1,000 episodes gave ± 0.07, too wide for +0.05).
  - *No pass:* An sees the table; the next try is decided with An.
- **Cost:** 2.5 to 4 hours of training and about 40 minutes of scoring. A policy trained with a
  teacher that sees the future: say so wherever it is reported. One weight, one fade, one length:
  a miss does not say another setting would miss. The tuning episodes are the ones step 1 looked
  at; nothing was fitted to them.
- **Prediction (before step 1 and the gate reported):** less likely than not to meet all four,
  about one in three. It asks 1 to 3 times an episode at 2 units and gains +0.10 to +0.20 over
  never asking there, +0.05 to +0.15 at 4 units, and is still silent at 8. Likeliest miss: 4 units
  again (bars 2 to 4), because the rule's choice leans on things the policy cannot see.
- **Hindsight (Dec 7, 06:15): NOT passed, bars [met, missed, missed, missed].** Three runs, 150
  updates, done 03:34; scored on the 1,000 tuning episodes at 03:51 (the chain's shell had stopped
  with the session, so the score was run by hand: `runs/turn_teach/handoff-tune.log`). Over never
  asking +0.08 ± 0.05 / +0.05 ± 0.06 / -0.01 ± 0.06 at 2, 4 and 8 units; over random asking at
  its rate +0.09 / +0.09 / +0.10; against the Dec 6 runs -0.05 ± 0.05 / -0.02 / 0.00. Crashes per
  crossing 3.6% against 3.4%. 1.6 questions an episode at every price; 48% to the car in view, 33%
  to the truck.
  - *Prediction against result:* 1 to 3 questions at 2 units, yes. Gain at 2 units below the
    range (+0.08, predicted +0.10 to +0.20); at 4 units at its bottom edge. "Silent at 8" was
    wrong: it asks the same 1.6 times at every price, so it stopped reading the price, which the
    Dec 6 runs did read. The miss was where predicted (4 units) and also at 8.
  - *What it says (my reading):* teaching did not help. Three learners now land in the same
    place at 2 / 4 / 8 units: PPO alone (+0.13 / +0.06 / 0.00 on these episodes), taught then PPO
    (above), and a predictor of each question's worth fitted to paired replays, tried in another
    session at 05:00 (`scripts/voi_turn.py`, uncommitted: +0.04 / +0.05 / 0.00 on 320 episodes).
    From the saved Dec 6 episodes: before cost the PPO runs earn +0.26 with 6.6 questions at 2
    units, as much as asking everyone earns free with 28, and the cost takes half. So the limit
    looks like what an answer is worth to this driver at these prices, not the training.

## 2026-12-06: Teach the request policy when to ask from the peeking rule: measure, record, and a gate before any training
- **Context:** the Dec 6 learner with the risk-line driver passed on tuning seeds and missed its
  real test (entry two below). Broken down from the saved test episodes: at 2 and 4 units its
  questions earn +0.22 / +0.18 before cost and it pays 0.12 of that back (6.4 / 3.0 questions); the
  peeking rule earns +0.47 with 0.7 questions. My reading, not yet measured: it learned how much to
  ask, not when. An asked whether forcing exploration would fix it, picked the option below, and
  said on Dec 6 to start steps 1 to 3.
- **Options:**
  - (a) More exploration (a larger bonus for random behaviour, or forced early questions). At a
    high price a question at a random moment loses money, so more of them push harder to silence.
  - (b) A cap of one or two questions an episode. Cheap, but a rule the assignment's road lacks.
  - (c) A better clue in the input (how near the driver's risk is to its 10% line).
  - (d) Show it the peeking rule first: fit the policy to the rule's choices, then PPO. Standard
    where a teacher sees more than the student (Chen et al. 2019, "Learning by Cheating"); the
    known risk is that what the teacher sees and the student does not gets averaged away
    (Weihs et al. 2021, the "imitation gap").
- **Choice:** (d), An's pick, in steps, with no training run until a gate is read:
  1. *Measure* (`python scripts/teach_turn.py when`): replay the three Dec 6 policies at 2 and 4
     units on 150 tuning episodes each (seeds 7,906,000+) and, at every step where they decide,
     ask the peeking rule what it would accept there.
  2. *Record* (`... record`): 2,000 episodes of the peeking rule with the risk-line driver, seeds
     4,000,000+ (training side, unused), prices drawn as in training. Saved at every waiting step:
     the policy's input and every question the rule would accept.
  3. *Gate* (`... gate`): fit the request network to those records (first 70% of episodes, the
     next 10% pick the stopping point) and score it on the last 20%.
- **Bar for the gate (written before any of it ran):** on the held-out episodes the fitted copy
  predicts the rule's choices better than a predictor that knows only how often the rule asks
  each car: mean gain in log-loss per episode, 95% interval above 0.
  - An was offered "beats never asking at predicting"; a certain "never" cannot be scored as a
    prediction, so the bar uses the how-often predictor.
  - *Fail:* no training. The input lacks the clue; option (c) comes first.
  - *Pass:* An decides on the training run (step 4); the readings below say what to expect.
  - This bar is easy on purpose and I expect it to be met: the input shows when a reply is on its
    way, and the rule never asks then. The readings carry the information.
- **Readings without a bar:** step 1's table; of the steps the copy ranks highest (as many as the
  rule asks at), the share that are the rule's; and the copy run as a policy, no PPO, on the
  1,000 tuning episodes at 2, 4 and 8 units against never asking (`... clone`).
- **Why:** steps 1 to 3 take about 1.5 hours and need no long training; a training run costs 5 to
  9. If the rule's timing cannot be read from the input, the long run is wasted.
- **Cost:** the policy is then trained with a teacher that sees the future, and every write-up has
  to say so (it is tested without one). The teacher's records come from its own episodes, not
  from situations the student gets itself into; step 1 keeps the rule's choices on the student's
  own steps for later. The rule sends one accepted question picked at random, so the fit targets
  the set of accepted questions, not the one sent.
- **Check before the run:** `python scripts/teach_turn.py verify` replays 12 saved peeking-rule
  episodes (same returns, same questions) and 12 saved Dec 6 learner episodes (same returns) from
  the new loop: 12 of 12 and 12 of 12.
- **Prediction:** step 1: under 15% of the policies' questions land on a step the rule would ask
  at, less than twice the share of such steps (so "how much, not when" holds). Gate: met. Of the
  copy's top-ranked steps, 20 to 40% are the rule's. The copy as a policy: about one question an
  episode and +0.05 to +0.15 over never asking at 2 units, more likely under the Dec 6 learner's
  +0.13 than over it.
- **Hindsight (Dec 7, 06:15):** the gate passed (loss a step 0.0764 against 0.0977) and was the
  wrong gate. The copy could rank steps (0.878) but only 16% of its top-ranked steps were the
  rule's, and run as a policy it gained +0.02 ± 0.05 with 0.6 questions. "Better than knowing how
  often" did not mean "good enough to act on". The copy's score as a policy was read at 00:45,
  before training, with no bar on it; a bar there would have saved the night's training. The
  imitation gap named under option (d) is what happened. Also seen too late: the peeking rule's
  +0.44 is more than asking everyone earns free (+0.27), so part of it is hindsight a real asker
  cannot have, and it was never a mark a request policy could reach (my reading).

## 2026-12-06: Talk page: a recorded episode redrawn in the browser, research below, numbers generated from the runs
- **Context:** An presents Dec 7: three minutes, one laptop screen, people walk up to read it. An
  wanted organised research material and a demo of how the model behaves, nothing elaborate.
- **Options:**
  - *Demo:* (a) run the model live (it can crash in front of the class, and the laptop has no
    Python set up); (b) annotated GIFs from the pygame renderer (built first: fixed size, small
    text, three files that drift out of step); (c) record each step's state once and redraw it on
    a canvas, three panes on one clock.
  - *Numbers:* typed into the page, or generated from the saved runs.
  - *Look:* a slide deck, or one scrolling page with the demo as its first screen.
- **Choice:** (c), on a static page that opens from disk (data loaded as script files: no
  server, no build). `scripts/talk_data.py` writes every number in the research sections from the
  saved runs. Type is the portfolio's pair (Newsreader, JetBrains Mono); colours are the road's;
  the chart colours passed the colour-blind check as a set.
- **Why:** An picked recorded over live. A canvas stays sharp at any screen size, so labels can
  be large enough to read standing up. One clock makes the three panes comparable second by
  second. Generated numbers cannot drift from the runs, and the learner's result goes in by
  running one script.
- **Cost:** the replay is one hand-picked episode (tuning seed 7906151) where the story is clear:
  an illustration, not a result. Its third pane is the rule that peeks at the future, labelled so,
  until a learned policy's pane is recorded. About 600 lines of page code. The GIF path stays in
  `scripts/demo_turn.py` behind a flag, unused.
- **Checked:** two review rounds by helper agents on a cheaper model (a first-time reader, a
  fact-checker against the saved runs, a design critic from screenshots), each claim checked by
  hand before acting. The fact-checker and the reader both caught a real error: the "share of the
  gap" column divided by the wrong total (37 / 32 / 6% shown, 59 / 46 / 6% right; the verdict
  file's `cheat` is already the peeking rule's lead over the best simple rule). Also fixed from
  the reviews: the two charts use different price units and now say so; the crash check compares
  with the same driver never asking while the score columns compare with the bold one, now said;
  the replay says it is a picked episode; the peeking rule is no longer called "best possible".
- **Hindsight:** (fill in after the talk)

## 2026-12-06: Request learner against the risk-line driver on blind turn A7, and its pass/fail (bars written before training)
- **Context:** the room check (entry below) found room: with the risk-line driver the cheating rule
  beats never asking by +0.44 with under one question an episode. No request policy has been
  trained against this driver. Part 3 of the plan An approved on Dec 6.
- **Options:**
  - *Prices (An's choice, Dec 6):* (a) 2, 4 and 8 units, a unit being the price where asking
    everyone stops paying with this driver (0.0068); (b) the old A7 test prices 0.065 / 0.13 /
    0.26, where the room at the top is +0.10; (c) the room check's formula prices, so low that a
    learner could ask freely. An chose (a): the rule that set the Dec 4 prices, with room of
    +0.43 / +0.41 / +0.37.
  - *Training setup:* (a) T2 only, the Dec 4 setup that passed; (b) all three setups again. Chose
    (a): T2 was best on both Dec 4 scenes and T3 failed, and at 98 s an update three runs already
    take the machine's share for a night.
  - *Tuning episodes:* (a) the room check's 1,000 (seeds 7,906,000+), whose rule rows are saved;
    (b) 1,000 new tuning episodes. Chose (a): it saves 1.5 hours and puts the learner in the same
    table as the cheating rule.
- **Run:** `python scripts/risk_learner.py run chain`. Three runs (`night_A7R_T2_s0,s1,s2`), 300 updates,
  the risk-line driver driving, the learner's input from `runs/wm_a7b`. Trained on 0, 1, 2, 4, 8 and
  16 units (0 to 0.109). Each episode is scored against the same road with no questions. 5 workers
  and 2,458 steps a worker, bonus for random behaviour 0.01. Training seeds 2,000,000+ as before.
- **Bars (the Dec 4 three, measured against the risk-line driver never asking):** at 2, 4 and 8
  units (0.0136 / 0.0272 / 0.0543), 1,000 episodes, the learner's score the mean of its three runs:
  1. Crashes per crossing attempted (episodes that timed out left out), learner over three runs
     and three prices: not above never asking's by more than the 95% interval of the difference.
  2. At 2 of 3 prices it beats never asking and random asking at its own rate, interval above 0.
  3. At 2 of 3 prices it beats the best simple rule (never asking, the bold driver, each neighbour
     alone, everyone, the two two-line rules, random at its rate), interval above 0.
  - *Pass:* all three bars, with all three runs trained.
- **Tuning score:** the room check's episodes (7,906,000+), rule rows from `runs/turn/room_a7.json`.
- **Real test, once:** only after a pass on tuning seeds. 1,000 episodes on unused seeds
  47,000,000+, every rule run fresh, same prices, same three bars
  (`python scripts/risk_learner.py test`). An said on Dec 6, before training: a pass on tuning
  seeds starts it by itself.
  - *No pass on tuning seeds:* no real test. An sees the table; the next try is decided with An.
- **Cost:** 5 to 8 hours of training on 15 workers (61 s an update in the smoke run with the three
  runs together, 98 s measured alone earlier), about 1 hour for the tuning score, about 2 for the
  real test. An presents on Dec 7, so the result lands the night before at best. One setup: a miss does not say whether another setup would pass. The prices
  were set on the tuning episodes, so the rules' side of that table is not new; the learner never
  saw them. Bar 1 is the one restated on Dec 4 after tuning results. Against the room check's
  table the learner can also ask in order not to go, which the cheating rule never does.
- **Prediction:** a pass on tuning seeds is somewhat more likely than not. The learner gets about
  half the room at 2 and 4 units (+0.15 to +0.25 over never asking, 1 to 3 questions an episode,
  most to the truck and the first car in line) and meets bars 2 and 3 there; 8 units is a coin
  flip. Bar 1 is the likeliest miss: one neighbour's answer makes this driver go more readily
  (truck only: 4.5% crashes per crossing against never asking's 3.4%), and the interval is about
  1.3 points wide. Second likeliest: a learner that goes silent and scores level with never asking.
  Smoke run (`NIGHT_SMOKE=1`, 2 updates, 16 episodes, seeds 7,900,400+ and 7,900,500+, bugs only):
  training, the tuning score and the chained test all ran and printed their tables.
- **Hindsight (Dec 6):** tuning PASSED, 3 of 3 bars; the real test did NOT pass, 1 of 3 (seeds
  47,000,000+, 1,000 episodes, now used; three runs, 300 updates, 6 h 20 min of training).

  | | 2 units | 4 units | 8 units |
  |---|---|---|---|
  | Tuning: over never asking | +0.13 ± 0.07 | +0.06 ± 0.06 | 0.00 |
  | Tuning: over random at its rate | +0.25 ± 0.07 | +0.15 ± 0.07 | 0.00 |
  | Test: over never asking | +0.09 ± 0.07 | +0.05 ± 0.07 | 0.00 |
  | Test: over random at its rate | +0.19 ± 0.07 | +0.16 ± 0.07 | 0.00 |
  | Test: the cheating rule over never asking | +0.45 | +0.43 | +0.39 |
  | Test: questions an episode | 6.4 | 3.0 | 0.0 |

  - Bar 1 met both times (test: 3.8% crashes per crossing against never asking's 3.6%). Bars 2
    and 3 missed on the test for the same reason: never asking was the best simple rule at every
    price, and at 4 units the lead over it was +0.05 ± 0.07, an interval that reaches below 0.
  - The tuning pass was by a hair: at 4 units the interval's low end was +0.001. The effect on
    the test is about the same size (+0.05 against +0.06); 1,000 episodes cannot tell +0.05
    from 0.
  - Prediction: right that tuning would pass, wrong on nearly everything else. Predicted +0.15 to
    +0.25 over never asking with 1 to 3 questions; got +0.05 to +0.13 with 3 to 6.6. Predicted
    bar 1 as the likeliest miss; it was the one bar met. 8 units was not a coin flip: the policy
    went silent there (0.0 questions).
  - What it learned: to ask often when asking is cheap (58% to the truck, the rest spread over
    the other four), not to time one question. The cheating rule gets +0.45 with 0.7 questions;
    the learner gets a fifth of that with 6.4. It does beat random asking at its own rate at 2
    and 4 units on both sets of episodes.
  - Next try: not started. Decided with An (no negative-result write-up).

## 2026-12-06: Blind turn A7, risk-line driver: is there room for a good asker at any price? (bar written before the run)
- **Context:** asking everyone for free is worth +0.31 to the risk-line driver, a quarter of what
  it is worth to the careful hand-written driver. The A7 prices were set for that driver. Before a
  night of training: does any price leave room? Part 2 of the plan An approved on Dec 6.
- **Options:** (a) train at the old prices and see; (b) score the hand-written asking rules and the
  cheating rule with this driver first, and set prices from that; (c) a stronger cheating rule that
  tries every question at every step and plays each episode out (about 5 hours). Chose (b): an
  hour against a night, and it is the check the hand-written driver's roads all had.
- **Run:** `python scripts/room_turn.py run 1000 7906000 runs/turn/room_a7.json 16`. 1,000 A7
  episodes, tuning seeds 7,906,000+ (unused), asking free, the same episodes for every rule, the
  risk-line driver driving: never asking; each neighbour alone; everyone; the two-line rules; the
  cheating rule; random questions at the cheating rule's rate; and the hand-written bold driver
  for reference. A rule's score at a price is its free score minus price x bits / 100, which is
  exact because the driver's model never sees the price (entry below).
- **The cheating rule for this driver:** it copies the episode and asks one neighbour only if the
  answer would bring the model's risk under the line and going then would not crash (the copy goes
  for 8 s). `Asker.would_go` now works out "would not crash" only when it is needed; the hand
  driver's cheating rules give the saved Dec 2 rows on 8 of 8 seeds after that change.
- **Prices:** 25%, 50% and 75% of the price at which the best simple asking rule stops beating
  never asking (the Dec 2 formula).
- **Bar ("room"):** at 2 of the 3 prices, the cheating rule beats the risk-line driver never asking
  with the low end of the 95% interval above +0.10, and beats the best simple rule (never asking,
  the bold driver, every simple asking rule, random) with the interval above 0.
  - *Met:* An sees the table and picks the prices; training gets its own entry and bars.
  - *Not met:* report to An; nothing is trained.
- **Reported, not a bar:** the same two differences at 0.5 to 16 times the price where asking
  everyone stops paying; whom the cheating rule asks; crashes per crossing for every rule.
- **Cost:** about 1.5 hours on half the machine (the cheating rule takes 30 s an episode). The
  +0.10 is my number. This cheating rule asks only to go sooner; it never asks for the answer that
  would stop a bad go, and asking everyone cut this driver's crashes from 3.1% to 0.4%. So it can
  understate what a good asker gets, and a miss here is weaker evidence than a pass. The second
  cheating rule (`cheat_go`) is left out to halve the time; it matched the first on the smoke run.
- **Prediction:** about even. The cheating rule leads never asking by about +0.2 with under one
  question an episode, so that half holds up to prices well above the bar's. The likelier miss is
  the best simple rule at the lowest price, where asking everyone is nearly free and also gets the
  answers that stop a bad go. Smoke run (16 episodes, 7,901,000+, bugs only): everything ran;
  the cheating rule asked 0.8 questions an episode, 92% of them to the first car in line.
- **Hindsight (Dec 6):** bar MET, 3 of 3 prices (tuning seeds 7,906,000+, 1,000 episodes, now used;
  about 1.5 hours). Tuning seeds: this sets prices, it is not a result for the paper.
  | rule | score, free | arrive | crash | timeout | crashes per crossing | questions | stops paying at |
  |---|---|---|---|---|---|---|---|
  | hand-written bold driver | -0.77 | 76% | 22.3% | 2% | 22.7% | 0 | |
  | never asking | -0.41 | 80% | 2.8% | 18% | 3.4% | 0 | |
  | truck only | -0.35 | 82% | 3.9% | 14% | 4.5% | 4.3 | 0.0083 |
  | first car in line only | -0.40 | 76% | 0.4% | 24% | 0.5% | 6.7 | 0.0007 |
  | truck and first car | -0.23 | 81% | 0.5% | 19% | 0.6% | 9.9 | 0.0094 |
  | everyone | -0.15 | 82% | 0.5% | 17% | 0.6% | 28.2 | 0.0068 |
  | random, cheating rule's rate | -0.38 | 81% | 2.8% | 17% | 3.4% | 0.8 | 0.0251 |
  | cheating rule | +0.03 | 89% | 2.0% | 9% | 2.2% | 0.7 | 0.3396 |
  - *At the bar's prices (0.0024 / 0.0047 / 0.0071):* cheating rule minus never asking +0.44 +/-
    0.06 at all three; minus the best simple rule +0.27 +/- 0.07 (everyone) / +0.35 +/- 0.07 /
    +0.39 +/- 0.07 (truck and first car).
  - *At 2 / 4 / 8 / 16 times the price where asking everyone stops paying (0.0068):* minus never
    asking +0.43 / +0.41 / +0.37 / +0.30, all +/- 0.06. From 4 times up no simple rule beats never
    asking, so the two comparisons are the same one.
  - *At the old A7 test prices (0.065 / 0.13 / 0.26), worked out from the same rows:* +0.36 /
    +0.27 / +0.10. The cheating rule stops paying at 0.34.
  - *Whom it asks:* truck 42%, first car in line 52%, the rest 6%. 0.7 questions an episode.
  - *What the gain is:* mostly waiting less (timeouts 18% to 9%, arrivals 80% to 89%). It leaves
    most of the crashes in (2.2% per crossing against 0.6% for asking everyone), as expected of a
    rule that only asks in order to go.
  - *Also seen:* asking the truck, the known car or a cross-street car alone raises crashes per
    crossing (4.5 to 4.8% against 3.4%): one answer makes this driver go more readily.
  - *Prediction:* wrong on size. I expected a lead of about +0.2 and a possible miss against
    asking everyone at the lowest price; the lead is +0.44 and it beats asking everyone even
    when asking is free (+0.18), because picking the moment gets the car across where asking
    everyone still waits.
  - *Open:* An picks the prices for training. Data: `runs/turn/room_a7.json`, `.log`.

## 2026-12-06: The risk-line driver as a class the training loop can use (check written before the run)
- **Context:** the driver that passed lives inline in `scripts/risk_turn.py`. The training loop
  (`lwta/ppo.py`), the rule check and the learner's test all take a driver class with `reset`,
  `act`, `.committed` and `.safe_with`. Part 1 of the request-policy plan An approved on Dec 6.
- **Options:**
  - *Whose model state:* (a) the driver keeps its own, updated inside `act`; (b) it reads the
    training loop's planner. (b) saves one model update a step but only works inside that loop;
    the rule check and the never-asking episode that training scores against have no planner.
  - *The price:* the price is one of the numbers in the observation (`lwta/env.py`, `vec[3]`) and
    the world model reads it. (a) show the driver's model the real price; (b) always show it 0.
- **Choice:** `RiskLineDriver` in `lwta/planner.py`, own model state, price shown as 0. It rebuilds
  last step's action from its own drive and the question the env sent (`env.last_requests`). The
  model copies load once per worker. `go_risk` moved from the gate script to `lwta/planner.py`.
  Switch: `"risk_driver": true` in the scene (`lwta/ppo.py`, `scripts/check_turn.py`,
  `scripts/eval_turn_ppo.py`); with it the learner's input comes from `runs/wm_a7b` too.
- **Why:** the driver passed with the price at 0, so that is the driver that was tested. A driver
  that does not look at the price also keeps one never-asking baseline for every price, and lets
  free-asking episodes be scored at any price afterwards.
- **Cost:** the model is updated twice a step in training (once for the driver, once for the
  learner's input, which does see the price). `safe_with` ignores the messages it is handed: this
  driver cannot be asked "would you go with a different answer" without running the model again,
  so the old one-step asking rule (`voi`) does not work with it.
- **Check (no new seeds; both must hold):**
  1. `scripts/risk_turn.py`, now on the class, gives the saved rows of
     `runs/turn/risk_a7_worst.json` on its first 48 seeds (46,000,000+, already used): return,
     ending and questions equal in every row of all five conditions. Pass: 240 of 240.
  2. `python scripts/eval_turn_ppo.py smoke risk`: the learner's loop with no questions scores
     exactly like the never-asking rule on 16 smoke seeds (7,900,000+), at price 0 and at 0.1298.
     Pass: 16 of 16 at both.
- **Hindsight (Dec 6):** check MET, 2 of 2.
  1. 240 of 240 rows equal (48 seeds, five conditions; 32 s on 12 workers).
  2. 16 of 16 at price 0 and 16 of 16 at 0.1298. The old driver's smoke still gives 16 of 16.
  - *Control for the price rule (16 smoke seeds, never asking, price 0.1298; not a result):* with
    the real price shown to the driver's model, 4 of 16 episodes come out differently (one
    timeout becomes an arrival 16 s sooner). So the price does move this model, and hiding it is
    what keeps the tested driver. Script: `price_control.py` in the session scratchpad.
  - *Training time (two updates, the Dec 4 setup T2, 5 workers, machine otherwise idle):* 98 s an
    update, against 64 s for the Dec 4 run with the hand-written driver while nine runs shared
    the machine. 300 updates: about 8 hours a run, more with three runs at once.
  - Not checked: the cheating rule with this driver. It copies the driver mid-episode, and it
    judges "going would be right" with the hand-written driver's `threat`, which this class does
    not have. That belongs to part 2.

## 2026-12-06: Blind turn A7 risk-line driver, most worried copy, on fresh seeds (bar written before the run)
- **Context:** the tuning look below: at the 10% line, reading the most worried of the three model
  copies instead of their average brought crashes per crossing from 5.8% to 1.2% (careful driver
  1.6%) and kept bars 1 and 2. Picked from six variants on those episodes.
- **Options weighed:** this variant; the 6% line on the average (also closes the gap, more waiting,
  little margin on bar 1); accepting the 5.6% as it stood.
- **Decision (An):** this variant, once, on fresh seeds. `scripts/risk_turn.py` (`go_risk(...,
  worst=True)`), line 10%, model `runs/wm_a7b`, 1,000 episodes, seeds 46,000,000+ (unused), asking free.
- **Bar (all three, unchanged):** (1) never asking, risk-line minus the better hand-written
  never-asker: low end of the 95% interval above -0.25; (2) asking everyone minus never asking:
  interval above 0; (3) crashes per crossing when asking everyone: not above the careful driver's
  by more than the 95% interval of the difference.
- **What a pass means:** a model-based driver for A7 (the decision to go is the learned model's;
  the approach to the line is hand-written). Next would be the request policy trained against it;
  not started without An.
- **Prediction:** all three about 2 in 3. Bar 3 is the likeliest miss; bar 1 next (more waiting
  when never asking).
- **Hindsight (Dec 6):** bar MET, 3 of 3 (seeds 46,000,000+, 1,000 episodes, now used).
  Hand-written: bold -0.71 (21.3% crashes), careful never asking -1.07 (43% timeouts), careful
  asking everyone +0.11 (92% arrive, 2.3% crashes, 6% timeouts, 18.0 questions).
  Risk-line never asking: -0.41, 79% arrive, 3.1% crashes, 18% timeouts.
  Risk-line asking everyone: -0.10, 84% arrive, 0.4% crashes, 16% timeouts, 27.5 questions.
  1. Never asking, minus the bold driver: +0.30 +/- 0.17 (bar: low end above -0.25), pass.
  2. Asking everyone minus never asking: +0.31 +/- 0.08 (bar: above 0), pass.
  3. Crashes per crossing, asking everyone: 0.5% against 2.4%, pass.
  Asking everyone, risk-line minus careful driver: -0.21 +/- 0.08: it is safer and waits more
  (16% timeouts against 6%).
  Limits: a look after a failed world-model gate (3 of 4), with the line and the reading of the
  copies picked on tuning seeds; one fresh run, not repeated. Asking was free; no request policy
  has been trained against this driver, and what asking is worth to it (+0.31) is about a quarter
  of what it is worth to the careful driver (+1.18). The approach to the line is hand-written.
  Data: `runs/turn/risk_a7_worst.json`.

## 2026-12-06: Blind turn A7 risk-line driver: closing the crash gap, a look on tuning seeds (not a result)
- **Context:** on fresh seeds the risk-line driver met bars 1 and 2 and missed bar 3 (5.6% crashes
  per crossing against the careful driver's 2.7%). An: try to close the gap.
- **Looked at (1,000 episodes, tuning seeds 7,905,000+, asking free):** the line at 6 / 8 / 10%,
  read from the three model copies' average risk or from the most worried copy.
  Careful driver asking on these episodes: +0.19, 1.6% crashes per crossing.
  | line, reading | asking: return | crashes per crossing | timeouts | never asking minus bold | gain from asking |
  |---|---|---|---|---|---|
  | 10%, average (as tested) | -0.01 | 5.8% | 5% | +0.39 | +0.33 |
  | 8%, average | -0.03 | 3.2% | 10% | +0.36 | +0.36 |
  | 6%, average | -0.15 | 0.6% | 17% | +0.05 | +0.54 |
  | 10%, most worried | -0.09 | 1.2% | 14% | +0.38 | +0.27 |
  | 8%, most worried | -0.31 | 0.4% | 22% | +0.11 | +0.33 |
  | 6%, most worried | -0.55 | 0.0% | 30% | -0.33 | +0.52 |
- **Where the 10%-average driver crashes (asking, 960 goes):** 43 of its 55 crashes come from the
  197 goes made with the lane hidden and no answer saying clear (21.8% crash). With an answer
  saying clear: 2 crashes in 442 goes. With a car in view: 10 in 307.
- **Reading:** the model lets the car go blind too easily; the copies disagree at those moments,
  so reading the most worried copy removes most of them. 10% with the most worried copy keeps the
  most return among the variants that close the gap. Cost: more waiting (14% timeouts against 5%)
  and about 0.08 of return when asking. It was picked from six on these episodes.
- **Data:** `gap.py`, `gap.json` in the session scratchpad.

## 2026-12-06: Blind turn A7: the risk-line driver on fresh seeds (bar written before the run)
- **Context:** on tuning seeds (entry below) a driver that goes when the model's imagined go-now
  crash risk is under 10% gained from asking and came close to the careful hand-written driver.
  The 10% line was picked on those episodes.
- **Options weighed:** (a) this reading with the three planner bars unchanged; (b) drop bar 3
  (crashes no higher than the careful driver's), which was my strictness and not the
  assignment's; (c) retrain so the full planner scores waiting plans properly (90 min plus a reading).
- **Decision (An):** (a), bars unchanged. `scripts/risk_turn.py`, line fixed at 10%, model
  `runs/wm_a7b`, 1,000 episodes, seeds 45,000,000+ (unused), asking free. "Asking everyone" is the
  hand rule's pattern for both drivers.
- **Bar (all three):** (1) never asking, risk-line minus the better hand-written never-asker: low
  end of the 95% interval above -0.25; (2) asking everyone minus never asking: interval above 0;
  (3) crashes per crossing when asking everyone: not above the careful driver's by more than the
  95% interval of the difference.
- **What a pass means:** a model-based driver candidate for A7 in which the decision to go is the
  learned model's and the approach to the line is hand-written. Next would be the request policy
  trained against it; not started without An.
- **Prediction:** bars 1 and 2 pass (about 9 in 10 each); bar 3 about even (3.1% against 2.3% on
  the tuning episodes, and the line was picked there). All three: about 1 in 2.
- **Hindsight (Dec 6):** bar NOT met, 2 of 3 (seeds 45,000,000+, 1,000 episodes, now used).
  Hand-written: bold -0.62 (19.8% crashes), careful never asking -1.04 (41% timeouts), careful
  asking everyone +0.11 (92% arrive, 2.6% crashes, 5% timeouts).
  Risk-line never asking: -0.30, 85% arrive, 6.6% crashes, 8% timeouts.
  Risk-line asking everyone: -0.04, 88% arrive, 5.2% crashes, 6% timeouts, 17.9 questions.
  1. Never asking, minus the bold driver: +0.32 +/- 0.17 (bar: low end above -0.25), pass.
  2. Asking everyone minus never asking: +0.26 +/- 0.11 (bar: above 0), pass.
  3. Crashes per crossing, asking everyone: 5.6% against 2.7%, FAIL.
  Asking everyone, risk-line minus careful driver: -0.15 +/- 0.09.
  First model-based driver here that beats both hand-written never-askers and gains from answers.
  It gains less from them than the careful driver does (+0.26 against +1.15), because it already
  drives well without them, and it crashes about twice as often when asking. Prediction held:
  bars 1 and 2 passed, bar 3 was the coin flip and lost. Data: `runs/turn/risk_a7.json`.

## 2026-12-06: Blind turn A7: two looks on tuning seeds after the planner's 1 of 3 (not a result)
- **Context:** with the creep rule the planner matched the hand never-asker but crashed more with
  answers and gained nothing. An: a hand-written driver does not meet the assignment, keep going.
- **Looked at (480 episodes, tuning seeds 7,904,000+, asking free, model `runs/wm_a7b`):**
  1. *Was it the asking pattern?* The planner asking as the hand rule does (each neighbour when its
     answer is missing or older than 2 s, 28 questions an episode) instead of at every step (89).
     No: gain from asking +0.03 +/- 0.19, crashes 12.9% against 6.2% never asking.
  2. *A simpler model-based driver:* the hand driver's approach (go to 8 m before the line, creep
     to 1 m before it), but it goes when the model's imagined go-now crash risk is under a line.
     Line 5% / 10% / 14% / 20%: never asking -1.03 / -0.39 / -0.42 / -0.52; asking -0.51 /
     +0.04 / -0.02 / -0.15; crashes when asking 0.4% / 3.1% / 6.5% / 10.8%.
     Same episodes, hand-written: bold -0.77, careful never asking -1.20, careful asking +0.12 (2.3% crashes).
     At the 10% line: gain from asking +0.43 +/- 0.16; never asking it beats the bold driver by
     +0.38 +/- 0.25; asking, it is -0.08 +/- 0.12 from the careful driver.
- **Reading:** the model's go-now risk is good enough to drive on; the planner's scoring of
  waiting plans is what fails. The 10% line was picked on these episodes, so it needs fresh seeds.
- **Cost of the simpler driver:** the approach to the line is hand-written; only the decision to
  go is the model's. That has to be said plainly wherever it is described.
- **Data:** `step12.py`, `step12.json` in the session scratchpad.

## 2026-12-06: Blind turn A7 planner: no creeping past the line, one more reading (written before the run)
- **Context:** the reading below failed 0 of 3. The check after it found the planner creeps past
  the stop line into the road and is hit there (86% of its crashes end on a creep).
- **Options weighed:** (a) stop and keep the hand-written driver; (b) a rule on top of the planner:
  it may creep only up to 1 m before the line, as the hand-written driver does, and from there
  chooses among stop and go plans only; (c) collect creeping past the line and wait-then-go labels
  and retrain (about 90 min plus a reading).
- **Decision (An):** (b). `Planner.drive(creep)`, `PlannerAgent(creep_until=-1.0)`, set in
  `scripts/plan_turn.py`. Cost: one hand-written rule inside the model-based driver; it has to be
  stated wherever the planner is described.
- **Run:** same reading, same three bars, same model (`runs/wm_a7b`), 1,000 episodes, seeds
  44,000,000+ (unused), asking free. Still a look: the gate did not pass.
- **Smoke (24 tuning episodes, 7,903,000+):** planner never asking 8% crashes, 25% timeouts;
  asking everyone 17% crashes, 8% timeouts. Too few episodes to judge.
- **Prediction:** not met. Crashes fall a lot and timeouts rise; bar 3 (crashes per crossing not
  above the careful driver's 3.7%) is the likeliest miss, then bar 1. Chance of all three: 1 in 6.
- **Hindsight (Dec 6):** bar NOT met, 1 of 3 as built (seeds 44,000,000+, 1,000 episodes, now used).
  Hand-written: bold -0.75 (22.1% crashes), careful never asking -0.95 (40% timeouts), careful
  asking everyone +0.12 (3.0% crashes, 4% timeouts).
  Planner never asking: -0.78, 75% arrive, 4.5% crashes, 20% timeouts.
  Planner asking everyone: -0.81, 78% arrive, 12.0% crashes, 10% timeouts.
  1. Never asking, minus the bold driver: -0.03 +/- 0.17 (bar: low end above -0.25), pass.
  2. Asking everyone minus never asking: -0.03 +/- 0.13 (bar: above 0), FAIL.
  3. Crashes per crossing, asking everyone: 13.4% against 3.1%, FAIL.
  Asking everyone, planner minus careful driver: -0.93 +/- 0.14. Pessimism 1: 1 of 3 (bar 2 only).
  The creep rule did what it was for: never asking, the planner now matches the better hand-written
  never-asker with a fifth of its crashes. The miss is in using answers: with answers it goes more
  and crashes almost three times as often, so it gains nothing, where the careful driver gains
  +1.07 from the same answers. Prediction right on the verdict and on bar 3, wrong on bar 1 (it
  passed) and I did not expect bar 2 to fail. Cause not measured; one known difference: this
  agent asks at every step (88 questions an episode against the hand rule's 17), a pattern the
  training episodes do not have. The hand-written driver stays. Data: `runs/turn/plan_a7_nocreep.json`.

## 2026-12-06: Blind turn A7: planner reading run after a failed gate, as a look (written before the run)
- **Context:** the retrained model (`runs/wm_a7b`) passed 3 of 4 gate bars; it missed bar 3 (calls
  20.5% of the careful driver's safe goes safe at the 5% line). The chain said no planner reading.
- **Options weighed:** (a) honest calibration of its risk, then re-gate: checked on the gate's own
  moments first, it would call 58.7% safe, a miss again; (b) move the safe line to about 14% and
  re-gate: likely passes, but it changes what "safe" means and the model is the same; (c) retrain
  with a direct crash-if-go output: the planner would not use it; (d) run the planner reading.
- **Decision (An):** (d). The planner compares plans by value and never uses the 5% line, so the
  reading tests the driving itself. Bar 3 turned out a poor stand-in for it.
- **Run:** the planner reading entry below, its three bars unchanged, `PLAN_WM=runs/wm_a7b/wm_*.pt`,
  1,000 episodes, seeds 42,000,000+ (unused), asking free.
- **What it counts for:** a look, since the gate did not pass. If the three bars are met the
  planner is a candidate driver and needs one confirming run on fresh seeds before any claim. If
  not, the hand-written driver stays.
- **Prediction:** about even. Most likely miss: bar 1, the planner waiting too long (timeouts)
  because its risk for a safe go sits near 8%.
- **Hindsight (Dec 6):** bar NOT met, 0 of 3 as built (seeds 42,000,000+, 1,000 episodes, now used;
  the first attempt died with a restart before saving, nothing was seen).
  Hand-written: bold -0.83 (23.1% crashes), careful never asking -1.04 (43% timeouts), careful
  asking everyone +0.05 (3.5% crashes).
  Planner as built: never asking -2.15, asking everyone -2.13; it crashes in 44% of episodes and
  never times out.
  1. Never asking, minus the bold driver: -1.32 +/- 0.22 (bar: low end above -0.25), FAIL.
  2. Asking everyone minus never asking: +0.03 +/- 0.06 (bar: above 0), FAIL.
  3. Crashes per crossing, asking everyone: 43.5% against 3.7%, FAIL.
  Pessimism 1: 1 of 3 (asking gains +0.18 +/- 0.08), still 43.5% crashes.
  It crashes about twice as often as the driver that always goes at the line, with no timeouts, so
  it is not waiting at all. My prediction (too much waiting) was wrong in direction. Cause not
  measured. One thing known: the go-now labels trained the model on going from real moments, and
  nothing taught it what waiting and then going leads to, which is the other half of every plan
  the planner compares. The hand-written driver stays. Data: `runs/turn/plan_a7.json`.
  **Check afterwards (Dec 6, tuning seeds 7,903,000+, 240 episodes; An asked why):** "not waiting
  at all" above was wrong. The planner creeps: 71% of its steps are creep, 7% stop, 22% go. It
  creeps past the stop line into the road and is hit there: in 86% of its crashes the last action
  is creep, 94% have no go at the end, and the car is 3 to 17 m past the line. At 1,724 moments at
  the line it picks go-now at 0% of those where going crashes and at 2.9% of those where going is
  fine; a waiting plan scores higher by 0.87 even when going is fine (it gives a fine go a 22%
  crash chance; truly 0%). So two faults: it does not know creeping past the line is being in the
  road (the data has almost no such creeping), and it rates going too low once at the line.
  Scripts and rows: `why.py`, `why2.py`, `why.json`, `why2.json` in the session scratchpad.

## 2026-12-05: Blind turn A7 world model, one capped retry: teach it what going now leads to (bar unchanged, written before the run)
- **Context:** the gate below passed 2 of 4. The model reads answers well and a car in view badly:
  305 of its 391 false "safe" calls had a car in view that was due (going crashes 43%, it says
  21%). The data held about 1,800 forced goes. An: try a run aimed at that.
- **Options:** (1) more labels for the same question: at a share of the steps at the line, copy
  the episode, let the copy go for 8 s, and save what happened and when; the model learns to
  imagine that outcome; (2) give the model the visible car as numbers (distance, speed) instead of
  grid cells, a new input; (3) a mixed driver, the model for the hidden lane and a hand rule for
  cars in view. Chose (1) with An: it changes only the data and one loss term, so a different
  result has one cause. (2) is the next thing if this misses; (3) is half hand-written.
- **What changes:**
  - *Data* (`scripts/collect_turn.py ... cf`): the same 4,000 episodes (seeds 40,000,000+), with a
    go-now label on 20% of the steps where the car is at the line and has not gone. About 29,000
    labels (smoke run: 7 an episode, 41% crashes). The episodes themselves are unchanged: the
    smoke run's outcome table matches the unlabelled one row for row.
  - *Training* (`go_now_loss` in `lwta/world_model.py`): from each labelled state the model
    imagines going and is scored against the copy: nothing until step k, then the crash or arrival.
    Everything else as before. Saved to `runs/wm_a7b`.
- **Gate:** the same script and the same four bars, word for word, on 1,000 new episodes, seeds
  43,000,000+ (unused). The first model (`runs/wm_a7`) and the Nov 19 one are scored on the same
  steps, reported only.
- **Is this teaching to the test?** The label is the gate's own truth, on different episodes. The
  gate measures the one thing a planner needs from the model, so training on it is the point; the
  fresh seeds are what keep it honest.
- **If 4 of 4:** the planner reading (entry below) runs as written, with `PLAN_WM=runs/wm_a7b/wm_*.pt`,
  on seeds 42,000,000+. An approved the chain on Dec 5.
- **If not:** report; this was the one capped retry. An chooses.
- **Cost:** about 2 hours on half the machine (collection is slower with the copies: about 35 min).
  The model is now told directly about "go now" but not about "wait two seconds, then go", so a
  planner may find waiting plans look better or worse than they should; the planner reading is
  where that would show.
- **Prediction:** bar 2 passes, a bit better than even (crashes among "safe" calls fall from 14.8%
  to under 5%). Bar 1 is less sure: about 0.80 needs the car-in-view steps to rank well, and the
  car still reaches the model as grid cells. Bars 3 and 4 hold. All four: about 2 in 5 again.
- **Hindsight (Dec 6):** NOT passed, 3 of 4 (seeds 43,000,000+, 7,124 steps from 1,000 episodes;
  26,785 go-now labels, 39% crashes; training 70 min). Planner reading not run.
  1. Ranking, all steps: AUC 0.868 (bar 0.80), pass. First A7 model on the same steps: 0.718.
  2. Steps called safe: 0.0% crash (bar 5%), pass. But it calls only 360 steps (5.1%) safe.
  3. Of the careful driver's 845 safe goes it calls 20.5% safe (bar 80%), FAIL. First model: 82.0%.
  4. Ranking, lane hidden and no car in view: AUC 0.791 (bar 0.75), pass.
  The car-in-view weakness is fixed: there going crashes 42.3% and the model says 44.8% (before:
  43% against 21%). The miss is a new one: its risk for a truly safe go sits just above the 5% line
  (median 7.9%, 80th percentile 12.6%), so it ranks well and still calls almost nothing safe.
  Looked at afterwards on the same steps, so not a result: with the line at 15% it would call 86.4%
  of safe goes safe with 4.5% crashes among its safe calls. The planner does not use the 5% line; it
  compares plans by value. My prediction (bar 2 likely, bar 1 unsure) missed which bar would fail.
  Data: `runs/turn/gate_a7b_wm.json`, `runs/wm_a7b/`.

## 2026-12-05: Blind turn A7: a first reading of the planner as the driver, chained after the gate (bar written before either result)
- **Context:** An approved starting the planner step unattended if the gate below passes ("Yes,
  chain it"), so the overnight hours are used. Written while the world model was still training.
- **Options:** (a) the real planner test at once, on unused seeds; (b) a reading on tuning seeds
  with the planner as built and one written-down variant, the real test only after An has seen
  it. Chose (b): a real test runs once, and an untuned planner nobody has looked at would most
  likely spend it. The blocked lane's planner also had a tuning reading before its test.
- **Only if the gate passes all four.** Otherwise this does not run.
- **Run:** `python scripts/plan_turn.py run 1000 42000000 runs/turn/plan_a7.json 12`. 1,000 A7
  episodes, tuning seeds 42,000,000+ (unused), asking free, same episodes for every row:
  - the bold driver; the careful driver never asking; the careful driver asking everyone;
  - the planner (`lwta/planner.py`, 23 plans "stop or creep for s steps, then go" over 8 s, the
    `runs/wm_a7` model) never asking and asking everyone on every step;
  - the same with pessimism 1 (plan value = the three copies' mean minus their spread). That is
    the one variant. Nothing else is tuned.
- **Bar, for the planner as built (pessimism 0)**, the assignment's bar as on Nov 26 and 27: the
  driver plans with a learned model and uses what it is told; it need not match the hand-written one.
  1. Never asking, planner minus the better hand-written never-asker (bold or careful): low end
     of the 95% interval above −0.25 (the blocked lane used −0.10 on a prize of +0.36; A7's is +0.86).
  2. Asking everyone, the planner gains over itself never asking: interval above 0.
  3. Crashes per crossing attempted, asking everyone: the planner is not above the careful driver
     by more than the 95% interval.
  - *Met:* worth the real test on unused seeds and then a learner trained with the planner
    driving, each with its own entry. An decides; nothing more runs unattended.
  - *Met only with pessimism 1:* report it as the variant; An chooses.
  - *Not met:* report which bar failed and what the planner did (crossed blind, never went, ignored
    answers). An chooses.
- **Reported:** asking everyone, planner minus the careful driver; arrive, crash and timeout shares.
- **Cost:** about 10 minutes on 12 threads. The −0.25 is my number. A never-asking planner that
  maximises the score may cross blind as the bold driver does (bold is the better never-asker on
  A7), which bar 1 allows and bar 3 does not judge; the learner's crash bar would then be read
  against a driver that gambles, and the write-up has to say so.
- **Prediction:** if the gate passes, about even. Bar 2 is the likeliest to pass (the gate's bar 4
  already asks that answers move the model). Bar 1 is the risk: plans are open-loop, the car cannot
  stop again once "go" begins in a plan, and the value past 8 s comes from the mixed drivers' data.
- **Hindsight:** not run. The gate below passed 2 of 4, and this was written to run only on 4 of 4.
  Seeds 42,000,000+ are unused.

## 2026-12-05: Blind turn A7: can a world model trained on it tell a safe go from an unsafe one? (gate written before the run)
- **Context:** A7 has a passing request learner (Dec 4) but a hand-written driver, and the
  assignment asks for a model-based one. The only planner tried on a blind turn was on Nov 19, on
  the old road, and it failed because the model's crash risk at the moment of going was the same
  in crashing and safe episodes (7.6% against 6.9%). An's point: nobody has tried on A7, so we do
  not know. A7 is friendlier: nobody changes their mind, every car answers, the answer fixes are in.
- **Options:** (a) present A7 with the hand-written driver and the blocked lane as the model-based
  one, no new runs; (b) build the whole chain (world model, planner test, learner retrained with
  the planner driving), two to three nights; (c) run only the first gate, the thing that failed on
  Nov 19, and decide on (b) from its result. Chose (c) with An: one evening, tuning seeds only.
- **Data** (`scripts/collect_turn.py`): 4,000 episodes on A7, seeds 40,000,000+ (unused). Each
  drives with one rule: the careful driver never asking, asking everyone, asking the truck then the
  first car in line, asking at random, or the bold driver. In half the careful episodes the car is
  made to go from the line at a random moment, so the data holds crossings the careful driver
  would never try. Random requests (15% of steps) and drive actions (5%) mixed in, as on Nov 19.
- **Model:** the Nov 19 design unchanged (`lwta/world_model.py`), three copies, 20 epochs, saved
  to `runs/wm_a7`. `scripts/train_wm.py` only gained a data folder and an output folder.
- **Gate** (`scripts/gate_turn_wm.py`): 1,000 careful-driver episodes on seeds 41,000,000+
  (unused, never trained on), asking rules in rotation. At the step the careful driver goes, and
  at 10% of the steps it waits at the line, the episode is copied and the copy is made to go for
  8 s: whether it crashes is the truth. The model's crash risk for "go now" is its imagined 8 s of
  going, scored the way the planner scores a plan. On the smoke run (seeds 7,901,500+) going
  crashed on 16% of sampled steps and on none of the careful driver's own.
- **Bar, all four** (the numbers are mine, not from a source; An can change them before the result):
  1. Ranking over all sampled steps: AUC at least 0.80.
  2. Not fooled: of the steps the model calls safe (risk under 5%), at most 5% truly crash. On
     Nov 19 this is where it failed.
  3. Not useless: of the steps where the careful driver goes and does not crash, the model calls
     at least 80% safe.
  4. Uses what it is told: on steps where the lane is hidden and no car is in view, so only an
     answer can tell, AUC at least 0.75.
  - *All four:* a planner test against the careful driver is worth a night, with its own entry and
    bar written first.
  - *Otherwise:* report which failed; An chooses. No planner is built.
- **Reported, not a bar:** the same four numbers for the Nov 19 model on the same steps.
- **Cost:** about 3 hours on half the machine (An's limit: 50 to 60%). A pass says the model can
  judge a go, not that a planner driving with it beats the careful driver; that is the next test.
  The copies are forced to keep going, which is what the careful driver does once it commits, but
  a planner could also stop again. Tuning seeds; nothing here is a result for the paper.
- **Prediction:** about 2 in 5 for all four. Bar 1 passes (a car in view is easy to read). Bar 3
  passes. Bar 2 is the risk: the model has to be right exactly where it is most confident. Bar 4
  is the other risk, since it needs the answers to change the model's mind. The Nov 19 model fails
  all four (smoke run: risk 12.2% where going crashes, 11.5% where it does not).
- **Hindsight:** **gate NOT passed, 2 of 4** (`runs/turn/gate_a7_wm.json`, 7,144 sampled steps from
  1,000 episodes, run once; data 2 min, training 77 min, gate about 2 min). The planner reading
  did not run.
  - *Bar 1, ranking:* AUC 0.709 (needs 0.80). **Fail.**
  - *Bar 2, not fooled:* it calls 36.9% of steps safe and 14.8% of those crash; its own risk
    there is 3.5%. **Fail.**
  - *Bar 3, not useless:* it calls safe 81.3% of the careful driver's safe goes. Pass.
  - *Bar 4, uses what it is told:* AUC 0.765 with the lane hidden and no car in view. Pass.
  - *It has signal now:* mean risk 24.1% where going crashes against 11.3% where it does not
    (the Nov 19 model on the same steps: 16.2% against 11.2%, AUC 0.633, 5% of safe goes called safe).
  - *Where it is fooled (same rows, looked at after the result):* 305 of its 391 false "safe"
    calls have a car in view that is due. On those steps going crashes 43% of the time, the model
    says 21%, AUC 0.607. With the lane hidden and a fresh answer in hand it is good: AUC 0.885,
    0.8% crashes among the steps it calls safe. With the lane in the ego's own view: AUC 0.999.
    So it reads answers well and reads a car it can see badly.
  - *A likely cause, not tested:* the data holds about 1,800 forced goes, perhaps half with a car
    in view, and the car reaches the model only as cells in the grid.
  - *Prediction:* right on bars 3 and 4 and on bar 2 being the risk; wrong on bar 1, which I
    expected to pass because a car in view is easy to read. It was the hard part.
  - *Open:* An chooses what follows.

## 2026-12-04: Blind turn: overnight training on the long, always-blind hidden lane (bars written before the run)
- **Context:** An chose this after the count below: train a request learner on the one road from
  the long-lane look where the truck is out of the picture and the cheating rule clearly leads.
- **Road L1:** hidden lane 160 m, truck never leaves, second blocker always there, every car and
  the truck connected, `GapDriver`, reported distances not cut off. Only the first car in line
  answers for the lane; the car-behind reports are off (at 100% connected they added −0.04 ± 0.04).
- **Options:** (a) this; (b) the same with 50% connected, where asking recovers little; (c) the
  same with the car-behind reports on, which needs a new input so the learner can tell who
  answered. Chose (a): no new env code, only the driver switch in `lwta/ppo.py` and
  `scripts/eval_turn_ppo.py`.
- **Run:** `python scripts/night_long.py run`. Setups T1, T2, T3 as last night, three runs each,
  300 updates, all nine at once. Prices 0, 1, 2, 4, 8, 16 units; one unit is 0.0156, where asking
  everyone stops paying in the look. Scored at 2, 4 and 8 units (0.031, 0.062, 0.125) on 1,000
  tuning episodes, seeds 17,000,000+. Smoke run on seeds 7,900,900+ went through end to end.
- **Bars** (the same three as the A7 test, per setup, three runs averaged):
  1. Crashes per crossing attempted: the learner is not above the cautious never-asker by more
     than the 95% interval.
  2. At 2 of 3 prices the learner beats the better never-asker (bold or cautious) and random
     asking at its own rate, intervals above 0.
  3. At 2 of 3 prices the learner beats the best simple rule (two-line rules and `lane_car`
     included), interval above 0.
  - *A setup meets all three on tuning seeds:* the best one is tested once on seeds 750,000+
    (unused), 1,000 episodes, same bars. That result is the result. An approved the automatic test
    for last night's search; it is on here the same way, and An is told so.
  - *None does:* report; nothing is tested; An chooses.
- **Reported, not a bar:** whom the learner asks. The reason for this road is a learner that does
  not lean on the truck.
- **Cost:** the room is small. In the look the cheating rule is +0.40 / +0.35 / +0.25 over the
  better never-asker at the three prices, about a third of A7's, with intervals near ± 0.14 at
  1,000 episodes. The better never-asker here is the bold one (−0.30 against −1.27 for the
  cautious one), and it crashes on 14% of crossings; the learner drives cautiously, so it starts
  0.97 behind bold and has to earn that back by asking. Bar 1 compares with the cautious one.
  About 8 hours of the whole machine.
- **Prediction:** more likely fail than pass, about 1 in 3. Bar 1 passes. Bar 2 passes at 2 units
  and maybe 4. Bar 3 is the hard one: at 2 units the rule "ask the first car" already gets +0.13,
  at 4 and 8 the best rule is bold never-asking and the learner has to stay above it while paying.
  Questions: first car in line (lane and car together) over 70%, truck under 10%.
- **Hindsight:** no result. The machine was shut down at 9:35 pm with the runs at update 190 of
  300 (T1, T3) and 112 (T2). A restart at 12:36 am began all nine from zero and An had it stopped;
  the saved policies hold 8 to 14 updates. Nothing was scored, no test ran, seeds 750,000+ are
  unused. Not rerun: An chose to try a model-based driver on A7 instead (entry above).

## 2026-12-04: Blind turn: "any car with a radio answers for the lane" counted before building; not built
- **Context:** after the long-lane look An chose the follow-up: let the nearest connected car in
  the hidden lane, wherever it sits in line, report what is ahead of it, so that silence at 50%
  connected stops being ambiguous.
- **What I got wrong when proposing it:** a connected first car far up the lane already clears the
  lane ("first" mode), and the second car already reports the first ("relay"). The new rule adds
  only the case "first two cars have no radio, a later one does". An empty lane still has nobody in
  it to answer.
- **Count** (80 smoke seeds 7,900,800+, long always-blind road, 50% connected, relay on; not a
  test). Steps the ego waits at the line: never asking 7,882, asking everyone 3,895. Of the 3,895:
  - a car in view is due: 2,633. Nothing to ask.
  - not safe to go: 378.
  - safe, cars in the lane but none has a radio: 309. No question helps.
  - safe, lane empty: 179. Only a cross-street car can say so.
  - safe, first car has a radio: 180 (answer on its way or just gone stale).
  - safe, first two no, a later one yes: 160. This is all the new rule could reach: 4% of the
    waiting, 2 steps (0.4 s) an episode.
  - safe, first no, second yes: 56 (relay already handles it).
- **Also:** on these seeds asking everyone scores −0.07 at 50% and +0.11 at 100%, against −1.44
  for the cautious never-asker. The "21% against 70% recovered" gap in the look is about 0.2 of
  return, measured against a prize of +0.6, so it looks bigger than it is.
- **Decision:** not built. Expected gain is smaller than the relay's (+0.05 to +0.08), and the bar
  from the look would not be met. Reported to An; An chooses what follows.
- **Cost:** 80 episodes on smoke seeds, one road; the count is of steps, not of return.

## 2026-12-04: Blind turn: a hidden lane twice as long, and the car behind reporting the car in front (a look on tuning seeds; bar written before the run)
- **Context:** the passing learner sends 70% of its questions to the truck. An asked whether a
  scene exists where the truck is not so necessary: an unconnected car with a connected car behind
  it, both going straight. Could asking the car behind help?
- **Why it cannot help on today's road** (found in the smoke run, before any bar): the hidden lane
  is 80 m. At 12 to 15 m/s every car in it is within about 6 s, and the ego needs 6 s
  (`CLEAR_TIME` + 1). A reported position never says "go". Only "the lane is empty" (the truck)
  and "I will stop" (the first car) do. Using reported distance and speed changed no score.
- **Options:** (a) keep the road and accept the truck; (b) a longer hidden lane, so cars exist that
  are more than 6 s away and "the nearest car is 110 m out" is a reason to go; (c) more lanes or
  occluders, a new scene. Chose (b) with An: it is the smallest change that makes An's example mean
  something.
- **What was built** (all off by default; with them off, last night's A0 screen reproduces on 8 of
  8 episodes for two rules):
  - `hidden_extra`: metres added to the far end of the hidden lane only (`lwta/road.py`). 80 here,
    so 160 m.
  - `far_reports`: a reported distance is no longer cut off at 60 m.
  - `relay`: the "car" question goes to the second car in line, which reports the first car's
    position and speed, not its intent. If the first car's own word on stopping is under 2 s old,
    it stands.
  - `GapDriver` (`lwta/policies.py`): a fresh answer clears the lane if the reported nearest car
    is 6 s or more away, or the first car says it will stop, or a cross-street car sees no car.
    The truck's "no car" no longer clears the lane: it sees 60 m, under 5 s of road.
  - `lane_car` rule: keep the first and second car's answers fresh.
- **Run:** `python scripts/look_relay.py run`, then `report`. Roads "long" and "long, always blind"
  (truck never leaves, second blocker always there). Cars and truck 50%, 80%, 100% connected. Modes
  "first" (only the first car in line answers for the lane) and "relay". 500 episodes per rule,
  tuning seeds 16,000,000+, crash −5. No cheat_go, no random asking (time).
- **Bar, at 50% connected in "relay", on either road:**
  1. Asking everyone recovers at least 2/3 of what knowing everything is worth.
  2. The car behind helps: asking everyone, relay minus first on the same episodes, 95% interval
     above 0.
  3. Whom matters: at 4 units the cheating rule beats the best simple rule (the two-line rules and
     `lane_car` included) with the interval above +0.05, and no one target gets over 60% of its
     questions.
  - *All three:* worth an overnight training run on that road, with its own entry.
  - *1 and 3 without 2:* the long road is worth it; the relay is not what does it. An chooses.
  - *Otherwise:* report; An chooses.
- **Cost:** the truck is close to useless on this road by construction, so "the truck matters less"
  is partly built in rather than found. `GapDriver` is a new driver rule, not tested beyond this
  look. The learner's inputs do not yet show which car answered.
- **Prediction:** the prize is larger than today's (+0.48), above +0.8 when always blind. The
  relay's effect is small, interval through 0: the second car is seldom there, connected and needed
  at once. Recovery at 50% stays under 2/3, because an empty lane can now only be confirmed by a
  cross-street car. The cheating rule's questions go mostly to the first car and the cross cars.
- **Hindsight:** bar NOT met at 50% on either road (`runs/turn/look_relay_report.md`, 500 episodes
  per rule, run once, 45 min).
  - *Bar 1, recovery at 50% with relay:* 22% (long) and 21% (always blind). At 80%: 61% / 60%. At
    100%: 68% / 70%.
  - *Bar 2, the car behind:* relay minus first at 50% is +0.05 ± 0.05 (long) and +0.08 ± 0.05
    (always blind). At 80% and 100% it is zero or slightly negative (−0.04 ± 0.04 at worst).
  - *Bar 3:* at 50% the cheating rule minus the best simple rule is +0.15 ± 0.18 / +0.18 ± 0.19,
    not above +0.05. At 100%: +0.27 ± 0.18 / +0.36 ± 0.17. Largest share of its questions 52 to
    70%, always the first car in line.
  - *The truck:* 0 to 7% of the cheating rule's questions everywhere. The first car in line took
    its place (52 to 70%); the second car gets 8 to 21%, the cross cars 16 to 31% together.
  - *Prize:* +0.51 ± 0.16 (long), +0.60 ± 0.17 (always blind). The 32-episode smoke run's +1.1
    was noise.
  - *Why 50% fails (my reading):* silence means either "no car" or "no radio", and nothing but a
    cross-street car can confirm an empty lane, which is the best time to go.
  - *Predictions:* right on the relay being small, on recovery at 50% and on where the questions
    go. Wrong on the prize when always blind (+0.60, not above +0.8).
  - *Open:* An chooses what follows.

## 2026-12-04: Crash bar restated as crashes per crossing attempted, then the real test (written before the test; changed after the tuning results)
- **Context:** in the overnight search every pair missed bar 1 ("the learner crashes no more often
  than the careful driver that never asks") by under a point. On A7 never asking times out in 43%
  of episodes and gets across in 56%; the learner gets across in 89%. Per crossing attempted they
  are level (1.8% against 1.7%). Even knowing everything misses the old bar (1.3% against 1.0%).
- **What was wrong with the bar:** it counted crashes per episode, so a driver that never moves
  looked safe. The score already charges for not making it (about −2.5); the bar did not. An's
  point: the reading of the data should penalise what we don't want and reward what we do.
- **Options:** (a) keep the bar, which fails anything that crosses more often; (b) drop it and judge
  on score alone, but a crash then costs only twice a timeout; (c) crashes per crossing attempted.
  Chose (c) with An.
- **Bar 1 now:** crashes divided by episodes that did not time out, learner (three runs, three
  prices) against never asking. Pass if the learner's rate is not above never asking's by more
  than the 95% interval of the difference. Bars 2 and 3 unchanged.
- **Real test:** `python scripts/night.py run` rescores the six pairs from the saved tuning
  episodes with this bar; among those that pass, the pair with the largest average lead over the
  best simple rule is tested once on seeds 740,000+, 1,000 episodes, same prices, same three bars.
- **Cost:** this bar was changed after seeing tuning results, and any write-up has to say so. The
  test seeds are unused. A pass is a pass on the changed road (A6 or A7), not on today's.
- **Prediction:** A7 with T2 is picked. It passes bars 1 and 2. Bar 3 is the risk: at the highest
  price it was −0.12 ± 0.14 on tuning seeds, so it needs both lower prices again.
- **Hindsight:** **PASS, 3 of 3 bars** (`docs/RESULTS_turn_night.md`; A7 with T2, runs
  `night_A7_T2_s0,s1,s2`, seeds 740,000+, 1,000 episodes, run once). The first learner to pass on a
  blind turn.
  - Rescored on tuning seeds, four pairs passed (T1 and T2 on both scenes); A7 with T2 had the
    largest lead and was the one tested.
  - *Bar 1:* 2.1% crashes per crossing against 1.8% for never asking, inside the interval.
  - *Bar 2, minus never asking:* +0.53 ± 0.14 / +0.32 ± 0.14 / +0.03 ± 0.14 at 2 / 4 / 8 units;
    minus random asking at its rate +0.76 / +0.82 / +0.90. Two of three prices.
  - *Bar 3, minus the best simple rule:* +0.37 ± 0.06 (the two-line rule) / +0.32 ± 0.14 /
    +0.03 ± 0.14 (never asking). Two of three prices.
  - *Questions:* 2.4 / 1.8 / 1.5 an episode; truck 70%, the car it knows 18%, the lane 10%.
  - *Still true:* the cheating rule is +0.5 to +0.7 ahead of the best simple rule, so the learner
    gets about half of what is there. The road is A7, not today's. Bar 1 was restated after the
    tuning results. The driver is still hand-written.
  - *Prediction:* right on all three counts.

## 2026-12-04: Blind turn overnight search: scenes where an answer is worth more, three training setups, and an automatic real test (rules and bars written before the run)
- **Context:** two learners failed on the connected blind turn. With prices counted, the Dec 3 look
  showed a wide range where asking everyone loses and the cheating rule still gains (everyone stops
  paying at 0.011, the cheating rule at 0.21), but only the cheating rule sits there. An ruled out
  stopping and asked for a search that runs overnight on the whole machine. An approved the scene
  changes and an automatic real test.
- **Why the learners failed (my reading, not measured):** the prize is small next to the noise
  (+0.36 against a crash at −5; +1.70 on the blocked lane); training prices sat where asking
  everyone still pays (top 0.023); the bonus for random behaviour (0.03) outweighed one question's
  price (about 0.015); each update saw only about 50 episodes.
- **Options weighed:** (a) retrain on higher prices only, about 2 h, tests two of the four causes;
  (b) change the scene first, then train; (c) both overnight, the scene screen first. Chose (c):
  the machine is free all night and (a)'s result alone would not say whether the scene is the limit.
- **Stage A, scenes** (`scripts/night.py`, hand-written rules, 500 episodes per rule, tuning seeds
  15,000,000+, crash −5, every car connected, plain replies). One change each from today's road:
  - A0 none. A1 hidden-lane traffic 1.5x. A2 a step of waiting costs −0.03, not −0.01.
    A3 no car changes its mind (`p_switch` 0). A4 the truck never leaves and the second blocker is
    always there. A5 60% of cars are polite, not 30%.
  - A6 = the two single changes with the largest prize, combined. A7 = the three largest.
  - *Prize:* knowing everything minus the better never-asking rule. *Unit price:* the price at
    which asking everyone stops paying. *Middle price:* 4 units.
  - **A scene qualifies** if the prize is at least +0.8 AND, at the middle price, the who-aware
    rule that cannot see the truth (`cheat_go`) keeps at least half of the cheating rule's gain
    over never asking.
  - **The two qualifying scenes with the largest prize go on.** Fewer than two: filled by largest
    prize, marked as fills.
- **Stage B, training** (blocked lane's scoring, careful driver, 300 updates, three runs each).
  Prices 0, 1, 2, 4, 8 and 16 units of that scene. Bonus for random behaviour 0.01.
  - T1 as above. T2 the same with 4x the episodes per update. T3 the same with the bonus fading to
    zero. The world model the learner reads is the old one (Nov 19), unchanged.
- **Scoring** each of the six scene-and-setup pairs: 1,000 episodes on tuning seeds 14,000,000+ at
  2, 4 and 8 units (prices where asking everyone loses). Bars, as before:
  1. The learner crashes no more often than the careful driver that never asks.
  2. At 2 of 3 prices it beats never asking and random asking at its own rate, 95% interval above 0.
  3. At 2 of 3 prices it beats the best simple rule, 95% interval above 0. The simple rules now
     include the two two-line rules from Dec 2 (`truck_lane`, `truck_then_lane`).
- **Real test, automatic:** if any pair meets all three bars with all three runs trained, the one
  with the largest average lead over the best simple rule is tested once: 1,000 episodes, seeds
  740,000+, same prices, same three bars. Only that one pair is tested. No pair passes: no test.
- **Smoke test:** `NIGHT_SMOKE=1` runs every step on 16 episodes and 2 updates (seeds 7,900,300+).
- **Cost:** about 8 h on 30 of 32 threads. Six tries on tuning seeds means a pass there can be
  luck, which is why the real test follows. A2, A3 and A5 change the rules of the road, so a pass
  on one of them is a pass on that road, not today's. 1,000 scoring episodes instead of the 500 I
  told An: at 500 the intervals are about ±0.17, too wide for the effects expected.
- **Prediction:** A3 and A4 raise the prize most; no single change reaches +0.8, a combination may.
  T2 does best. The likeliest failure is a learner that goes silent at 4 and 8 units. A pass on
  bar 3 is less likely than on bar 2, because the two-line rules are now in the comparison.
- **Hindsight:** no pair met all three bars, so no real test ran and seeds 740,000+ are unused.
  Four of six pairs met bars 2 and 3; every pair missed bar 1 by a fraction of a point
  (`docs/RESULTS_turn_night.md`; ran 02:31 to 12:59, 10.5 h, not 8).
  - *Scenes:* only A7 qualified (heavier traffic + nobody changes their mind + always blind):
    prize +0.86 ± 0.20. A6 (the first two of those) went on as a fill at +0.69 ± 0.09. Today's road
    +0.48; no single change passed +0.67. Tripling the cost of waiting (A2) and more polite cars
    (A5) lowered the prize.
  - *Learners, minus never asking at 2 / 4 / 8 units:* A7 T1 +0.38 / +0.18 / −0.33; A7 T2 +0.44 /
    +0.21 / −0.12; A6 T1 +0.25 / +0.18 / +0.03; A6 T2 +0.37 / +0.24 / +0.03 (all ± 0.14). All four
    beat random asking at every price and the best simple rule at 2 and 4 units. T3 (bonus fading
    to zero) failed bars 2 and 3 on both scenes.
  - *Questions:* 1.5 to 3.1 an episode at 2 and 4 units (18 to 24 in the two failed learners), 66
    to 89% to the truck.
  - *Bar 1:* learner 1.6% crashes against 1.0% for never asking on A7, 1.3% against 1.2% on A6.
    Never asking is 10 to 12 crashes in 1,000 episodes, so the bar as written (no more often,
    exact) turns on one or two crashes. I did not change it after the run.
  - *Predictions:* right that no single change reaches +0.8 and a combination does, and that T2 is
    best. Wrong that A3 and A4 would lead (A1 did), and wrong that bar 3 is harder than bar 2 (they
    passed together: at 4 and 8 units the best simple rule is never asking). The silent learner
    showed up only at 8 units (0.3 to 0.6 questions).
  - *Open:* An decides whether to run the real test with bar 1 restated before the run.

## 2026-12-03: Blind turn: do shared views make asking pay with half the cars connected? (a look on tuning seeds; bar written before the run)
- **Context:** both request learners failed on the connected blind turn. The professor suggested
  that a reply carry the answering car's sensor data, read by the ego as its own. An asked whether
  going back to about 50% connected would then make whom to ask interesting, since different cars
  hold different information. On Dec 2 the limit at 50% was reach: asking everyone recovered −4%.
- **What a shared view is** (`share_views` in `lwta/env.py`, off by default):
  - A reply from the truck (while parked, within its 60 m), a cross-street car, or the first car in
    line also carries what that car sees at that moment: which stretch of road, and which cars
    (itself included).
  - The ego counts that stretch as seen for 2 s (`view_fresh`, the same 2 s the driver already
    trusts an answer). The cars enter the driver's own tracker when the view arrives.
  - The first car in line still says whether it will stop. Only it knows that.
  - Prices, delays and who can answer are unchanged. No noise on a shared view.
- **Three modes compared:** "replies" (Dec 2, as built); "views" (`ViewDriver`: a "no car" answer
  no longer clears the lane by itself, only the merged view or a will-stop answer does); "both"
  (views on top of the Dec 2 replies, `LineDriver`).
- **Run:** `python scripts/look_views.py run`, then `report`. 50%, 80% and 100% connected, 500
  episodes per rule on tuning seeds 13,000,000+ (the Dec 2 sweep's), crash −5.
  - Smoke test: with the switch off, "ask everyone" and the cheating rule match the Dec 2 check on
    8 of 8 episodes each.
- **Bar for going on with shared views at 50%:** in "views" or "both", asking everyone recovers at
  least 2/3 of what knowing everything is worth (the check's condition 2), AND the cheating rule
  beats the best simple rule at the middle price with the interval above +0.05.
  - *Met:* worth a fresh check on unused seeds, with its own entry.
  - *Not met at 50% but met at 80%:* report it; An chooses.
  - *Not met:* shared views don't rescue 50%; stop.
- **Cost:** tuning seeds, already used three times, so this can only say "worth a real check". The
  grid's car channels don't show shared cars yet, which a learner's input would need.
- **Prediction:** at 50% "views" recovers well under 2/3: with half the radios off, the car with
  the view often can't answer, and a view doesn't change that. "views" lands below "replies" at
  100%, as the Dec 2 try (c2) did (−36%), because a truck that sees part of the lane no longer
  clears it. "both" is at or slightly above "replies".
- **Hindsight:** bar NOT met at 50%, and not at 80% either (`runs/turn/look_views.json`, 500
  episodes per rule, run once). Knowing everything is worth +0.36 ± 0.16 over never asking at
  every rate.

  | Connected | Mode | Asking everyone recovers | Cheating rule minus best simple rule, middle price | Crashes, asking everyone |
  |---|---|---|---|---|
  | 50% | replies | −4% | can't test | 5.2% |
  | 50% | views | 20% | −0.07 ± 0.10 | 5.6% |
  | 50% | both | 34% | −0.01 ± 0.10 | 5.4% |
  | 80% | replies | 46% | +0.12 ± 0.08 | 5.8% |
  | 80% | views | 48% | +0.04 ± 0.10 | 6.2% |
  | 80% | both | 60% | +0.15 ± 0.10 | 6.0% |
  | 100% | replies | 74% | +0.15 ± 0.09 | 5.8% |
  | 100% | views | 48% | +0.15 ± 0.11 | 7.0% |
  | 100% | both | 54% | +0.07 ± 0.10 | 7.0% |

  - *Shared views help when radios are scarce and hurt when they aren't.* At 50% asking everyone
    goes from −4% to 34%; at 100% it drops from 74% to 54%, with more crashes (7.0% against 5.8%).
  - *The truck gains the most.* "Ask the truck only" with both: −0.49 / −0.23 / −0.05 at 50 / 80 /
    100%, against −0.59 / −0.42 / −0.28 with replies. At 100% it beats asking everyone (−0.12).
  - *Whom the cheating rule asks barely changes:* truck 49 to 67%, first car in line 15 to 29%,
    0.5 to 0.7 questions an episode in every row.
  - *Prediction:* right that 50% stays well under 2/3 and that "views" falls below "replies" at
    100%. Wrong that "both" is never below "replies": it is at 100%.
  - *Not looked into:* why more views crash more at 100%. A guess: the views bring more cars into
    the driver's tracker, and its timing misreads slow or stopped cars (the Dec 2 crash entry).
  - Nothing changed after the run. `share_views` stays in the code, off.

## 2026-12-02: Can a two-line rule do what the cheating rule does on the blind turn? (diagnosis on tuning seeds; pass/fail written before the run)
- **Context:** the professor's worry is that a hand-written rule could do the learner's job. On the
  connected blind turn the cheating rule sends 86% of its questions to the truck or the oncoming
  lane. An asked whether the road should be a green light (no cross traffic, so the hidden car
  really comes fast), which would drop the other 11%. None of the check's simple rules chains two
  questions, so the worry was never tested.
- **Rules** (both with `LineDriver`, asking only while the driver waits):
  - `truck_lane`: keep answers under 2 s old from the truck (while it is there) and from the first
    car in line.
  - `truck_then_lane`: the same, but ask the first car in line only once a car is known to be
    coming (the truck reported one, or one is in view).
- **Roads:** "now" (the connected check's settings) and "nocross" (the same with no cross traffic;
  there "ask everyone" means the truck, the lane and the car, and random asking is not run).
- **Seeds:** tuning 13,000,000 to 13,000,499, the sweep's 500, crash −5, prices 0.0057, 0.0115 and
  0.0172 (the check's). On "now" the other rules come from the sweep.
- **Smoke test:** "everyone" and "cheat" match the sweep on 8 of 8 episodes each. No cross car
  appears on "nocross". Both short rules ask only the truck and the lane.
- **Bar** (the check's bar 3 with the two short rules added to the simple rules), per road:
  - *Choosing whom to ask is not trivial* if the cheating rule beats the better short rule with
    the 95% interval above +0.05 at 2 of 3 prices.
  - *Otherwise* a short rule does about as well, and the professor's point holds for that road.
  - *Reported only:* cheating rule minus the best of the old simple rules, questions, crashes.
- **What follows:**
  - *Not trivial on "nocross":* the green-light road keeps the research question.
  - *Trivial on both roads:* whom to ask needs more on the blind turn (more lanes, cars that
    cannot answer), or the blocked lane stays the main scenario.
- **Cost:** these tuning seeds were already used by the sweep and the crash replay. This is a
  diagnosis, not the real test.
- **Code:** `short_rules.py` in the session scratchpad (see the entry below for the path).
- **Hindsight (Dec 2): split.**
  - *Today's road: not trivial, 2 of 3.* The cheating rule minus the better short rule
    (`truck_then_lane`): +0.11 / +0.16 / +0.21 ± 0.09. With free questions the short rule is only
    0.06 behind (−0.08 against −0.02), but it asks 5.0 questions a trip to the cheating rule's 0.7.
    Most of the lead is asking less, not asking someone else.
  - *Green-light road: a short rule does about as well, 0 of 3.* The cheating rule minus
    `truck_lane`: +0.05 / +0.08 / +0.12 ± 0.07; free, +0.39 against +0.40. It would also miss the
    check's bar 3 against the old simple rules (minus asking everyone: +0.08 / +0.12 / +0.16 ± 0.08,
    1 of 3 above +0.05).
  - *Reported only:* with no cross traffic every rule does better (never asking −0.35 against
    −0.94, its crashes 5.0% against 6.4%). Not looked into.
  - *What it says:* on the blind turn the professor is right about whom to ask: the truck and the
    first car in line are nearly always the ones. What is left for a learner is when a question
    is worth its price. The green light makes the road realistic and leaves almost nothing to
    learn about whom.

## 2026-12-02: What the careful rules crash into on the connected blind turn (diagnosis on tuning seeds; no decision yet)
- **Context:** the fresh connected check passes at a crash of −5 but fails at −50, on the
  traffic-level intervals (`docs/RESULTS_turn_connected.md`). Every careful rule crashes 4 to 6% of
  the time, free full information included, so at −50 crashes swamp the gap. I replayed every crash
  of three rules on 500 tuning episodes (seeds 13,000,000 to 13,000,499, every car connected, crash
  −5, from the Dec 2 sweep) and labeled the car each one hit.

  | Rule | Crashes | Changed its mind after we went | Timing misjudged | Car never checked | Other |
  |---|---|---|---|---|---|
  | Free full information | 26 (5.2%) | 15 | 8 | 2 (van, westbound car) | 1 (polite car stayed polite) |
  | Never ask, careful | 32 (6.4%) | 20 | 10 | 2 (westbound cars) | 0 |
  | Ask everyone | 29 (5.8%) | 18 | 8 | 1 (westbound car) | 2 (polite car stayed polite; hidden car due in 2.7 s) |

- **Causes:**
  - *Mind changes (over half):* a polite oncoming car turns not polite while our car is crossing.
    Each polite car flips with chance 0.01 a step, three times that after the truck leaves: about
    14% over a ~3 s crossing with the truck there, 37% after. The answer was true when given; no
    answer can foresee this. 15 crash seeds are shared by all three rules.
  - *Timing:* `eta_to_conflict` uses the car's current speed, so a slow car reads as 6 to 25 s
    away and a stopped one as never arriving; the driver goes and the car speeds up. A car also
    counts as "passed" at 3 m, less than a car length.
  - *Never checked:* `CONFLICT` holds only the eastbound cross lane and the southbound lane, so
    westbound cross cars and the truck/van pulling away are never checked.
  - Only 1 of the 87 crashes is the case asking is meant to fix (a not-polite car, hidden, due in
    2.7 s). Under free full information, 24 of the 26 cars hit were in plain view when our car went.
- **Options:**
  1. Scenario: a car that has stopped for our car does not change its mind while our car is in its
     path.
  2. Driver: time arrivals at the speed a car will reach, and count "passed" only after a car length.
  3. Driver: also watch westbound cross cars and the truck/van.
  4. Change nothing; run more episodes at −50 to narrow the intervals.
  5. Change nothing; report at −5 only.
- **Choice:** none yet. An's read: "bad luck/implementation, rather than a failure of the model."
  The data agree for the −50 failure: nearly all crashes are scenario chance (1) or the hand-written
  driver (2, 3), not missing information. It does not explain the first learner's failure (entry
  below), which asked 20 to 24 questions spread over everyone; that is a learning problem, and the
  retry above is aimed at it.
- **Why log it now:** the blind-turn session can weigh these options around the retry's test.
- **Cost:** these come after seeing results, so any of 1 to 3 needs the check rerun on unused seeds
  with pass/fail written first. They make crossing safer for every rule, never asking included, so
  the −5 gap (what information is worth) may shrink too.
- **Prediction (guess):** with 1 to 3, free full information falls from 5.2% toward 1% (25 of its
  26 crashes are in those groups), and never asking falls about as far (all 32 of its). The −50
  check would then turn on time saved, not crashes; whether the gap stays at 0.30 or more is unknown.
- **Hindsight:** pending.
- **Data:** `crash_causes.py`, `crash_{oracle,never,everyone}.json` and `sweep_100.json` in
  `C:\Users\azure\AppData\Local\Temp\claude\7a9f7d20ef731528\c3c61236-9a0c-470a-8892-52e10d3ba68a\scratchpad\`
  (temporary, not in the repo; the script reruns from the sweep in one process).

## 2026-12-02: Blind turn learner retry: the blocked lane's scoring, and its pass/fail (written before training)
- **Context:** the first learner on the connected blind turn failed 1 of 3 bars (entry below). It
  asked 20 to 24 questions an episode at every price. The likely cause I named: it learned from the
  raw score, where a question's price (0.003 to 0.02) is buried under the luck of the road (scores
  swing by several points between episodes).
- **Options:** (1) the blocked lane's scoring, nothing else changed; (2) also retrain the world
  model on the connected scene; (3) both at once.
- **Choice (An):** 1. One change, so a different result has one cause.
  - *Reward:* each step, minus the price paid at that step (the change in `env.log["paid"]`). At the
    last step, add the episode's score before prices minus the same driver's score with no questions
    on the same road (same seed, second `TurnEnv` with the same config). Undiscounted (`gamma=1.0`).
  - *Switch:* `PPO_RELATIVE=1` (`scripts/train_ppo.py`, `lwta/ppo.py`). Without it the code trains as
    before.
  - *Unchanged:* network, gate, the `connected` price grid, 300 rounds, 6 workers a run, `LineDriver`,
    the Nov 19 world model in `runs/wm`.
  - *Runs:* `rel_s0,s1,s2` (seeds 0, 1, 2).
    `PPO_RELATIVE=1 PPO_WORKERS=6 python scripts/train_ppo.py rel_s0 300 0 connected`.
  - *Smoke test (seeds 7,900,100+):* with no questions, the training reward is exactly 0 on 26 of
    26 episodes. With the starting policy, 36 episodes, 364 questions, mean +0.33.
- **Test, once** (seeds 730,000 to 730,999, never used; 1,000 episodes; crash −5): exactly the test
  of the entry below, with `rel_s0,rel_s1,rel_s2`.
  `python scripts/eval_turn_ppo.py test rel_s0,rel_s1,rel_s2 730000 1000`, then
  `report 730000 1000 docs/RESULTS_turn_learner_rel.md`. An approved starting it right after
  training, unattended.
- **PASS, all three** (the same bars as the entry below, word for word):
  1. The learner crashes no more often than the careful driver that never asks.
  2. At 2 of the 3 prices (0.0057 / 0.0115 / 0.0172), the learner beats never asking (the better of
     bold and careful) AND random asking at its own rate, with the low end of the 95% interval
     above 0.
  3. At 2 of the 3 prices, the learner beats the best simple rule (best of never asking, each single
     neighbor, everyone, and random, at each price), with the interval above 0.
- **If it fails:** report to An before changing anything.
- **Why:** subtracting the no-question score on the same road removes most of the road's luck from
  the training signal, so what is left is what the questions changed, minus what they cost. It is
  what the blocked-lane learner trained on.
- **Cost:** every training episode is driven twice, so training is slower. The world model is still
  the old scene's. The test is still 1,000 episodes, so intervals are about ±0.12 against never
  asking.
- **Prediction:** questions per episode fall well below 20 and fall as the price rises. Bars 1 and
  2 pass. Bar 3 is a coin flip: it has to beat asking everyone by more than about 0.05 at two
  prices, which needs it to choose whom, and the scoring only makes the price visible, it doesn't
  teach whom. If the count stays near 20, the scoring wasn't the cause.
- **Hindsight:** FAIL, 1 of 3 bars, the same bars as the first try
  (`docs/RESULTS_turn_learner_rel.md`, run once; training 52 min, twice the first try's because each
  episode is driven twice).
  - *Bar 1 passes:* the learner crashes 3.8% of the time, against 6.0% for never asking.
  - *Bar 2 fails, 1 of 3:* it beats random asking at its own rate at every price (+0.18 / +0.24 /
    +0.27). It beats never asking only at the cheapest price: +0.25 ± 0.12, then +0.09 ± 0.12 and
    −0.02 ± 0.12.
  - *Bar 3 fails, 0 of 3:* −0.02 ± 0.05 and −0.03 ± 0.05 against asking everyone, −0.04 ± 0.08
    against asking the truck only. The cheating rule beat the best simple rule by +0.11 / +0.24 /
    +0.34.
  - *It still asks a lot:* 23.8 / 20.1 / 18.3 questions an episode at the three prices (25.8 when
    free), spread over everyone: truck 28%, east 23%, the car it knows 22%, west 15%, lane 12%. In
    training the count went up, from 14 to 20 in the first 30 rounds to 22 in the last 30, in all
    three runs.
  - *Prediction:* wrong. The count does fall a little as the price rises (the first try's didn't),
    but it stays near 20, so by my own line the scoring wasn't the main cause.
  - *Likely causes, untested:* (1) the entropy bonus (0.03) pushes toward choosing evenly among
    the six options, which is asking on 5 of 6 steps; a question costs 0.003 to 0.02 at most, so
    the push may outweigh the price. The ask rate ended at 0.57 to 0.68. (2) The old world model.
    Nothing changed after the test.

## 2026-12-02: The request learner on the connected blind turn, and its pass/fail (written before training)
- **Context:** the every-car-connected blind turn passed the worth-learning check at a crash of −5
  (entry below). An wants to know whether the blind turn can replace the blocked lane as the main
  scenario, so the request learner trains on it now. Its driver stays hand-written (`LineDriver`),
  so even a pass doesn't give the blind turn a model-based driver.
- **Choice:** the Nov 19 blind-turn PPO (`scripts/train_ppo.py`, `lwta/ppo.py`), unchanged except
  that it runs on the Dec 2 world (`TurnEnv` with `lwta/turn.py` `CONNECTED`) with `LineDriver`.
  - *Input:* the world model's state (`runs/wm`, trained Nov 19 on the old blind turn, unchanged),
    the observation vector, and the price as a one-hot code.
  - *Gate:* it chooses only while the driver waits.
  - *Prices:* drawn per episode from 0 / 0.0029 / 0.0057 / 0.0115 / 0.0172 / 0.0229. These are free,
    the check's three formula prices, and 12.5% and 100% of its break-even, to fill the six price
    slots.
  - *Runs:* three, `conn_s0,s1,s2` (seeds 0, 1, 2), 300 rounds each, 6 workers each, in parallel.
    `PPO_WORKERS=6 python scripts/train_ppo.py conn_s0 300 0 connected`.
  - Smoke test: 3 rounds ran, at 3 to 5 s a round.
- **Test, once** (seeds 720,000 to 720,999, never used; 1,000 episodes; crash −5):
  - *Learner:* at each of the prices 0.0057 / 0.0115 / 0.0172 (and free, reported only). Its score
    on an episode is the mean over the three runs. It samples from its policy, as in training.
  - *Rules:* every rule of `check_turn.py` on the same seeds, with the same settings. Random asking
    runs at the learner's own question rate.
  - *Smoke test:* the learner's loop with no questions must give exactly the never-asking rule's
    score.
- **PASS, all three** (the blocked lane's bars):
  1. The learner crashes no more often than the careful driver that never asks.
  2. At 2 of the 3 prices, the learner beats never asking (the better of bold and careful) AND
     random asking at its own rate, with the low end of the 95% interval above 0.
  3. At 2 of the 3 prices, the learner beats the best simple rule (best of never asking, each
     single neighbor, everyone, and random, at each price), with the interval above 0.
- **Also reported:** the cheating rule, the who-aware rule, free full information, questions per
  episode, and whom it asks.
- **If it fails:** report to An before changing anything.
- **Prediction:** 1 and 2 pass, because asking pays here (asking everyone recovers 84%). 3 is close.
  The cheating rule beat the best simple rule by +0.12 / +0.26 / +0.31; earlier learners got 51 to
  88% of that room, which would pass. The risk is that it learns to keep asking the truck, which is
  near "ask the truck only".
- **Cost:** the world model was trained on the old world, so its state is a weaker input here. It
  is only 1,000 test episodes, to fit before An's meeting.
- **Hindsight:** FAIL, 1 of 3 bars (`docs/RESULTS_turn_learner.md`, run once, 26 min; training 21 min).
  - *Bar 1 passes:* the learner crashes 4.7% of the time, against 5.3% for never asking.
  - *Bar 2 fails, 1 of 3:* it beats random asking at its own rate at every price (+0.17 / +0.26 /
    +0.27). It beats never asking only at the cheapest price: +0.24 ± 0.12, then +0.08 ± 0.12 and
    −0.06 ± 0.12.
  - *Bar 3 fails, 0 of 3:* it ties asking everyone at the two lower prices (−0.01 and −0.02, ± 0.05)
    and trails asking the truck only at the top price (−0.12 ± 0.08). The room was there: the
    cheating rule beat the best simple rule by +0.14 / +0.28 / +0.31.
  - *What it learned is to ask a lot, not whom.* It sends 20 to 24 questions an episode at every price
    (asking everyone sends 17.8), spread over all five neighbors: truck 28%, the car it knows 24%,
    east 23%, lane 15%, west 10%. Training never brought the count down: the last 30 rounds averaged
    19 to 23. With free asking it beats asking everyone (+0.05 ± 0.05) and comes close to knowing
    everything.
  - *Prediction:* wrong on bar 2. On bar 3 the risk I named was asking the truck too much; it did the
    opposite.
  - *Likely causes, untested:* the blocked-lane learner scored each episode against the same road with
    no questions, which makes a question's price easy to see; this one learns from the raw score.
    Its world-model input was also trained on the old, half-connected scene. Nothing changed after
    the test. Reported to An before any retry, as written.

## 2026-12-02: Blind turn: where the value of asking was lost, and a fresh check with every car connected (written before the run)
- **Context:** the Dec 1 re-check failed condition 2 at both prices. The professor's point: hidden state
  makes information valuable, so why doesn't asking pay here? Value of information can't be negative
  for a driver that could ignore it, so the loss is somewhere between the truth and the driver. I
  looked for it one change at a time on tuning seeds 13,000,000+ (1,000 episodes per rule unless noted).
  - *Asking changed the traffic.* Asking everyone but ignoring every answer should match never asking
    exactly. It did on only 238 of 400 seeds: answers drew from the same random numbers as the traffic,
    so asking reshuffled every car that came later. Unbiased, but it buries paired differences in noise.
    With answers on their own random numbers (`reply_rng`): 1,000 of 1,000.
  - *The ladder* (share of what knowing everything is worth over the best never-ask rule, crash −5 / −50):

    | Change, each on top of the one before | −5 | −50 |
    |---|---|---|
    | Ask everyone, as built | −8% | 13% |
    | (b) Lane and car questions: only the first car in line answers (`lane_nearest`) | −12% | 27% |
    | (c) The truck never randomly misses a car it can see (`truck_misses` off) | −2% | 57% |
    | (c2) "No car" only from a neighbor that sees the whole 60 m (dropped) | −36% | 40% |
    | (d) Every answer, fresh, every step (diagnosis only) | −29% | 49% |
    | Knowing everything | 100% | 100% |

    Before (b), a car further back answered for the lane, so "I'll stop" could come from behind a car
    that wouldn't. (c2) cost −0.13 ± 0.04 at −5, so it's out. With the truck connected, (c) reached
    about 90% at −50; without it, little.
  - *There is something worth knowing.* The driver that never asks waits 17 s per episode at the line.
    On 29% of those waiting steps (in 86% of episodes) knowing everything would say go, and on 23% a
    hidden car that won't stop is due. So the hidden state matters to the decision.
  - *A driver that uses the whole answer* (a reported car's distance and speed, not just "car" or "no
    car"), two tries, both dropped: letting a far-off reported car clear the lane (−0.42 at −50, 5.8%
    crashes: a stopped car at the line has speed 0 and reads as infinitely far, then pulls out), and
    letting a reported car due soon only rule out going (−0.06 ± 0.05 at −5, −0.20 at −50).
  - *The real limit was reach.* Same world, same driver, every car and the truck connected: asking
    everyone recovers 79% / 86%; with every answer fresh every step, 95% / 94%. At 50% connected, the
    neighbor who can see the hidden lane often has no radio.
  - *Does full connection make "who to ask" trivial?* (An's worry.) A sweep of all four conditions,
    500 episodes per rule, fixes (a)-(c) on:

    | Connected | Asking everyone recovers (−5 / −50) | Cheating rule minus best simple rule, middle cost (−5 / −50) | Cheating rule's questions |
    |---|---|---|---|
    | 50% | −4% / 76% | can't test at −5 / +0.59 ± 0.60 | truck 50%, lane 29% |
    | 80% | 46% / 70% | +0.12 ± 0.08 / +1.09 ± 0.64 | truck 51%, lane 32% |
    | 100% | 74% / 76% | +0.15 ± 0.09 / +1.18 ± 0.78 | truck 50%, lane 36% |

    No. A radio doesn't give a car a view: the truck sees the hidden lane only while it's parked, and
    after it leaves the first car in line is the one to ask. Connection changes how much asking can get,
    not whether choosing matters. Condition 3 failed at every rate, on traffic-level intervals with about
    170 episodes per level, not on the 70% cap. I predicted the truck would get over 70% at 100%; wrong.
- **Options:** a fresh check at (1) 50% connected, as before; (2) 80%, the commute lane's rate;
  (3) 100%.
- **Choice (An):** 3. `python scripts/check_turn.py connected`, then `report connected`, which writes
  `docs/RESULTS_turn_connected.md`. The Nov 22 conditions and bars, unchanged, scored at −5 and −50 like
  Dec 1. `LineDriver`; `reply_rng`, `lane_nearest` on, `truck_misses` off; every car and the truck
  connected. 2,000 new episodes per rule on seeds 700,000+ (never used), run once. The whole-answer
  driver and (c2) are removed from the code.
- **Why:** 100% is the only rate where asking clears the 2/3 bar at −5 on tuning seeds, and choosing
  whom to ask still matters there. (a) to (c) fix what an answer means; they aren't price or traffic
  tuning.
- **Cost:** not blind. The fixes were picked on the ladder and the rate on the sweep, both on tuning
  seeds, so the fresh seeds guard against luck but not against choosing the world that passes. The
  claim narrows to "when every car can answer". Checked before the run: the new mode reproduces the
  sweep's 100% episodes (48 of 48) and the Dec 1 dev episodes (36 of 36) with the edited code.
- **Prediction:**
  - *At −5: PASS.* 1 (+0.36 on tuning), 2 (74%), 3 (+0.15 at the middle cost; the risk is medium
    traffic at the cheapest cost), 4 (+0.33).
  - *At −50: FAIL.* 2 and 4 pass, but 3 likely fails in light traffic (+0.23 ± 0.83 on tuning), and 1
    may fail in heavy traffic (+0.54 ± 2.1). Crashes are rare and costly, so about 670 episodes per traffic
    level isn't enough to separate rules there.
- **Hindsight:** PASS at −5, FAIL at −50, both as predicted (`docs/RESULTS_turn_connected.md`, run
  once, 71 min).
  - *At −5, all four pass.* 1: +0.46 ± 0.08, every traffic level above zero. 2: asking everyone for
    free recovers 84% (Dec 1, half connected: 23%). 3: the cheating rule beats the best simple rule by
    +0.12 / +0.26 / +0.31, every level above zero at 2 of 3 costs. It asks the truck 52% of the time
    and the first car in line 34%. The who-aware rule that can't see the truth does as well (+0.15 /
    +0.28 / +0.34). 4: +0.31 ± 0.05.
  - *At −50, it fails on traffic-level intervals, as predicted.* 2 passes (87%), and 4 passes just
    (+0.37 ± 0.37). Pooled, 1 and 3 clear their bars (+1.78; +0.73 to +1.19), but 1 fails in heavy
    traffic (+0.89 ± 0.96) and 3 in light traffic (+0.48 ± 0.68 to +0.70 ± 0.68). Every careful rule
    crashes 4-6%, so at −50 each level's interval is about ±0.7 to ±1.0.
  - *What it says:* once the neighbors who can see the hidden lane can also answer, the blind turn has
    something worth asking for and a real choice of whom to ask. Asking everyone crashes no more than
    knowing everything (4% each), and the cheating rule needs 0.7 questions per episode where asking
    everyone sends 18. This is a check with hand-written rules; no learner has been trained here.

## 2026-12-01: Blind turn re-check: the careful driver waits at the line, scored at two crash prices (written before the run)
- **Context:** the professor asked three things about the blind turn. If going blind was nearly the
  best rule, was the traffic really there, was the view really blocked, and why didn't going blind
  crash more? I re-ran the Nov 22 check's episodes for three drivers (seeds 300,000+; 6,000 of
  6,000 reproduced exactly) and logged what was on the road when each one went.
  - *The view was really blocked.* When the blind driver went, the stretch of the hidden lane it
    needs was hidden in 99% of episodes, and the truck was still parked in 87%. It went at 3.2 s on
    average; the truck leaves at 11 s.
  - *Going blind did crash:* in 16% of episodes. When a hidden car that would not stop was coming
    (27% of its goes), it crashed 48% of the time; otherwise 4%.
  - *Traffic was thinner than set.* With our car out of the way, an oncoming car arrived every
    12 / 7 / 6 s against a setting of 10 / 5 / 3.3 s (tuning seeds 13,000,000+). Raising the
    setting doesn't help: the lane tops out near one car every 6 s. Cars stop for the cross
    street, polite drivers slow near the line, and new cars that would appear within 12 m of
    another are dropped. Making the oncoming road the main road and queuing new cars reached only
    one every 5 s.
  - *The careful driver had a bug.* It crept up to 7 m in to peek, and past 3 m `Policy.drive`
    counted it as committed, so it went even with a car in view (261 times, 56% crashed; 218 of
    its 280 crashes). Every asking rule drove with it, which likely explains "asking everyone
    recovers 11%". Peeking barely works anyway: from the line it sees 12–22 m up the hidden lane,
    from 7 m in 16–28 m, and it needs about 60 m. Creeping in also parks it in the cross street's
    lane.
  - *Polite drivers deadlock a careful driver.* 30% of oncoming drivers stop for a car waiting at
    the line, and the stopped car hides the lane behind it.
- **Options:** (1) fix the careful driver and re-run the Nov 22 check as written; (2) also score
  it at a higher crash price; (3) leave the blind turn for the center-lane road (its own session,
  started today).
- **Choice (An):** 1 and 2, with a crash at −50. Traffic stays as it is; the rates that actually
  arrive are reported.
  - *Driver:* `LineDriver` (`lwta/policies.py`) waits at the line and never creeps into the
    intersection. It counts the hidden lane as clear if it can see it, or if the nearest oncoming
    car is in view with nothing hidden in front of it, since in one lane nothing gets past that
    car. It drives every asking rule and both cheating rules. Never ask (bold) and free full
    information are unchanged.
  - *Check:* the Nov 22 entry's four conditions and bars, unchanged. 2,000 new episodes per rule
    on seeds 600,000+ (never used), run once: `python scripts/check_turn.py fixed`, then
    `report fixed`, which writes `docs/RESULTS_turn_fixed.md`.
  - *Two prices:* judged as written (a crash −5), and again at −50. At −5 a crash costs about
    2 minutes of waiting; at −50, about 17. No rule looks at the reward, so the second scoring is
    the same episodes with each crash's reward changed. The cost levels for condition 3 come from
    the formula at each price.
- **Why:** the driver change is a bug fix, not tuning: the old driver went with a car in view. On
  the price: at −5, crashing 16% of the time is cheaper than waiting for the truck, which is why
  going blind looked good. −50 is still mild next to what a crash costs in real life.
- **Cost:** not blind. I saw the 400 dev seeds at −5 before the price was picked. I suggested −20;
  An picked −50, and the dev seeds were rescored at −50 only after that. On those seeds the new
  careful driver crashed 4% instead of 11%, but ran out of time in 27% of episodes: the truck
  leaves as late as 20 s, and the episode ends at 30 s. Tried and dropped on dev seeds: reading
  stopped cars as harmless, and letting cars inside the intersection finish before giving way.
  Neither cut the timeouts much, and both added crashes.
- **Prediction:**
  - *At −5:* conditions 1 and 4 pass, 2 fails (dev: 22%), and 3 lands near the bar.
  - *At −50:* 2 fails. Answers that say "clear" are sometimes wrong: the truck sees only 60 m and
    misses up to half the cars at that range, and a car that said it would yield can change its
    mind. So asking everyone crashes more than waiting (dev: 6% vs 4%). 4 passes.
- **Hindsight:** FAIL at both prices (`docs/RESULTS_turn_fixed.md`, run once, 93 min).
  - *At −5, as predicted.* 1 passes (+0.52), 3 passes (+0.12 / +0.15 / +0.18 over asking
    everyone), 4 passes (+0.23). 2 fails: asking everyone for free recovers 23% of what knowing
    everything is worth (Nov 22: 11%; bar: 67%). It recovers 45% when the truck is connected and
    5% when it isn't, so the answers from the hidden lane and the cross street barely help.
  - *At −50, worse than predicted.* 2 fails as predicted: asking everyone recovers 0%, because it
    crashes 7% against 5% for the careful driver that never asks. 4 fails, against the
    prediction: asking 2 s earlier crashes less (4% vs 5%), and at −50 that outweighs its extra
    timeouts (+0.12 ± 0.27). 3 fails too: pooled, the cheating rule beats asking the truck by
    +0.85 to +0.94, but in heavy traffic its interval reaches below zero (+0.46 ± 0.96).
  - *What it says:* the driver bug was real (asking everyone went from 11% to 23%), but it was
    not the main problem. Most of the value of knowing everything still can't be reached by
    asking, because a "clear" answer is sometimes wrong, and at −50 each crash from one costs
    more than the waiting it saves. The center-lane road (its own session) has to make "go"
    answers trustworthy.

## 2026-11-28: How trained models and raw data ship
- **Context:** the assignment wants trained models and raw data on GitHub; `runs/` is
  gitignored and holds 5.3 GB, most of it data from the failed planner attempts. The GitHub
  repo is public and has never been pushed. GitHub refuses files over 100 MB in a repo (the
  largest data file is 160 MB); a release takes files up to 2 GB.
- **Options:** (1) commit the trained models and the test results (about 25 MB), training data
  in a release zip; (2) only the models in the repo (about 2 MB), results and data in the
  release; (3) everything in the release, code only in the repo.
- **Choice (An):** 1.
- **Why:** every number in the README can be checked from a clone, with no download.
- **What:** force-added (`git add -f`, no `.gitignore` change) at the paths the code reads.
  Blocked lane: world model `wm_r3.npz`, request policies `ppo_s0/1/2.npz` and `dqn_s0.npz`
  (lost the pick), the never-asking references the learner trains against, training logs, and
  the road check, planner test, step 0, pick and final test results. Commute lane: world model
  `lane_busy_wm/model0.pt`, policies `busyw_s0/1/2.pt`, and the road check and learner test on
  the HighwayEnv lane. Release zip `out/release/lwta_training_data.zip` (530 MB raw, 335 MB
  zipped, archive checked): `runs/scout_closing/wm_data_r0-r3.pkl` and `runs/lane_busy_data/`,
  laid out so unzipping at the repo root puts them where the training scripts look. Left out:
  the failed planners' data, earlier scenarios, tuning readings.
- **Evidence:** a fresh clone of the commit, run from the clone: the blocked-lane test on its
  first 4 seeds gives the same 48 of 48 learner episodes as the saved test; the commute-lane
  test on its first 2 seeds gives the same 24 of 24. (Random asking differs on the short run as
  it should: its rate is the learner's rate over the episodes in that run.)
- **Cost:** the repo carries about 25 MB of results, and a regenerated file shows as modified.
  The release needs a push, so it is An's call when it goes up; pushing makes the whole
  history public, this file included.
- **Hindsight:**

## 2026-11-27: The request learner on the blocked lane, and its pass/fail (written before training)
- **Context:** on the 24-car blocked lane the road check and the world-model planner passed
  (entry below). What is left is the second model: a learned policy that decides whom to ask,
  and when, while the planner drives and uses the answers. An asked for several algorithms.
- **Options for the algorithms:** (1) PPO, the one that passed on the commute lane; (2) DQN
  (learns a value per question instead of a policy); (3) a contextual bandit (one question,
  one payoff); (4) the assignment's planning-value score (ask the car whose "yes" would change
  the best plan most, when that is worth the price) as a reported baseline, not a learner.
- **Choice (An approved):** PPO and DQN, the same input, reward and training budget; the winner on
  tuning seeds is the only one tested. The bandit is dropped: here a question's payoff shows up
  seconds later, when a space opens, so its one-step reward is only the price and it would
  learn never to ask. It works only if the planner scores every possible answer at every step
  (about 5 to 10 times the planner's own work), which is option 4 with learning on top.
  Option 4 is optional: about 2 more hours on the test.
- **The learner's job:** every 0.5 s while the ego is in the blocked lane (the planner's clock),
  pick nobody or one of 8 cars: the 4 just ahead of it in the line and the 4 just behind, as it
  goes along. The reply is instant and truthful and the planner plans with it on the same step.
  A slot cannot be picked if it is empty, the car is not connected, it has already answered, or
  its blinker is on (all visible to the ego; asking them buys nothing). This only removes
  useless questions; it does not say where questions are useful.
- **Input:** the ego (speed, distance to the blockage, place in line, cars left, time); per
  slot: where the car is, its speed, the space in front of it, blinker, connected, its answer;
  the planner (best imagined score, best minus second best, the best plan's speed and move-over);
  questions so far; the price as a one-hot code.
- **Reward:** the price for each question, at once; at the end, the episode's score minus the
  same planner's score with no questions on the same road (as on the commute lane: doing
  nothing is worth exactly 0). Undiscounted.
- **Training:** 128 x 128 networks, as on the commute lane. PPO with the commute lane's settings,
  starting out asking on a few percent of steps. DQN: double DQN with 10-step returns (the
  payoff comes seconds after the question), replay, a target network, exploration from 20% down
  to 2%. Each run: 20,000 training episodes (about 2 hours), the price drawn per episode from
  0 / 0.0095 / 0.0191 / 0.0286 (the road check's three formula prices, plus free). Training
  roads: seeds 20,000,000 to 20,009,999, each scored once with no questions (about 1 hour).
  Runs use the load-aware pool (at most 60% of the machine).
- **Step 0, before any training** (tuning seeds 7,660,000 to 7,660,499, 500 episodes): the
  planner with no questions, with each simple rule (ahead1/3, behind1/3, near2/4, everyone),
  with the rule told who will say yes, and told every plan. This names the best simple rule
  with the planner driving. World model round 3, the three fixed prices above:
  `SCOUT_CONFIG='{"n_cars": 24}' SCOUT_PRICES=0.0095,0.0191,0.0286 SCOUT_TAG=_step0 python scripts/scout_closing_ask.py 7660000 500 wm 3`
  If the told-who rule does not beat it at 2 of 3 prices, there is no room for a learner:
  report to An before training.
  **Result (run once, 21 min): room is there, 3 of 3.** No crashes. Best simple rule: near4 at
  every price (9.0 questions; +0.170 / +0.084 / −0.001 ± 0.045 over never asking; with the
  planner it stops paying at 0.0284, against 0.0381 with the hand-written driver). Told-who
  minus near4: +0.060 ± 0.030 / +0.100 ± 0.032 / +0.140 ± 0.034. Told every plan, nothing
  paid: +0.318 ± 0.045. Everyone (full communication): +0.093 / −0.091 / −0.273. Raw rows:
  `runs/scout_closing/ask_wm_7660000_500_step0.json`.
- **Picking the algorithm** (same 500 tuning seeds): one run each (s0). Winner: the higher mean,
  over the three prices, of learner minus the best simple rule; within noise, PPO. At most one
  settings change per algorithm after its first reading, written here before it runs. The
  winner's s0 counts; s1 and s2 are trained the same way.
  **Training (Nov 27):** training roads scored in 57 min (never asking −1.784, no crashes). PPO
  took 93 min, DQN 90 min, 20,000 episodes each, no crashes. PPO first asked less (4.3 to 2.6
  questions by round 11), then learned: +0.24 over never asking before prices by the end, 5.8
  questions free down to 3.7 at the top price. DQN: about the same gain with about twice the
  questions (10.3 down to 7.1).
  **Pick, run once each (`runs/scout_learn/pick_*.txt`): PPO.** Learner minus near4 at the three
  prices: PPO +0.034 ± 0.020 / +0.081 ± 0.024 / +0.117 ± 0.027 (mean +0.077), DQN +0.000 /
  +0.059 / +0.096 (mean +0.052). PPO clears all three bars at 3 of 3 prices on these seeds
  (never asking +0.204 / +0.165 / +0.116; random at its own rate +0.19 / +0.22 / +0.18), DQN
  at 3 / 3 / 2. PPO asks 4.9 / 4.3 / 3.7 questions, 20 to 22% answered yes (DQN 12 to 19%),
  and spreads them over the slots (22 / 20 / 16 / 2% to the 4 ahead, 20 / 12 / 7 / 0% to the
  4 behind), unlike the commute learner's 86 to 90% to one car. On the same seeds the told-who
  rule beat near4 by +0.060 / +0.100 / +0.140, so PPO gets 57 to 84% of that room. No
  settings changed.
- **Test, once** (seeds 7,670,000 to 7,670,999, 1,000 episodes, each price): the three winner
  runs; the learner's score on an episode is the mean over the three. Same baselines as step 0,
  plus random asking at the learner's own rate (same slots, same blocked choices). About 3 hours.
  An chose to chain s1, s2 and the test (Nov 28). Commands, in order:
  `python scripts/scout_closing_learn.py ppo ppo_s1 1`, `... ppo ppo_s2 2`,
  `SCOUT_CONFIG='{"n_cars": 24}' SCOUT_PRICES=0.0095,0.0191,0.0286 SCOUT_TAG=_test python scripts/scout_closing_ask.py 7670000 1000 wm 3`,
  `python scripts/scout_closing_learn.py eval ppo_s0,ppo_s1,ppo_s2 7670000 1000 runs/scout_closing/ask_wm_7670000_1000_test.json`.
- **Code and commands** (`lwta/scout_closing_learn.py`, `scripts/scout_closing_learn.py`):
  `refs` (training roads), `ppo <run> <seed>`, `dqn <run> <seed>`,
  `eval <runs> <first seed> <episodes> <ask_wm json of the same seeds>`. In the evaluation PPO
  samples from its policy (as on the commute lane) and DQN takes its best choice. Random asking
  at the learner's rate: on each step with an askable car, ask a random one with the learner's
  share of questions on such steps, per run and price. Smoke test (seeds 7,900,000+): never
  asking through the learner's loop gives exactly the planner's own score.
- **PASS, all three:**
  1. No crashes.
  2. At 2 of the 3 nonzero prices, the learner beats never asking AND random asking at its own
     rate, low end of the 95% interval above 0 (the commute lane's bar).
  3. At 2 of the 3 nonzero prices, the learner beats the best simple rule (best of the seven at
     each price, on the test episodes), interval above 0 (An's bar).
- **Also reported:** full communication (everyone), the told-who rule, told every plan;
  questions per episode at each price; who it asks by slot; share of questions answered "yes".
- **If it fails:** report to An before changing anything.
- **Why:** the commute lane's design and bars, which passed, moved onto the road where the
  driver is a world-model planner; two algorithms, so the result does not hang on PPO alone.
- **Cost:** about 13 hours of machine time in all (step 0 0.5, training roads 1, two tuning
  runs 4, picking 0.5, s1 and s2 4, test 3). New code: the learner's input and blocked
  choices, a DQN learner, the planner taking the simple rules, one script. Bar 3 is the hard
  part: with this planner, being told every plan is worth less than with the hand-written
  driver (+0.34 against +0.48), so the room above the best simple rule may be small. Step 0
  shows how small before anything is trained.
- **Hindsight:** s1 and s2 trained like s0 (about 70 min each; 4.3 and 3.9 questions at the
  end). Test run once (seeds 7,670,000 to 7,670,999, runs `ppo_s0,s1,s2` untouched, no
  settings changed): **PASS, 3 of 3 prices on every bar.** No crashes. At prices 0.0095 /
  0.0191 / 0.0286: learner minus never asking +0.193 / +0.155 / +0.119 (± 0.027; +0.241 free);
  minus random asking at its own rate +0.193 / +0.209 / +0.206 (± 0.025); **minus the best
  simple rule (near4 at every price) +0.037 ± 0.012 / +0.087 ± 0.013 / +0.137 ± 0.015.** Each
  run alone beats near4 by +0.084 / +0.087 / +0.090 on average. Behind the told-who rule by
  −0.036 ± 0.019 / −0.028 ± 0.019 / −0.019 ± 0.020 (a tie at the top price); that rule beat
  near4 by +0.073 / +0.115 / +0.156 here, so the learner gets 51 / 76 / 88% of the room. Ahead
  of full communication (everyone, 19.2 questions) by +0.101 / +0.247 / +0.393; when asking is
  free it is 0.034 behind asking everyone. Told every plan for free: +0.327 over never asking.
  Questions 4.3 / 4.0 / 3.6 (5.1 free), 21 to 22% answered yes. Whom it asks: s0 spreads over
  six slots; s1 and s2 mostly the two nearest cars on each side (19 to 27% each). Caveats as
  stated above (the planner never asking is about 0.1 behind the best hand-written never-asking
  rule; a hand-written fallback finishes each imagined plan; instant replies; invented traffic
  numbers). Raw rows: `runs/scout_learn/eval_ppo_s0+ppo_s1+ppo_s2_7670000_1000.json`,
  `runs/scout_closing/ask_wm_7670000_1000_test.json`. These are the numbers to report.

## 2026-11-27: The blocked lane becomes the main scenario, with a world-model driver (written before running)
- **Context:** the commute lane passes An's own bar (the learner beats the best simple rule), but
  with a hand-written driver; two planners failed there, and with the manoeuvre planner no way
  of asking paid (entry below). The assignment is called "Communication-Efficient *World
  Models*": the model-based driver is not optional, and the request policy is meant to serve it.
  A side session scouted new scenarios (Nov 26 to 27, notes in the side-session folder):
  - **Leaving a blocked lane** (`lwta/scout_closing.py`): the ego's lane is blocked; it must get
    into a tight line of cars beside it. Hidden fact: which line cars are about to turn off (a
    space opens for about 3 s). Rules only, knowing every plan: +0.177 ± 0.010 (14 cars, 2,000
    episodes); +0.408 ± 0.034 with 24 cars. A planner on the real simulator passed its test
    (3 of 3, 500 episodes). **A planner on a learned world model passed its test** (3 of 3,
    seeds 7,560,000+, 1,000 episodes): never asking −0.010 ± 0.010 against the hand-written
    driver, told every plan +0.107 ± 0.013. On 24 cars (untrained on them) it gains +0.334 ±
    0.048 from being told everything, free asking +0.22, and the rule told who will say yes
    beats the best simple rule by +0.06 to +0.11 at the three formula prices.
  - Turning across traffic: +0.17 to +0.57 on paper, but HighwayEnv's stock junction crashes
    even a fully told driver (turning cars swing wide). Passing on a highway: +0.0004, dropped.
    The commute lane with driveways all along it: passed a rules-only bar by a hair
    (+0.33 ± 0.29) but ten times noisier than the blocked lane (missing the turn dominates).
- **Options:** (1) keep the commute lane and state the hand-written driver plainly; (2) the
  blocked lane as the main scenario, world-model driver plus request learner, the commute lane
  as a supporting result; (3) a third planner attempt on the commute lane.
- **Choice (An):** 2, on the 24-car line (knowing whom to ask is worth about twice what it is on
  14 cars). Request learners: several algorithms (PPO, DQN, a contextual bandit), picked on
  tuning seeds, only the winner tested. An's remark: "the blocked lane is very uninspired"; the
  angle for the write-up is the contrast in hidden facts (one that depends on the ego and can be
  probed, against one that does not) and that an answer is used by putting it into the model.
- **Why:** the only option that covers every line of the assignment with parts that already pass.
- **Cost:** smaller stakes than the commute lane (+0.41 against +1.70); a fixed rule (one or two
  cars each side) gets most of what asking gives; traffic numbers invented (25% turn off, 1 s
  blinker); replies are instant; an unknown car is assumed to stay, so a "no" never changes the
  plan; the planner's 5 s imagination is finished by a hand-written fallback. Everything learned
  is built again on the 24-car road.
- **The road, fixed now:** `ClosingLane` with `n_cars=24`, everything else as scouted (line at
  11 to 13 m/s, time gaps 0.35 to 0.65 s, 25% turn off at 0 to 12 s, blinker 1 s before,
  blockage 200 to 260 m, 80% connected). Score −0.05 per second, −100 for a crash.
- **Road check, rules only, run once** (seeds 7,630,000 to 7,631,999, 2,000 episodes):
  `python scripts/scout_closing.py 7630000 2000 read n_cars=24` and
  `SCOUT_CONFIG='{"n_cars": 24}' SCOUT_TAG=_road24 python scripts/scout_closing_ask.py 7630000 2000 hand`
  1. No crashes.
  2. Knowing every plan beats the best of the four never-asking rules by at least +0.30, low end
     of the 95% interval above 0.
  3. The rule told who will say yes beats the best simple asking rule at 2 of the 3 formula
     prices (25 / 50 / 75% of the price at which the best simple rule stops paying), interval
     above 0. This is the room a learner has.
- **World model:** rounds 2 (3,000 episodes of hand-written rules with random pedal stretches,
  seeds 12,200,000+) and 3 (1,000 episodes driven by the round-2 planner, seeds 12,300,000+),
  both on 24 cars; trained on rounds 0 to 3 (the 14-car data stays in). One network size, as
  before. The round with the better tuning reading goes to the test.
- **Planner tuning** (seeds 7,640,000+, at most 200 episodes, at most two changes, each written
  down). Planned change 1: once the imagined ego is back in the line, estimate the rest from the
  line's speed instead of imagining it (41% of imagined steps; about 1.6x faster). Kept only if
  its tuning reading is within noise of the full imagination.
- **Planner test, run once** (seeds 7,650,000 to 7,650,999, 1,000 episodes, 24 cars):
  `SCOUT_CONFIG='{"n_cars": 24}' python scripts/scout_closing_wm.py eval 7650000 1000 none,all,ahead3 <round> road24`
  1. No crashes with the planner driving.
  2. Never asking, planner minus the hand-written never-asker: low end of the interval above
     −0.10 (2 s).
  3. Told every plan, the planner gains over never told: interval above 0.
  Reported: the hand-written driver's gain on the same episodes; told the three cars ahead.
  PASS needs all three. If the road check or the planner test fails: stop and report to An.
- **Road check, run once: PASS, 3 of 3** (`runs/scout_closing/road24_read.txt`, `road24_ask.txt`).
  1. No crashes in 2,000 episodes of any rule. 2. Best never-asker here: drive on along the
  line (−1.680; on 14 cars it was heading for the back). Knowing every plan: **+0.360 ± 0.022**
  (8.4 cars told the three ahead: +0.240; one car at random: −0.054). 3. Best simple rule: two
  cars each side as it goes (8.6 questions); it stops paying at 0.0381 a question, prices 0.0095
  / 0.0191 / 0.0286. Told who will say yes (4.8 questions) minus it: **+0.102 ± 0.016 /
  +0.137 ± 0.017 / +0.173 ± 0.018**, all three above 0.
- **World model:** round 2 (3,000 episodes, 0 crashes) and round 3 (1,000 driven by the round-2
  planner, 0 crashes). Held-out error per 0.5 s step: line cars 2 mm, ego 3.4 cm. Imagining 5 s
  on 24-car roads (100 tuning episodes, 924 points): round 2 ego off by 0.51 m, nearest cars
  0.18 m, in the line or not right 97.6%; round 1 (14-car data only) 0.62 m, 0.31 m, 94.9%.
- **Planner tuning (seeds 7,640,000 to 7,640,095, 96 episodes):** change 1, the in-line
  shortcut, **dropped**: only 11% faster on 24 cars (4.25 to 3.79 s an episode) and it took the
  gain from being told every plan from +0.345 ± 0.113 to +0.205 ± 0.111 (difference
  −0.095 ± 0.093). No second change. Full imagination, never asking minus hand-written: round 2
  −0.076 ± 0.083, round 3 −0.055 ± 0.076; told every plan gains: round 2 +0.345 ± 0.113, round 3
  +0.313 ± 0.103 (hand-written +0.528 ± 0.122). Level; **round 3 goes to the test**, being
  ahead on the tight bar (2).
- **Next, if both pass:** the request learners, with their own entry written before training.
- **Hindsight:** **planner test, run once: PASS by the bar as written, 3 of 3** (seeds 7,650,000
  to 7,650,999, round 3, `runs/scout_closing/wm_eval_road24_r3_7650000_1000.jsonl`).
  1. No crashes in 3,000 planner episodes. 2. Never asking, planner minus the hand-written
  never-asker (head for the back, as in the scout's test): −0.020 ± 0.022 (bar: low end above
  −0.10). 3. Told every plan the planner gains **+0.342 ± 0.031** (hand-written +0.477 ± 0.034,
  so the planner keeps 72%). Told the three ahead: +0.198 ± 0.027 (hand-written +0.354).
  **What the bar does not show:** the road check found a better never-asker on 24 cars (drive on
  along the line). Measured on the same 1,000 episodes afterwards (rules only,
  `read_7650000_1000_n_cars24.json`): the planner never asking is **−0.105 ± 0.032** behind it,
  which would miss bar 2 had it been written against that rule. Told every plan the planner
  beats it by +0.237 ± 0.037. The assignment compares ways of asking with the same driver, so
  this is a weakness of the driver to state in the write-up, not a gap in the spec.

## 2026-11-27: Faster planner runs: batched imagination and a load-aware worker pool
- **Context:** learned-planner episodes took about 6 s each overnight; a request learner needs
  tens of thousands of them. An: "I have a 9950X3D", and asked for workers that use spare CPU
  and step down when the machine is in use.
- **Measured first:** the 6 s was mostly sharing the machine with another session's 16-worker
  test; alone an episode took 1.7 s. A profile: the network calls are about 30% of the time,
  feature building most of the rest, and 41% of imagined steps come after the imagined ego is
  already back in the line. 24 workers finish twice as many episodes per second as 8.
- **Options:** (1) imagine the 14 plans side by side, one network call per step for all of
  them (exact); (2) stop imagining once the ego is back in the line (faster, changes the
  planner); (3) more workers.
- **Choice:** 1 and 3 now; 2 goes to the planner tuning above, where it is tested.
- **Evidence:** batching gives identical scores (144 of 144 tuning episodes) at 1.28 s instead
  of 1.7 s, 25% (I had guessed 5 to 10x; the profile said otherwise). `lwta/scout_pool.py`:
  below-normal priority, every 2 s it reads how busy the machine is and keeps the whole machine
  under 60%, at most 16 workers, down at once, up by two at a time.
- **Failed attempt:** the first pool left only 4 threads free whatever else was running and took
  the machine to 90 to 99% while An was using it. Low priority alone does not protect other
  programs: they still share cores and cache. The 60% cap fixed it (a test run peaked at 64%).
- **Cost:** runs use at most about 60% of the machine.
- **Hindsight:**

## 2026-11-26: The manoeuvre planner as the driver, judged by the assignment's bar (written before running)
- **Context:** the learner passes on the HighwayEnv lane, but with a hand-written driver, and
  An does not accept that: the model-based driver is half the assignment. My stage 2 gate
  asked the planner to match the hand-written driver. The assignment does not: it asks for a
  driver that learns a world model and plans with it, and compares ways of asking with that
  same driver. The gate was my bar, stricter than the spec (the same mistake as Nov 22).
- **Options:** (1) the manoeuvre planner drives, judged by the spec; (2) keep pushing it
  toward the hand-written driver; (3) a new, simpler scenario for a pedal-level planner.
- **Choice (An):** 1, with a second session scouting whether 3 is worth exploring.
- **First measurement (2,000 tuning episodes, fast lane, round 5 model, margin 0.25):** the
  planner is 0.56 ± 0.21 behind the hand-written driver, no crashes, makes the turn 71%. But
  it barely uses answers: asking everyone free +0.18 ± 0.16 (hand-written +1.27 ± 0.19);
  told every answer −0.14 ± 0.20 (hand-written +1.51 ± 0.20). With this driver information
  creates no gap, so there is nothing for the learner to learn yet.
- **Likely cause:** answers are rare in the model's data (a few questions an episode, most
  to random cars), so it has seen little of what a yes is worth.
- **The one fix, capped:** in new data, a random share of cars per episode (none in half the
  episodes, otherwise anywhere up to all) have their answer shown for free from the start, so
  the rules and the planner drive with answers in view and the model sees what they lead to.
  Training data only; in every check and test answers still come only from questions. Two
  rounds (6 and 7), model retrained on everything, then one reading on 2,000 tuning episodes.
- **Bar to go on to the learner, fixed now:** no crashes; told every answer, the planner gains
  at least +0.5 over never asking with the interval above 0; asking everyone free gains with
  the interval above 0. If not: stop and report to An, with the scout's findings.
- **Why:** data coverage is the one lever that moved this planner before (−1.1 to −0.7).
- **Cost:** another capped pass. Showing answers for free in training data is a device, and
  the write-up has to say so. Pedals stay with a fixed controller.
- **Hindsight:** rounds 6 and 7 with answers shown, model retrained on all eight rounds, 2,000
  tuning episodes (fast lane, margin 0.25). **The bar is met:** no crashes; told every answer
  +0.61 ± 0.18 (was −0.14); asking everyone free +0.24 ± 0.17 (was +0.18). Never asking it is
  0.57 ± 0.21 behind the hand-written driver.
  Then one more reading before any learner training, same episodes: what asking is worth to
  the planner once questions cost, with the simple rules asking for it. At prices 0.0211 /
  0.0422 / 0.0633, against the planner never asking: ask the roomiest +0.08 / −0.08 / −0.24
  (± 0.15); ask the next car +0.09 / −0.03 / −0.15; the rule told who will say yes
  +0.07 / −0.03 / −0.13; ask everyone −0.25 / −0.74 / −1.23. So with the planner driving,
  no way of asking beats not asking at any price, including the rule that knows whom to ask.
  The learner's test (beat never asking at 2 of 3 prices) cannot pass on this driver as it
  is, so **no learner was trained.** The planner turns full knowledge into +0.61 but a
  handful of real answers into almost nothing; the hand-written driver gets +1.27 from the
  same questions. Not committed to a next step: An's call, with the scout's verdict.

## 2026-11-25: The learner tested on the HighwayEnv lane (written before the run)
- **Context:** stage 2 ended with the hand-written driver staying (entries below). What is
  left of the plan is stage 3: the learner's result has to hold on the lane built on
  HighwayEnv, because that is the lane the project now reports.
- **Options:** (1) retrain the learner on the fast lane and test on the HighwayEnv lane;
  (2) test the three learners that already exist (`busyw_s0,s1,s2`) on the HighwayEnv lane.
- **Choice:** 2. Those three were trained on the fast lane with this driver, which is exactly
  the agreed arrangement (train on the fast twin, report only HighwayEnv-lane numbers).
  Retraining would add tuning chances and nothing else. Nothing is retrained or changed; the
  world model feeding the learner is the same file.
- **Test, once:** `python scripts/eval_lane_ppo.py busyw_s0,busyw_s1,busyw_s2 2000 490000 hw`,
  seeds 490,000-491,999 (reserved for the planner gate, which never ran), every price. The
  learner's score on an episode is the mean over the three runs.
- **PASS, same as the first test:** at 2 of the 3 nonzero prices the learner beats never
  asking AND random asking at its own rate, both intervals above 0.
- **Reported with the same fixed label:** learner minus the best simple asking rule on the
  test episodes ("beats" / "loses" = interval above / below 0 at 2 of 3 prices, else "ties");
  against the rule told who will say yes; questions per episode; who it asks.
- **If it fails:** report to An before changing anything. The fast-lane result stands either
  way, but then the HighwayEnv lane cannot be the lane the paper reports the learner on.
- **Why:** the two lanes matched on 480 shared episodes (mean scores within 0.07, 92-100% of
  episodes ending the same way), so this should carry over; the test is there to show it.
- **Cost:** about 3 hours of computer time. The driver is still hand-written.
- **Hindsight:** run once, seeds 490,000-491,999, HighwayEnv lane, runs `busyw_s0,s1,s2`
  untouched (it took about 6 hours, not 3): **PASS.** At prices 0.0211 / 0.0422 / 0.0633:
  learner minus never asking +1.11 / +0.94 / +0.78 (± 0.19; +1.34 when free); learner minus
  random asking at its own rate +0.33 / +0.44 / +0.44 (± 0.14 to 0.16; +0.15 ± 0.13 when
  free). Label against the best simple rule: **beats** (`q40_roomiest` +0.21 / +0.18 / +0.16,
  ± 0.15; `q40_next` +0.31 / +0.24 / +0.18). Behind the rule told who will say yes:
  −0.34 / −0.45 / −0.54 (± 0.13). Asks less as the price rises: 8.7 questions free, then
  6.4 / 5.2 / 4.6. Makes the turn 80-82%, no crashes. Same weak spot as on the fast lane:
  86-90% of questions go to one position (the next car ahead). The numbers sit a little below
  the fast-lane test (+1.20 / +1.02 / +0.83 over never asking; +0.31 / +0.27 / +0.23 over
  roomiest) but every interval is on the same side. Raw rows:
  `runs/lane_ppo/busyw_s0_eval_490000_hw.json`. These are the numbers to report.

## 2026-11-25: One more capped pass on the manoeuvre planner (written before running)
- **Context:** the manoeuvre planner is steady at about 1.1 behind the hand-written driver
  after its budget (entry below). An chose one more capped pass over keeping the hand-written
  driver now.
- **The three changes, fixed now:** (1) a switch margin: the planner keeps the gap it is
  going for unless another manoeuvre scores better by a margin (0.25 or 0.5, picked on tuning
  seeds); (2) the back-or-window call is flipped in 50% of data episodes, not 30%, so there
  are more short-queue episodes that drive on; (3) the model trains for 8,000 updates, not
  3,000.
- **Cap:** retrain on the existing four rounds and read it (changes 1 and 3 alone), then two
  new rounds (4 and 5) with all three, a reading after each. Nothing else gets changed.
- **Gate or stop:** the gate and its bars are unchanged ("The manoeuvre planner, and its
  gate"). It is run, once, only if the last reading (1,000 tuning episodes, fast lane) has the
  planner within 0.2 of the hand-written driver on average. Otherwise stop: the hand-written
  driver drives, and the learner is rerun on the HighwayEnv lane.
- **Why:** each change answers something measured: 11 target changes an episode against 5,
  about 20 short-queue drive-on episodes in 500, and a return estimate that got worse as
  planner data was added.
- **Cost:** a second extension of stage 2. My own estimate before running: under half.
- **Hindsight:** tuning seeds 7,000,000+, planner minus hand-written driver, never asking.
  Longer training on the old four rounds, no margin: −1.22 ± 0.51 (no change). With the switch
  margin: −1.51 (0.25) and −1.52 (0.5), so changing gap too often was not the problem; the
  margin does raise the gain from answers (+0.84 ± 0.37 at 0.25). Margin 0.25 kept. Round 4,
  all three changes: −0.64 ± 0.43. Round 5, the deciding reading on 1,000 episodes:
  **−0.71 ± 0.29, outside the 0.2 needed, so the gate was not run** (seeds 490,000+ unused).
  What moved it was the data: with more short-queue episodes that drive on, the planner now
  joins the back 25-30% of the time (hand-written 20-21%) and makes the turn 69% (71%), with
  no crashes. What is left: it holds traffic up a little longer (45 s against 42 s), takes
  9 s longer, and gains +0.27 ± 0.22 from answers against +1.07 ± 0.26 for the hand-written
  driver, too little for the learner to work with. **Stopped, as written: the hand-written
  driver drives.** Stage 2 summary for the paper: three learned drivers tried on this lane;
  pedal planner 2 to 4 behind, manoeuvre planner 0.7 behind, none crash with the safety rule;
  the hand-written driver stays because it is better and uses answers four times as well.

## 2026-11-25: The manoeuvre planner, and its gate (written before building)
- **Context:** the pedal-level planner was stopped after its six rounds (entry below): it
  ranks pedal plans by a predicted score that is off by about 3 points. An chose the
  manoeuvre planner over keeping the hand-written driver.
- **Options for what the model decides:** (a) only back-or-window; (b) every choice the
  hand-written driver makes by rule: back or window, which gap to go for, when to give one up;
  (c) pedals too (the stopped attempt).
- **Choice:** (b). `lwta/lane_planner.py`. Each step in the faster lane the planner lists the
  manoeuvres open to it: join the back (only while it is still behind the whole queue), drive
  on, or go for the gap behind one of the nine nearest cars ahead (gaps in the window only).
  The world model, given the manoeuvre as its action, imagines holding each one and predicts
  the score; the planner takes the best and decides again next step. A fixed controller turns
  the manoeuvre into pedals: drive to the gap, hold beside it, move over once it is open and
  the speeds match. That controller is the hand-written driver's own, so the model replaces
  its three rules (the 40-car rule, "roomiest of the next four", "give up after 2.2 s") and
  how it uses answers, not its pedal work. The safety rule stays in front of the car.
- **Data:** `collect_lane.py ... man <round>`, seeds 11,000,000+. Round 0: the hand-written
  rules, with the back-or-window call flipped at random in 30% of episodes and a random
  manoeuvre held for 1 to 10 s now and then, so the model sees what the rules never do. Later
  rounds: the planner drives three episodes in four, same random holds.
- **Budget:** 4 rounds (0 to 3) and one setting, how far it imagines (1, 5 or 25 steps),
  all on tuning seeds 7,000,000+.
- **Gate, fixed now:** the same three parts and bars as the pedal planner's gate, on the
  seeds it never used: `python scripts/gate_lane_planner.py 490000 2000 hw`, HighwayEnv lane,
  questions free, once. (1) no crashes; (2) never asking, planner minus `q40_window_hint`,
  lower end of the interval above −0.3; (3) with the "ask everyone" questions minus without,
  interval above 0. PASS needs all three. If it fails: report to An before changing anything.
- **Why:** it removes the two things that sank the pedal planner: speed matching (now the
  controller's job) and scoring states the model imagined 5 s out. HighwayEnv's own agents
  also choose manoeuvres and leave pedals to a controller.
- **Cost:** the driver gap closes in part: pedals stay hand-written. If the best setting turns
  out to be imagining one step, the "world model" is doing little more than scoring each
  manoeuvre from where the car is, and the write-up has to say so. Stage 3 still carries the
  risk that this driver uses answers differently.
- **Hindsight (tuning seeds 7,000,000+ only, 480 episodes a reading; the gate was not run and
  seeds 490,000+ are still unused):**
  - First pass, rounds 0 to 3, planner minus hand-written driver, never asking, imagining one
    step: −1.00 / −1.17 / −0.78 / −1.13 (± 0.5). Imagining five steps is no better (−1.24 to
    −2.11). No crashes. It never joined the back.
  - A fault in the data, found by comparing predicted with real scores: the logged score
    included the price of the random questions in the data (15% of steps, even while sitting
    in the queue, where a question reaches nobody but its header is paid). Long episodes
    looked about 4 points worse than they are (joining the back: −15.4 logged, −11.2 real).
    Fixed: the price paid is logged per step and the planner's model learns the driving score
    without it. Same fault in the pedal planner's data; it would not have rescued it (its
    problem was getting into the lane, not the back).
  - Second pass with the fix, all four rounds redone: −1.22 / −1.08 / −1.08 / −1.25 (± 0.5).
    Makes the turn 53-55% (hand-written 71%), delay caused 60-65 s (42 s). Gain from answers
    +0.21 to +0.45 (± 0.35; hand-written +0.92 ± 0.38), above zero in one round of four.
    Still never joins the back: the model now scores back and drive-on within 0.3 of each
    other on short queues, and the data has few short-queue episodes that drive on (about 20
    in 500). That call is worth about 0.1 overall, so it is not where the point goes.
  - Where the point goes is not pinned down. On 40 episodes the planner changes its target
    gap 11 times an episode against 5 for the hand-written driver, and its best manoeuvre
    leads the second-best by a median of 0.23, small next to an estimate that is off by 3.
- **Hindsight:** budget used (4 rounds, both settings). The manoeuvre planner is safe and
  steady at about 1.1 behind the hand-written driver, against 2 to 4 for the pedal planner; the
  gate needs about −0.05 or better. **Not passing on tuning seeds, so the gate was not run.**
  Next is An's call.

## 2026-11-24: The planner that drives, and its gate (written before building)
- **Context:** stage 2 of closing the two gaps against the assignment: the driver has to be
  model-based (learn a world model, plan with it), and ours is hand-written. Two earlier
  planners failed their gates (blind turn: crashes; turn lane: stalls and misses, −20.4).
- **What I found before designing (tuning seeds, fast lane, 320 episodes):** the old turn-lane
  planner with the busy-road model and one safety rule added no longer crashes, but joins the
  back 97% of the time: −11.20 against −9.01 for the hand-written driver (−2.19 ± 0.61). Cause:
  the model's return estimate is discounted at 0.997 a step, so it only looks about 67 s ahead
  and scores every start between −3 and −4 whether the episode really ends at −3 or −13. It
  cannot tell a slow plan from a fast one. Two smaller faults: rare endings were weighted 20x in
  training, which inflates their predicted chance, and the return was fitted with a loss that
  leans to the typical case, not the average.
- **Options:** (1) pedal-level planner, as promised to An: plans are short sequences of
  stop/creep/go/move over, tried in the world model; fix the three faults; retrain the model on
  the planner's own driving, in rounds, so it knows the states the planner gets into. (2) the
  planner picks a manoeuvre (join the back, go for this gap, wait) and a fixed controller does
  the pedals, like HighwayEnv's own meta-actions. More likely to pass, but speed is no longer
  planned. (3) keep the hand-written driver.
- **Choice:** 1, with a budget of 6 rounds on tuning seeds. If the tuning numbers are not within
  reach of the gate by then, stop and take option 2 to An before building it.
- **Design:** `lwta/lane_planner.py`. Every step in the faster lane, 18 plans (hold stop, creep
  or go; optionally move over after 0 to 3 s) are imagined 5 s ahead in the world model and
  scored by predicted running cost, predicted endings at their known prices, and the model's
  estimate of the return after that, undiscounted. Safety rule between planner and car: moving
  over never starts into a gap that is not open; the car holds beside it instead. The model is
  trained on what the shielded action did. Model training for the planner
  (`train_lane_wm.py ... plan`): no discount, endings unweighted, return fitted to the average.
  Data in rounds (`collect_lane.py ... plan <round>`, seeds 10,000,000+): round 0 is the
  hand-written rules; later rounds are mostly the planner itself with some random actions.
- **Gate, fixed now.** HighwayEnv lane, busy road, questions free, seeds 490,000-491,999 (never
  used), 2,000 episodes, once: `python scripts/gate_lane_planner.py 490000 2000 hw`.
  1. No crashes with the planner driving, with and without questions.
  2. Never asking, planner minus the hand-written driver (`q40_window_hint`), same episodes:
     the lower end of the 95% interval is above −0.3.
  3. It uses answers: the planner with the questions of "ask everyone at the window" minus the
     planner never asking, interval above 0. Stage 3 has nothing to learn otherwise.
  PASS needs all three. Reported next to it: the hand-written driver's own gain from the same
  questions. If it fails: report to An before changing anything; the hand-written driver and
  its passing result stay as the fallback.
- **Why:** it is what the assignment describes, and a round costs minutes on the fast lane.
- **Cost:** the model and planner are trained on the fast lane and gated on the HighwayEnv
  lane (An's choice for stage 3, used here already; the episode-by-episode comparison of the
  two lanes is in Hindsight). The −0.3 margin means "as good as" allows a small loss.
- **Hindsight (in progress, tuning seeds 7,000,000+ only; the gate seeds are untouched):**
  - Fast lane against HighwayEnv lane, same 480 episodes, four rules: mean scores differ by
    −0.07 to +0.06 (± 0.04 to 0.26), the same share make the turn, 92-100% of episodes end the
    same way, per-episode correlation 0.82-0.97. Training on the fast lane is fair.
  - A loader fault cost an hour: `train_lane_wm.py` re-read the compressed file for every
    episode and ran out of memory on the long busy-road episodes. It now reads each file once
    and keeps the part of each episode it trains on (same coverage as before).
  - Readings, 480 episodes, planner minus hand-written driver, never asking: round 0 (rules'
    data only) −7.84 ± 0.66, stalls and misses 71%; round 1 −2.30 ± 0.49; round 2 −3.75 ± 0.49,
    no longer stalls but drives through the window and misses 87%. No crashes in any round.
    Never joins the back. Asking changes nothing (−0.27 to +0.37, intervals include 0).
  - A fault of mine, found by watching episodes: plans pressed "move over" on every remaining
    step; in all the data a driver presses it once and then drives on, so the model had never
    seen what the planner imagined. Fixed (one press, then go). Round 2's model with the fix:
    −4.26 ± 0.51, no better.
  - What is really wrong: from one spot beside an open gap, the imagined scores of the 18 plans
    range from −1.0 to −6.7 while the real outcome of moving over is about −4.4. The return
    estimate is off by about 3 points on held-out data in every round (a constant guess is off
    by 5); the choices that matter are worth tenths. It also has to creep to match the speed of
    the car ahead of the gap before moving over (within 2.5 m/s), which the hand-written
    driver does by rule. The planner is choosing on noise.
  - Rounds 3 to 6 with the fix, same 480 episodes, planner minus hand-written driver:
    −2.15 / −4.37 / −3.45 / −4.02 (± 0.5). Makes the turn 17% / 3% / 38% / 20% (hand-written
    71%). It starts joining the back in rounds 5 and 6 (16%, 14%; hand-written 20%). No crashes.
    Asking helps in one round of four (+0.36 ± 0.34 in round 3; 0.0 to +0.2 otherwise). The
    return estimate stays off by 2.8 to 3.0 points however much data it gets (24,000 to 56,000
    episodes), so it is noise in the outcome, not too little data.
- **Hindsight:** the budget of 6 rounds is used and no round is within 2 points of the gate,
  with no trend. **The pedal-level planner is stopped; the gate was not run** and seeds
  490,000+ are unused. Lesson: a planner that ranks pedal plans by a predicted episode score
  needs that score sharper than the choices are worth; here an episode's score swings by
  several points on things the car cannot see, and the choices are worth tenths to 2 points.
  The hand-written driver never predicts a score, which is why it works. The safety rule did
  its job: no crashes in about 10,000 planner episodes. Next is An's call: the manoeuvre-level
  planner (option 2) or keep the hand-written driver.

## 2026-11-24: The lane rebuilt on HighwayEnv, and its road check (written before the run)
- **Context:** the busy turn lane and its learner passed, but against the assignment two gaps
  are large: the lane is our own simulator (the spec says extend HighwayEnv), and the driver is
  hand-written (the spec says model-based). An chose to close both in full, in stages: (1) the
  lane on HighwayEnv, (2) a planner that drives, (3) the learner retrained. This is stage 1. The
  passing result on the old lane stays as the fallback at every stage.
- **Options:** (a) ask the professor how much HighwayEnv is needed; (b) wrap the old lane in
  HighwayEnv classes for looks only; (c) hand the motion to HighwayEnv.
- **Choice:** (c). `lwta/lane_hw.py`, `HwLaneEnv`: HighwayEnv's road network and lanes, its
  `IDMVehicle` (unmodified `act`) for every queue car and for the ego once in the queue, its
  speed controller for the ego before that. Ours on top: who lets the ego in, opening and closing
  a gap (a floor on the desired gap, a zero time gap), no reversing, the window and move-over,
  pedestrians (an `Obstacle` at the turn), questions and prices. Two of HighwayEnv's searches
  are replaced because a single-file queue already knows the answer: the car ahead, and a car's
  lane. Collisions stay our own rule. `LaneEnv` is unchanged (it reproduces a saved result to
  0.0) apart from splitting `_at_turn` out of `_queue`.
- **Why:** (b) would not survive a reading of the code; (c) is the same level of HighwayEnv use
  as the first, approved scenario.
- **Cost:** about 2.5 s per episode against 0.05 s. Decided with An for stage 3: train on a
  fast twin (the vectorised lane, shown to match this one first), report only numbers from the
  HighwayEnv lane.
- **Pass/fail:** the same three parts and bars as "Real check for the busy turn lane", same
  rules, same script: `python scripts/check_lane_busy.py 450000 2000 hw`, seeds
  450,000-451,999 (reserved, never run), once. Rehearsal on 1,000 tuning episodes passed 3 of 3
  with nothing tuned (knowing everything +1.52 ± 0.29; asking recovers 74%; knowing who minus
  best simple +0.33 / +0.40 / +0.48 ± 0.21). If it fails: report to An before changing anything.
- **Hindsight:** PASS, 3 of 3 (seeds 450,000-451,999, run once, 2,000 episodes, nothing tuned;
  `runs/lane_hw/check_450000.json`). Never asking (`q40_window_hint`) −9.12. Knowing everything
  +1.70 ± 0.21 (bar +1.0). Free asking +1.36 ± 0.20, 80% recovered (bar 67%). Knowing who minus
  best simple (`q40_roomiest`) +0.43 / +0.50 / +0.57 (± 0.14), above zero at all three prices.
  No crashes; largest share of questions to one position 30%. The road behaves the same with
  HighwayEnv doing the motion, so stage 1 is closed. Next: stage 2, the planner that drives.

## 2026-11-24: Visible car types to make "whom to ask" matter (tried, dropped)
- **Context:** the learner on the busy turn lane passed its test but always asks the next car
  ahead; it times questions, it does not choose among cars (entry below).
- **Options:** (1) cars of three visible kinds with different chances of letting the ego in;
  (2) neighbors that know different things (front of queue vs window); (3) a new road.
- **Choice:** tried (1) with rules only, no training: each kind shifts the yes chance by
  −s, 0, +s. New rules pick the gap or the car to ask by kind. The never-asking car sees the
  kinds too and goes for the likeliest one.
- **Why:** smallest change; the cheap check says whether choosing pays before any training.
- **Cost:** about 20 lines in `lwta/lane.py` and `lwta/lane_policies.py`, not kept.
- **Hindsight:** 1,000 tuning episodes (7,000,000+), paired. Choosing by kind beats choosing by
  position among the asking rules: +0.43 / +0.45 / +0.46 (± 0.20) at s = 0.3, about the same at
  s = 0.45. But the kinds help the never-asking car just as much (−8.69 → −7.62 at s = 0.3), so
  asking is barely worth anything: best asking rule minus never asking +0.36 / +0.24 / +0.12
  (± 0.30), and even knowing everything gains only about +0.6 (s = 0.3) or +0.4 (s = 0.45),
  under the +1.0 bar. Third time the same thing happened (queue length, friendliness, now car
  kind): a cue the car can see for itself replaces the question. For "whom" to matter without
  killing "ask at all", the visible cue has to say what a neighbor knows, not what it would
  answer. Not run on test seeds; code removed.

## 2026-11-23: The learner on the busy turn lane, and its pass/fail (written before training)
- **Context:** the busy turn lane passed its rules-only check (entry below). The earlier
  learner design (early questions, then "back unless one yes") is retired: most of what its
  early questions bought, the car gets free from the queue length. This entry replaces the
  pass/fail in "The learner on the friendly queue"; seeds 470,000+ were never run.
- **Design:** the hand-written driver makes the back-or-window call from the queue length
  (under 40 cars: back) and drives. The learner (PPO) only chooses a question, or none, on
  each step while the car is in the faster lane heading for the window. Input: observation,
  world-model state (new model trained on busy-road data, seeds 9,000,000+), price. Reward:
  each question's price at once; at the end, the episode's score minus the same driver's
  score with no questions on the same episode. Training settings unchanged
  (`scripts/train_lane_ppo.py`).
- **Options for the reference in the reward:** join the back (old); the same driver with no
  questions (chosen: it is the fair baseline, and it makes "do nothing" worth exactly 0).
- **Budget:** three seeds, 300 iterations each. One trial run on tuning seeds first to check
  the wiring; any setting changed after it gets noted here before the test.
- **Test, once:** `scripts/eval_lane_ppo.py <three runs> 2000 470000`, seeds 470,000-471,999,
  each price. The learner's score on an episode is the mean over the three seeds.
- **PASS:** at 2 of the 3 nonzero prices, the learner beats never asking AND random asking at
  its own rate, both intervals above 0.
- **Questions-off control:** with no questions the learner's driver is exactly the
  never-asking baseline (checked: identical on 40 episodes), so beating never asking is the
  control.
- **Reported with a label fixed now, not part of PASS (the professor's question):** learner
  minus the best simple asking rule at each price (best of roomiest/next/everyone on the test
  episodes). "Beats" = interval above 0 at 2 of 3 prices; "loses" = interval below 0 at 2 of
  3; otherwise "ties".
- **Also reported:** against the knowing rule, questions per episode, who it asks (by
  position), and whether it asks more as the price falls.
- **If it fails:** An's call: re-evaluate the scenario as a whole.
- **Cost:** one world-model member, not an ensemble. The driver is hand-written, so the
  learner can only gain through what the driver does with answers.
- **Changed after the trial run, before the test:** the first trial (`busy_s0`, tuning seeds)
  did not learn. It could ask any nearby car on every step of the approach, about 270 choices
  an episode, nearly all useless; random asking there scored below not asking, the policy went
  to zero questions by iteration 50 and stayed, then jumped to 21 questions at the last
  iteration (−0.3 to −1.5 against never asking at nonzero prices). Fix: the learner may only
  ask cars behind a gap in the window that the driver could still go for, the same cars the
  hand-written asking rules consider, and it only chooses on steps where there is one. Random
  asking at its rate uses the same restriction. Cost: I decide where questions can be useful;
  the learner decides who, when and whether within that. Seeds 1 and 2 of the first attempt
  were stopped unfinished. Budget and pass/fail unchanged; test seeds untouched.
- **Hindsight:** test run once, seeds 470,000-471,999, runs `busyw_s0,s1,s2` (300 iterations
  each, window-only questions): **PASS.** Learner minus never asking +1.20 / +1.02 / +0.83
  (± 0.19) at prices 0.0211 / 0.0422 / 0.0633 (+1.38 when free). Learner minus random asking at
  its own rate +0.47 / +0.47 / +0.44 (± 0.15). Label against the best simple rule: **beats**
  (`q40_roomiest` +0.31 / +0.27 / +0.23 ± 0.15; `q40_next` +0.44 / +0.37 / +0.29). Still behind
  the rule that is told who will say yes: −0.21 / −0.32 / −0.44 (± 0.11). Asks less as the price
  rises: 8.3 questions free, then 6.1 / 4.9 / 4.3. Makes the turn 81-83%, no crashes.
  Weak spot: 84-89% of its questions go to one window position, so what it learned is mostly
  when to ask that car, not a choice among neighbors. The trial run (`busyw_s0` alone, tuning
  seeds) gave the same picture and no setting was changed between it and the test.
  Follow-up on that weak spot (exploratory, 1,000 tuning episodes × 3 runs, price 0.0422):
  positions are relative to the ego, so position 1 is "the next car ahead", a different car as
  the ego rolls along: 4.9 questions go to 2.6 different cars per episode. It does not choose
  among cars (4.5 are askable on a typical step; 89% of asks go to position 1; only 18% go to the
  car the driver is heading for). Its timing is learned: it beats asking position 1 at random
  moments at its own rate by +0.27 ± 0.18, and asking the driver's target at random moments by
  +0.27 ± 0.19, out of +0.78 over never asking. So about a third of the gain is when it asks,
  the rest is asking the next car at all. Waste: 37% of its position-1 questions go to a car it
  is already waiting on (header paid, nothing new).

## 2026-11-23: Real check for the busy turn lane (written before the run)
- **Context:** against a fair never-asking car the friendly road as it was leaves asking about
  +0.3 (entry below), because most days the queue is short and there is nothing to ask. An asked
  for the road to be shifted, a fresh check, and then the learner; if this does not pass, the
  whole scenario gets re-evaluated.
- **Road, `BUSY_CONFIG` (picked on tuning seeds, 7,000,000+ and 7,100,000+):** the friendly
  road with 35 to 57 cars in the queue (was 8 to 57) and 80% of cars connected (was 50%).
  Every rule joins the back when it sees fewer than 40 queue cars ahead. Tried and dropped:
  30-57 and 40-57 cars; 50% connected (asking recovered 51%: half the queue cannot answer).
- **A fault fixed in the hand-written asking driver, also on tuning seeds:** a driver who said
  yes holds back to open a gap, the ego ends up just ahead of it and cannot ask it again, the
  yes went stale after 5 s and the driver abandoned a gap that was opening. Now a yes stays
  believed while the ego can see that driver making room. Before the fix asking recovered 61%
  and scored below not asking on friendly days; after, 79%.
- **The check, `scripts/check_lane_busy.py 480000 2000`, run once on seeds 480,000-481,999
  (never used):** the same three parts and the same bars as the friendly-queue check.
  1. Knowing everything gains at least +1.0 over the best never-asking rule, interval above
     +0.5. Never-asking rules: back, window, and back-if-short at 35/40/45/50 cars; the best on
     the check episodes is the baseline.
  2. Honest asking with questions free (`q40_everyone`) recovers at least two thirds of that.
  3. Knowing who to ask (`q40_cheat`) beats the best simple asking rule, interval above 0, at
     2 of 3 prices (0.0211/0.0422/0.0633), with no position taking over 70% of its questions.
     Simple rules: everyone, roomiest, next, each with and without 5 or 9 early questions.
  PASS needs all three.
- **Rehearsal on tuning seeds 7,000,000+ (2,000 episodes):** 3 of 3. Never asking −8.97;
  knowing everything +1.61 ± 0.21; asking +1.27 ± 0.19 (79%); knowing who minus best simple
  +0.36/+0.43/+0.50 (± 0.14); best simple minus never asking +1.00/+0.85/+0.71.
- **Why:** same bars as before so the bar is not what moved; what moved is the baseline (fair),
  the road (busy, more connected) and one driver fault.
- **Cost:** three things were changed after seeing tuning numbers: queue range, connected
  share, the driver fix. All are stated here and belong in the paper. With 80% connected there
  is less variety in who can answer.
- **Hindsight:** real run, seeds 480,000-481,999, once: **PASS, 3 of 3.** Never asking −9.02
  (back if under 40 cars, else window). Knowing everything +1.64 ± 0.21. Asking, free,
  +1.45 ± 0.20 (88%). Knowing who minus best simple +0.47/+0.54/+0.62 (± 0.15 to 0.17); best
  simple (ask the roomiest; ask the next car at the top price) minus never asking
  +0.95/+0.81/+0.66; knowing who minus never asking +1.42/+1.35/+1.28. Knowing who asks 2.1
  questions, largest position share 30%, no crashes. Raw rows in
  `runs/lane_busy/check_480000.json`. The friendly-queue write-up
  (`docs/RESULTS_lane_friendly.md`) is superseded: its baseline was too weak.

## 2026-11-23: The never-asking baseline was too weak; queue length goes into the driver
- **Context:** the learner that makes its own back-or-window call gained +0.9 over never asking
  with no questions at all (entry below). The car can see how long the queue is, and that
  mostly settles back or window: short queue, the back is cheap; long queue, the back is very
  slow and the window is worth trying. My never-asking baseline always joined the back, so the
  real check (3 of 3, `docs/RESULTS_lane_friendly.md`) credited asking with gains that come
  from going to the window at all. My miss: no never-asking rule in the check looked at queue
  length.
- **Options:** (1) fix the baseline, keep the road; (2) also make long queues more common;
  (3) change the road so the back-or-window call depends on something hidden.
- **Choice (An):** 1.
- **What changed:** `q<N>_<rule>` in `lwta/lane_policies.py`: with fewer than N queue cars
  ahead at the start, join the back and ask nothing; otherwise run `<rule>`. N = 40 picked on
  the settings seeds 7,100,000+ (never asking, minus back, 1,000 episodes: 25: +0.50,
  30: +0.73, 35: +0.91, 40: +0.96, 45: +0.91, 50: +0.51; plain window +0.06).
- **Why:** the model-based driver should make every call it can make from what it sees; the
  learner is for the questions. That is also the assignment's split.
- **Cost:** the passed check no longer stands as written, and its write-up overstates the value
  of asking. One threshold, picked for the never-asking car and reused for the asking rules.
- **Hindsight:** against the fair never-asking car (`q40_window_hint`, −6.77), 2,000 tuning
  episodes per price (0.0211/0.0422/0.0633), every rule with the same 40-car rule:
  knowing everything +0.79 ± 0.15; knowing who to ask +0.62/+0.59/+0.56 (0.8 questions);
  ask the roomiest at the window +0.35/+0.28/+0.20 ± 0.13 (2.7 questions); ask the next car
  +0.12/+0.08/+0.03; ask everyone +0.27/+0.02/−0.22; the early-sampling rules are no better
  than not asking (roomiest_9_1 +0.17/+0.04/−0.09, next_5_1 −0.11/−0.17/−0.24). So asking
  still pays and knowing who still beats the simple rules, but by the old three-part bar this
  would fail: knowing everything is under +1.0 and simple asking recovers under half of it.
  All of the value sits in long-queue episodes (about 36%); there the blind window car scores
  −9.3 and the knowing rule −7.9 at price 0. Early sampling, the centre of the earlier design,
  is not what helps once the queue rule is in. Tuning seeds only; no fresh check run.

## 2026-11-23: Exploring whether the learner can beat the simple rule (tuning seeds only)
- **Context:** the first short run beats never asking and random asking but only ties my best
  simple asking rule, and "no reason to use RL over a simple rule" was the professor's
  objection. The pre-registered test (seeds 470,000+) has not been run and stays untouched.
- **Options:** (a) the same design trained twice as long; (b) the learner also makes the
  back-or-window call (one extra choice in the early phase: join the back now; otherwise it
  goes to the window); (c) the world model makes the call from its predicted scores.
- **Choice (An):** explore. (a) and (b) first, 300 iterations each, one seed, scored on the
  2,000 tuning episodes. (c) only if (b) shows the call matters.
- **Why:** the fixed rule "back unless one yes" caps what the early questions can do.
- **Cost:** whichever version goes forward is picked on tuning seeds, and the pass/fail entry
  below gets amended before the test, not after. If (b) is picked the design is no longer
  "RL for requests only": the learner also makes one driving decision.
- **Hindsight:** (b), `friendly_learnercall`, 300 iterations, 2,000 tuning episodes per price:
  minus never asking (back) +0.90/+0.85/+0.86/+0.78 (± 0.18); minus `sample_roomiest_9_1`
  −0.37/−0.03/+0.37/+0.68; minus `sample_next_5_1` +0.01/+0.15/+0.35/+0.46; minus the knowing
  rule −0.62/−0.55/−0.41/−0.36. But it asks about 1 question (0.1 early), and a control with
  every question switched off scores the same (no-ask minus with-questions +0.02 ± 0.04 at price
  0, +0.11 ± 0.04 at 0.0633). It did not learn to ask; it learned to drive: its back-or-window
  choice follows queue length (correlation 0.84) and not friendliness (0.01). See the entry
  above. The "random asking" row for this run was wrong (it used the fixed-rule call, so it was
  really "join the back"); not used.
  (a), `friendly_long`, 300 iterations, same episodes: minus back +1.18/+0.96/+0.78/+0.68
  (± 0.15); minus random at its own rate +0.53/+0.68/+0.70/+0.64; minus `sample_roomiest_9_1`
  −0.09/+0.08/+0.30/+0.57; minus `sample_next_5_1` +0.29/+0.26/+0.28/+0.36; minus the knowing
  rule −0.34/−0.44/−0.48/−0.47; questions 12.6/9.4/6.6/5.4. Longer training helped and it now
  beats both simple rules at the two higher prices. But the fair never-asking car (entry above)
  is +0.93 over back on these same episodes, so this learner only beats it when questions are
  free (about +0.25) and loses at the higher prices (about −0.15, −0.25; by subtraction, not a
  paired run). The old design's early questions were mostly buying what queue length gives free.

## 2026-11-23: The learner on the friendly queue, and its pass/fail (written before training)
- **Context:** the friendly-queue road passed its rules-only check. There are two kinds of
  question (early: what kind of day is it; in the window: will you let me in) and an early
  back-or-window choice that someone has to make.
- **Options:** (1) a fixed rule makes the choice (back unless one early answer is a yes) and
  the learner only picks questions; (2) the learner makes the choice too; (3) the world model
  makes it by comparing its predicted score for the two plans.
- **Choice (An):** 1. Option 3 is a follow-up if 1 passes.
- **Design:** PPO picks none or one of the nine nearest cars each step, for the first 16
  steps after the signal and again in the window. The hand-written window driver drives.
  Input: observation (with the patience clock added), world-model state, cost as a one-hot
  code. Training as the failed runs taught: each episode scored against never asking on the
  same episode, each question pays at once, small exploration bonus. Costs 0, 0.0211, 0.0422,
  0.0633. Settings may be adjusted on training and tuning seeds only.
- **Pass/fail, fixed now.** Three training seeds; one run on seeds 470,000+, 2,000 episodes
  per cost. At a cost the learner passes if the 95% interval of the paired difference (mean
  of three seeds minus the baseline) is above 0 against both never asking (join the back) and
  random asking at its own rate in the same two phases. It passes overall at 2 of the 3
  nonzero costs. Reported, not pass/fail: against the best simple asking rule, against the
  rule that knows who to ask, and who it asks.
- **Why:** fewest moving parts, and it matches the assignment's split of a driver plus RL
  for requests. Joint driving and asking collapsed on the exit lane.
- **Cost:** the learner steers the plan only through how many cars it samples early. The
  patience clock adds a number to the observation, so the old turn-lane world model has to be
  retrained before its results can be rerun.
- **Hindsight:** before training, random asking was checked against never asking on tuning
  seeds: +0.20 +- 0.08 at 2.4 questions, +1.26 at cost 0 when asking on every step, so a
  random question helps on this road (on the old one it did not). World model retrained on
  6,000 episodes of this road (seeds 8,000,000+): next observation 0.0055 against 0.0133 for
  a copy, willingness 72% against a 54% base, score estimate off by 0.92 against 1.93.
  First short run (150 iterations, one seed, about 65,000 episodes), 2,000 tuning episodes
  per cost: against never asking +1.03, +0.74, +0.60, +0.43; against random asking at its own
  rate in each phase +0.43, +0.38, +0.36, +0.40 (all +- 0.14 to 0.15). Questions fall with
  cost: 9.5, 7.7, 5.8, 5.4. About level with the best simple rules (-0.24 to +0.33), behind
  the rule that knows who to ask by 0.5 to 0.7. Turn made 94 to 95%, no crashes. Tuning
  seeds only; the three-seed run and the test on 470,000+ are still to come.

## 2026-11-23: Real check for the friendly queue (written before the run)
- **Context:** on tuning seeds the turn lane with a friendly-or-not queue passes checks 1 and
  3 and misses check 2 by a hair. Road and rule settings were picked on those seeds, so the
  numbers lean optimistic. One run on unused seeds decides.
- **Frozen.** Road: friendliness 0 to 90% per episode, patience 20 s, gap needed 14 m,
  question range 400 m, signalling while rolling, everything else as the second version
  (`FRIENDLY_CONFIG` in `lwta/lane.py`). Seeds 460,000 to 461,999, used for nothing else.
  Never asking: the better of "join the back" and the window driver on these episodes.
  Knows everything: joins the back if friendliness is under 10%, else the window driver that
  knows every driver. Asking rule for check 2: ask the 9 nearest after the signal, back
  unless 1 says yes, everyone in the window. Knows who to ask: the 9-nearest, 1-yes version.
  Costs 0.0211, 0.0422, 0.0633. Simple asking rules: all 21 variants; at each cost the
  knowing rule is compared with whichever scores best on these same episodes, which favours
  the simple rules.
- **Pass/fail.** (1) Knowing everything gains at least +1.0 over never asking, whole 95%
  interval above +0.5. (2) The asking rule at cost 0 recovers at least two thirds of that.
  (3) Knowing who to ask beats the best simple asking rule, interval above 0, at 2 of 3
  costs, and no position takes over 70% of its questions. Reported as well: best simple rule
  against never asking at each cost. The road passes only if all three pass.
- **Cost:** one shot. If check 2 misses again it is a miss, and the log says so.
- **Hindsight:** pass, 3 of 3 (`docs/RESULTS_lane_friendly.md`). Never asking -7.67 (the
  back). Knowing everything +1.89 +- 0.17. Asking recovers 76% (+1.43 +- 0.18). Knowing who
  to ask beats the best simple rule by +0.68, +0.87, +0.94 (+- 0.15 to 0.17); largest share
  of questions to one position 18%. Best simple rule beats never asking at all three costs
  (+0.80, +0.48, +0.29). First situation of six to pass every check on unused seeds. What
  made the difference, in order: the window can fail, so there are two plans; which plan is
  right depends on something only the queue knows; and the asking driver had two faults that
  hid the value of answers until they were traced.

## 2026-11-23: Proposal, not yet chosen: ask about what the car cannot find out for itself
- **Context:** on the turn lane, even full information gains about half a point over never
  asking, because the one thing a question tells you ("will you let me in?") can be found out
  in 2 s by signalling beside the gap. Across all five situations, asking paid only when the
  car could not safely find out for itself, someone who knows was there in time, and who knows
  varied. None had all three; the turn lane lacks the first.
- **Idea:** keep the road, change what is hidden. The decision that cannot be tested or undone
  is the early one: join the back, or drive on to the window. Questions should feed that.
- **Measured first (tuning episodes 7,000,000+, 2,000, cost 0):** joining the back beats the
  window in 31% of episodes, by more than a point in 7%. Picking the better plan with hindsight
  gains +0.83 +- 0.23, but hindsight includes luck. What predicts the better plan is queue
  length (correlation 0.37), which the car already sees. The share of hesitant drivers and the
  share of willing drivers predict nothing (0.01 and -0.02), because both are the same in
  every episode (20% and 30%). So as built, there is nothing hidden worth asking about early.
- **Options for the hidden thing** (each a change to the road, each needs its own check):
  1. *How friendly today's queue is.* The share of drivers who let people in varies by
     episode (say 5% to 60%). In an unfriendly queue the window fails and the detour costs 6
     to 9 points, so the back is right. Each driver only knows itself, so one answer is a
     sample: how many to ask before committing is the decision. Needs questions to reach the
     window from the early point (today the range is 70 m).
  2. *Whether the turn is held up.* Some episodes have a long hold-up at the front (a driver
     who will not go). Only cars near the front see it. If it is there, the back barely moves
     and the window is the only way; if not, a long queue still clears.
  3. Both, so the front cars and the window cars know different things.
- **Check, before anything learned is built.** Tuning seeds only, 2,000 episodes, cost 0,
  every number against the best never-ask rule: (1) a driver that knows the hidden thing gains
  at least +1.0, with the whole 95% interval above +0.5; (2) asking for it recovers at least
  two thirds; (3) a rule that knows who to ask beats the best simple asking rule at 2 of 3
  costs, interval above 0. Then one real run on unused seeds, as before. If (1) fails, the
  option is dropped within the hour.
- **Cost:** options 1 and 2 are invented settings, though both match the commute (some days
  nobody lets you in; some days one driver holds the whole lane). Option 1 risks the same end
  as before: "ask three, count the yeses" may be all there is to learn.
- **Choice (An, Nov 23):** option 1, the friendly queue. Share of willing drivers drawn per
  episode from 5% to 60%, off by default so earlier results still reproduce. Check 1 runs
  first: the back-or-window cut-off for the driver that knows the share is picked on seeds
  7,100,000+ and read on 7,000,000+.
- **Hindsight:** check 1 fails, option 1 dropped. Knowing the share of willing drivers gains
  +0.00: the best cut-off is "never join the back". The window driver gets in on every one of
  2,000 episodes even when 5 to 15% of drivers are willing (gaps open by themselves because
  drivers accelerate differently), scoring -5.9 there against -7.6 for the back. Unfriendly
  days cost the window driver about one point (52 s of delay caused against 30 s), never the
  turn. Knowing every driver as well gains +0.41 +- 0.37, as before. Lesson: the window is the
  better plan in every kind of episode, so nothing hidden can change the early choice. Option
  2 (held-up turn) would make the back worse still, so it is expected to fail the same way.
  The `friendly` setting stays in `lwta/lane.py`, off by default.
  Then (An: let the window fail on unfriendly days). Why it never failed: the queue is
  finite, so the car could wait for it to pass and slip in behind; and gaps open by
  themselves whenever the queue stops and restarts. Tried on the same tuning episodes, cost 0,
  gain of knowing friendliness and every driver over the best never-ask rule:
  tighter unwilling drivers (time gap 0.4 to 0.9 s): window still 100%, +0.92 +- 0.76 and
  -0.09 +- 0.51 in two variants; plus a new `patience` limit (sit in the faster lane longer
  than this and you have to drive on; off by default) of 20 s or 10 s: window still 90%+,
  +0.20, -0.16, -0.57; patience 20 s with a bigger gap needed to merge (`need` 12 m, tight
  drivers): window 57 to 69%, +0.29 +- 0.14; `need` 14 m: window 39 to 69% by friendliness,
  +0.83 +- 0.16; `need` 14 m with friendliness 0 to 90%: **+1.38 +- 0.17** (patience 30 s:
  +1.25 +- 0.17). Check 1 passes for patience 20 s, need 14 m, friendliness 0 to 90%.
  Caveats: picked as the best of eight settings on the same 2,000 episodes, so the real figure
  is likely a little lower; the best never-ask rule is now "join the back" (-7.6) and the
  never-ask window driver is poor; knowing friendliness alone gains nothing (-0.02), it only
  pays together with knowing which driver will make room; the informed driver here knows
  cars that cannot be asked, which check 2 has to settle.
  Check 2 fails (same tuning episodes, cost 0, question range raised to 400 m so the early
  questions reach the queue). The asking rule asks the nearest 5 cars right after the signal,
  joins the back unless 2 say yes, and asks everyone in the window; its settings were picked
  on seeds 7,100,000+. It gains +0.00 +- 0.13 over joining the back with 10 questions, where
  the driver who knows everything gains +1.38: 0% recovered. Two losses: knowing only the
  connected drivers already halves the gain (+0.75 +- 0.16), and real asking loses the rest.
  Even on the friendliest days (70 to 90% willing) asking everyone in the window scores -7.3
  against -5.4 for the driver who knows, and -7.7 for the back. Not yet known: whether that
  last loss is the reply delay and the 20 s patience, or my asking rule driving badly.
  Answer: the rule. With instant replies, every car connected and no changes of mind, the
  asking rules still lose to joining the back (-0.25 to -1.14) while the cheating rule, which
  then holds the same information, gains +0.98 +- 0.21. Reply delay and connection alone
  change little. A traced friendly-day episode (dev seed 1, 85% willing) shows two faults in
  the hand-written asking driver: (1) an answer is dropped after 5 s and asked again, so the
  list of drivers who said yes flickers and the car keeps switching which gap it goes for;
  (2) beside a willing driver it creeps along at 2.6 to 2.8 m/s, just above the 2.5 m/s under
  which its signal counts, so the driver never makes room. Also seen: while the queue stands
  still nobody can open a 14 m gap, and the patience clock keeps running.
  Fixed: (1) an asker asks again before an answer goes stale, so the list no longer
  flickers; (2) new road setting `signal_moving` (off by default): the signal also counts
  while the car rolls along beside a driver at that driver's speed, not only below 2.5 m/s.
  The second is a change to the road, and it helps the never-ask driver too. Rerun on the
  same tuning episodes, cost 0, rule settings picked on 7,100,000+ and read on 7,000,000+,
  against the best never-ask rule (now the window driver, -7.58; the back is -7.7):
  knows friendliness and every driver +1.87 +- 0.22 (check 1 passes); knows friendliness
  and every connected driver +1.72 +- 0.22; best asking rule (ask the 9 nearest after the
  signal, back unless 1 says yes, then everyone in the window) +1.23 +- 0.23 with 31
  questions, turn made 91%, no crashes. Recovered 66%, against a bar of two thirds: check 2
  misses by a hair on tuning seeds. Asking the roomiest instead reaches about the same score
  with 9 to 14 questions. Before the fixes the best asking rule gained +0.00.
  Check 3 passes on tuning seeds. Break-even cost of the best simple asking rule 0.0843, so
  costs 0.0211, 0.0422, 0.0633. Best simple rule at each: ask the 5 nearest after the signal,
  back unless 1 says yes, then the roomiest gaps in the window (8.8 questions). The rule that
  knows who to ask (knows what the 9 nearest connected cars would say, pays for one early
  question, then one per car it goes for; 3.6 questions) beats it by +0.55, +0.67, +0.79
  (each +- 0.14), and no position takes more than 21% of its questions. The best simple rule
  beats never asking by +0.73, +0.48, +0.24 (+- 0.22), the rule that knows who by +1.28,
  +1.15, +1.03. Assumption to flag: the knowing rule pays for one early question even when
  it learns that nobody nearby is willing, which a real asker could not do with one.
  All of this is on tuning seeds 7,000,000+ and 7,100,000+, with settings picked on them.

## 2026-11-22: The request policy on the turn lane, and its pass/fail (written before training)
- **Context:** the planner failed its gate, so the hand-written window driver drives. What is
  left to learn is the part the project is named for: who to ask, and whether it is worth it.
- **Options:** (1) hold the learner to my own bar, beating the best hand-written asking rule;
  (2) hold it to the assignment's bar, better driving than random requests at the same
  communication budget, and report the comparison with my rules next to it.
- **Choice:** 2. A PPO policy picks the question (none, or one of nine cars) each step while
  the car is still getting into the lane; the hand-written driver uses the answers. Input: the
  observation, the world model's state, and the cost level as a one-hot code. Costs 0 and the
  three from the check (0.0246, 0.0492, 0.0738). Three training seeds, one fixed budget.
  Settings may be adjusted on training and dev seeds only. Test seeds 450,000+, 2,000 episodes
  per cost, run once.
- **Pass/fail, fixed now.** At a cost, the learner passes if the 95% interval of the paired
  difference (mean of three seeds minus the baseline, same test episodes) is above 0 against
  both no communication and random asking at the learner's own rate. It passes overall at 2 of
  the 3 nonzero costs. Reported, not pass/fail: against asking everyone, against my best
  hand-written asking rule, against the planning-value score, and who it asks.
- **Why:** the assignment's bar is the one I am graded on, and I had been holding myself to a
  stricter one. The stricter comparison is still reported, so nothing is hidden.
- **Cost:** a lower bar than I set for the blind turn, where PPO beat random asking but lost to
  "ask the truck". If it passes here and loses to my hand-written rule, the honest summary is
  "learns something, not better than a simple rule". Timing does not matter on this road, so
  the policy can only show who and whether.
- **Hindsight:** first short run (150 iterations, about 10,000 episodes, one seed) learned
  nothing. On 2,000 tuning episodes per cost (seeds 7,000,000+) it asks about 3 questions an
  episode at every cost, and scores the same as random asking at that rate (+0.03, +0.02,
  -0.03, -0.04, each +- 0.15 to 0.18) and no better than never asking (+0.06 to -0.21 +- 0.14).
  Likely cause: a question is worth a few tenths of a point, one episode's score swings by
  about 5, and each update saw only about 70 episodes. Asking everyone for free gained +0.35
  on the same episodes, so answers do reach the driver. Test seeds not touched.
  Two fixes tried, one seed each, same tuning episodes. (a) Score each training episode against
  never asking on the same episode, 8x more episodes per update: asking blew up to 100
  questions an episode (-2.65, -5.40, -8.07 against never asking), because the whole score
  was paid at the end and the exploration bonus pushed toward asking. (b) Each question pays
  its price at once, exploration bonus 10x smaller: it stopped asking altogether, also at
  cost 0. Control, same episodes, hand-written rules against never asking: the cheating rule
  gains +0.33, +0.26, +0.19, +0.11 (each +- 0.36) at the four costs with 1.8 questions; the
  best simple rule +0.33 +- 0.33 at cost 0 and nothing above cost 0.0246. So the room above
  never asking is about a third of a point and inside the noise of 2,000 episodes. The check
  measured the cheating rule against the simple asking rules, not against never asking, and
  its +1.01 for full information counts cars that cannot be asked. Lesson: a random question
  is worth less than its price here, so the learner's first lesson is "ask less", and there
  is too little to gain for it to find the few questions that pay.
  Where the value goes (Nov 23, same tuning episodes, cost 0, against never asking): full
  information +0.47 +- 0.35 as built; +0.47 if every car can answer; +0.71 +- 0.32 if drivers
  never reconsider; +0.71 with both. So neither is the main block: the ceiling itself is low.
  Knowing who is willing cuts the delay caused to cars behind from 34 s to 19 s, but the
  informed driver takes 6 s longer itself (93 s against 87 s), and the never-ask driver finds
  out for itself by watching a gap for 2.2 s. The +1.01 from the check on seeds 430,000+ and
  the +0.47 here are the same quantity on different episodes; each is +- 0.35.

## 2026-11-22: Build the learned parts on the second version of the turn lane
- **Context:** two lanes scored 3 of 4 on my check: the first exit lane (missing the exit is the
  stake, tight intervals) and the second version (my real turn: join the back early or cut in
  at the window, with the delay I cause others as the cost of waiting; wider intervals).
- **Options:** the first exit lane; the second version; keep redesigning.
- **Choice:** the second version. The assignment's structure, one part at a time, each gated:
  1. log episodes from the hand-written rules with some random actions mixed in;
  2. train a world model on them (observation, action and any answer in; next observation,
     reward and how the episode ends out);
  3. a planner that tries action sequences in the model and takes the best first step. Gate: it
     must drive about as well as the best hand-written never-ask rule before anything is built
     on it. If it does not, the hand-written driver drives and the model only informs requests,
     as on the blind turn;
  4. an RL request policy, compared with the assignment's baselines: no communication, full
     communication, random requests, and the planning-value score.
- **Why:** it is the road I drive, and the cost of waiting comes from what I see there. The
  redesigning has to stop somewhere, and nothing has been trained on any version yet.
- **Cost:** noisier than the first lane, so every evaluation needs 2,000 episodes or more; 400
  misled me twice. More invented behavior. "When to ask" does not matter in it, so the question
  it can answer is who to ask and whether it is worth the price. The planner failed its gate on
  the blind turn and may again.
- **Hindsight on parts 1–3 (Nov 22):** the data and world model took four rounds. The first
  model's return estimate was worse than a constant because random "move over" actions in the
  data ended 8% of episodes in a −100 crash; logging half the episodes without random driving
  and training the return on those fixed it (error 0.81 against 1.58 for a constant). On 6,000
  episodes it puts 79% on a crash when one happens and almost none otherwise. **The planner
  failed its gate** (2,000 episodes, seeds 440,000+): −25.72 against −5.28 for the best
  hand-written never-ask rule, a difference of −20.44 ± 2.29. It made the turn 59% of the time,
  missed 36%, crashed 5% and held traffic up for 269 s per episode. It stalls in the faster
  lane, a state no logged driver was ever in, where the model's return estimate is a guess.
  The same failure as on the blind turn. Fallback as planned: the hand-written window driver
  drives, and the world model only informs requests.

## 2026-11-22: Turn lane, second version: waiting is not free, and gaps do not open for everyone
- **Context:** a 60-episode smoke test of the second version showed that driving to the window
  and waiting always works (60 of 60, about 90 s) without asking anyone. When the queue moves
  its gaps stretch past what I need, and nothing stops me sitting at the end of the window until
  one comes by. With looking free, a question has nothing to do, as on the corner.
- **Options:** for waiting: (1) charge me for the delay I cause the cars behind me; (2) a chance
  of being hit from behind. For gaps: drivers who close up when they see my signal, which I had
  left out.
- **Choice:** 1, plus the gap-closing drivers, plus one physical rule. Before any check.
  - *Delay I cause:* cars arrive behind me in the faster lane at the project's existing traffic
    rates (0.1 / 0.2 / 0.3 per second). While I go slower than that lane's speed they pile up in
    proportion to how much slower; once I am out of the way they leave at one car per 2 s. Every
    second each of them is held up costs me what my own second costs. No chance involved.
  - *Closing the gap:* a driver who would not let me in and sees my signal beside their gap
    closes up to the car ahead, for as long as a willing one would hold a gap open.
  - *Moving over needs matched speed:* I can only move into a gap if my speed is within
    2.5 m/s of the car ahead of it. Otherwise I could step from a standstill into a gap going
    by at 5 m/s.
- **Why:** on the real road, stopping beside the queue stacks cars up behind me, and the gap
  beside me closes unless that driver means to let me in. Option 2 would hang the whole result
  on a crash chance I would have to make up; option 1 only counts seconds.
- **Cost:** three more behaviors of my own design, though each matches what I see daily. The
  2.5 m/s match is a round number. If these make the window too costly, joining the back wins
  every time and there is again nothing to ask.
- **Hindsight (Nov 22, dev seeds only, 400 episodes, no real run):** waiting now costs
  something (about 30 s of other people's time per episode at the window), but asking still has
  no job. The window gets me in every time without a question (−4.90), joining the back is far
  worse (−7.61), knowing everything saves only +0.35 ± 0.61, and asking everyone saves nothing
  (−4.95). Finding a willing driver by signalling takes a few seconds, and with drivers changing
  their minds an answer is not worth much more than a look. I did not run the real check: on
  these numbers it cannot pass, and the first exit lane with answers that only inform (3 of 4)
  remains the better base. The second version stays in the repo as an attempt.
- **Hindsight, corrected (Nov 22, the real run, 2,000 episodes per rule, seeds 430,000+,
  `docs/RESULTS_lane.md`):** the dev-seed reading above was wrong. **3 of 4.** Information
  +1.01 ± 0.35; asking everyone recovers 73%; the cheating rule beats the best simple rule by
  +0.40, +0.53 and +0.58 (± 0.28), in every queue-length band; "when matters" fails (−0.05).
  The delay I cause others has a long tail (a few episodes with a minute or more of it), so
  400 episodes swing by ±0.6 and told me nothing. This is the second time a 400-seed reading
  has misled me; I should not have said it could not pass. The second version is as good a
  base as the first exit lane on the check, and it is my real road. Its intervals are wider.

## 2026-11-22: Exit lane, second version: my real right turn, with the back of the line as the safe choice
- **Context:** with replies that only inform, the exit lane kept "who to ask" but lost "when",
  because nothing in it changes over time. It also ended the moment I got into the lane, so
  getting in near the front counted the same as at the back. My real turn (Capitol Expressway
  onto Aborn Road) is not like that: the lane moves in fits, the back of the line is safe but
  slow, cutting in further up saves time if someone lets me in, and some days the line already
  reaches past where I come on.
- **Options:** (1) keep the first version and accept that timing does not matter; (2) rebuild
  around the real turn, trimmed to two lanes; (3) model the whole road: four lanes and the
  signal before it.
- **Choice:** 2, written before any code.
  - Two lanes: the right-turn queue and one faster lane beside it.
  - The queue's length varies, so I sometimes arrive behind its tail (joining the back needs
    nobody's help) and sometimes beside it.
  - The episode runs until I make the turn, so time spent riding the queue counts. Reward is
    time, the detour (120–180 s) if I miss, and 100 for a crash, as before.
  - The queue moves in fits: the front car stops for pedestrians, some drivers stop for no
    reason, and each driver has their own acceleration, braking and time gap.
  - A driver's willingness to let me in can change (1% per step, the blind turn's number).
  - A solid-line stretch before the turn where my car may not cut in.
  - Replies only inform. Gap-closing drivers, the other two lanes and the first signal are left
    out for now.
- **Correction the same day, before any code:** the solid line is not the last 30 m. On the
  road it now runs most of the way back from Aborn, about 250 m (my mark on the map; not
  measured). So the last legal place to get in is where the solid line starts, which becomes
  the deadline. If the queue is shorter than that stretch I just move right before the line and
  need nobody. Asking can only matter on days the queue spills back past the start of the solid
  line, so how often that happens decides most of the result. I now come on about 450 m before
  the turn, and the queue is 8–45 cars so that it sometimes spills past the line. The right lane
  is also a carpool lane at peak hours; left out.
- **Numbers that are my guesses until I correct them from the real road:** queue length as
  corrected above; a pedestrian stop every 20 s
  on average, lasting 5–8 s (one lane at walking pace); one driver in five hesitates about 2 s
  at the front; the queue flows at 3–4 m/s between stops. Everything else keeps its value.
- **Why:** the back of the line turns the value of an answer into seconds of queue saved, which
  I can count. Fits and changing minds give answers a reason to go stale. It is the turn I
  drive every day, so I can check each number against what I see.
- **Cost:** a rebuild, not a tweak: longer episodes (one to two minutes), a new episode
  structure, new hand-written rules, and the three earlier exit results stop being comparable.
  When the queue flows, gaps may fit me without help, which could make asking worth little, as
  on the corner. This is the fourth version of this situation; I stop adding after it until a
  driver and a request policy exist.
- **Hindsight:**

## 2026-11-22: Back to the assignment: a reply only informs, the driver plans with a world model
- **Context:** PPO learning to drive and ask together collapsed to "never move over, always take
  the detour" (200 iterations, with and without asking). Rereading the assignment showed I had
  drifted from it in four ways: it wants a model-based driver (world model plus planner) and a
  separate RL request policy, where I had one model-free PPO; it wants HighwayEnv extended,
  where the exit lane is my own line-of-cars simulator; it says being asked does not change a
  neighbor's behavior, where my "yes" made the car open a gap; and its baselines are no
  communication, full communication, random requests and the planning-value score, not my
  hand-written rules.
- **Options:** (1) keep going with model-free PPO and block forcing or warm-start it; (2) go
  back to the assignment's structure, one step at a time.
- **Choice:** 2. This replaces the "learn driving and asking together" entry below; its
  pass/fail is withdrawn untested. Steps: (a) a yes only reveals intent, and the exit check is
  rerun once on seeds 420,000+ to see what survives; (b) the driver becomes world model plus
  planner, RL learns requests only; (c) ask the professor how much of HighwayEnv the simulator
  must use. For (a) nothing else changes: same queue, detour and crash price. A willing driver
  still opens its gap only when it sees my signal beside it. The cheating rule asks the one car
  it will use, once; re-asking is dropped because there is no promise to renew.
- **Why:** the collapse is what learning to drive by trial and error does when a mistake costs
  100; a planner with a model does not have to crash to learn that. And the promise is the rule
  the assignment excludes, so the exit lane has to be judged without it.
- **Cost:** the pass of the exit lane with the detour leaned on the promise, so it may not
  survive. Timing probably stops mattering, since an intention does not go stale. The
  assignment's own bar is lower than mine (beat random requests at the same budget over a
  range of costs) and it allows adjusting the scenario until information creates a gap; I keep
  my stricter check as a filter but should not treat a miss on it as failing the assignment.
- **Prediction for (a):** information is still worth a lot and who still matters, both by less;
  "when matters" fails.
- **Hindsight on (a) (Nov 22, one run, seeds 420,000+, `docs/RESULTS_exit_intent.md`):** as
  predicted, 3 of 4. Information +1.57 ± 0.14; asking everyone recovers 72%; the cheating rule
  beats the best simple rule by +0.41, +0.61 and +0.71 (± 0.10 to 0.13). "When matters" fails
  (−0.04): an intention does not go stale, so asking 2 s earlier loses nothing. The exit lane
  survives the assignment's rule that a reply only informs; what it loses is timing. That
  leaves "who to ask, and whether it is worth the cost" as the question this situation can
  answer. The honest hint-only rule still loses to the simple rules.

## 2026-11-22: Exit lane: a real detour for missing the exit, and a crash priced as a crash
- **Context:** the exit lane is the turn I make every day: north on Capitol Expressway, right
  onto Aborn Road, where the right-turn lane backs up. If I don't get in, I carry on to Nieman
  Boulevard and come back, which takes 2–3 minutes longer. In the prototype a missed exit cost a
  flat −1 that I had made up. Putting the real detour in exposed the reward scale: time costs
  0.05 per second and a crash 5, so a crash was priced like 100 s of delay and a 2–3 minute
  detour came out worse than crashing. A learner would rightly ram its way in.
- **Options:** (1) keep time and the real detour, and raise the crash price until the order is
  right; (2) keep the crash at 5 and shrink the detour to fit; (3) remove forcing.
- **Choice:** 1. Missing the split or running out of the 30 s costs the detour, drawn per
  episode from 120–180 s at the usual 0.05 per second (6 to 9). A crash costs 100. Nothing else
  changes: same queue, same rules, same frozen rule code. The check is rerun once on seeds
  410,000+, and both runs are kept and reported.
- **Why:** a crash is extremely bad in real life and the detour is the safe choice; the prices
  have to say so, or the detour means nothing. At 100, forcing a closed gap averages about −70,
  far below any detour. The detour is my own measured-by-feel number, not a tuned one.
- **Cost:** 100 is a judgment call; only the order (crash far above detour far above a few
  seconds) is principled. This changes the situation after I saw its first result, so the two
  runs are not comparable and the first one stays in the record. Bigger penalties mean noisier
  training. The learner's pass/fail (entry below) is unchanged but now applies to these numbers,
  with its costs taken from this rerun.
- **Prediction:** missing gets expensive, so information is worth much more than +0.75 and
  asking recovers more of it, because the best never-ask rule misses 17% of the time. Who
  matters should grow with it. Forcing drops out entirely.
- **Hindsight (Nov 22, after the one rerun):** **pass, 4 of 4** (`docs/RESULTS_exit_detour.md`,
  2,000 episodes per rule, seeds 410,000+, rule code unchanged since `d987f7c`). Information
  +1.70 ± 0.14. Asking everyone recovers 76%. The cheating rule beats the best simple rule by
  +0.49, +0.76 and +0.86 (± 0.08 to 0.12), in every speed band, with no position above 22% of
  its questions. When matters: +0.08 ± 0.03. The prediction held. What to keep in mind: this is
  the second run on a situation I changed after seeing the first (which failed by two points,
  and stays in `docs/RESULTS_exit.md`); the pass comes from missing the exit now costing 6 to 9
  where it cost 1, which is my real detour but also exactly the kind of change that helps. And
  the honest hint-only rule still does not beat the simple rules, so the room is still shown
  only for a rule that knows the answers in advance. Training is the test of that.

## 2026-11-22: The learner on the exit lane, and its pass/fail (written before any training)
- **Context:** the exit lane goes forward as "3 of 4". The check only showed room for a rule
  that knows answers in advance. The real question is whether a trained policy beats the best
  simple rule.
- **Options:** (1) learn only who to ask, with the hand-written driver driving; (2) learn
  driving and asking together; (3) bring the world model in as the policy's input.
- **Choice:** 2. One PPO policy picks both the drive action (stop, creep, go, move over) and the
  question (none, or one of nine cars) every step. Input: the 67-number observation plus the
  cost level as a one-hot code. No world model. Three training seeds, one fixed budget, costs
  0 and the three from the check (0.029, 0.058, 0.086). Settings may be adjusted on training
  and dev seeds only; test seeds 500,000+ are run once, 2,000 episodes per cost.
- **Pass/fail, fixed now.** At a cost, the learner passes if the 95% interval of the paired
  difference (mean of the three seeds minus the baseline, same test episodes) is above 0
  against both:
  - *the best hand-written rule at that cost*, asking or not; and
  - *the same learner trained with asking switched off*, so a win has to come from asking and
    not just from driving better than my rules.

  It passes overall at 2 of the 3 nonzero costs. Reported, not pass/fail: cost 0, how many
  questions it asks, who it asks, when, and how often it forces a gap.
- **Why:** learning to drive too is the fuller test, and it removes my hand-written driver as
  the bottleneck, which is what sank the blind turn. The second baseline is needed because of
  that same choice: a learned driver could beat my rules without ever asking.
- **Cost:** a bigger learning problem. Moving over into a closed gap is a crash 70% of the time,
  so early training will crash a lot, and PPO collapsed or over-asked on the blind turn. Two
  policies to train per seed, not one. Without the world model this departs from the original
  pitch. If it fails, I go back to searching for a situation.
- **Prediction:** the driving part is learnable. Whether it asks well is a coin flip: beating
  "roomiest first, timed" needs it to time questions against the 5 s promise, which my own
  honest rule did not manage.
- **Hindsight:**

## 2026-11-22: Take the exit lane forward, with caution
- **Context:** the backed-up exit lane failed its check by the written rule: 3 of 4, with
  "asking everyone recovers the gap" at 65% against two thirds. Four earlier situations failed
  by much more.
- **Options:** (1) hold the bar, drop it and keep searching; (2) take it forward as it is and
  test the real question, whether a trained policy beats the best simple rule; (3) adjust the
  situation or the bar until it passes.
- **Choice:** 2, and stay ready to look for another situation if training shows nothing.
- **Why:** it is the only one where who to ask clearly matters (+0.23 to +0.39), the miss is
  two points and inside the resampling interval (62–68%), and only training can answer what I
  care about. Option 3 is the tuning I want to avoid.
- **Cost:** I am going past my own bar, and it must be reported that way: "3 of 4, condition 2
  missed by two points", never as a pass. The room was shown only for a rule that knows the
  answers in advance; my honest hint rule found none. Much of the behavior is invented. The
  learner needs its own pass/fail written before any training.
- **Hindsight:**

## 2026-11-22: Exit queue: details pinned before the real run, and what changed on the dev seeds
- **Context:** building the exit queue showed gaps the entry below left open. I also ran the
  dev seeds (0–399) four times while fixing my own rules, and the reading on them went from
  fail to pass. That history belongs on the record before the real run.
- **Options:** run the real check and mention none of it; or freeze the code, write everything
  down, then run.
- **Choice:** freeze and write it down. Pinned details:
  - *The queue is a line of cars.* They follow each other with the formula HighwayEnv uses, but
    steering is not simulated: moving over takes a fixed 3 s (4 m sideways at walking pace).
    Steering into a crawling queue with only three speeds made the outcome depend on my
    steering code.
  - *A promise:* the car starts making room at once, and the 5 s count from when the gap is
    wide enough. Making room is physical: the car stops and the one ahead pulls away, so in the
    slowest queue it takes up to 9 s.
  - *Testing:* the signal counts while I am beside a gap at 2.5 m/s or less. A rule gives up on
    a driver after watching it for 2.2 s.
  - *Forcing:* steering into a gap that is not open is a crash unless that driver is willing.
  - *Questions:* nine slots, the car behind the gap beside me and the next eight ahead, within
    70 m. An unconnected car never answers and the header is still paid.
  - *"Traffic levels"* in conditions 1 and 3 become three bands of queue speed.
  - *Rules:* one more never-ask rule, "test the roomiest gap first", which uses the hint. Every
    asking rule drives like the best never-ask rule, skips cars that said no and goes to one
    that said yes. The cheating rule knows what each connected car would answer and asks only
    the one it will use; it knows nothing about cars that cannot answer.
- **What I changed between dev runs,** each for a reason, none touching a number below:
  1. The asking rules drove like the weaker tester; they now drive like the better one.
  2. The cheating rule asked so late that a copy asking earlier beat it; it now aims for the
     middle of the 5 s.
  3. The cheating rule used the intentions of drivers who cannot answer, which no question
     could tell it. Cutting that took "who matters" from about +0.4 to about +0.25.
  4. Askers now ask a car again if its promise ran out, and stop asking once one said yes.
  5. Every simple asking rule got a "timed" twin, as in the corner check, and condition 2 uses
     the better "everyone" rule, as there.

  Condition 2 on the dev seeds read 60%, 60%, 65%, then 68% against a bar of 67%. Changes 4
  and 5 are what carried it over.
- **Why:** a rule that wastes its own answers, or a cheating rule that knows too much, makes
  the check measure my code and not the situation. The turn check failed partly for that.
- **Cost:** this is the weak point of whatever the real run says. Condition 2 crossed its bar
  through rule changes made while I could see dev numbers. Each is defensible alone; together
  they are the pattern I set out to avoid. The real run uses seeds nothing has touched and the
  code is frozen, but a pass by a hair on condition 2 means "at the bar", not "clear".
- **Hindsight (Nov 22, after the run):** on new seeds condition 2 came out at 65%, not the 68%
  the dev seeds showed after my changes. Part of that dev reading was me fitting 400 episodes.
  Writing the history down first is what makes the 65% believable, and it is why the result
  below is recorded as a fail and not argued into a pass.

## 2026-11-22: Third situation: getting into a backed-up exit lane (numbers fixed before building)
- **Context:** the corner, passing a truck and the blind turn all ended the same way. Asking
  pays when one well-placed bystander is reliably there, and then who to ask is trivial. When
  that bystander is missing, asking is worth little. They were all about one hidden lane. This
  one is a different kind: each car answers about its own gap, so who to ask is a choice among
  alternatives.
- **Options:** (1) the lane I need flows at speed: nearly any gap works without help, so
  nothing depends on asking; (2) it is backed up and crawling: no gap fits unless a driver
  opens one. A second choice: (a) an answer only reveals whether a driver would let me in;
  (b) a yes is a promise and the driver starts making room.
- **Choice:** 2 and b, written before any code. The situation:
  - Two lanes. Mine is clear. The exit lane beside me is a crawling queue. I must be in it
    before the lanes split, 120–240 m ahead; past that I have missed the exit.
  - 30% of queue drivers would let me in. Three ways to find one: *test* (pull alongside a gap
    with the signal on: such a driver notices after 1.5 s and opens it, anyone else never
    does; costs time), *force* (steer into a gap that is not open; risks a crash), or *ask*
    (a connected car within 70 m answers yes or no after the reply delay; costs bits).
  - A yes is a promise: that car opens a gap at once and holds it for 5 s. Miss the window and
    the promise is gone.
  - A hint, as in the blind turn: drivers who would let me in tend to leave more room. Their
    time gap to the car ahead is drawn from 1.3–2.3 s, everyone else's from 1.0–2.0 s, so a
    bigger gap makes a yes more likely without settling it (right about 3 times in 4).
- **Fixed numbers.** *Already in the project:* 30% willing, half of cars connected, reply delay
  0.6–1.4 s, 100 header + 64 payload bits, 70 m range, rewards, 30 s limit, my speeds 0 / 2 /
  8 m/s, 5 m cars, 2 m standstill gap. *Physical:* I need a 7 m gap (my length plus 1 m each
  end); 1.5 s to react to a turn signal. *Assumed, no good source:* the queue crawls at
  0.5–2 m/s; the time-gap ranges above; a promise holds 5 s; my lane has no other traffic, so
  testing costs time only. I found no measured share of drivers who yield in a queue, so 30%
  stays an assumption too.
- **The check:** the four conditions of the Nov 22 check entry, 2,000 episodes per rule on
  seeds 400,000+, once. Adaptations: the never-ask rules are "test each gap in turn", "force
  the first gap" and "wait at the split"; the simple asking rules ask the car beside me, the
  next one ahead in turn, the biggest gap first, or everyone in range; the top row knows every
  driver's answer, and connected willing drivers open for it at the best moment for free.
  "No one neighbor" becomes: no one position in the queue gets over 70% of the cheating
  rule's questions. Reported, not pass/fail: a who-aware rule that sees only the hint.
- **Why:** it has what the others lacked. Many possible answerers (15 to 25 cars), so someone
  who would say yes is almost always in reach. The cars that answer are there whether or not
  the answer is yes. No safe way to find out without spending time. A deadline. And a real
  standard for it: SAE J3186 defines a request and response between two cars for a lane change.
- **Cost:** more invented behavior than any earlier situation: the promise, the hint and the
  crawl speed are mine. Nobody can crash except by forcing, so most of the stakes are seconds
  and a missed exit, not safety. Asking changes what the other driver does, so "free full
  information" had to be redefined as above. It is a new road and new behaviors: 2–3 days.
- **Prediction, by arithmetic before building:** a failed test costs about 3 s and it takes
  2.3 of them on average to find a willing driver, so information is worth about +0.4 to +0.5
  (pass). Asking everyone recovers most of it (pass). The cheating rule saves about two
  wasted questions, +0.1 to +0.2 (pass). When matters only because of the 5 s promise (pass
  if it binds). The honest hint-only rule gains about half of what the cheating rule does. My
  last arithmetic prediction of this kind (the turn screen) was badly off, so this is weak.
- **Hindsight (Nov 22, after the one run):** **fail by the written rule, 3 of 4**
  (`docs/RESULTS_exit.md`). The closest of the five situations by a wide margin.
  - *Passed:* information is worth +0.75 ± 0.04, the same in every speed band. Who matters:
    the cheating rule beats the best simple rule by +0.23, +0.35 and +0.39 (± 0.02 to 0.04),
    with its questions spread over positions (largest share 24%). When matters: +0.03 ± 0.01.
  - *Failed:* asking everyone for free recovers 65% against two thirds. Resampling the episodes
    puts it between 62% and 68%, so it sits at the bar, on the low side.
  - *The arithmetic* called three of four and overstated condition 2.
  - *Not predicted:* a simple rule that asks fewer cars (roomiest first, timed) recovers more
    for free (68%) than asking everyone, because promises asked for too early run out. And my
    own hint-only who-aware rule does not beat the simple rules at all (−0.15 to −0.03). So
    the +0.23 to +0.39 is room a learner would have to find for itself; I have not shown it
    can be reached without knowing the answers in advance.
  - *Still true:* the promise, the hint and the crawl speed are my inventions, and almost all
    the stakes are seconds and a missed exit.

## 2026-11-22: Real check for the blind turn with the truck connected half the time
- **Context:** screening on 400 dev seeds with throwaway code showed the blind turn is better
  than I had concluded once the truck stops being special. Full information is worth +0.62 per
  episode. A rule that knows who would answer beats the best simple rule by about +0.1 without
  seeing the truth and +0.2 with it, but the intervals (±0.19) can't settle that. Asking
  everyone recovers 53–58% of the gap. I decided to try three things in order: screen a richer
  turn, run the real check on this turn as it is, then build the exit scenario.
- **Options:** (1) keep screening only; (2) run the written check unchanged; (3) loosen the
  two-thirds bar first, since the screen says this turn misses it.
- **Choice:** 2. Same four conditions and bars as the Nov 22 check entry, 2,000 new episodes
  per rule on seeds 300,000+, run once. Fixed before any of its code:
  - *Situation:* the blind turn exactly as it is, except the truck is connected with the same
    50% chance as every other car. An unconnected truck never answers; the question still
    costs its header.
  - *Driver:* the existing informed driver, unchanged.
  - *Simple rules:* never ask (bold, cautious); one rule per neighbor (truck, lane broadcast,
    the car it knows, west, east) that asks while the driver is still waiting and the last
    answer is older than 2 s; the same for everyone at once; random asking at the cheating
    rule's rate. The truck rule gives up after two unanswered questions.
  - *Cheating rule:* copies the episode and asks one neighbor only if that answer would make
    the driver go and going would be right.
  - *"2 s earlier" (condition 4):* this turn has no brake point, so it means replaying the
    episode with each of the cheating rule's questions sent 10 steps sooner.
  - *Reported, not pass/fail:* a who-aware rule that cannot see the truth; the same run with
    the truck always connected (500 episodes, seeds 310,000+).
- **Why:** 400 episodes can't tell +0.1 from 0; 2,000 can (about ±0.085). Option 3 would be
  moving a bar after seeing which side of it the candidate falls on.
- **Cost:** not blind: I have seen the dev-seed estimates. The cheating rule sees the truth,
  so it is an upper estimate; the honest version is reported next to it.
- **Prediction:** passes condition 1, fails condition 2 (so fails overall), condition 3 lands
  near the bar, condition 4 I can't call.
- **Hindsight (Nov 22, after the one run):** **fail**, 2 of 4 (`docs/RESULTS_turn.md`).
  - *Passed:* information is worth +0.51 ± 0.09, and when matters: +0.13 ± 0.04 over the same
    questions sent 2 s earlier.
  - *Failed:* asking everyone recovers 11% of the gap, and the cheating rule beats the best
    simple rule by only +0.05 to +0.08 (± 0.08).
  - *What the screen got wrong:* it said 53–58% recovered. On the 400 dev seeds the two
    never-ask drivers tied (−0.64, −0.65). On 2,000 new episodes the bold one is far better
    (−0.40 vs. −0.66), as it already was in the Nov 19 sweep (−0.49 vs. −0.68). 400 episodes
    are too few here (±0.2); later screens use 2,000 seeds from a range nothing else uses.
  - *What it means:* asking does help the cautious driver (+0.32 ± 0.09), and a who-aware rule
    clearly beats truck-only (+0.21 to +0.26 ± 0.08 at costs 0.01–0.03). But every asking rule
    drives with the cautious driver, and a driver that never asks and just goes when it sees
    nothing is nearly as good as the best of them (−0.40 vs. −0.31). Caution costs 5 s a turn
    and does not even crash less (14.0% vs. 15.5%).
  - *Lesson:* the bottleneck is the driver the answers feed, more than who is asked. Answers
    that say "don't go" exist (a hidden car can announce itself). Answers that say "go" mostly
    don't. The cautious driver waits for "go". With the truck always connected (500 episodes)
    the picture is the same: 13% recovered.

## 2026-11-22: Passing a truck dropped on a paper estimate; the search continues
- **Context:** the city corner failed its check, and the stop rule said passing a slow truck
  gets the same check next. That build is 2–3 days, and the corner had failed mostly because
  nobody could confirm a clear road. So I estimated that one thing for passing before building.
- **Options:** (1) build it and run the real check; (2) build it with generous numbers;
  (3) drop it on the estimate; (4) stop and write up a negative result.
- **Choice:** 3, and keep searching. A negative result is not acceptable to me, and the
  deadline does not decide this.
- **Why:** `scripts/estimate_passing.py` draws traffic as random positions on a straight road
  (20,000 draws per row). A pass needs about 360 m of clear road behind a 30 mph truck and
  about 810 m behind a 45 mph one. A car senses about 250 m and reaches others about 300 m
  away. When the road really is clear, a set of connected cars can confirm it in 8–31% of
  cases at 30 mph, 5–20% at 35 mph and never at 40–45 mph; the check wants two thirds. With
  generous numbers (70% connected, 300 m sensors, 600 m radio, passing at 65 mph) it is
  14–81%. If the car may abort mid-pass, the needed distance drops to 275–305 m and the truck's
  own view covers it, which is "ask the truck" again. Option 2 would be picking numbers until
  it passes.
- **Cost:** this departs from the stop rule: passing never got the real check. The estimate is
  a snapshot, not a simulator, and two inputs are unconfirmed (1 s gaps before and after the
  truck, from memory of the passing-distance study; 300 m radio is a nominal figure that field
  tests often beat).
- **What three situations taught (my screen for the next ones):** asking only pays when
  (a) the car has no safe way to find out for itself, (b) someone who can say "go" is still
  there when the road is clear, and (c) the useful neighbor is not the same one every time.
  The blind turn had (a) and (b) but not (c). The corner had none. Passing has (a) only.
- **Hindsight:**

## 2026-11-22: Corner prototype: details pinned down before the first run
- **Context:** the two entries below left gaps that only showed up while writing the code. They
  are fixed here, after a 12-episode smoke test that only checked the code runs and before the
  dev seeds or the check, so they can't bend to a result.
- **Options:** leave them as code-only choices; write them down first.
- **Choice:** write them down.
  - *Traffic:* the opposite approach carries the same kind of traffic as the side streets (same
    rate, about 9 m/s, half connected). The blind turn's faster oncoming stream doesn't fit a
    street with a yield sign.
  - *Answers:* any car that is asked reports both side streets: how far it can see the lane is
    empty, and the nearest car if it sees one. One reply is 64 bits, no noise. Nobody in that
    street: the header is paid and no reply comes.
  - *Driving:* every driver goes only if nothing can reach its path before it is clear, plus
    1 s. A car that could be just beyond what is known is assumed to come at 12 m/s (cross
    speed + 3 sd); answers are aged at that speed, with no fixed freshness cutoff. To look, the
    driver stops with its nose at the edge of the cross road.
  - *Simple rules:* each one runs in two versions: "when stale" (older than 2 s, as on the
    blind turn) and "timed" (ask once, so the answer lands just before the last moment to
    brake, allowing for the longest reply delay). The timed versions are added on purpose:
    they are stronger, so the cheating rule can't win on timing alone. Random asking is
    matched to the cheating rule's request rate.
  - *Cheating rule:* copies the episode, tries each set of neighbors, and asks the smallest set
    whose answers let the driver keep rolling; nobody if none would. Ties are broken at random.
    "2 s earlier" is the same procedure with every question sent 10 steps sooner.
  - *Reading the check:* condition 1 is the mean gap. Condition 2 uses the better "everyone"
    rule. The cost formula uses whichever simple asking rule breaks even last. Inside a traffic
    level, condition 3 means interval above 0 at 2 of 3 costs. The 30% and 70% connected runs
    are 500 episodes each on seeds 210,000+ and 220,000+.
- **Two bugs fixed on dev seeds 0–399, before the check run:** (1) cars on the opposite approach
  drove into cross traffic and left wrecks that blocked the road, which caused most of the
  8–14% timeouts in the first dev run. They now wait at the edge for a gap, the way the ego's
  own cautious driver does (0 wrecks in 100 dev episodes after). (2) At the start of an episode
  no car had already crossed, so cars driving away, which can see back down both streets, were
  missing just when the ego needs to ask. Cars are now also placed on the way out. Both changes
  make asking more useful, not less. Neither touches a number in the entries below.
- **Why:** each is the plainest reading of the entries below, or makes the bar harder to clear.
- **Cost:** more hand-written choices than those entries admitted. The driver's caution numbers
  (1 s, 12 m/s) are mine and untested.
- **Expectation, by arithmetic before any run:** with buildings 2.5–5 m behind the curb, the car
  can stop at the edge and see both streets without being in a lane. So looking costs only the
  stop, about 3 s or 0.15 per episode, and only when the road was clear anyway. That puts the
  information gap well under 0.30: B likely fails condition 1 too, not only condition 3.
- **Hindsight (Nov 22, after the run):** right verdict on condition 1, wrong size: the gap was
  0.23, not 0.15. The stop is the small part; in heavy traffic the bigger loss is missing the
  first gap and waiting for the next (gap 0.37 heavy, 0.09 light). The wreck fix mattered: the
  full-information driver's timeouts fell from 8% to 4% on the dev seeds, with 0 wrecks in the
  30,000 check episodes of the careful rules.

## 2026-11-22: New situation, first try: a city corner as a rough prototype
- **Context:** the blind turn failed its check (Nov 20): one neighbor, the truck, was always the
  best source, and the driver wasted good answers. Tweaks weren't enough, so I looked for a new
  situation. I want it recognizable from real driving, stable when settings change, and giving
  learning a real job. My core complaint so far: nothing gave a learned policy a reason to beat
  a simple rule.
- **Options:** (A) passing a slow truck on a two-lane road: a pass needs roughly 500 m of clear
  road, more than one vehicle's sensors cover, so no single neighbor can clear it; new road,
  2–3 days. (B) a city corner where buildings hide both side streets: same road as now, about
  half a day. (C) stopped traffic ahead on a three-lane highway: the stakes are mostly minutes,
  and real cars broadcast that warning unasked. A highway merge was dropped: it needed a barrier
  to hide things, and a turn signal already does the asking.
- **Choice:** B first, as a rough runnable prototype judged by the check in the next entry.
  Hand-written rules only, no training, new files; the blind turn stays as it is. If B fails,
  it is dropped without retuning and A gets the same check. What B is:
  - The same four-way intersection, with buildings on all four corners hiding both side streets.
  - The car comes from the south at 8 m/s with a yield sign and goes straight across. If it
    knows both side streets are clear it keeps rolling; otherwise it has to slow down and look.
  - No truck. Helpers are whoever is around and connected: a car in the west street, a car in
    the east street, a car waiting opposite (it sees both streets once it is near its own line).
    Each answers with what it can see from where it is.
  - Three prices, as before: slow down and look (time), roll through blind (risk), ask (bits
    and a reply delay).
- **Fixed before building:** every number the blind turn already uses stays: side-street traffic
  at 0.04 / 0.08 / 0.12 cars per second per direction and about 9 m/s, half of all cars
  connected, 30% of cross drivers inattentive, reply delay 0.6–1.4 s, 100 header + 64 payload
  bits, 70 m witness range, rewards, 30 s limit. Two new numbers: buildings start 2.5–5 m back
  from the curb, drawn per episode (downtown sidewalks are about 8–12 ft plus a frontage strip;
  that figure is secondhand, to confirm on NACTO's sidewalk page before building), and the car
  starts 40 m before the line.
- **Why:** B is the cheapest to try and keeps the road my professor approved. A rule wins by
  default unless three things hold: the cast changes every episode, one answer is not enough to
  act, and there is a deadline. B has the second (both streets), the third (the last moment to
  brake) and part of the first (no always-connected truck).
- **Cost:** B is close to the blind-turn tweaks I had already passed on. US sign rules list a
  restricted view as a reason for a stop sign, so a yield sign at a blind corner is the less
  common version. I chose it because at a stop sign the car can sit and re-ask forever, which
  is how "ask again when stale" won before. Going straight replaces the left turn (in this road
  model a left turn only conflicts with one side street).
- **Prediction, written before building:** B passes "information is worth a lot" and "when
  matters" and fails "who matters". Both side streets are needed together, so "ask both" is the
  obvious rule and choosing who is worth about one message per episode.
- **Hindsight (Nov 22, after the one run):** **fail**, 3 of 4 conditions
  (`docs/RESULTS_corner.md`). B is dropped without retuning; A gets the same check.
  - *Looking is cheap.* From the edge the car sees both streets without being in a lane, so
    full information is worth 0.23 per episode, under the 0.30 bar.
  - *There is rarely anyone to ask.* A timed question got a reply 26% of the time. A clear road
    is an empty road: on the dev seeds the road was truly clear in 182 of 400 episodes, a car
    was in range to ask in 76 of those, and its answer was enough in 45. Most cars that can see
    a side street are the ones coming down it (254, against 58 driving away). So asking let the
    car roll through in 13% of episodes; full information did in 50%. Asking everyone for free
    recovered 26% of the gap, not two thirds.
  - *Who barely matters:* +0.01 to +0.03 over the best simple rule. *When does:* +0.03 ± 0.01
    over asking 2 s earlier.
  - *Predictions:* right on "who" and "when", wrong on "information is worth a lot", and
    nothing I wrote saw the "rarely anyone to ask" failure coming.
  - *Lesson for the next situation:* the neighbor who knows must not be the hazard itself, and
    must still be around when the road is clear.

## 2026-11-22: The check that decides whether a new situation is good (written before building)
- **Context:** my worry with any new situation is that it is "invented": tuned until the model
  wins. On the blind turn the pass/fail rule was written only after the first sweep. This time
  it comes before any code, and it uses hand-written rules only, so it measures the situation
  and not the learner.
- **Options:** (1) build, train PPO, see if it wins; (2) build rough versions of several
  situations and keep the one with the best numbers; (3) one fixed check per candidate, run
  once, pass or fail.
- **Choice:** 3. 2,000 new episodes per rule on seeds 200,000+ (never used before), run once.
  Every asking rule uses the same driver (the cautious driver plus trust in fresh answers).
  Rules compared: never ask (bold and cautious), ask one fixed neighbor when its answer is
  stale (one rule per neighbor), ask both side streets when stale, ask everyone when stale,
  random asking at a matched rate, free full information, and a cheating rule that reads from
  the simulator which one question, if any, would settle go or wait, and sends it so the answer
  lands just before the last moment to brake. Differences are paired on the same episodes, with
  a 95% interval.
- **Pass needs all four:**
  1. *Information is worth a lot.* Free full information beats the best never-ask rule by at
     least 0.30 per episode.
  2. *The driver uses answers.* Asking everyone for free recovers at least two thirds of that gap.
  3. *Who matters.* The cheating rule beats the best simple rule, with the whole interval above
     +0.05, at 2 of 3 costs. The costs come from a formula, not from me: 25%, 50% and 75% of
     the cost at which the best simple asking rule stops beating never asking. And no one
     neighbor gets more than 70% of the cheating rule's questions.
  4. *When matters.* At the middle cost the cheating rule beats the same rule asking 2 s
     earlier, interval above 0.

  Conditions 1 and 3 must also hold (interval above 0) inside each traffic level, not only on
  average. Reported but not pass/fail: 30% and 70% of cars connected, short vs. long reply delay.
- **Why:** each bar is tied to what the blind turn showed. Its information gap was 0.60 and it
  still failed, so 0.30 is a floor, not a target. Its driver recovered about half of the gap;
  two thirds would have rejected it. One neighbor alone was its best rule; the 70% cap is aimed
  at that. Costs by formula from the baselines keep me from moving the grid.
- **Cost:** the margins (0.30, two thirds, 0.05, 70%, 2 s) are judgment calls, fixed here so
  they can't drift. The cheating rule is a hand-written upper estimate, not the true best.
  Passing says learning has room, not that PPO will find it: PPO asked 4–5x too often on the
  blind turn, and a new road doesn't fix that. While building I can fix bugs on dev seeds 0–399
  but can't change a number in these two entries; if I do, it gets its own entry and the extra
  run is reported.
- **Hindsight (Nov 22, first use, on the city corner):** held up. It rejected B in one run, in
  about half a day, for reasons that make sense, and no number in it was touched. One flaw in
  the wording: condition 2 is called "the driver uses answers", but it also fails when there
  are no answers to use, which is what happened. It stays as written for A; if I split it into
  "answers exist" and "the driver uses them", that is a new entry before A is built.

## 2026-11-19: Second cost grid where asking can pay off (written before training or running it)
- **Context:** in the first sweep PPO tied random asking at every cost. The baselines alone show
  why the grid can't tell them apart: truck-only gains 0.36 per episode over never asking with
  692 bits, so it pays for itself only below a cost of ~0.05. At 0.1–1.0 "never ask" is
  trivially right; at 0 "ask everything" is. Only 0.05 sat near the interesting range.
- **Options:** (A) a second grid inside the range where some asking pays, chosen from the
  baselines' break-even; (B) redesign the scenario; (C) report the first sweep as is.
- **Choice:** A, run once. Grid: 0, 0.005, 0.01, 0.02, 0.03, 0.05. PPO retrained on it with the
  same settings as before (3 seeds, 200 iterations, no tuning). Evaluated on the same test seeds
  (100,000+, 1,000 episodes per cost). Both sweeps are reported.
- **Pass/fail, fixed now:** PPO passes at a cost if the 95% interval of the per-seed paired
  difference (mean of the 3 PPO seeds minus baseline, same test episode) is above 0 against
  both truck-only and random asking at PPO's rate. PPO passes overall if it passes at 2 of
  0.01, 0.02, 0.03. Reported but not part of pass/fail: vs. the one-step rule, vs. never asking,
  timing before commit.
- **Why:** the range comes from the hand-written baselines, not from PPO. Fixing the rule and
  running once keeps it from becoming "move the grid until PPO wins".
- **Cost:** not fully blind: I'd already seen PPO lose at 0.05. The paper has to say the grid
  was added after the first sweep. The world-model planner is left out of this sweep (it
  failed its gate and is slow).
- **Hindsight (Nov 20, after the one run):** **fail**, 0 of 3 costs. PPO minus truck-only:
  −0.09 ± 0.11 at 0.01, −0.32 ± 0.11 at 0.02, −0.38 ± 0.11 at 0.03. One thing did change: PPO
  now beats random asking at its own rate at every cost (+0.14, +0.15, +0.18, all intervals
  above 0), so it learned something about *who* to ask, which the first sweep couldn't show.
  It loses because it asks too often (18–24 requests vs. truck-only's 4.3), and its requests
  are no closer to the commit than evenly spread ones (29% vs. 29% within 2 s). The one-step
  rule does time its asks (54–58% vs. 10–19%) but asks too rarely to gain. The best non-oracle
  policy across 0.005–0.03 is "ask the truck when its reply is stale", a one-line rule. That
  points at the scenario: one neighbor (the truck) is the obvious best source, so "which
  neighbor" has little to learn.

## 2026-11-19: How the final evaluation is run
- **Context:** the plan was 6 cost levels × 5 seeds × 1,000 new episodes for every policy. Some
  policies are slow (the world-model filter runs every step), and the sweep had to fit in an hour.
- **Options:** run everything at every cost; split policies by whether their actions depend on
  the cost.
- **Choice:** policies that ignore the cost (never ask, the rules, ask everyone, truck only, the
  oracle) run once at cost 0 on test seeds 100,000+, and their return at each cost is recomputed
  exactly as driving return − cost × bits / 100. Cost-aware ones (one-step rule, PPO, the planner)
  run at every cost on the same seeds. PPO has 3 training seeds, not 5. The random baseline asks
  with a fixed chance per step set to PPO's measured request rate at that cost, so its request
  count matches PPO's roughly, not exactly bit for bit. PPO is evaluated by sampling, as trained.
- **Why:** same seeds everywhere make rows comparable; recomputing is exact for policies whose
  actions don't change with the cost, and it cut the sweep about in half.
- **Cost:** 3 seeds give a weak seed spread. Matched rate, not matched bits: random's bits are
  within ~10% of PPO's at costs 0–0.2.
- **Two bugs caught after the sweep:** (1) each episode's saved `cost` was the total request cost
  paid, not the cost level (the env's log overwrote the field), so the first report mixed rows
  up. Renamed the log field to `paid`; the report now reads the level from the file name. Data
  shards from `collect.py` have the same wrong `cost` field; the level is still in every
  observation vector. (2) "Commit" was the first step past the stop line, which creeping also
  triggers (one episode "committed" at 1.8 s and arrived at 27 s). Redefined as the start of the
  last unbroken run of "go" and re-ran the askers at costs 0 and 0.05 for the timing table.
- **Hindsight:**

## 2026-11-19: PPO request policy: gate it like the rule, one-hot cost, more exploration
- **Context:** the first PPO run (3 seeds, ~850k steps each, mixed costs) collapsed to never
  asking by iteration ~50 in every seed (ask rate ~0%, return -0.6 = never ask). The one-step
  rule shows asking is worth +0.19 per episode at cost 0, so there was something to learn.
- **Options:** report the collapse; train one policy per cost level (not cost-conditioned);
  make the learning problem easier without changing what it's asked to do.
- **Choice:** three changes together. (1) The policy only decides while the driver is waiting
  (not committed, lane not known clear); other steps are forced to "no request" but still feed
  the value targets. The one-step rule has the same gate, so the comparison stays fair.
  (2) The cost level is given as a one-hot code, not just one number among 166 inputs. (3) The
  entropy bonus goes from 0.01 to 0.03 to keep it exploring.
- **Why:** with costs mixed (mean 0.31), early random asking costs ~4 points per episode, so
  "never ask" is the fastest lesson. Once the ask rate is ~0 it stops exploring and never finds
  the cheap-cost cases. I first guessed most steps were moments where asking can't matter, but
  the gate showed the policy still decides on 66% of steps. That guess was mostly wrong, which
  is why (2) and (3) were added.
- **Cost:** three changes at once, so I can't say which one mattered. The gate is a hand-written
  prior on *when* asking can matter, so "PPO learns when to ask" is only within the waiting phase.
- **Hindsight:** the collapse is fixed, but the result is mixed (1,000 test episodes per cost).
  At cost 0 PPO is the best non-oracle policy (−0.16 vs −0.40 for the one-step rule, −0.68 never
  ask), but random asking at the same rate gets −0.22, within the error bars. So most of the
  gain is from asking often, not from picking who. At cost 0.05 PPO still asks ~13 times per
  episode and ends at −1.32, worse than never asking (−0.68); the one-step rule correctly stops.
  From cost 0.1 up PPO and never-ask tie. One policy over all costs didn't learn to stop asking
  at a small nonzero price. Next try would be one policy per cost, or more training at 0.05.
  Timing: PPO's requests are no closer to the commit than evenly spread ones (28% within 2 s
  vs. 28%); the one-step rule's are (71% vs. 34%).

## 2026-11-19: Planner gate failed: hand-written driver drives, world model decides asking
- **Context:** the Nov 19 plan kept the world-model planner as the driver, with a gate: drop to
  the hand-written driver if the planner drives worse.
- **Options:** keep tuning the planner; drop to the hand-written driver (fallback A).
- **Choice:** fallback A. A new `InformedDriver` = the cautious baseline plus trust in fresh
  replies (truck or witness says no car, or the lane says the car yields). The world model's
  filter still runs every step: its belief and values power the one-step rule, and its state is
  PPO's input. The planner stays in the evaluation as a "learned driver" row.
- **Why:** three tries, all worse than the simple baselines (crash 13–19%) on 400 dev seeds:
  3 s horizon 26% crashes, 8 s horizon 27%, 8 s + ensemble pessimism 20–22%. The control run
  showed why: at the go decision the model predicted 7% crash risk, but 25% crashed, and the
  prediction barely differed between crashing and safe episodes (7.6% vs 6.9%). The planner picks
  the moments where the model is most wrong. Control for the new driver: with no requests it
  reproduces the cautious baseline exactly (400/400 seeds, same numbers).
- **Cost:** the "world model drives" story is gone; the world model now only informs asking. The
  one-step rule's "plan" is the driver's go/wait decision. Its gain estimate uses the model's
  values, which are fairly flat (going vs. waiting differ by ~0.01–0.05), so it only asks when
  requests are nearly free.
- **Hindsight:**

## 2026-11-19: Failed attempt: a 3-second planning horizon
- **Context:** first world model imagined 15 steps (3 s) ahead; the planner added a learned value
  at the end of the horizon to cover the rest.
- **Options:** keep 3 s and fix the value; make the planner more cautious (pessimism / bigger
  crash weight); imagine far enough to see the whole turn.
- **Choice:** imagine and plan 40 steps (8 s). Retrained the world model with 40-step rollouts.
- **Why:** with 3 s the planner crashed 26% of the time vs. 13–19% for the never-ask baselines
  (400 dev seeds). At the moment it chose to go, the model predicted 1.7% crash risk within the
  horizon, the same in episodes that crashed and episodes that didn't. Crashes came a median 6.1 s
  after that decision, past the horizon. The end-of-horizon value was learned from baselines that
  only enter when it's safe, so being mid-turn looked good. A cautious knob would hide that.
- **Cost:** training is ~1.6x slower per epoch; planning cost per step rises. Plans were thinned
  from 31 to 23 (switch times 1, 2, 3, 4, 6, 8, 10, 15, 20, 30, 40 steps) to compensate.
- **Hindsight:**

## 2026-11-19: World model design
- **Context:** the planner and the one-step rule need to imagine futures under different drive
  actions and to imagine "what if this neighbor answered X".
- **Options:** a full stochastic RSSM (Dreamer-style); a deterministic latent model trained on
  multi-step rollouts (closer to TD-MPC / MuZero); a model that predicts raw grids.
- **Choice:** deterministic latent. A GRU filter reads grid + vec + last action into h_t. A
  separate GRU cell imagines forward from h_t with actions only. Heads predict the event
  (none / crash / arrive / timeout), next ego speed and progress, driving value, and a belief
  head for the hidden car. Imagined states are pulled toward the real filter states. Ensemble of
  3 (different seeds), averaged.
- **Why:** the planner only needs event probabilities and value, not pixels. "What if they
  answered X" becomes simple: write the hypothetical answer into the message slot and rerun one
  filter step. Deterministic is the least code; ensemble averaging covers some uncertainty.
- **Cost:** no sampled futures. Risk from hidden cars comes only through averaged probabilities,
  and the ensemble spread isn't used for caution. Next-step speed/progress prediction lost to a
  "nothing changes" baseline (0.47 vs 0.20 m/s): the latent isn't precise about ego kinematics.
- **Hindsight:**

## 2026-11-19: How the world-model data is logged
- **Context:** the world model can only learn what's in its data. The baselines alone barely
  ask anyone but the truck and the lane, and they rarely do anything risky.
- **Options:** (1) baselines only; (2) fully random actions; (3) baselines with random actions
  mixed in.
- **Choice:** 3. Each episode drives with one random baseline. Each step, 15% of the time the
  request is swapped for a random target, and 5% of the time the drive action is swapped for a
  random one. Hidden ground truth (next oncoming car: there or not, distance, speed, yields, seen;
  truck ETA) is saved as a training target for the belief head only. Seeds start at 1,000,000,
  so they never overlap the evaluation seeds.
- **Why:** fully random driving almost never completes the turn, so the model would rarely see
  the moments that matter. A 40-episode test asked all five targets (62–137 times each).
  Replays matched 20/20, and a control with one changed action was caught 20/20.
- **Cost:** the data's mix of behaviors matches no single policy, so the model may be less
  accurate on a policy that acts very differently, like a trained PPO policy. The fix there is
  to collect again with that policy.
- **Hindsight:**

## 2026-11-19: Keep the world-model planner as the driver
- **Context:** 12 days to the Dec 1 deadline, and nothing learned exists yet. The plan had three
  learned or model-based pieces: a world model, a planner that searches over it, and a PPO request
  policy. The planner was the one that could be cut.
- **Options:** (A) cut the planner; PPO asks, hand-written logic drives. (B) keep the planner as
  the driver; PPO only decides requests. (C) use the world model only for the one-step rule; PPO
  trains on raw observations.
- **Choice:** B.
- **Why:** it stays closest to the approved pitch (a world model that's actually used to act),
  and the one-step rule "ask only if the answer would change the plan" needs a plan to compare
  against, which the planner supplies.
- **Cost:** about 2 extra days and a second thing that can fail. Running the planner inside PPO's
  training loop is slow. Fallback: if the planner drives worse than the hand-written logic by
  Nov 26, drop to A.
- **Hindsight:**
