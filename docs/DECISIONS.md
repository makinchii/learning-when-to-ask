# Decisions

Newest first.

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
