# Handoff: the blind turn (Dec 2, 2026)

## Goal
An wants to know whether the blind turn can replace the blocked lane as the main scenario. An finds
the blocked lane uninspired. To replace it, the blind turn needs three things:
1. **A scene worth learning in.** Done: it passes the check at a crash of −5.
2. **A request learner that passes its test.** The first try failed. The retry is next.
3. **A model-based driver, which the assignment asks for.** The blind turn's driver is hand-written
   (`LineDriver` in `lwta/policies.py`). Only the blocked lane has a world-model driver.

## Where it stands
Everything is committed on `main`. Nothing is pushed. The reasons and numbers for every step are in
the three newest entries of `docs/DECISIONS.md`.
- **Scene check** (`e3a8c13`, `f0b17db`): the answer fixes, with every car and the truck connected
  (`CONNECTED` in `lwta/turn.py`). The check ran once on seeds 700,000+. It PASSES at a crash of −5:
  asking everyone recovers 84% of the value, and the rule that knows whom to ask beats every simple
  rule by +0.12 / +0.26 / +0.31. It FAILS at −50, on intervals inside single traffic levels.
  Results are in `docs/RESULTS_turn_connected.md`.
- **First learner** (`988873f`, `21bcd4a`, `a367b3f`): the Nov 19 PPO, with the careful driver on
  the connected scene. Runs `conn_s0,s1,s2` are in `runs/ppo/`, trained for 21 min. The test ran
  once on seeds 720,000+ and FAILS 1 of 3 bars. It asks 20 to 24 questions an episode at every
  price, so it ties "ask everyone" rather than choosing whom to ask. Results are in
  `docs/RESULTS_turn_learner.md`.
- **Explainer page for An** (private): https://claude.ai/artifact/MGq2GDC9PrcoqsH18roTEf

## Next: retry the learner with the blocked lane's scoring (An approved; not started, code unchanged)
- **Reward.** Charge each question's price at the step it is paid: `cost_t` is the change in
  `env.log["paid"]` over the step. At the episode's last step, add the episode's score before prices
  minus the same driver's score with no questions on the same road. Undiscounted: `gamma=1.0` in
  `gae` (`lwta/ppo.py`).
- **The no-question score.** Get it with `run_episode(never_env, Asker("never", driver=LineDriver),
  seed)` (`lwta/turn_policies.py`). `never_env` is a second `TurnEnv` with exactly the learner's
  config, including `cost_levels` with the price left unset. The env draws the price from the
  world's random numbers in `reset`, so forcing a price would change the road.
  - Smoke test: with no questions, every episode's total reward must be exactly 0.
- **One change only.** Keep the same network, gate, the `connected` price grid in `lwta/ppo.py`,
  300 rounds, 3 runs with 6 workers each (`PPO_WORKERS=6`), and the world model in `runs/wm`.
  Switch the scoring on with something like `PPO_RELATIVE=1` read in `scripts/train_ppo.py` and passed
  to `_init_worker`. Name the runs `rel_s0,s1,s2`.
- **Pass/fail.** Use the same three bars as the first learner (the newest DECISIONS entry), written
  and committed before training. Test once on seeds 730,000 to 730,999, which are unused (checked
  by grep).
  - `scripts/eval_turn_ppo.py report` writes `docs/RESULTS_turn_learner.md`. Give it an output path
    first, so it doesn't overwrite the first try's results.
- **Ask An before training** whether to start the test right after training, unattended. Overnight
  hours were lost on Dec 2 by stopping to wait.
- **If it passes,** the next piece is a world-model driver for the blind turn. Note that the world
  model in `runs/wm` was trained on Nov 19, on the old half-connected scene.

## Rules and gotchas
- Write the pass/fail and commit it before any run. Real tests run once, on unused seeds.
- Nothing is pushed unless An asks.
- No "Co-Authored-By" or "Generated with" lines in commits.
- Use at most about 60% of the machine (32 threads): training used 3 × 6 workers, the test 18.
- Use `.venv/Scripts/python.exe`. On Windows, run multiprocessing from a script file, never from
  stdin.
- Seeds already used:
  - 700,000–701,999: the check
  - 720,000–720,999: the first learner's test
  - 7,900,000+: smoke tests
  - 13,000,000+: tuning
- Timing: 300 training rounds take about 21 min (3 runs in parallel). The test takes about 26 min.
- The Status section of `CLAUDE.md` is out of date: it still describes the commute lane as the
  current scenario.

## Commands
```
python scripts/check_turn.py connected                     # the scene check (already run once)
PPO_WORKERS=6 python scripts/train_ppo.py conn_s0 300 0 connected
python scripts/eval_turn_ppo.py smoke                      # learner loop with no questions = never asking
python scripts/eval_turn_ppo.py test conn_s0,conn_s1,conn_s2 720000 1000   # already run once
python scripts/eval_turn_ppo.py report 720000 1000
```
