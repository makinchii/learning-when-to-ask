# Learning When to Ask

CS272 final project (SJSU). Can a connected car learn **which neighbor to ask, and when**, if
every question costs something?

There are two learned parts:

- **A driver that uses a learned world model** of the traffic around it. Whatever it is told
  goes into the model.
- **A request policy** trained with reinforcement learning (PPO). While the driver is waiting it
  decides whom to ask, or nobody.

Replies are truthful and don't change how the asked car drives. The policy is compared with
never asking, asking everyone (full communication), random asking and simple fixed rules, at
several prices per question.

The road is a **blind left turn**, built on
[HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) 1.12.1. Both learned parts
work on it, together: the model-based driver passed its test, and the request policy trained
with that driver beats never asking, random asking and the best simple rule at all three
prices, with about one question an episode. It mostly asks the truck: it learned when to ask
more than whom. This is the fifth version of the road, and the versions before it are listed
under [How this road was reached](#how-this-road-was-reached). A second road, a busy
right-turn lane with a hand-written driver, is described after it.

**Where the four things the assignment asks for are:**

| | Blind left turn |
|---|---|
| Environment code | `lwta/turn.py` on `lwta/env.py`, `lwta/road.py` |
| Agent code | driver `lwta/planner.py` (`RiskLineDriver`), world model `lwta/world_model.py`, request policy `lwta/ppo.py` |
| Trained models | `runs/wm_a11b/`, `runs/ppo/night_A11bR_*` |
| Raw data | `runs/turn/` |

File by file: [Trained models and raw data](#trained-models-and-raw-data). Every decision, each
pass/fail written before its run, and every failed attempt: [`docs/DECISIONS.md`](docs/DECISIONS.md),
newest first.

## The blind left turn

```
                north: the oncoming lane, cars coming toward us at 12-15 m/s
                       a TRUCK waiting to turn left hides a stretch of it from us
                              |
   west: our way out  --------+--------  east
                              |           cross street, empty
                south: us, turning left across the oncoming lane
```

- Our car comes from the south and turns left across the oncoming lane. A truck waiting to turn
  left from the opposite side hides
  the stretch of that lane from about 25 to 70 m before the crossing, for the whole episode.
  Our car can see a car far up the lane, loses it behind the truck, and sees it again only when
  it is nearly there.
- A car comes down that lane every 2 to 7 s. About one driver in three slows to let us through.
  Nothing else is on the road.
- Our car can ask one neighbor per step (five steps a second). The answer is truthful and
  arrives 0.6 to 1.4 s later.
  - **The truck** sees about 60 m of the lane and reports the nearest car in it, or that it
    sees none.
  - **The hidden lane:** the nearest car within 90 m answers where it is and whether it will
    slow down. If no car is there, the answer is "no car".
  - **The car it already sees**, and **either side of the cross street** (always empty on this
    road; the request policy is not told that).
- A message is charged by its size: the price times its bits / 100. A question to the truck and
  its answer are 164 bits.
- **Score:** +1 for getting across, -5 for a crash, -1 for running out of time (30 s), -0.01 per
  step, minus what the questions cost.
- **This is road "A11b"** in the code and the decision log.

**HighwayEnv's part and ours.** HighwayEnv provides the road network, the lanes and `IDMVehicle`
for every other car. Ours: what the car can see around the truck, the questions, the answers and
their delay, the prices and the score. Code: `lwta/turn.py` (`TurnEnv`) on `lwta/env.py`
(`BlindTurnEnv`), the road in `lwta/road.py`. The road's settings are `CLEAN_TURN` in
`lwta/turn.py`, on top of `scene_config()` in `scripts/collect_turn.py`; `LWTA_ROAD=A11b`
selects them.

![The turn from above](docs/fig_turn.png)

One moment of a real episode, drawn with our car coming from the left. The dark wedge is
the truck's shadow, the part of the road our car cannot see. Drawn by `scripts/fig_turn.py`.

### The agent

**World model** (`lwta/world_model.py`, trained by `scripts/train_wm.py`). A recurrent network
that learns from 4,000 logged episodes to predict what the car sees next, and how likely a crash
is if it goes now. Three copies are trained (`runs/wm_a11b/wm_0.pt`, `wm_1.pt`, `wm_2.pt`).

**The driver** (`RiskLineDriver` in `lwta/planner.py`). At the line it imagines going now, 8 s
ahead, in each of the three copies, and goes when the most worried copy puts the crash risk
under 8%. Otherwise it waits. Any answer it has received is part of what the model sees. The
8% was picked on tuning episodes from 4, 6, 8, 10, 12 and 16%.
Only go-or-wait is the model's: the approach to the line (drive to 8 m before it, creep to 1 m
before it, stop) is hand-written.

**The request policy** (`lwta/ppo.py`, trained by `scripts/train_ppo.py`).

- **When:** every step while the driver is waiting (it has not gone, and would not go now).
- **Choices:** nobody, or one of the five neighbors above.
- **What it sees:** the world model's state (128 numbers), what the car sees and has been told
  (38 numbers), and the price.
- **Reward:** the episode's score minus the same driver's score with no questions on the same
  road, so asking nothing is worth exactly 0.
- **Training:** PPO, three runs (seeds 0, 1, 2), 180 updates each, the price drawn per episode.

### Results

Every test ran once on seeds nothing else used, with its pass/fail written and committed before
the run. ± is the 95% interval of the difference, measured episode by episode.

**1. The driver** (1,000 episodes, seeds 76,000,000+):

| Driver | Score | Gets across | Crashes | Out of time |
|---|---|---|---|---|
| Hand-written, bold (just goes) | -0.54 | 81% | 19.1% | 0% |
| Hand-written, careful (waits until it can see) | -1.35 | 41% | 0.0% | 59% |
| **World-model driver** | **-0.47** | 72% | 0.3% | 28% |
| World-model driver, asking everyone for free | +0.26 | 94% | 0.0% | 6% |

- **PASS** (3 of 3 checks). Without questions it matches the bold driver's score (+0.07 ± 0.15)
  with 0.3% crashes against 19.1%. What it has left to gain is the 28% of episodes in which it
  waits until time runs out.
- Free answers are worth +0.73 ± 0.08 to it, at about 8 questions an episode.
- When both ask everyone, the careful hand-written driver scores 0.07 ± 0.03 higher.

**2. Is there something for a request policy to learn?** (asking free, 1,000 tuning episodes,
seeds 7,923,000+, used to set the prices, so not a test):

| Asking rule | Questions an episode | Over never asking |
|---|---|---|
| Ask everyone | 7.7 | +0.83 |
| Ask the hidden lane | 3.0 | +0.76 |
| Ask the truck | 3.0 | +0.67 |
| Random | 1.1 | +0.30 |
| Rule that peeks at the future: asks only when the answer lets the car go safely | 0.7 | +0.92 |

One well-timed question is worth more than asking everyone. The peeking rule sends 57% of its
questions into the hidden lane and 41% to the truck; it is a ceiling, not something a real car
could do. Asking everyone stops paying at a price of 0.061; the prices tested are 2, 4 and 8
times that.

**3. The request policy** (2,000 episodes, seeds 73,000,000+, three trained runs):

| Learner minus... | price 0.122 | 0.245 | 0.489 |
|---|---|---|---|
| Never asking (no communication) | +0.45 ± 0.05 | +0.34 ± 0.04 | +0.12 ± 0.02 |
| Asking everyone (full communication) | +1.23 ± 0.07 | +2.73 ± 0.13 | +5.71 ± 0.26 |
| Random asking at the learner's own rate | +0.40 ± 0.04 | +0.42 ± 0.04 | +0.22 ± 0.03 |
| Best simple rule at that price | +0.37 ± 0.05 | +0.34 ± 0.04 | +0.12 ± 0.02 |
| Questions an episode | 1.0 | 0.6 | 0.2 |

- **PASS** (3 of 3 checks; it passed the same 3 on tuning episodes first).
- Asking everyone at these prices costs far more than it gains (score -1.33 at the lowest
  price), which is why the gap to it is so large.
- At the lowest price, with one question an episode, the car gets across in 92% of episodes
  against 69% for never asking, and runs out of time in 7% against 30%.
- Crashes per crossing are 0.8% against 1.1% for never asking, which is no difference.
- At the lowest price the best simple rule is "ask the truck whenever waiting" (2.8 questions an
  episode). At the two higher prices no simple asking rule pays, so the best simple rule there
  is never asking.

**Weak spots:**
- **It learned when to ask more than whom.** 84% of its questions go to the truck and 4% into
  the hidden lane, where the peeking rule sends more than half of its own. 11% go to the empty
  cross street. On this road the truck is always there and always answers, so there is little
  reason to ask anyone else.
- On tuning episodes it gets about two thirds of the peeking rule's gain (+0.50 of +0.74 at the
  lowest price).
- Part of the gain comes from a driver that, left alone, waits out 28% of episodes, so almost
  any useful answer helps it.
- One road, and it was chosen after others (next section).
- Only go-or-wait is model-based; the approach to the line is hand-written.
- A planner that scores whole wait-then-go plans in the world model was tried as the driver on
  an earlier version of the road and failed (it crept into the road). `docs/DECISIONS.md`,
  Dec 5 and 6.

### How this road was reached

The reported road is the fifth version of the blind turn. The test above used new episodes,
once, with its checks written first, but the road was shaped knowing what had failed before.

| Version | What it was | How it ended |
|---|---|---|
| A7 | A van behind the truck, cross traffic | Request policy: 1 of 3 checks on a first test of 1,000 episodes, 3 of 3 on a second of 4,000 with the same policies. Gain +0.13 ± 0.04 at its lowest price |
| A8 | A7 with no cross traffic | Stopped three times: at the world model's check, at the driver's crash rate, and (with a stricter driver) at the request policy's crash rate on tuning episodes |
| A9, A10 | A8 with cars waiting on the cross street; A10 with a dearer truck | Stopped: no reason to ask anyone but the truck |
| A11 | A8 with no van, distances not cut off at 60 m, and an empty lane that answers "no car" | First run stopped at the driver's test with a smaller world model. The second run (4,000 episodes, 20 epochs) is the one reported, as "A11b" |

Replaying A8's runs showed why it stopped: the van hid part of the lane from the truck itself,
reported distances were cut off at 60 m, and an empty lane gave no answer at all. A11 fixes
those three things. The world model's own check was also narrowed, before A11's runs, to the
steps where the lane is hidden: it scores 0.888 there (bar 0.80) and 0.788 over all steps.
Every one of these is in `docs/DECISIONS.md`; A7's models and test episodes are still in
`runs/` (`*a7*`, `*A7R*`).

## A second road: the busy right-turn lane

This one comes from my commute.

- The car comes on at a signal in the faster lane. The right-turn lane next to it is a long
  queue (35 to 57 cars).
- It can join the back early, which always works but is slow. Or it can drive to a short dashed
  window near the turn and get in there, if somebody leaves room. Missing the window means a
  long detour, and sitting in the faster lane holds up the cars behind.
- Hidden: whether each queue driver would let it in, which can change. A question asks one
  nearby car, and the reply arrives after a delay. 80% of the cars are connected.
- Code: `lwta/lane_hw.py` (`HwLaneEnv`) is built on HighwayEnv's road network, lanes and
  `IDMVehicle`. `lwta/lane.py` is a fast copy with the same rules, about 50x faster, used for
  training. All numbers below are from the HighwayEnv version.
- Driver: hand-written (`lwta/lane_policies.py`). It joins the back if fewer than 40 cars are
  queued, and otherwise goes for the window. Request policy: PPO (`lwta/lane_ppo.py`), whose
  input includes a learned world model's state (`lwta/lane_wm.py`).

The test ran once, on 2,000 unused seeds (490,000-491,999), with three runs. Prices are 25, 50
and 75% of the price at which the best simple rule stops paying.

| Learner minus... | price 0.0211 | 0.0422 | 0.0633 |
|---|---|---|---|
| Never asking (± 0.19) | +1.11 | +0.94 | +0.78 |
| Random asking at its own rate (± 0.14-0.16) | +0.33 | +0.44 | +0.44 |
| Best simple rule, ask about the roomiest gap (± 0.15) | +0.21 | +0.18 | +0.16 |
| Rule told who will say yes (± 0.13) | −0.34 | −0.45 | −0.54 |

- **PASS.** No crashes, and it makes the turn 80-82% of the time. It asks 6.4, 5.2 and 4.6
  questions an episode.
- Weak spot: 86-90% of its questions go to the next car ahead, so it learned when to ask more
  than whom.
- **Why it isn't the main result:** the driver is hand-written. Three drivers that plan with a
  learned world model were tried here. The best was 0.7 per episode behind the hand-written
  driver, and it barely used answers. The outcome on this lane swings on things the car can't
  see. The model's guess of how an episode would end was off by about 3 points, while the
  choices it had to rank were worth tenths.

## Trained models and raw data

The models and results are in the repo, at the paths the code reads:

| What | Where |
|---|---|
| Blind turn: world models | `runs/wm_a11b/wm_0.pt`, `wm_1.pt`, `wm_2.pt` (the driver's, and read by the request policy) |
| Blind turn: request policies | `runs/ppo/night_A11bR_T2_s0.pt`, `_s1`, `_s2`; training logs `*_log.json` |
| Blind turn: every test episode | driver `runs/turn/risk_a11b.json`; request policy `runs/turn/night_T_A11bR_T2.json`, `night_T_A11bR_rules.json`, `night_T_A11bR_verdict.json` |
| Blind turn: tuning episodes | asking rules `runs/turn/room_a11b.json`; request policy `runs/turn/night_B_A11bR_T2.json`, `night_B_A11bR_verdict.json`; world-model check `runs/turn/a11b_gate.json`; the run's own log `runs/turn/a11b_chain.log`; scene settings `runs/turn/night_plan.json` |
| Commute lane: world model | `runs/lane_busy_wm/model0.pt` |
| Commute lane: request policies | `runs/lane_ppo/busyw_s0.pt`, `busyw_s1.pt`, `busyw_s2.pt`, with `*_log.json` |
| Commute lane: every test episode | road check `runs/lane_hw/check_450000.json`; learner test `runs/lane_ppo/busyw_s0_eval_490000_hw.json` |

**World-model training data is not in the repo.** It is only needed to retrain a world model,
and the commands under [Reproduce](#reproduce) make it again from fixed seeds: 4,000 episodes
for the blind turn (about 3 minutes, 21 MB, the first stage of `scripts/road_a8.py run`) and
6,000 for the commute lane (`scripts/collect_lane.py`, 530 MB).

## Reproduce

Python 3.13.

```bash
pip install -r requirements.txt
```

**Blind turn: print each results table from the saved episodes** (seconds each). The road is
picked by `LWTA_ROAD`:

```bash
export LWTA_ROAD=A11b
python scripts/risk_turn.py report runs/turn/risk_a11b.json     # 1. the driver
python scripts/room_turn.py report runs/turn/room_a11b.json     # 2. the asking rules
LWTA_TEST_N=2000 python scripts/risk_learner.py report          # 3. the request policy, tuning and test
python scripts/gate_turn_wm.py report runs/turn/a11b_gate.json  # the world model's check
```

**Blind turn, from scratch.** One command runs every stage in order and stops at the first
check missed: driving data, three world models, the world model's check, the risk line, the
driver's test, the asking rules, three request policies, their tuning score and their test.
About 5 hours on a 32-thread desktop; progress goes to `runs/turn/a11b_chain.log`. It skips
stages already done, so delete `runs/turn/a11b_state.json` first.

```bash
LWTA_ROAD=A11b python scripts/road_a8.py run
LWTA_ROAD=A11b LWTA_WM="runs/wm_a11b/wm_*.pt" LWTA_LINE=0.08 python scripts/fig_turn.py docs/fig_turn.png   # the figure
```

**Commute lane:**

```bash
python scripts/check_lane_busy.py 450000 2000 hw        # road check, rules only
python scripts/collect_lane.py 6000 busy                # world-model data to runs/lane_busy_data/
python scripts/train_lane_wm.py 0 3000 busy             # the world model the learner reads
python scripts/train_lane_ppo.py busyw_s0 300 0         # request policy; also busyw_s1 300 1, busyw_s2 300 2
python scripts/eval_lane_ppo.py busyw_s0,busyw_s1,busyw_s2 2000 490000 hw   # the test (about 6 h)
```

**Seeds:** each check or test uses its own block of seeds, run once. Tuning used 7,000,000 and
up, and training roads 20,000,000 and up.

## Layout

```
lwta/env.py, turn.py, road.py blind left turn on HighwayEnv (the road's settings: CLEAN_TURN in lwta/turn.py)
lwta/world_model.py           blind turn: the learned world model
lwta/planner.py               blind turn: the world-model driver (RiskLineDriver) and the loop the request policy runs in
lwta/ppo.py                   blind turn: the request policy
lwta/turn_policies.py         blind turn: hand-written asking rules, including the one that peeks at the future
lwta/lane_hw.py, lane.py      commute lane (HighwayEnv version, fast copy)
lwta/lane_policies.py         commute lane hand-written driver and asking rules
lwta/lane_wm.py, lane_ppo.py  commute lane world model and request policy
scripts/road_a8.py            blind turn: the whole chain for one road, start to finish
scripts/                      every experiment (commands above)
docs/DECISIONS.md             every decision, each pass/fail written before its run, failed attempts
```

Earlier scenarios are still in the repo and in the decision log, but none is reported: a city
corner, an exit lane and the `scout_*` files. The `docs/RESULTS*.md` files and the other
figures in `docs/` describe earlier versions and are out of date.
