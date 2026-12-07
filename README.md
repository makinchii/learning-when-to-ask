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

Two roads are reported, both built on [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)
1.12.1:

- **The blind left turn** (first below) is the road presented in class. Its model-based driver
  passed its test, and so did a request policy trained with a hand-written driver. Trained
  together they have not passed yet.
- **The blocked lane** (second) is the road where both learned parts passed together.

**Where the four things the assignment asks for are:**

| | Blind left turn | Blocked lane |
|---|---|---|
| Environment code | `lwta/turn.py` on `lwta/env.py`, `lwta/road.py` | `lwta/scout_closing.py` |
| Agent code | driver `lwta/planner.py` (`RiskLineDriver`), world model `lwta/world_model.py`, request policy `lwta/ppo.py` | `lwta/scout_closing_wm.py`, `lwta/scout_closing_plan.py`, `lwta/scout_closing_learn.py` |
| Trained models | `runs/wm_a7b/`, `runs/wm/`, `runs/ppo/` | `runs/scout_closing/`, `runs/scout_learn/` |
| Raw data | `runs/turn/` | `runs/scout_closing/`, `runs/scout_learn/` |

File by file: [Trained models and raw data](#trained-models-and-raw-data). Every decision, each
pass/fail written before its run, and every failed attempt: [`docs/DECISIONS.md`](docs/DECISIONS.md),
newest first.

## The blind left turn

```
                north: the hidden lane, cars coming toward us at 12-15 m/s
                       a TRUCK waiting to turn, and a parked van, block our view of it
                              |
   west: our way out  --------+--------  east
                              |           cross street, traffic both ways
                south: us, turning left across the hidden lane
```

- Our car comes from the south and turns left across a lane it cannot see: a truck waiting to
  turn, and a parked van behind it, block the view for the whole episode.
- It can ask one neighbor per step (five steps a second): the truck, the first car in the
  hidden lane, the car it already sees, or the cross street on either side. The answer is truthful
  and arrives 0.6 to 1.4 s later. The truck sees about 60 m up the lane.
- A message is charged by its size: the price times its bits / 100. A question to the truck and
  its answer are 164 bits.
- **Score:** +1 for getting across, -5 for a crash, -1 for running out of time (30 s), -0.01 per
  step, minus what the questions cost.
- **This is scene "A7"**, a harder version of the first blind turn: 1.5 times the traffic in the
  hidden lane, the view never clears, and drivers don't change their mind about letting us in.
  The assignment says to adjust the scenario until missing information makes a measurable gap;
  on the first version an answer was worth too little for a learner to find
  (`docs/RESULTS_turn_night.md`, stage A).

**HighwayEnv's part and ours.** HighwayEnv provides the road network, the lanes and `IDMVehicle`
for every other car. Ours: what the car can see around the truck, the questions, the answers and
their delay, the prices and the score. Code: `lwta/turn.py` (`TurnEnv`) on `lwta/env.py`
(`BlindTurnEnv`), the road in `lwta/road.py`, the scene's settings in `scene_config()` in
`scripts/collect_turn.py`.

### The agent

**World model** (`lwta/world_model.py`, trained by `scripts/train_wm.py`). A recurrent network
that learns from 4,000 logged episodes to predict what the car sees next, and how likely a crash
is if it goes now. Three copies are trained (`runs/wm_a7b/wm_0.pt`, `wm_1.pt`, `wm_2.pt`).

**The driver** (`RiskLineDriver` in `lwta/planner.py`). At the line it imagines going now, 8 s
ahead, in each of the three copies, and goes when the most worried copy puts the crash risk
under 10%. Otherwise it waits. Any answer it has received is part of what the model sees.
Only go-or-wait is the model's: the approach to the line (drive to 8 m before it, creep to 1 m
before it, stop) is hand-written.

**The request policy** (`lwta/ppo.py`, trained by `scripts/train_ppo.py`).

- **When:** every step while the driver is waiting (it has not gone, and would not go now).
- **Choices:** nobody, or one of the five neighbors above.
- **What it sees:** the world model's state (128 numbers), what the car sees and has been told
  (38 numbers), and the price.
- **Reward:** the episode's score minus the same driver's score with no questions on the same
  road, so asking nothing is worth exactly 0.
- **Training:** PPO, three runs (seeds 0, 1, 2), 300 updates each, the price drawn per episode.

### Results

Every test ran once on seeds nothing else used, with its pass/fail written and committed before
the run. ± is the 95% interval of the difference, measured episode by episode. 1,000 episodes
each.

**1. The driver on its own** (nobody asks; seeds 46,000,000+):

| Driver | Score | Gets across | Crashes | Out of time |
|---|---|---|---|---|
| Hand-written, bold (just goes) | -0.71 | 78% | 21.3% | 1% |
| Hand-written, careful (waits until it can see) | -1.07 | 56% | 0.8% | 43% |
| **World-model driver** | **-0.41** | 79% | 3.1% | 18% |

- **PASS.** It gets across as often as the bold driver with a seventh of the crashes, and beats
  the better hand-written driver by +0.30 ± 0.17.
- Free answers are worth +0.31 ± 0.08 to it (score -0.10 when it asks everyone) and cut its
  crashes to 0.4%. That takes about 27 questions an episode.

**2. Is there something for a request policy to learn?** (asking free, tuning seeds
7,906,000+, used to set the prices, so not a test):

| Asking rule | Questions an episode | Over never asking |
|---|---|---|
| Ask everyone | 28.2 | +0.27 |
| Ask the truck and the first car in the hidden lane | 9.9 | +0.18 |
| Random, under one question | 0.8 | +0.03 |
| Rule that peeks at the future: asks only when the answer lets the car go safely | 0.7 | +0.44 ± 0.06 |

Which question, and when, is worth more than how many. Asking everyone stops paying at a price
of 0.0068; the prices tested are 2, 4 and 8 times that. The peeking rule is a ceiling, not
something a real car could do.

**3. The request policy with the hand-written careful driver** (seeds 740,000+, prices set for
that driver):

| Learner minus... | price 0.065 | 0.13 | 0.26 |
|---|---|---|---|
| Never asking | +0.53 ± 0.14 | +0.32 ± 0.14 | +0.03 ± 0.14 |
| Random asking at the learner's own rate | +0.76 ± 0.08 | +0.82 ± 0.08 | +0.90 ± 0.09 |
| Best simple rule at that price | +0.37 ± 0.06 | +0.32 ± 0.14 | +0.03 ± 0.14 |

- **PASS.** No more crashes than never asking (2.1% against 1.8% per crossing). It asks 2.4, 1.8
  and 1.5 questions an episode, 70% of them to the truck.

**4. The request policy with the world-model driver** (seeds 47,000,000+):

| Learner minus... | price 0.0136 | 0.0272 | 0.0543 |
|---|---|---|---|
| Never asking | +0.09 ± 0.07 | +0.05 ± 0.07 | 0.00 |
| Random asking at the learner's own rate | +0.19 ± 0.07 | +0.16 ± 0.07 | 0.00 |
| Questions an episode | 6.4 | 3.0 | 0.0 |

- **Not passed** (1 of 3 checks; it passed all 3 on tuning seeds first). No more crashes than
  never asking, and it beats random asking, but it beats never asking clearly at one price where
  the check needed two.
- Why: it learned how much to ask, not when. Measured afterwards, its questions land on a
  moment where an answer would let the car go about as often as chance would put them there
  (`python scripts/teach_turn.py report`).

**Weak spots:**
- One road, adjusted until missing information mattered.
- Only go-or-wait is model-based; the approach to the line is hand-written.
- When both ask everyone, the careful hand-written driver scores 0.21 higher than the
  world-model driver.
- A planner that scores whole wait-then-go plans in the world model was tried as the driver and
  failed (it crept into the road). `docs/DECISIONS.md`, Dec 5 and 6.

## The blocked lane

The road where both learned parts passed together (test of Dec 1).

```
side lane    . . . . . . . . . . . .      some line cars turn off into here
line lane    ▭ ▭ ▭ ▭ ▭ ▭ ▭ ▭ ▭ ▭ ▭ ▭      24 cars, bumper to bumper
ego lane       ▶ ego ─────────────────── ██ blocked 200-260 m ahead
```

- The car's lane is blocked ahead. Next to it is a tight line of 24 cars at 11-13 m/s, with
  too little room to get in.
- A quarter of the line cars turn off into a side lane at some point in the first 12 s. Each
  driver knows its own plan. The only thing anyone can see is the blinker, 1 s before the car
  goes. The space it leaves closes within a few seconds as the car behind catches up.
- The car either gets into one of those spaces, or lets the whole line pass and goes in behind
  it (always works, but slow). The blinker comes too late to line up beside a space, so knowing
  early who is turning off is what pays.
- 80% of the line cars are connected. A question asks one car whether it is turning off, and
  when. The reply is instant and truthful.
- **Score:** −0.05 per second until the car is past the blockage, −100 for a crash, minus the
  price of each question. Prices: free, 0.0095, 0.0191 and 0.0286 per question. The last three
  are 25, 50 and 75% of the price at which the best simple rule stops paying, so they come from
  a formula rather than being picked by hand.

**HighwayEnv's part and ours.** [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)
1.12.1 provides the road, the lanes and `IDMVehicle` for every car: car following, steering and
the collision check, unchanged. Ours: the blockage, the turn-offs and blinkers, questions,
prices and the score. Code: `lwta/scout_closing.py` (`ClosingLane`).

The blocked lane's files start with `scout_closing` because it began as a scouted candidate.
Docstrings in them that say "scout only" are out of date.

### The agent

**World model** (`lwta/scout_closing_wm.py`). Two small networks learned from logged driving:

- one predicts how a line car moves in the next 0.5 s, from its speed, the car ahead of it and
  whether it has started to turn off (one network shared by every line car);
- one predicts how our car moves from its pedal action, including whether "move over" takes
  effect.

Written by hand: who is ahead of whom, when a car counts as out of the line, and the score.
Trained in four rounds of data (9,000 episodes). Rounds 0 and 2 are hand-written driving with
random stretches, and rounds 1 and 3 are driven by the previous round's planner. On held-out
data, one 0.5 s step is off by 2 mm for line cars and 3.4 cm for our car.

**The driver** (`LearnedPlanner` in `lwta/scout_closing_wm.py`, on `lwta/scout_closing_plan.py`).
Every 0.5 s it imagines 14 plans inside the world model: 7 speeds, each with or without moving
over, held for 5 s and then finished by a hand-written fallback. It takes the plan that gets
past the blockage soonest. A car it was told about turns off in its imagination at the time it
gave. Any other car is assumed to stay until its blinker comes on. A safety rule on the real
car stops it from moving over into a space that isn't open.

**The request policy** (`lwta/scout_closing_learn.py`, `scripts/scout_closing_learn.py`).

- **When:** every 0.5 s while our car is still in the blocked lane.
- **Choices:** nobody, or one of 8 cars: the 4 just ahead in the line and the 4 just behind.
  It can't pick an empty slot, an unconnected car, a car that already answered, or a car with
  its blinker on.
- **What it sees (86 numbers):** our car; each of the 8 cars (where it is, its speed, the room
  in front of it, blinker, connected, its answer); the planner's best imagined score and its
  lead over the second best; questions so far; the price.
- **Reward:** minus the price for each question. At the end, the score minus the same driver's
  score with no questions on the same road, so asking nothing is worth exactly 0.
- **Training:** PPO, three runs (seeds 0, 1, 2), 20,000 episodes each, with the price drawn per
  episode. DQN was trained the same way and lost the pick on tuning seeds. It averaged +0.052
  over the best simple rule against PPO's +0.077, so only PPO was tested.

### Results

The test ran once, on 1,000 seeds nothing else used (7,670,000-7,670,999). Its pass/fail was
written and committed before training. The learner's score on an episode is the mean of its
three runs. ± is the 95% interval of the paired difference.

| Learner minus... | price 0.0095 | 0.0191 | 0.0286 |
|---|---|---|---|
| Never asking | +0.193 ± 0.027 | +0.155 ± 0.027 | +0.119 ± 0.027 |
| Random asking at the learner's own rate | +0.193 ± 0.025 | +0.209 ± 0.025 | +0.206 ± 0.025 |
| **Best simple rule** (ask the 2 nearest cars on each side) | **+0.037 ± 0.012** | **+0.087 ± 0.013** | **+0.137 ± 0.015** |
| Asking everyone (full communication) | +0.101 | +0.247 | +0.393 |
| Rule told who will say yes (sees the truth, so an upper mark) | −0.036 ± 0.019 | −0.028 ± 0.019 | −0.019 ± 0.020 |

- **PASS** on every bar at all 3 prices, with no crashes. Each run on its own beats the best
  simple rule (by +0.084, +0.087 and +0.090 on average).
- It asks less as the price rises: 4.3, 4.0 and 3.6 questions an episode (5.1 when free). About
  21-22% of its questions get a "yes". It spreads them over the nearest cars on both sides.
- It is just behind the rule that is told who will say yes. It gets 51, 76 and 88% of that
  rule's lead over the best simple rule.

**Weak spots:**
- With no questions, the planner is about 0.1 per episode behind the best hand-written driver.
- Each imagined plan is finished by a hand-written fallback.
- Replies are instant, and the traffic numbers (25% turn off, 1 s blinker) are made up.
- A car the planner hasn't heard from is assumed to stay, so a "no" never changes its plan.
- The stakes are small. Being told every plan for free is worth +0.33 an episode, and a fixed
  rule gets a good share of what asking gives.

## A third road: the busy right-turn lane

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

The test ran once, on 2,000 unused seeds (490,000-491,999), with three runs. Prices come from
the same formula, on this lane's own numbers.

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
| Blind turn: world models | `runs/wm_a7b/wm_0.pt`, `wm_1.pt`, `wm_2.pt` (the driver's, and read by the request policy trained with it); `runs/wm/wm_*.pt` (read by the request policy trained with the hand-written driver) |
| Blind turn: request policies | with the hand-written driver `runs/ppo/night_A7_T2_s0.pt`, `_s1`, `_s2`; with the world-model driver `runs/ppo/night_A7R_T2_s0.pt`, `_s1`, `_s2`; training logs `*_log.json` |
| Blind turn: every test episode | driver `runs/turn/risk_a7_worst.json`; asking rules `runs/turn/room_a7.json`; request policy with the hand-written driver `runs/turn/night_T_A7_T2.json`, `night_T_A7_rules.json`; with the world-model driver `runs/turn/night_T_A7R_T2.json`, `night_T_A7R_rules.json`, `night_T_A7R_verdict.json` (tuning: `night_B_A7R_*`); world-model check `runs/turn/gate_a7b_wm.json`; scene settings `runs/turn/night_plan.json` |
| Blocked lane: world model | `runs/scout_closing/wm_r3.npz` |
| Blocked lane: request policies | `runs/scout_learn/ppo_s0.npz`, `ppo_s1.npz`, `ppo_s2.npz`; `dqn_s0.npz` (lost the pick); training logs `*_log.json`, `*.txt` |
| Blocked lane: every test episode | road check `runs/scout_closing/read_7630000_2000_n_cars24.json`, `ask_hand_7630000_2000_road24.json`; planner test `wm_eval_road24_r3_7650000_1000.jsonl`; final test `runs/scout_closing/ask_wm_7670000_1000_test.json` (rules) and `runs/scout_learn/eval_ppo_s0+ppo_s1+ppo_s2_7670000_1000.json` (learner); printed tables `runs/scout_learn/test.txt`, `test_rules.txt` |
| Commute lane: world model | `runs/lane_busy_wm/model0.pt` |
| Commute lane: request policies | `runs/lane_ppo/busyw_s0.pt`, `busyw_s1.pt`, `busyw_s2.pt`, with `*_log.json` |
| Commute lane: every test episode | road check `runs/lane_hw/check_450000.json`; learner test `runs/lane_ppo/busyw_s0_eval_490000_hw.json` |

**World-model training data** (530 MB, too big for the repo): `lwta_training_data.zip` on the
[Releases page](../../releases). Unzip it at the repo root, and it puts
`runs/scout_closing/wm_data_r0-r3.pkl` (blocked lane, 9,000 episodes) and
`runs/lane_busy_data/` (commute lane, 6,000 episodes) where the training scripts look. You
only need it to retrain a world model.

## Reproduce

Python 3.13. Commands are for bash. In PowerShell, set the variables first, for example
`$env:SCOUT_CONFIG='{"n_cars": 24}'`.

```bash
pip install -r requirements.txt
```

**Blind turn: print each results table from the saved episodes** (seconds each):

```bash
python scripts/risk_turn.py report runs/turn/risk_a7_worst.json     # 1. the driver
python scripts/room_turn.py report runs/turn/room_a7.json           # 2. the asking rules
python scripts/risk_learner.py report                               # 4. request policy with the world-model driver
```

Table 3 is the last table of `docs/RESULTS_turn_night.md`, written by `scripts/night.py`.

**Blind turn, from scratch, in order.** Times are from the real runs on a 16-core desktop.

```bash
python scripts/collect_turn.py 4000 runs/turn_a7_data_cf 40000000 16 cf   # driving data for the world model (8 min, 33 MB)
python scripts/train_wm.py 0 20 5 runs/turn_a7_data_cf runs/wm_a7b        # one model copy (70 min for all three; also 1, 2)
python scripts/gate_turn_wm.py report runs/turn/gate_a7b_wm.json          # can the model tell a safe go from an unsafe one?
python scripts/risk_turn.py run 1000 <unused seed> <out.json> 12          # the driver's test (10 to 25 min)
python scripts/room_turn.py run 1000 <seed> <out.json> 12                 # the asking rules, same episodes for each
python scripts/risk_learner.py run chain                                  # train three request policies, tuning score, then the test (about 12 h)
```

**Check the shipped models without retraining** (about 1 minute). This reruns the blocked-lane
test on its first 4 seeds. The learner's episodes match the saved test file exactly:

```bash
python scripts/scout_closing_learn.py eval ppo_s0,ppo_s1,ppo_s2 7670000 4 runs/scout_closing/ask_wm_7670000_1000_test.json
```

**Blocked lane, in order.** Times are from the real runs on a 16-core desktop. The scripts use
a worker pool that keeps the whole machine under 60% load, so they run slower on a busy machine.

```bash
# road check, rules only (26 + 37 min)
python scripts/scout_closing.py 7630000 2000 read n_cars=24
SCOUT_CONFIG='{"n_cars": 24}' SCOUT_TAG=_road24 python scripts/scout_closing_ask.py 7630000 2000 hand

# world model: four rounds of driving data, each round trained on all rounds so far
# (rounds 0-1 on 14-car roads, 2-3 on 24; skip the collect lines if you unzipped the data)
python scripts/scout_closing_wm.py collect 12000000 4000 0
python scripts/scout_closing_wm.py train 0
python scripts/scout_closing_wm.py collect 12100000 1000 1
python scripts/scout_closing_wm.py train 1
SCOUT_CONFIG='{"n_cars": 24}' python scripts/scout_closing_wm.py collect 12200000 3000 2 mix
python scripts/scout_closing_wm.py train 2
SCOUT_CONFIG='{"n_cars": 24}' python scripts/scout_closing_wm.py collect 12300000 1000 3
python scripts/scout_closing_wm.py train 3

# planner test (19 min)
SCOUT_CONFIG='{"n_cars": 24}' python scripts/scout_closing_wm.py eval 7650000 1000 none,all,ahead3 3 road24

# request policy: score every training road with no questions (57 min), then train
python scripts/scout_closing_learn.py refs
python scripts/scout_closing_learn.py ppo ppo_s0 0      # 70-93 min each; also ppo_s1 1, ppo_s2 2
python scripts/scout_closing_learn.py dqn dqn_s0 0      # 90 min

# the test (31 + 71 min)
SCOUT_CONFIG='{"n_cars": 24}' SCOUT_PRICES=0.0095,0.0191,0.0286 SCOUT_TAG=_test python scripts/scout_closing_ask.py 7670000 1000 wm 3
python scripts/scout_closing_learn.py eval ppo_s0,ppo_s1,ppo_s2 7670000 1000 runs/scout_closing/ask_wm_7670000_1000_test.json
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
lwta/env.py, turn.py, road.py blind left turn on HighwayEnv (scene A7's settings: scripts/collect_turn.py)
lwta/world_model.py           blind turn: the learned world model
lwta/planner.py               blind turn: the world-model driver (RiskLineDriver) and the loop the request policy runs in
lwta/ppo.py                   blind turn: the request policy
lwta/turn_policies.py         blind turn: hand-written asking rules, including the one that peeks at the future
lwta/scout_closing.py         blocked lane on HighwayEnv, hand-written drivers and asking rules
lwta/scout_closing_plan.py    the planner: imagine each plan, take the best
lwta/scout_closing_wm.py      the learned world model, and the planner running inside it
lwta/scout_closing_learn.py   the request policy's choices, input and episode loop
lwta/scout_pool.py            worker pool that keeps the machine under 60% load
lwta/lane_hw.py, lane.py      commute lane (HighwayEnv version, fast copy)
lwta/lane_policies.py         commute lane hand-written driver and asking rules
lwta/lane_wm.py, lane_ppo.py  commute lane world model and request policy
scripts/                      every experiment (commands above)
docs/DECISIONS.md             every decision, each pass/fail written before its run, failed attempts
```

Earlier scenarios are still in the repo and in the decision log, but none is reported: a city
corner and an exit lane. Apart from `docs/RESULTS_turn_night.md`, the `docs/RESULTS*.md` files and
the figures in `docs/` describe earlier versions and are out of date.
