# Learning When to Ask

CS272 final project: communication-efficient world models for connected driving.

A connected car making an unprotected left turn can't see past a truck waiting to turn from the other side. It can find out what's in the blind spot three ways, each with a different price:

| Way | Cost |
|---|---|
| **Wait** for the truck to leave | Time |
| **Creep** forward to widen its view | Risk |
| **Ask** a connected vehicle that can see the lane | Bits, plus a reply delay |

The goal is a request policy that learns which to use and when, and gets better driving per bit than hand-written rules.

## Environment: `BlindTurn-v0`

Built on [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)'s road, lane and vehicle models (`lwta/env.py`).

- **Road:** four-way intersection, two lanes in and two out per approach. The ego approaches from the south and turns left, the lowest-priority movement.
- **Occlusion:** a truck waits in the north left-turn lane and blocks the view of the north through lane. Sometimes a van queues behind it. Visibility is computed by ray casting against every vehicle's footprint, and it works both ways.
- **Factors that change per episode:**
  - **Traffic density** (light, medium or heavy) sets how often oncoming cars arrive in the hidden lane and how busy cross traffic gets.
  - **Oncoming cars:** a stream of them in the hidden lane, each with its own speed, whether it's connected, and its driver type (yielding or assertive). A driver's intent can switch mid-episode.
  - **Truck:** when it leaves, and how far back from the stop line it waits.
  - **Reply delay:** 0.6–1.4 s.
  - **Request cost:** given to the policy as an input.
- **Driver hints:** yielding drivers ease off approaching the intersection, while assertive drivers drive faster.
- **Action:** `MultiDiscrete([3, 6])`.
  - Drive: `stop`, `creep` or `go`.
  - Request: `none`, `truck`, `lane` (a broadcast to the hidden lane), `car` (directed, needs the car's ID), `west` or `east` (a connected cross-traffic car).
- **Observation:**
  - `grid`: a 4×40×32 world-frame grid with channels for occupied, vx, vy and unknown.
  - `vec`: ego state, cost level, and one message slot per source (age, pending, content).
- **Reward:** +1 for arriving, −5 for a crash, −1 for a timeout, −0.01 per step, minus the request cost of overhead plus payload bits.

## How the agent works

- **World model** (`lwta/world_model.py`): a recurrent network that reads every observation and
  keeps a running summary of the scene. It is trained on logged driving data to predict crashes,
  arrivals, and what the hidden oncoming car is like (there or not, yielding or not). Three copies
  with different seeds are averaged.
- **Driver** (`InformedDriver` in `lwta/policies.py`): the cautious hand-written driver, plus it
  goes when a fresh reply says the lane is clear or the oncoming car will yield. A planner that
  drove with the world model was tried first and crashed more often (see `docs/DECISIONS.md`).
- **Who to ask** is decided by one of:
  - the **one-step world-model rule**: ask the neighbor whose likely answers would most often
    let the driver go, if the world model thinks that's worth more than the bits;
  - a **PPO request policy** (`lwta/ppo.py`) that sees the world model's summary, the message
    slots and the cost level, and picks who to ask (or nobody) while the driver waits.

## Results

1,000 new episodes per policy and cost level. Return is the mean ± 95% interval.
Full tables, who-is-asked, timing and stress tests: [`docs/RESULTS.md`](docs/RESULTS.md).

| Policy | Return, cost 0 | Return, cost 0.05 | Return, cost 0.5 | Success / crash, cost 0 |
|---|---|---|---|---|
| Free full information (oracle) | +0.11 ± 0.08 | +0.11 | +0.11 | 92% / 4% |
| Never ask, bold (ignores the blind spot) | −0.49 ± 0.14 | −0.49 | −0.49 | 81% / 17% |
| Never ask, cautious (the driver below, with no requests) | −0.68 ± 0.13 | −0.68 | −0.68 | 80% / 14% |
| Hand-written rule | −0.27 ± 0.10 | −0.92 | −6.71 | 84% / 7% |
| Ask everyone every step | −0.20 ± 0.11 | −4.17 | −39.93 | 87% / 9% |
| Truck only | −0.32 ± 0.12 | −0.66 | −3.78 | 85% / 10% |
| Random, same request rate as PPO | −0.22 ± 0.11 | −1.27 | −0.73 | 87% / 9% |
| One-step world-model rule | −0.40 ± 0.12 | −0.68 | −0.68 | 84% / 11% |
| PPO (3 seeds) | **−0.16 ± 0.06** | −1.32 | −0.73 | 88% / 9% |
| World-model planner drives, never asks | −1.12 ± 0.15 | −1.18 | −1.20 | 74% / 22% |

![Return vs. request cost](docs/fig_return_vs_cost.png)

What this says:
- When asking is free, PPO is the best policy short of the oracle. But asking at random at the
  same rate is about as good, so most of the gain comes from asking often, not from picking who.
- At a small price (0.05), PPO keeps asking and does worse than never asking. The one-step rule
  correctly stops. From cost 0.1 up, every cost-aware policy ends up close to never asking.
- Once asking costs anything, the best policy short of the oracle is the bold driver that never
  asks. The askers are built on the cautious driver, which loses time waiting; asking buys back
  safety but not enough to pay for the bits.
- **Timing.** The one-step rule asks right before committing to the turn: 71% of its requests
  come within 2 s of the commit, vs. 34% if the same requests were spread evenly over the wait.
  That's partly built in, since it only asks when an answer could let the driver go, and the
  driver goes as soon as a clear reply lands. PPO shows no timing at cost 0 (28% vs. 28%) and a
  little at 0.05 (37% vs. 25%).

![When requests are made, relative to committing](docs/fig_request_timing.png)

### Second cost grid: where some asking pays off

Most of the first grid sits above ~0.05, where even the best simple asker can't pay for its
questions, so "never ask" wins by default. A second grid (0–0.05) was chosen from that
break-even point, with PPO retrained on it and a pass/fail rule written down before running it
once ([`docs/DECISIONS.md`](docs/DECISIONS.md)). Full tables: [`docs/RESULTS_fine.md`](docs/RESULTS_fine.md).

| Policy | Cost 0.01 | Cost 0.02 | Cost 0.03 |
|---|---|---|---|
| Truck only | **−0.39** | **−0.46** | **−0.52** |
| Never ask, bold | −0.49 | −0.49 | −0.49 |
| PPO (3 seeds) | −0.48 | −0.77 | −0.90 |
| Random, same request rate as PPO | −0.61 | −0.92 | −1.08 |
| One-step world-model rule | −0.65 | −0.67 | −0.68 |
| Never ask, cautious | −0.68 | −0.68 | −0.68 |

- **PPO fails the check:** it loses to truck-only at all three costs (by 0.09, 0.32, 0.38).
- It does beat random asking at the same rate everywhere (+0.14 to +0.18, intervals above 0),
  so it learned something about who to ask. It still asks far too often (18–24 requests vs. 4.3).
- Its requests aren't timed: 29% land within 2 s of committing, the same as evenly spread ones.
- A one-line rule, "ask the truck when its reply is stale", is the best policy short of the oracle
  in this range. The scenario has one obviously best neighbor, so there is little to learn
  about which one to ask.

![Return vs. request cost, second grid](docs/fig_return_vs_cost_fine.png)

## Trained models and data

- World model: `runs/wm/wm_{0,1,2}.pt`. PPO request policies: `runs/ppo/seed{0,1,2}.pt` (first grid) and `runs/ppo/fine{0,1,2}.pt` (second grid), with training logs.
- Driving data for the world model: `runs/data/shard_*.npz` (3,000 episodes, `lwta/data.py` loads it).
- Raw evaluation records (every episode): `runs/eval/final_*.json`, `runs/eval/timing_*.json`, `runs/eval/fine_*.json`.

## Quick start

```bash
pip install -r requirements.txt
python scripts/ladder.py 200 0.1     # hand-written baselines: the worth-learning ladder
python scripts/demo.py               # render an episode to out/demo.gif
python scripts/collect.py 3000       # driving data for the world model, to runs/data/
python scripts/check_data.py         # replay saved episodes to check the data
python scripts/train_wm.py 0 20      # train world-model copy 0 (repeat with 1 and 2)
python scripts/eval_wm.py            # check the world model's predictions
python scripts/train_ppo.py seed0 200 0   # train a PPO request policy (seed 0)
python scripts/sweep.py 1000         # final evaluation over 6 cost levels (~1 hour on 32 cores)
python scripts/train_ppo.py fine0 200 0 fine   # PPO on the second cost grid
python scripts/sweep.py 1000 fine    # second-grid evaluation
python scripts/report.py fine        # its tables, figures and pass/fail check
python scripts/report.py             # tables and figures to docs/
```

## Layout

```
lwta/road.py         two-lane intersection network
lwta/env.py          BlindTurn environment
lwta/geometry.py     vectorized line-of-sight
lwta/policies.py     hand-written baselines and the informed driver
lwta/render.py       top-down renderer with blind-spot and request overlays
lwta/data.py         recording, saving and loading driving data
lwta/world_model.py  recurrent world model
lwta/planner.py      planner over the world model, one-step rule, agents that ask
lwta/ppo.py          PPO request policy and rollout workers
scripts/             experiments
docs/DECISIONS.md    design decisions, tradeoffs and failed attempts
docs/RESULTS.md      final tables
```
