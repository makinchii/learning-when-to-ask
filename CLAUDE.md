# Learning When to Ask — project context

CS272 (graduate RL) final project at SJSU. Owner: An Ngo (GitHub: makinchii). Solo project.
Decisions and their tradeoffs go in `docs/DECISIONS.md` (newest first).
Deliverables due **Dec 1**: code + README (environment, agent, trained models, raw data) on GitHub,
and a 2-page LaTeX paper. In-class presentation Dec 2 or Dec 7.

## Working style
- An likes to stay involved: explain plans before big changes, check in at decision points,
  don't run off and do everything autonomously.
- Commit after each meaningful step with clear messages.
- Write in plain language; avoid jargon in anything user-facing (README, slides, paper drafts).

## The research question
Can a connected car learn **which neighbor to ask, and when**, if each one knows something
different and every question costs? Sub-questions:
- **Timing:** does it learn to ask right before committing to the turn, when answers are freshest?
- **Learning vs. a rule:** does a learned request policy beat a one-step rule that asks only when
  the world model predicts the answer would change the plan?

The professor approved the scenario but said the first version was too trivial for RL, so it was
redesigned around **three ways to get information, each with a different price**:
wait (time), creep forward (risk), ask (bits + reply delay).

## Environment: `lwta/env.py` (`BlindTurn-v0`)
Built on HighwayEnv 1.12.1's road, lanes and vehicle models; the loop, observations,
communication and behaviors are custom.

- Two-lane, four-way intersection (`lwta/road.py`). Ego starts **stopped at the south stop line**
  and turns left (west), the lowest-priority movement.
- A truck waits in the north left-turn lane and blocks the view of the north through lane, which
  carries a **stream of oncoming cars** (12–15 m/s). Sometimes a van queues behind the truck.
- Visibility is ray-cast against every vehicle footprint (`lwta/geometry.py`); occlusion is mutual.
- Per-episode factors: traffic density (light/medium/heavy: oncoming and cross-traffic rates),
  truck departure time and position, reply delay (0.6–1.4 s), request cost level, and for each car
  whether it's connected and its driver type (yielding vs. assertive; can switch mid-episode).
- Driver hints: yielding drivers ease off near the intersection; assertive drivers go faster.
- Inattentive drivers (assertive oncoming, 30% of cross traffic) ignore the ego until it's within
  6 m — HighwayEnv's IDM otherwise brakes smoothly for anything in its lane, which made blind turns
  almost risk-free. This override lives in `BlindTurnRoad.neighbour_vehicles`.
- Action `MultiDiscrete([3, 6])`: drive {stop, creep, go} × request {none, truck, lane broadcast,
  car (directed, needs its ID), west cross car, east cross car}.
- Observation: `grid` 4×40×32 world-frame (occupied, vx, vy, unknown) + `vec` (ego state, cost,
  one message slot per source: has_info, age, pending, present, dist, speed, yields, extra).
- Reward: +1 arrive, −5 crash, −1 timeout (30 s), −0.01/step, minus cost × (header + payload bits)/100.
  Requests with no reply still pay the header.
- Truck replies: what it sees in the lane (noisy, range-limited) + its own departure ETA.
  Lane broadcast: nearest connected oncoming car's state + intent. Witnesses: connected cross cars.

## Status (as of Nov 14)
Environment, renderer (`lwta/render.py`) and hand-written baselines (`lwta/policies.py`) are done.
The **worth-learning ladder** (`python scripts/ladder.py 120 0.1`) shows a real gap:

| Policy | Return | Success | Crash | Timeout |
|---|---|---|---|---|
| Never ask, ignore blind spot | −0.64 | 80% | 19% | 1% |
| Never ask, creep to peek | −0.69 | 81% | 13% | 6% |
| Hand-written "ask truck, then lane" rule | −2.22 | 75% | 12% | 12% |
| Free full information (oracle) | +0.02 | 92% | 5% | 2% |

The gap between the best rule and the oracle is what the learned policy must close.

## Next steps
1. ~~Log driving data (baselines + random requests) for world-model training.~~ Done Nov 19:
   3,000 episodes / 181k steps in `runs/data/` (24 MB), replay-checked.
2. Recurrent latent world model (GRU/light RSSM, small ensemble, belief head for neighbor intent);
   validate prediction quality before trusting it.
3. Random-shooting MPC planner over the world model.
4. One-step world-model value-of-information rule (middle rung of the ladder).
5. PPO request policy conditioned on the cost level.
6. Evaluation: baselines (never ask, ask everyone every step, one neighbor only, random at matched
   bits, world-model rule); cost sweep 6 levels × 5 seeds × 1,000 new episodes; log who is asked and
   when relative to committing; stress tests over the factor settings. Metrics: return, success,
   collision, time to turn, requests, bits.

Extensions only if the base works (not part of Dec 1): network effects (loss, contention, pull vs.
broadcast), neuromorphic inference (spiking request policy vs. MLP, energy from measured spike
rates), richer encoded messages, any connected car as a witness.

## Commands
```
pip install -r requirements.txt
python scripts/ladder.py 120 0.1        # baseline ladder
python scripts/demo.py rule 1 heavy     # GIF to out/
python scripts/collect.py 3000          # world-model data to runs/data/
python scripts/check_data.py            # replay-check the saved data
```
