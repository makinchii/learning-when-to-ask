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

## Quick start

```bash
pip install -r requirements.txt
python scripts/ladder.py 200 0.1     # hand-written baselines: the worth-learning ladder
python scripts/demo.py               # render an episode to out/demo.gif
python scripts/collect.py 3000       # driving data for the world model, to runs/data/
python scripts/check_data.py         # replay saved episodes to check the data
```

## Layout

```
lwta/road.py       two-lane intersection network
lwta/env.py        BlindTurn environment
lwta/geometry.py   vectorized line-of-sight
lwta/policies.py   hand-written baselines (never ask, rule, free full information)
lwta/render.py     top-down renderer with blind-spot and request overlays
lwta/data.py       recording, saving and loading driving data
scripts/           experiments
```
