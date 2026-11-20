# Decisions

Newest first.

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
