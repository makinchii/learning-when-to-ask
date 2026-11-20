# Decisions

Newest first.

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
