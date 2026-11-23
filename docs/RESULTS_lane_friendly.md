# Turn lane with a friendly-or-not queue: rules-only check

One run, 2,000 episodes, seeds 460,000 to 461,999 (used for nothing else). Pass/fail and all
settings were written down first: see `docs/DECISIONS.md`, "Real check for the friendly
queue". Reproduce with `python scripts/check_lane_friendly.py 460000 2000`.

**Result: pass, 3 of 3.**

Never asking scores -7.67 (join the back; the window driver without questions scores -7.72
and makes the turn 72% of the time).

| Check | Bar | Result |
|---|---|---|
| 1. Knowing everything, against never asking | at least +1.0, interval above +0.5 | +1.89 +- 0.17, pass |
| 2. Asking at cost 0 recovers | at least two thirds | +1.43 +- 0.18, 76%, pass |
| 3. Knowing who to ask, against the best simple asking rule | interval above 0 at 2 of 3 costs | 3 of 3, pass |

Check 3 by cost (the best simple rule is picked on these same episodes, which favours it):

| Cost | Knowing who minus best simple | Best simple minus never asking | Knowing who minus never asking |
|---|---|---|---|
| 0.0211 | +0.68 +- 0.15 | +0.80 +- 0.20 | +1.48 +- 0.17 |
| 0.0422 | +0.87 +- 0.17 | +0.48 +- 0.18 | +1.35 +- 0.17 |
| 0.0633 | +0.94 +- 0.17 | +0.29 +- 0.18 | +1.23 +- 0.17 |

The rule that knows who to ask uses 3.7 questions an episode, spread over all nine positions
(largest share 18%), makes the turn 93% of the time, and never crashes. No rule crashed.

## What to keep in mind
- The road has four settings invented to make information matter: friendliness varies from 0
  to 90% by episode, 20 s of patience in the faster lane, a 14 m gap needed to merge, and the
  signal counting while rolling beside a car.
- The rule that knows who to ask pays for one early question even when it learns that nobody
  nearby is willing. A real asker cannot learn that from one question, so check 3 flatters it.
- This check is about hand-written rules. It says there is room for a learner (about 0.7 to
  0.9 between a simple rule and perfect targeting), not that a learner finds it.
