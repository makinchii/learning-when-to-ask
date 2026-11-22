# Results, city-corner prototype

Made by `scripts/check_corner.py`: 2,000 new episodes per rule (seeds 200,000+), hand-written rules only, run once. The check and its pass marks were written in `docs/DECISIONS.md` (Nov 22) before the code. Return is the mean ± 95% interval; differences are paired on the same episodes.

## Verdict: FAIL

| Condition | Result | |
|---|---|---|
| 1. Information is worth a lot (free full information beats the best never-ask rule by ≥ 0.30) | +0.23 ± 0.03 over never ask (cautious) | **fail** |
| 2. The driver uses answers (asking everyone for free recovers ≥ 2/3 of that) | 26% | **fail** |
| 3. Who matters (cheating rule beats the best simple rule, interval above +0.05 at 2 of 3 costs; no neighbor gets over 70% of its questions) | +0.01 ± 0.01 at 0.006; +0.02 ± 0.01 at 0.012; +0.03 ± 0.01 at 0.018. Questions: west 53%, east 40%, opposite 8% | **fail** |
| 4. When matters (cheating rule beats itself asking 2 s earlier at the middle cost) | +0.03 ± 0.01 | **pass** |

Costs come from the formula: 25%, 50% and 75% of 0.024, the cost at which the best simple asking rule (ask west street only, timed for the brake point) stops beating never asking.

## Every rule

| Rule | Return, free asking | At cost 0.006 | At cost 0.012 | At cost 0.018 | Success | Crash | Timeout | Time to arrive | Requests | Replies | Bits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.05 ± 0.07 | -0.05 | -0.05 | -0.05 | 91% | 8% | 0% | 11.0 s | 0.00 | 0.00 | 0 |
| never ask (cautious) | 0.03 ± 0.04 | 0.03 | 0.03 | 0.03 | 90% | 0% | 10% | 14.0 s | 0.00 | 0.00 | 0 |
| ask west street only, when stale | 0.06 ± 0.04 | 0.03 | -0.01 | -0.04 | 91% | 0% | 9% | 13.7 s | 5.00 | 0.66 | 542 |
| ask west street only, timed for the brake point | 0.05 ± 0.04 | 0.05 | 0.04 | 0.03 | 91% | 0% | 9% | 13.7 s | 1.00 | 0.26 | 117 |
| ask east street only, when stale | 0.06 ± 0.04 | 0.03 | -0.01 | -0.04 | 91% | 0% | 9% | 13.7 s | 4.95 | 0.68 | 539 |
| ask east street only, timed for the brake point | 0.05 ± 0.04 | 0.04 | 0.03 | 0.03 | 91% | 0% | 9% | 13.8 s | 1.00 | 0.27 | 117 |
| ask car opposite only, when stale | 0.03 ± 0.04 | -0.00 | -0.04 | -0.07 | 90% | 0% | 10% | 14.0 s | 5.45 | 0.48 | 576 |
| ask car opposite only, timed for the brake point | 0.03 ± 0.04 | 0.02 | 0.01 | 0.01 | 90% | 0% | 10% | 14.0 s | 1.00 | 0.20 | 113 |
| ask both side streets, when stale | 0.08 ± 0.04 | 0.02 | -0.05 | -0.11 | 92% | 0% | 8% | 13.6 s | 9.65 | 1.31 | 1049 |
| ask both side streets, timed for the brake point | 0.07 ± 0.04 | 0.05 | 0.04 | 0.02 | 91% | 0% | 9% | 13.6 s | 2.00 | 0.53 | 234 |
| ask everyone, when stale | 0.09 ± 0.04 | -0.01 | -0.10 | -0.20 | 92% | 0% | 8% | 13.5 s | 14.53 | 1.76 | 1566 |
| ask everyone, timed for the brake point | 0.06 ± 0.04 | 0.04 | 0.02 | 0.00 | 91% | 0% | 9% | 13.6 s | 3.00 | 0.73 | 347 |
| random asking (matched rate) | 0.03 ± 0.04 | 0.03 | 0.03 | 0.03 | 90% | 0% | 10% | 14.0 s | 0.14 | 0.06 | 18 |
| free full information | 0.26 ± 0.03 | 0.26 | 0.26 | 0.26 | 96% | 0% | 4% | 12.5 s | 0.00 | 0.00 | 0 |
| cheating rule (knows who is useful) | 0.06 ± 0.04 | 0.06 | 0.06 | 0.06 | 91% | 0% | 9% | 13.7 s | 0.14 | 0.13 | 23 |
| cheating rule, 2 s earlier | 0.03 ± 0.04 | 0.03 | 0.03 | 0.03 | 90% | 0% | 10% | 13.9 s | 0.02 | 0.01 | 2 |

## Condition 1 inside each traffic level

| Traffic | Free full information minus best never-ask |
|---|---|
| heavy | +0.37 ± 0.06 |
| light | +0.09 ± 0.02 |
| medium | +0.24 ± 0.05 |

## Condition 3 in detail

| Cost | Best simple rule | Cheating rule minus it | heavy | light | medium |
|---|---|---|---|---|---|
| 0.006 | ask both side streets, timed for the brake point | +0.01 ± 0.01 | +0.00 ± 0.02 | +0.01 ± 0.00 | +0.02 ± 0.01 |
| 0.012 | ask west street only, timed for the brake point | +0.02 ± 0.01 | +0.03 ± 0.02 | +0.01 ± 0.00 | +0.03 ± 0.01 |
| 0.018 | ask west street only, timed for the brake point | +0.03 ± 0.01 | +0.03 ± 0.02 | +0.02 ± 0.00 | +0.03 ± 0.01 |

When one answer was enough to let the car keep rolling, how often each neighbor alone would have done it: west 63%, east 42%, opposite 4%.

## Reported only (not part of pass or fail)

Return with free asking, by reply delay (same run) and by share of connected cars (500 extra episodes each).

| Setting | never ask (cautious) | ask west street only, timed for the brake point | cheating rule (knows who is useful) | free full information |
|---|---|---|---|---|
| reply delay 0.6–0.8 s | 0.04 | 0.08 | 0.10 | 0.27 |
| reply delay 1.0–1.4 s | 0.01 | 0.04 | 0.04 | 0.25 |
| 30% of cars connected | -0.03 | -0.00 | 0.01 | 0.23 |
| 70% of cars connected | -0.06 | 0.02 | 0.03 | 0.26 |
