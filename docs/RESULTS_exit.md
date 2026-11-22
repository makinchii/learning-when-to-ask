# Results, backed-up exit lane

Made by `scripts/check_exit.py`: 2,000 new episodes per rule (seeds 400,000+), hand-written rules only, run once. The situation, its numbers and the check were written in `docs/DECISIONS.md` (Nov 22) before the code. Return is the mean ± 95% interval; differences are paired on the same episodes.

## Verdict: FAIL

| Condition | Result | |
|---|---|---|
| 1. Information is worth a lot (everything known for free beats the best never-ask rule by ≥ 0.30) | +0.75 ± 0.04 over "never ask: test the roomiest gap first" | **pass** |
| 2. The driver uses answers (asking everyone for free recovers ≥ 2/3 of that) | 65% | **fail** |
| 3. Who matters (cheating rule beats the best simple rule, interval above +0.05 at 2 of 3 costs; no position gets over 70% of its questions) | +0.23 ± 0.02 at 0.0288; +0.35 ± 0.03 at 0.0575; +0.39 ± 0.04 at 0.0863. Questions: beside 15%, 1 ahead 14%, 2 ahead 24%, 3 ahead 20%, 4 ahead 11%, 5 ahead 6%, 6 ahead 4%, 7 ahead 2%, 8 ahead 3% | **pass** |
| 4. When matters (cheating rule beats its own questions sent 2 s earlier, middle cost) | +0.03 ± 0.01 | **pass** |

Costs come from the formula: 25%, 50% and 75% of 0.1150, the cost at which the best simple asking rule (ask the next car in turn, timed) stops beating never asking.

## Every rule

| Rule | Return, free asking | At cost 0.0288 | At cost 0.0575 | At cost 0.0863 | Got in | Crash | Missed or timed out | Time to get in | Questions | Answers | Bits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| never ask: test each gap in turn | -0.40 ± 0.05 | -0.40 | -0.40 | -0.40 | 77% | 0% | 23% | 15.3 s | 0.00 | 0.00 | 0 |
| never ask: test the roomiest gap first | -0.21 ± 0.05 | -0.21 | -0.21 | -0.21 | 83% | 0% | 17% | 15.1 s | 0.00 | 0.00 | 0 |
| never ask: force the first gap | -3.29 ± 0.11 | -3.29 | -3.29 | -3.29 | 30% | 70% | 0% | 6.0 s | 0.00 | 0.00 | 0 |
| never ask: wait at the split | -2.12 ± 0.04 | -2.12 | -2.12 | -2.12 | 18% | 0% | 82% | 26.9 s | 0.00 | 0.00 | 0 |
| ask the car beside me | -0.04 ± 0.04 | -0.12 | -0.20 | -0.27 | 88% | 0% | 12% | 14.1 s | 2.07 | 1.06 | 275 |
| ask the next car in turn | 0.13 ± 0.04 | 0.04 | -0.04 | -0.13 | 92% | 0% | 8% | 12.9 s | 2.26 | 1.15 | 300 |
| ask the next car in turn, timed | 0.13 ± 0.04 | 0.04 | -0.04 | -0.13 | 92% | 0% | 8% | 12.8 s | 2.25 | 1.14 | 298 |
| ask the roomiest gap first | 0.23 ± 0.03 | 0.06 | -0.10 | -0.27 | 96% | 0% | 4% | 12.9 s | 4.29 | 2.34 | 579 |
| ask the roomiest gap first, timed | 0.29 ± 0.03 | 0.13 | -0.03 | -0.20 | 96% | 0% | 4% | 11.7 s | 4.29 | 2.17 | 568 |
| ask everyone in range | 0.27 ± 0.03 | -0.27 | -0.80 | -1.33 | 96% | 0% | 4% | 12.4 s | 13.75 | 7.52 | 1856 |
| ask everyone in range, timed | 0.27 ± 0.03 | -0.11 | -0.50 | -0.89 | 96% | 0% | 4% | 11.9 s | 9.96 | 5.46 | 1345 |
| random asking (matched rate) | -0.16 ± 0.04 | -0.22 | -0.27 | -0.32 | 85% | 0% | 15% | 15.1 s | 1.36 | 0.64 | 177 |
| everything known for free | 0.53 ± 0.01 | 0.53 | 0.53 | 0.53 | 100% | 0% | 0% | 9.0 s | 0.00 | 0.00 | 0 |
| cheating rule (knows who is useful) | 0.41 ± 0.02 | 0.36 | 0.31 | 0.27 | 97% | 0% | 3% | 10.3 s | 1.00 | 1.00 | 164 |
| cheating rule, 2 s earlier | 0.37 ± 0.02 | 0.32 | 0.28 | 0.23 | 97% | 0% | 3% | 10.9 s | 0.96 | 0.96 | 158 |
| who-aware rule that sees only the hint | 0.04 ± 0.04 | -0.02 | -0.09 | -0.15 | 90% | 0% | 10% | 13.4 s | 1.74 | 0.89 | 231 |

## Condition 1 inside each crawl-speed band

| Queue speed | Everything known for free minus best never-ask |
|---|---|
| slow crawl, 0.5-1.0 m/s | +0.78 ± 0.07 |
| middle, 1.0-1.5 m/s | +0.73 ± 0.07 |
| faster, 1.5-2.0 m/s | +0.74 ± 0.07 |

## Condition 3 in detail: the cheating rule

| Cost | Best simple rule | Minus it | slow crawl, 0.5-1.0 m/s | middle, 1.0-1.5 m/s | faster, 1.5-2.0 m/s |
|---|---|---|---|---|---|
| 0.0288 | ask the roomiest gap first, timed | +0.23 ± 0.02 | +0.24 ± 0.04 | +0.22 ± 0.05 | +0.24 ± 0.04 |
| 0.0575 | ask the roomiest gap first, timed | +0.35 ± 0.03 | +0.35 ± 0.05 | +0.33 ± 0.05 | +0.36 ± 0.05 |
| 0.0863 | ask the next car in turn, timed | +0.39 ± 0.04 | +0.41 ± 0.06 | +0.38 ± 0.07 | +0.40 ± 0.07 |

## Reported only: the who-aware rule that sees only the hint

| Cost | Best simple rule | Minus it | slow crawl, 0.5-1.0 m/s | middle, 1.0-1.5 m/s | faster, 1.5-2.0 m/s |
|---|---|---|---|---|---|
| 0.0288 | ask the roomiest gap first, timed | -0.15 ± 0.04 | -0.10 ± 0.05 | -0.13 ± 0.06 | -0.22 ± 0.07 |
| 0.0575 | ask the roomiest gap first, timed | -0.05 ± 0.04 | -0.01 ± 0.06 | -0.04 ± 0.07 | -0.12 ± 0.08 |
| 0.0863 | ask the next car in turn, timed | -0.03 ± 0.04 | +0.03 ± 0.06 | -0.01 ± 0.06 | -0.10 ± 0.07 |
