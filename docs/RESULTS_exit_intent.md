# Results, backed-up exit lane, real detour, a yes only informs

Made by `scripts/check_exit.py`: 2,000 new episodes per rule (seeds 420,000+), hand-written rules only, run once. The situation, its numbers and the check were written in `docs/DECISIONS.md` (Nov 22) before the code. Return is the mean ± 95% interval; differences are paired on the same episodes.

## Verdict: FAIL

| Condition | Result | |
|---|---|---|
| 1. Information is worth a lot (everything known for free beats the best never-ask rule by ≥ 0.30) | +1.57 ± 0.14 over "never ask: test the roomiest gap first" | **pass** |
| 2. The driver uses answers (asking everyone for free recovers ≥ 2/3 of that) | 72% | **pass** |
| 3. Who matters (cheating rule beats the best simple rule, interval above +0.05 at 2 of 3 costs; no position gets over 70% of its questions) | +0.41 ± 0.10 at 0.0526; +0.61 ± 0.10 at 0.1052; +0.71 ± 0.13 at 0.1578. Questions: beside 16%, 1 ahead 12%, 2 ahead 12%, 3 ahead 9%, 4 ahead 9%, 5 ahead 6%, 6 ahead 6%, 7 ahead 7%, 8 ahead 21% | **pass** |
| 4. When matters (cheating rule beats its own questions sent 2 s earlier, middle cost) | -0.04 ± 0.00 | **fail** |

Costs come from the formula: 25%, 50% and 75% of 0.2103, the cost at which the best simple asking rule (ask the next car in turn) stops beating never asking.

## Every rule

| Rule | Return, free asking | At cost 0.0526 | At cost 0.1052 | At cost 0.1578 | Got in | Crash | Missed or timed out | Time to get in | Questions | Answers | Bits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| never ask: test each gap in turn | -2.00 ± 0.18 | -2.00 | -2.00 | -2.00 | 76% | 0% | 24% | 15.4 s | 0.00 | 0.00 | 0 |
| never ask: test the roomiest gap first | -1.25 ± 0.15 | -1.25 | -1.25 | -1.25 | 84% | 0% | 16% | 15.3 s | 0.00 | 0.00 | 0 |
| never ask: force the first gap | -69.90 ± 2.02 | -69.90 | -69.90 | -69.90 | 30% | 70% | 0% | 5.9 s | 0.00 | 0.00 | 0 |
| never ask: wait at the split | -7.39 ± 0.15 | -7.39 | -7.39 | -7.39 | 19% | 0% | 81% | 26.8 s | 0.00 | 0.00 | 0 |
| ask the car beside me | -0.86 ± 0.13 | -1.01 | -1.15 | -1.30 | 88% | 0% | 12% | 15.1 s | 2.07 | 1.04 | 273 |
| ask the next car in turn | -0.62 ± 0.12 | -0.78 | -0.93 | -1.09 | 91% | 0% | 9% | 14.8 s | 2.24 | 1.12 | 296 |
| ask the next car in turn, timed | -0.63 ± 0.12 | -0.78 | -0.94 | -1.09 | 90% | 0% | 10% | 14.8 s | 2.23 | 1.11 | 294 |
| ask the roomiest gap first | -0.35 ± 0.09 | -0.63 | -0.91 | -1.19 | 94% | 0% | 6% | 16.6 s | 4.02 | 2.05 | 534 |
| ask the roomiest gap first, timed | -0.32 ± 0.10 | -0.62 | -0.92 | -1.23 | 94% | 0% | 6% | 15.4 s | 4.36 | 2.20 | 577 |
| ask everyone in range | -0.12 ± 0.08 | -1.00 | -1.89 | -2.77 | 96% | 0% | 4% | 15.0 s | 12.76 | 6.37 | 1684 |
| ask everyone in range, timed | -0.17 ± 0.09 | -0.82 | -1.47 | -2.13 | 95% | 0% | 5% | 14.5 s | 9.40 | 4.70 | 1241 |
| random asking (matched rate) | -1.20 ± 0.15 | -1.27 | -1.33 | -1.40 | 85% | 0% | 15% | 15.4 s | 0.99 | 0.48 | 129 |
| everything known for free | 0.33 ± 0.03 | 0.33 | 0.33 | 0.33 | 99% | 0% | 1% | 12.2 s | 0.00 | 0.00 | 0 |
| cheating rule (knows who is useful) | -0.12 ± 0.08 | -0.21 | -0.30 | -0.38 | 96% | 0% | 4% | 15.1 s | 1.01 | 1.01 | 165 |
| cheating rule, 2 s earlier | -0.12 ± 0.08 | -0.19 | -0.26 | -0.33 | 96% | 0% | 4% | 15.1 s | 0.80 | 0.80 | 131 |
| who-aware rule that sees only the hint | -0.85 ± 0.13 | -0.96 | -1.08 | -1.20 | 89% | 0% | 11% | 15.9 s | 1.70 | 0.84 | 223 |

## Condition 1 inside each crawl-speed band

| Queue speed | Everything known for free minus best never-ask |
|---|---|
| slow crawl, 0.5-1.0 m/s | +1.60 ± 0.25 |
| middle, 1.0-1.5 m/s | +1.54 ± 0.24 |
| faster, 1.5-2.0 m/s | +1.58 ± 0.25 |

## Condition 3 in detail: the cheating rule

| Cost | Best simple rule | Minus it | slow crawl, 0.5-1.0 m/s | middle, 1.0-1.5 m/s | faster, 1.5-2.0 m/s |
|---|---|---|---|---|---|
| 0.0526 | ask the roomiest gap first, timed | +0.41 ± 0.10 | +0.46 ± 0.14 | +0.43 ± 0.18 | +0.34 ± 0.20 |
| 0.1052 | ask the roomiest gap first | +0.61 ± 0.10 | +0.71 ± 0.16 | +0.56 ± 0.17 | +0.56 ± 0.19 |
| 0.1578 | ask the next car in turn | +0.71 ± 0.13 | +0.82 ± 0.22 | +0.69 ± 0.23 | +0.60 ± 0.24 |

## Reported only: the who-aware rule that sees only the hint

| Cost | Best simple rule | Minus it | slow crawl, 0.5-1.0 m/s | middle, 1.0-1.5 m/s | faster, 1.5-2.0 m/s |
|---|---|---|---|---|---|
| 0.0526 | ask the roomiest gap first, timed | -0.34 ± 0.13 | -0.36 ± 0.21 | -0.36 ± 0.22 | -0.32 ± 0.23 |
| 0.1052 | ask the roomiest gap first | -0.17 ± 0.13 | -0.13 ± 0.23 | -0.25 ± 0.23 | -0.12 ± 0.25 |
| 0.1578 | ask the next car in turn | -0.11 ± 0.13 | -0.05 ± 0.23 | -0.17 ± 0.22 | -0.11 ± 0.25 |
