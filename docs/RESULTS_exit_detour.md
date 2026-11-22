# Results, backed-up exit lane, with the real detour

Made by `scripts/check_exit.py`: 2,000 new episodes per rule (seeds 410,000+), hand-written rules only, run once. The situation, its numbers and the check were written in `docs/DECISIONS.md` (Nov 22) before the code. Return is the mean ± 95% interval; differences are paired on the same episodes.

## Verdict: PASS

| Condition | Result | |
|---|---|---|
| 1. Information is worth a lot (everything known for free beats the best never-ask rule by ≥ 0.30) | +1.70 ± 0.14 over "never ask: test the roomiest gap first" | **pass** |
| 2. The driver uses answers (asking everyone for free recovers ≥ 2/3 of that) | 76% | **pass** |
| 3. Who matters (cheating rule beats the best simple rule, interval above +0.05 at 2 of 3 costs; no position gets over 70% of its questions) | +0.49 ± 0.08 at 0.0767; +0.76 ± 0.11 at 0.1534; +0.86 ± 0.12 at 0.2300. Questions: beside 16%, 1 ahead 16%, 2 ahead 22%, 3 ahead 17%, 4 ahead 12%, 5 ahead 7%, 6 ahead 4%, 7 ahead 2%, 8 ahead 4% | **pass** |
| 4. When matters (cheating rule beats its own questions sent 2 s earlier, middle cost) | +0.08 ± 0.03 | **pass** |

Costs come from the formula: 25%, 50% and 75% of 0.3067, the cost at which the best simple asking rule (ask the next car in turn) stops beating never asking.

## Every rule

| Rule | Return, free asking | At cost 0.0767 | At cost 0.1534 | At cost 0.2300 | Got in | Crash | Missed or timed out | Time to get in | Questions | Answers | Bits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| never ask: test each gap in turn | -1.98 ± 0.18 | -1.98 | -1.98 | -1.98 | 76% | 0% | 24% | 15.0 s | 0.00 | 0.00 | 0 |
| never ask: test the roomiest gap first | -1.18 ± 0.15 | -1.18 | -1.18 | -1.18 | 85% | 0% | 15% | 15.3 s | 0.00 | 0.00 | 0 |
| never ask: force the first gap | -70.10 ± 2.02 | -70.10 | -70.10 | -70.10 | 30% | 70% | 0% | 6.0 s | 0.00 | 0.00 | 0 |
| never ask: wait at the split | -7.40 ± 0.15 | -7.40 | -7.40 | -7.40 | 19% | 0% | 81% | 26.8 s | 0.00 | 0.00 | 0 |
| ask the car beside me | -0.65 ± 0.12 | -0.86 | -1.07 | -1.29 | 90% | 0% | 10% | 14.3 s | 2.08 | 1.06 | 276 |
| ask the next car in turn | -0.28 ± 0.10 | -0.50 | -0.73 | -0.95 | 93% | 0% | 7% | 13.0 s | 2.23 | 1.14 | 295 |
| ask the next car in turn, timed | -0.29 ± 0.11 | -0.51 | -0.74 | -0.96 | 93% | 0% | 7% | 12.8 s | 2.20 | 1.13 | 293 |
| ask the roomiest gap first | -0.03 ± 0.08 | -0.47 | -0.91 | -1.36 | 96% | 0% | 4% | 13.1 s | 4.31 | 2.30 | 578 |
| ask the roomiest gap first, timed | 0.11 ± 0.07 | -0.33 | -0.77 | -1.20 | 97% | 0% | 3% | 11.9 s | 4.31 | 2.17 | 570 |
| ask everyone in range | 0.11 ± 0.07 | -1.31 | -2.72 | -4.14 | 97% | 0% | 3% | 12.5 s | 13.71 | 7.43 | 1846 |
| ask everyone in range, timed | 0.10 ± 0.07 | -0.92 | -1.93 | -2.94 | 97% | 0% | 3% | 12.1 s | 9.83 | 5.30 | 1322 |
| random asking (matched rate) | -0.97 ± 0.14 | -1.10 | -1.24 | -1.37 | 87% | 0% | 13% | 15.2 s | 1.35 | 0.62 | 175 |
| everything known for free | 0.52 ± 0.02 | 0.52 | 0.52 | 0.52 | 100% | 0% | 0% | 9.1 s | 0.00 | 0.00 | 0 |
| cheating rule (knows who is useful) | 0.28 ± 0.06 | 0.15 | 0.03 | -0.10 | 98% | 0% | 2% | 10.5 s | 1.01 | 1.01 | 165 |
| cheating rule, 2 s earlier | 0.19 ± 0.07 | 0.07 | -0.05 | -0.17 | 97% | 0% | 3% | 11.1 s | 0.97 | 0.96 | 159 |
| who-aware rule that sees only the hint | -0.53 ± 0.12 | -0.70 | -0.88 | -1.05 | 91% | 0% | 9% | 13.6 s | 1.73 | 0.89 | 230 |

## Condition 1 inside each crawl-speed band

| Queue speed | Everything known for free minus best never-ask |
|---|---|
| slow crawl, 0.5-1.0 m/s | +1.89 ± 0.26 |
| middle, 1.0-1.5 m/s | +1.55 ± 0.24 |
| faster, 1.5-2.0 m/s | +1.66 ± 0.24 |

## Condition 3 in detail: the cheating rule

| Cost | Best simple rule | Minus it | slow crawl, 0.5-1.0 m/s | middle, 1.0-1.5 m/s | faster, 1.5-2.0 m/s |
|---|---|---|---|---|---|
| 0.0767 | ask the roomiest gap first, timed | +0.49 ± 0.08 | +0.59 ± 0.13 | +0.40 ± 0.11 | +0.46 ± 0.15 |
| 0.1534 | ask the next car in turn | +0.76 ± 0.11 | +0.93 ± 0.21 | +0.61 ± 0.17 | +0.73 ± 0.20 |
| 0.2300 | ask the next car in turn | +0.86 ± 0.12 | +1.02 ± 0.21 | +0.71 ± 0.18 | +0.83 ± 0.21 |

## Reported only: the who-aware rule that sees only the hint

| Cost | Best simple rule | Minus it | slow crawl, 0.5-1.0 m/s | middle, 1.0-1.5 m/s | faster, 1.5-2.0 m/s |
|---|---|---|---|---|---|
| 0.0767 | ask the roomiest gap first, timed | -0.37 ± 0.11 | -0.34 ± 0.20 | -0.32 ± 0.18 | -0.45 ± 0.21 |
| 0.1534 | ask the next car in turn | -0.15 ± 0.12 | -0.05 ± 0.23 | -0.16 ± 0.19 | -0.24 ± 0.22 |
| 0.2300 | ask the next car in turn | -0.10 ± 0.13 | -0.01 ± 0.23 | -0.11 ± 0.19 | -0.18 ± 0.23 |
