# Results, blind turn with the truck connected half the time

Made by `scripts/check_turn.py`: 2,000 new episodes per rule (seeds 300,000+), hand-written rules only, run once. The check was written in `docs/DECISIONS.md` (Nov 22) before the code. Return is the mean ± 95% interval; differences are paired on the same episodes.

## Verdict: FAIL

| Condition | Result | |
|---|---|---|
| 1. Information is worth a lot (free full information beats the best never-ask rule by ≥ 0.30) | +0.51 ± 0.09 over never ask (bold) | **pass** |
| 2. The driver uses answers (asking everyone for free recovers ≥ 2/3 of that) | 11% | **fail** |
| 3. Who matters (cheating rule beats the best simple rule, interval above +0.05 at 2 of 3 costs; no neighbor gets over 70% of its questions) | +0.05 ± 0.08 at 0.0004; +0.06 ± 0.08 at 0.0009; +0.08 ± 0.08 at 0.0013. Questions: truck 40%, lane 42%, car 5%, west 4%, east 9% | **fail** |
| 4. When matters (cheating rule beats its own questions sent 2 s earlier, middle cost) | +0.13 ± 0.04 | **pass** |

Costs come from the formula: 25%, 50% and 75% of 0.0017, the cost at which the best simple asking rule (ask everyone) stops beating never asking.

## Every rule

| Rule | Return, free asking | At cost 0.0004 | At cost 0.0009 | At cost 0.0013 | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.40 ± 0.09 | -0.40 | -0.40 | -0.40 | 83% | 16% | 1% | 9.1 s | 0.00 | 0 |
| never ask (cautious) | -0.66 ± 0.09 | -0.66 | -0.66 | -0.66 | 82% | 14% | 4% | 14.1 s | 0.00 | 0 |
| ask the truck only | -0.50 ± 0.09 | -0.50 | -0.50 | -0.50 | 83% | 12% | 5% | 12.9 s | 2.53 | 347 |
| ask the hidden lane only | -0.45 ± 0.09 | -0.45 | -0.46 | -0.46 | 85% | 12% | 4% | 13.2 s | 6.67 | 1396 |
| ask the car it knows only | -0.62 ± 0.09 | -0.62 | -0.62 | -0.63 | 82% | 14% | 4% | 13.8 s | 7.51 | 771 |
| ask west cross cars only | -0.64 ± 0.09 | -0.64 | -0.65 | -0.65 | 82% | 14% | 4% | 13.9 s | 10.17 | 1074 |
| ask east cross cars only | -0.62 ± 0.09 | -0.63 | -0.63 | -0.64 | 82% | 14% | 4% | 13.8 s | 10.12 | 1068 |
| ask everyone | -0.35 ± 0.08 | -0.36 | -0.37 | -0.39 | 85% | 11% | 4% | 11.9 s | 24.41 | 3230 |
| random asking (matched rate) | -0.66 ± 0.09 | -0.66 | -0.66 | -0.66 | 82% | 14% | 5% | 14.0 s | 0.65 | 89 |
| free full information | 0.10 ± 0.06 | 0.10 | 0.10 | 0.10 | 93% | 4% | 3% | 10.8 s | 0.00 | 0 |
| cheating rule (knows who is useful) | -0.31 ± 0.08 | -0.31 | -0.31 | -0.31 | 86% | 10% | 4% | 12.3 s | 0.58 | 111 |
| cheating rule, 2 s earlier | -0.45 ± 0.09 | -0.45 | -0.45 | -0.45 | 84% | 11% | 5% | 12.7 s | 0.58 | 108 |
| who-aware rule that cannot see the truth | -0.41 ± 0.09 | -0.41 | -0.41 | -0.41 | 85% | 12% | 3% | 11.9 s | 0.66 | 124 |

## Condition 1 inside each traffic level

| Traffic | Free full information minus best never-ask |
|---|---|
| heavy | +0.39 ± 0.15 |
| light | +0.52 ± 0.14 |
| medium | +0.61 ± 0.15 |

## Condition 3 in detail: the cheating rule

| Cost | Best simple rule | Minus it | heavy | light | medium |
|---|---|---|---|---|---|
| 0.0004 | ask everyone | +0.05 ± 0.08 | +0.03 ± 0.15 | +0.08 ± 0.11 | +0.04 ± 0.13 |
| 0.0009 | ask everyone | +0.06 ± 0.08 | +0.05 ± 0.15 | +0.09 ± 0.11 | +0.05 ± 0.13 |
| 0.0013 | ask everyone | +0.08 ± 0.08 | +0.06 ± 0.15 | +0.10 ± 0.11 | +0.07 ± 0.13 |

## Reported only: the who-aware rule that cannot see the truth

| Cost | Best simple rule | Minus it | heavy | light | medium |
|---|---|---|---|---|---|
| 0.0004 | ask everyone | -0.05 ± 0.07 | +0.00 ± 0.13 | -0.13 ± 0.11 | -0.01 ± 0.13 |
| 0.0009 | ask everyone | -0.03 ± 0.07 | +0.02 ± 0.13 | -0.12 ± 0.11 | +0.00 ± 0.13 |
| 0.0013 | ask everyone | -0.02 ± 0.07 | +0.03 ± 0.13 | -0.11 ± 0.11 | +0.01 ± 0.13 |

## Who the cheating rule asks

| Episodes | Share | Its questions |
|---|---|---|
| truck connected | 47% | truck 63%, lane 29%, car 4%, west 1%, east 4% |
| truck not connected | 53% | truck 0%, lane 63%, car 9%, west 10%, east 19% |

Free full information minus never asking, and what asking everyone recovers of it: truck connected: +0.53, 35%; truck not connected: +0.49, -12%.

## Reported only: the truck always connected (500 episodes, seeds 310,000+)

Information gap +0.46 ± 0.16; asking everyone recovers 13%; cheating rule minus best simple rule +0.01 ± 0.20 at 0.0005; +0.02 ± 0.20 at 0.0011; +0.04 ± 0.20 at 0.0016; its questions: truck 64%, lane 26%, car 5%, west 1%, east 4%.
