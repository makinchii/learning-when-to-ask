# Blind turn re-check: the careful driver waits at the line

Made by `scripts/check_turn.py`: 2,000 new episodes per rule (seeds 600,000+), hand-written rules only, run once. The check was written in `docs/DECISIONS.md` (Dec 1) before the run. Return is the mean ± 95% interval; differences are paired on the same episodes.

## Verdict: FAIL

| Condition | Result | |
|---|---|---|
| 1. Information is worth a lot (free full information beats the best never-ask rule by ≥ 0.30) | +0.52 ± 0.09 over never ask (bold) | **pass** |
| 2. The driver uses answers (asking everyone for free recovers ≥ 2/3 of that) | 23% | **fail** |
| 3. Who matters (cheating rule beats the best simple rule, interval above +0.05 at 2 of 3 costs; no neighbor gets over 70% of its questions) | +0.12 ± 0.06 at 0.0008; +0.15 ± 0.06 at 0.0016; +0.18 ± 0.06 at 0.0024. Questions: truck 46%, lane 32%, car 3%, west 7%, east 11% | **pass** |
| 4. When matters (cheating rule beats its own questions sent 2 s earlier, middle cost) | +0.23 ± 0.04 | **pass** |

Costs come from the formula: 25%, 50% and 75% of 0.0031, the cost at which the best simple asking rule (ask everyone) stops beating never asking.

## Every rule

| Rule | Return, free asking | At cost 0.0008 | At cost 0.0016 | At cost 0.0024 | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.42 ± 0.09 | -0.42 | -0.42 | -0.42 | 83% | 16% | 2% | 9.1 s | 0.00 | 0 |
| never ask (cautious) | -0.88 ± 0.07 | -0.88 | -0.88 | -0.88 | 70% | 5% | 24% | 18.7 s | 0.00 | 0 |
| ask the truck only | -0.52 ± 0.07 | -0.52 | -0.52 | -0.53 | 79% | 6% | 16% | 14.9 s | 2.58 | 360 |
| ask the hidden lane only | -0.67 ± 0.07 | -0.68 | -0.70 | -0.72 | 78% | 7% | 16% | 17.1 s | 10.28 | 2143 |
| ask the car it knows only | -0.80 ± 0.07 | -0.81 | -0.82 | -0.83 | 72% | 5% | 22% | 18.0 s | 12.31 | 1257 |
| ask west cross cars only | -0.76 ± 0.07 | -0.78 | -0.79 | -0.80 | 74% | 5% | 21% | 17.9 s | 14.89 | 1571 |
| ask east cross cars only | -0.72 ± 0.07 | -0.73 | -0.74 | -0.76 | 75% | 5% | 20% | 17.4 s | 14.45 | 1524 |
| ask everyone | -0.30 ± 0.07 | -0.33 | -0.36 | -0.39 | 85% | 7% | 8% | 13.2 s | 29.12 | 3843 |
| random asking (matched rate) | -0.86 ± 0.07 | -0.86 | -0.86 | -0.86 | 71% | 6% | 23% | 18.5 s | 0.72 | 100 |
| free full information | 0.10 ± 0.06 | 0.10 | 0.10 | 0.10 | 92% | 4% | 4% | 10.8 s | 0.00 | 0 |
| cheating rule (knows who is useful) | -0.21 ± 0.07 | -0.21 | -0.21 | -0.21 | 86% | 5% | 9% | 13.6 s | 0.52 | 96 |
| cheating rule, 2 s earlier | -0.44 ± 0.07 | -0.44 | -0.44 | -0.44 | 80% | 4% | 16% | 14.9 s | 0.52 | 92 |
| who-aware rule that cannot see the truth | -0.38 ± 0.08 | -0.38 | -0.38 | -0.38 | 84% | 9% | 8% | 13.0 s | 0.59 | 108 |

## Condition 1 inside each traffic level

| Traffic | Free full information minus best never-ask |
|---|---|
| heavy | +0.46 ± 0.15 |
| light | +0.53 ± 0.14 |
| medium | +0.58 ± 0.17 |

## Condition 3 in detail: the cheating rule

| Cost | Best simple rule | Minus it | heavy | light | medium |
|---|---|---|---|---|---|
| 0.0008 | ask everyone | +0.12 ± 0.06 | +0.10 ± 0.12 | +0.08 ± 0.07 | +0.19 ± 0.12 |
| 0.0016 | ask everyone | +0.15 ± 0.06 | +0.13 ± 0.12 | +0.10 ± 0.07 | +0.22 ± 0.13 |
| 0.0024 | ask everyone | +0.18 ± 0.06 | +0.17 ± 0.12 | +0.13 ± 0.07 | +0.25 ± 0.13 |

## Reported only: the who-aware rule that cannot see the truth

| Cost | Best simple rule | Minus it | heavy | light | medium |
|---|---|---|---|---|---|
| 0.0008 | ask everyone | -0.04 ± 0.07 | -0.03 ± 0.12 | -0.07 ± 0.09 | -0.03 ± 0.14 |
| 0.0016 | ask everyone | -0.01 ± 0.07 | -0.00 ± 0.12 | -0.04 ± 0.09 | -0.00 ± 0.14 |
| 0.0024 | ask everyone | +0.01 ± 0.07 | +0.03 ± 0.12 | -0.02 ± 0.09 | +0.03 ± 0.14 |

## Who the cheating rule asks

| Episodes | Share | Its questions |
|---|---|---|
| truck connected | 51% | truck 72%, lane 19%, car 3%, west 2%, east 4% |
| truck not connected | 49% | truck 0%, lane 55%, car 4%, west 17%, east 24% |

Free full information minus never asking, and what asking everyone recovers of it: truck connected: +0.46, 45%; truck not connected: +0.58, 5%.

# Blind turn re-check: the careful driver waits at the line, a crash priced at -50

Made by `scripts/check_turn.py`: 2,000 new episodes per rule (seeds 600,000+), hand-written rules only, run once. The check was written in `docs/DECISIONS.md` (Dec 1) before the run. Return is the mean ± 95% interval; differences are paired on the same episodes.

## Verdict: FAIL

| Condition | Result | |
|---|---|---|
| 1. Information is worth a lot (free full information beats the best never-ask rule by ≥ 0.30) | +1.68 ± 0.53 over never ask (cautious) | **pass** |
| 2. The driver uses answers (asking everyone for free recovers ≥ 2/3 of that) | -0% | **fail** |
| 3. Who matters (cheating rule beats the best simple rule, interval above +0.05 at 2 of 3 costs; no neighbor gets over 70% of its questions) | +0.85 ± 0.52 at 0.0176; +0.89 ± 0.52 at 0.0351; +0.94 ± 0.52 at 0.0527. Questions: truck 46%, lane 32%, car 3%, west 7%, east 11% | **fail** |
| 4. When matters (cheating rule beats its own questions sent 2 s earlier, middle cost) | +0.12 ± 0.27 | **fail** |

Costs come from the formula: 25%, 50% and 75% of 0.0702, the cost at which the best simple asking rule (ask the truck only) stops beating never asking.

## Every rule

| Rule | Return, free asking | At cost 0.0176 | At cost 0.0351 | At cost 0.0527 | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|---|---|---|
| never ask (bold) | -7.42 ± 0.81 | -7.42 | -7.42 | -7.42 | 83% | 16% | 2% | 9.1 s | 0.00 | 0 |
| never ask (cautious) | -3.34 ± 0.50 | -3.34 | -3.34 | -3.34 | 70% | 5% | 24% | 18.7 s | 0.00 | 0 |
| ask the truck only | -3.08 ± 0.52 | -3.15 | -3.21 | -3.27 | 79% | 6% | 16% | 14.9 s | 2.58 | 360 |
| ask the hidden lane only | -3.68 ± 0.55 | -4.06 | -4.44 | -4.81 | 78% | 7% | 16% | 17.1 s | 10.28 | 2143 |
| ask the car it knows only | -3.23 ± 0.50 | -3.45 | -3.67 | -3.89 | 72% | 5% | 22% | 18.0 s | 12.31 | 1257 |
| ask west cross cars only | -3.15 ± 0.50 | -3.42 | -3.70 | -3.98 | 74% | 5% | 21% | 17.9 s | 14.89 | 1571 |
| ask east cross cars only | -3.13 ± 0.50 | -3.39 | -3.66 | -3.93 | 75% | 5% | 20% | 17.4 s | 14.45 | 1524 |
| ask everyone | -3.34 ± 0.56 | -4.01 | -4.69 | -5.36 | 85% | 7% | 8% | 13.2 s | 29.12 | 3843 |
| random asking (matched rate) | -3.43 ± 0.51 | -3.44 | -3.46 | -3.48 | 71% | 6% | 23% | 18.5 s | 0.72 | 100 |
| free full information | -1.66 ± 0.43 | -1.66 | -1.66 | -1.66 | 92% | 4% | 4% | 10.8 s | 0.00 | 0 |
| cheating rule (knows who is useful) | -2.28 ± 0.47 | -2.30 | -2.32 | -2.33 | 86% | 5% | 9% | 13.6 s | 0.52 | 96 |
| cheating rule, 2 s earlier | -2.40 ± 0.45 | -2.42 | -2.43 | -2.45 | 80% | 4% | 16% | 14.9 s | 0.52 | 92 |
| who-aware rule that cannot see the truth | -4.27 ± 0.62 | -4.29 | -4.31 | -4.32 | 84% | 9% | 8% | 13.0 s | 0.59 | 108 |

## Condition 1 inside each traffic level

| Traffic | Free full information minus best never-ask |
|---|---|
| heavy | +1.65 ± 1.01 |
| light | +2.15 ± 0.65 |
| medium | +1.20 ± 1.03 |

## Condition 3 in detail: the cheating rule

| Cost | Best simple rule | Minus it | heavy | light | medium |
|---|---|---|---|---|---|
| 0.0176 | ask the truck only | +0.85 ± 0.52 | +0.46 ± 0.96 | +1.05 ± 0.70 | +1.09 ± 0.99 |
| 0.0351 | ask the truck only | +0.89 ± 0.52 | +0.52 ± 0.96 | +1.07 ± 0.70 | +1.14 ± 0.99 |
| 0.0527 | ask the truck only | +0.94 ± 0.52 | +0.58 ± 0.96 | +1.10 ± 0.70 | +1.19 ± 0.99 |

## Reported only: the who-aware rule that cannot see the truth

| Cost | Best simple rule | Minus it | heavy | light | medium |
|---|---|---|---|---|---|
| 0.0176 | ask the truck only | -1.14 ± 0.64 | -1.55 ± 1.13 | -0.46 ± 0.92 | -1.39 ± 1.25 |
| 0.0351 | ask the truck only | -1.10 ± 0.64 | -1.50 ± 1.13 | -0.44 ± 0.92 | -1.34 ± 1.25 |
| 0.0527 | ask the truck only | -1.05 ± 0.64 | -1.44 ± 1.13 | -0.41 ± 0.92 | -1.29 ± 1.25 |

## Who the cheating rule asks

| Episodes | Share | Its questions |
|---|---|---|
| truck connected | 51% | truck 72%, lane 19%, car 3%, west 2%, east 4% |
| truck not connected | 49% | truck 0%, lane 55%, car 4%, west 17%, east 24% |

Free full information minus never asking, and what asking everyone recovers of it: truck connected: +1.96, 13%; truck not connected: +1.38, -19%.
