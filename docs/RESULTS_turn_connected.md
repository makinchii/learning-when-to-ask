# Blind turn, every car and the truck connected

Made by `scripts/check_turn.py`: 2,000 new episodes per rule (seeds 700,000+), hand-written rules only, run once. The check was written in `docs/DECISIONS.md` (Dec 2) before the run. Return is the mean ± 95% interval; differences are paired on the same episodes.

## Verdict: PASS

| Condition | Result | |
|---|---|---|
| 1. Information is worth a lot (free full information beats the best never-ask rule by ≥ 0.30) | +0.46 ± 0.08 over never ask (bold) | **pass** |
| 2. The driver uses answers (asking everyone for free recovers ≥ 2/3 of that) | 84% | **pass** |
| 3. Who matters (cheating rule beats the best simple rule, interval above +0.05 at 2 of 3 costs; no neighbor gets over 70% of its questions) | +0.12 ± 0.04 at 0.0057; +0.26 ± 0.04 at 0.0115; +0.31 ± 0.06 at 0.0172. Questions: truck 52%, lane 34%, car 4%, west 2%, east 8% | **pass** |
| 4. When matters (cheating rule beats its own questions sent 2 s earlier, middle cost) | +0.31 ± 0.05 | **pass** |

Costs come from the formula: 25%, 50% and 75% of 0.0229, the cost at which the best simple asking rule (ask the truck only) stops beating never asking.

## Every rule

| Rule | Return, free asking | At cost 0.0057 | At cost 0.0115 | At cost 0.0172 | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.37 ± 0.09 | -0.37 | -0.37 | -0.37 | 83% | 14% | 2% | 9.2 s | 0.00 | 0 |
| never ask (cautious) | -0.92 ± 0.07 | -0.92 | -0.92 | -0.92 | 69% | 6% | 26% | 18.6 s | 0.00 | 0 |
| ask the truck only | -0.23 ± 0.07 | -0.27 | -0.30 | -0.34 | 84% | 4% | 11% | 12.8 s | 3.66 | 600 |
| ask the hidden lane only | -0.49 ± 0.07 | -0.58 | -0.66 | -0.75 | 81% | 6% | 13% | 15.8 s | 6.91 | 1493 |
| ask the car it knows only | -0.75 ± 0.07 | -0.82 | -0.88 | -0.94 | 73% | 5% | 22% | 17.5 s | 10.62 | 1107 |
| ask west cross cars only | -0.73 ± 0.07 | -0.81 | -0.88 | -0.96 | 74% | 5% | 21% | 17.2 s | 12.00 | 1346 |
| ask east cross cars only | -0.62 ± 0.07 | -0.69 | -0.77 | -0.84 | 77% | 5% | 18% | 16.3 s | 11.54 | 1284 |
| ask everyone | 0.02 ± 0.06 | -0.13 | -0.27 | -0.42 | 91% | 4% | 5% | 11.4 s | 17.83 | 2551 |
| random asking (matched rate) | -0.81 ± 0.07 | -0.82 | -0.83 | -0.84 | 73% | 6% | 22% | 18.1 s | 1.14 | 172 |
| free full information | 0.09 ± 0.06 | 0.09 | 0.09 | 0.09 | 92% | 4% | 4% | 10.9 s | 0.00 | 0 |
| cheating rule (knows who is useful) | -0.00 ± 0.06 | -0.01 | -0.02 | -0.02 | 90% | 4% | 6% | 11.7 s | 0.71 | 131 |
| cheating rule, 2 s earlier | -0.31 ± 0.07 | -0.32 | -0.32 | -0.33 | 82% | 4% | 14% | 12.9 s | 0.71 | 130 |
| who-aware rule that cannot see the truth | 0.03 ± 0.06 | 0.02 | 0.01 | 0.00 | 90% | 4% | 5% | 11.2 s | 0.76 | 141 |

## Condition 1 inside each traffic level

| Traffic | Free full information minus best never-ask |
|---|---|
| heavy | +0.37 ± 0.14 |
| light | +0.41 ± 0.13 |
| medium | +0.62 ± 0.16 |

## Condition 3 in detail: the cheating rule

| Cost | Best simple rule | Minus it | heavy | light | medium |
|---|---|---|---|---|---|
| 0.0057 | ask everyone | +0.12 ± 0.04 | +0.17 ± 0.08 | +0.05 ± 0.06 | +0.13 ± 0.07 |
| 0.0115 | ask everyone | +0.26 ± 0.04 | +0.34 ± 0.08 | +0.14 ± 0.06 | +0.28 ± 0.08 |
| 0.0172 | ask the truck only | +0.31 ± 0.06 | +0.48 ± 0.11 | +0.13 ± 0.08 | +0.31 ± 0.10 |

## Reported only: the who-aware rule that cannot see the truth

| Cost | Best simple rule | Minus it | heavy | light | medium |
|---|---|---|---|---|---|
| 0.0057 | ask everyone | +0.15 ± 0.04 | +0.20 ± 0.07 | +0.07 ± 0.06 | +0.17 ± 0.08 |
| 0.0115 | ask everyone | +0.28 ± 0.04 | +0.37 ± 0.08 | +0.15 ± 0.06 | +0.32 ± 0.08 |
| 0.0172 | ask the truck only | +0.34 ± 0.06 | +0.51 ± 0.11 | +0.15 ± 0.08 | +0.35 ± 0.11 |

## Who the cheating rule asks

| Episodes | Share | Its questions |
|---|---|---|
| truck connected | 100% | truck 52%, lane 34%, car 4%, west 2%, east 8% |

Free full information minus never asking, and what asking everyone recovers of it: truck connected: +0.46, 84%.

# Blind turn, every car and the truck connected, a crash priced at -50

Made by `scripts/check_turn.py`: 2,000 new episodes per rule (seeds 700,000+), hand-written rules only, run once. The check was written in `docs/DECISIONS.md` (Dec 2) before the run. Return is the mean ± 95% interval; differences are paired on the same episodes.

## Verdict: FAIL

| Condition | Result | |
|---|---|---|
| 1. Information is worth a lot (free full information beats the best never-ask rule by ≥ 0.30) | +1.78 ± 0.56 over never ask (cautious) | **fail** |
| 2. The driver uses answers (asking everyone for free recovers ≥ 2/3 of that) | 87% | **pass** |
| 3. Who matters (cheating rule beats the best simple rule, interval above +0.05 at 2 of 3 costs; no neighbor gets over 70% of its questions) | +0.73 ± 0.44 at 0.0493; +0.96 ± 0.44 at 0.0987; +1.19 ± 0.44 at 0.1480. Questions: truck 52%, lane 34%, car 4%, west 2%, east 8% | **fail** |
| 4. When matters (cheating rule beats its own questions sent 2 s earlier, middle cost) | +0.37 ± 0.37 | **pass** |

Costs come from the formula: 25%, 50% and 75% of 0.1974, the cost at which the best simple asking rule (ask the truck only) stops beating never asking.

## Every rule

| Rule | Return, free asking | At cost 0.0493 | At cost 0.0987 | At cost 0.1480 | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|---|---|---|
| never ask (bold) | -6.90 ± 0.78 | -6.90 | -6.90 | -6.90 | 83% | 14% | 2% | 9.2 s | 0.00 | 0 |
| never ask (cautious) | -3.44 ± 0.51 | -3.44 | -3.44 | -3.44 | 69% | 6% | 26% | 18.6 s | 0.00 | 0 |
| ask the truck only | -2.26 ± 0.46 | -2.55 | -2.85 | -3.15 | 84% | 4% | 11% | 12.8 s | 3.66 | 600 |
| ask the hidden lane only | -3.17 ± 0.53 | -3.91 | -4.64 | -5.38 | 81% | 6% | 13% | 15.8 s | 6.91 | 1493 |
| ask the car it knows only | -3.09 ± 0.49 | -3.64 | -4.19 | -4.73 | 73% | 5% | 22% | 17.5 s | 10.62 | 1107 |
| ask west cross cars only | -3.09 ± 0.50 | -3.75 | -4.42 | -5.08 | 74% | 5% | 21% | 17.2 s | 12.00 | 1346 |
| ask east cross cars only | -3.00 ± 0.50 | -3.64 | -4.27 | -4.90 | 77% | 5% | 18% | 16.3 s | 11.54 | 1284 |
| ask everyone | -1.89 ± 0.45 | -3.15 | -4.41 | -5.67 | 91% | 4% | 5% | 11.4 s | 17.83 | 2551 |
| random asking (matched rate) | -3.33 ± 0.51 | -3.41 | -3.50 | -3.58 | 73% | 6% | 22% | 18.1 s | 1.14 | 172 |
| free full information | -1.66 ± 0.43 | -1.66 | -1.66 | -1.66 | 92% | 4% | 4% | 10.9 s | 0.00 | 0 |
| cheating rule (knows who is useful) | -1.76 ± 0.43 | -1.82 | -1.89 | -1.95 | 90% | 4% | 6% | 11.7 s | 0.71 | 131 |
| cheating rule, 2 s earlier | -2.13 ± 0.44 | -2.20 | -2.26 | -2.32 | 82% | 4% | 14% | 12.9 s | 0.71 | 130 |
| who-aware rule that cannot see the truth | -1.86 ± 0.45 | -1.93 | -2.00 | -2.07 | 90% | 4% | 5% | 11.2 s | 0.76 | 141 |

## Condition 1 inside each traffic level

| Traffic | Free full information minus best never-ask |
|---|---|
| heavy | +0.89 ± 0.96 |
| light | +2.65 ± 0.99 |
| medium | +1.85 ± 0.98 |

## Condition 3 in detail: the cheating rule

| Cost | Best simple rule | Minus it | heavy | light | medium |
|---|---|---|---|---|---|
| 0.0493 | ask the truck only | +0.73 ± 0.44 | +1.01 ± 0.81 | +0.48 ± 0.68 | +0.68 ± 0.78 |
| 0.0987 | ask the truck only | +0.96 ± 0.44 | +1.35 ± 0.81 | +0.59 ± 0.68 | +0.93 ± 0.78 |
| 0.1480 | ask the truck only | +1.19 ± 0.44 | +1.68 ± 0.81 | +0.70 ± 0.68 | +1.17 ± 0.78 |

## Reported only: the who-aware rule that cannot see the truth

| Cost | Best simple rule | Minus it | heavy | light | medium |
|---|---|---|---|---|---|
| 0.0493 | ask the truck only | +0.62 ± 0.46 | +0.85 ± 0.82 | +0.35 ± 0.68 | +0.65 ± 0.85 |
| 0.0987 | ask the truck only | +0.85 ± 0.46 | +1.17 ± 0.83 | +0.46 ± 0.68 | +0.89 ± 0.85 |
| 0.1480 | ask the truck only | +1.07 ± 0.46 | +1.50 ± 0.83 | +0.57 ± 0.68 | +1.13 ± 0.85 |

## Who the cheating rule asks

| Episodes | Share | Its questions |
|---|---|---|
| truck connected | 100% | truck 52%, lane 34%, car 4%, west 2%, east 8% |

Free full information minus never asking, and what asking everyone recovers of it: truck connected: +1.78, 87%.
