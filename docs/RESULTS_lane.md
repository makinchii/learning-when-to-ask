# Results, right-turn lane, second version

Made by `scripts/check_lane.py`: 2,000 new episodes per rule (seeds 430,000+), hand-written rules only, run once. Return is the mean ± 95% interval; differences are paired on the same episodes.

## Verdict: FAIL

| Condition | Result | |
|---|---|---|
| 1. Information is worth a lot (everything known for free beats the best never-ask rule by ≥ 0.30) | +1.01 ± 0.35 over "never ask: window, roomiest gap first" | **pass** |
| 2. Asking everyone for free recovers ≥ 2/3 of that | 73% | **pass** |
| 3. Who matters (cheating rule beats the best simple rule, interval above +0.05 at 2 of 3 costs; no position over 70% of its questions) | +0.40 ± 0.28 at 0.0246; +0.53 ± 0.28 at 0.0492; +0.58 ± 0.29 at 0.0738. Questions: beside 24%, 1 ahead 8%, 2 ahead 6%, 3 ahead 18%, 4 ahead 9%, 5 ahead 3%, 6 ahead 2%, 7 ahead 3%, 8 ahead 25% | **pass** |
| 4. When matters (cheating rule beats its own questions sent 2 s earlier, middle cost) | -0.05 ± 0.00 | **fail** |

Costs: 25%, 50% and 75% of 0.0984, where the best simple asking rule (ask the next car in turn) stops beating never asking.

## Every rule

| Rule | Return, free asking | Made the turn | Crash | Missed | Time to the turn | Delay caused to others | Got in early / at the window | Questions | Bits |
|---|---|---|---|---|---|---|---|---|---|
| never ask: join the back early | -7.73 ± 0.16 | 100% | 0% | 0% | 174 s | 1 s | 100% / 0% | 0.0 | 0 |
| never ask: window, test each gap in turn | -5.76 ± 0.31 | 100% | 0% | 0% | 92 s | 43 s | 0% / 100% | 0.0 | 0 |
| never ask: window, roomiest gap first | -5.58 ± 0.36 | 100% | 0% | 0% | 88 s | 43 s | 0% / 100% | 0.0 | 0 |
| never ask: join the back if the queue reaches the window | -7.75 ± 0.17 | 100% | 0% | 0% | 173 s | 2 s | 71% / 29% | 0.0 | 0 |
| never ask: force a gap | -54.25 ± 2.15 | 49% | 51% | 0% | 94 s | 3 s | 0% / 49% | 0.0 | 0 |
| ask the next car in turn | -5.18 ± 0.30 | 100% | 0% | 0% | 89 s | 35 s | 0% / 100% | 3.3 | 411 |
| ask the roomiest gap first | -4.96 ± 0.28 | 100% | 0% | 0% | 89 s | 30 s | 0% / 100% | 6.2 | 825 |
| ask everyone in range | -4.85 ± 0.26 | 100% | 0% | 0% | 91 s | 26 s | 0% / 100% | 13.5 | 1771 |
| random asking (matched rate) | -5.60 ± 0.36 | 100% | 0% | 0% | 88 s | 44 s | 0% / 100% | 1.0 | 117 |
| everything known for free | -4.58 ± 0.15 | 100% | 0% | 0% | 94 s | 18 s | 0% / 100% | 0.0 | 0 |
| cheating rule (knows who is useful) | -4.69 ± 0.23 | 100% | 0% | 0% | 91 s | 23 s | 0% / 100% | 1.8 | 291 |
| cheating rule, 2 s earlier | -4.69 ± 0.23 | 100% | 0% | 0% | 91 s | 23 s | 0% / 100% | 1.2 | 190 |

## By queue length

| Queue | Condition 1 gap | Who matters at 0.0246 | Who matters at 0.0492 | Who matters at 0.0738 |
|---|---|---|---|---|
| short queue, under 25 cars | +0.18 ± 0.16 | +0.15 ± 0.14 | +0.21 ± 0.14 | +0.13 ± 0.13 |
| middle, 25-41 cars | +1.56 ± 0.84 | +0.50 ± 0.61 | +0.67 ± 0.61 | +1.06 ± 0.69 |
| long, 42 or more | +1.31 ± 0.64 | +0.57 ± 0.57 | +0.73 ± 0.57 | +0.57 ± 0.54 |
