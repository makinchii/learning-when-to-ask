# Request learner on the connected blind turn

Made by `scripts/eval_turn_ppo.py`: 1,000 new episodes (seeds 720,000+), crash −5, runs conn_s0, conn_s1, conn_s2 (score = mean over the runs), run once. Pass/fail written in `docs/DECISIONS.md` (Dec 2) before training. Differences are paired on the same episodes, mean ± 95% interval.

## Verdict: FAIL

| Bar | Result | |
|---|---|---|
| 1. Crashes no more than the careful driver that never asks | learner 4.7%, never asking 5.3% | **pass** |
| 2. Beats never asking and random asking at its own rate, 2 of 3 prices | 1 of 3 | **fail** |
| 3. Beats the best simple rule, 2 of 3 prices | 0 of 3 | **fail** |

| Price | Learner return | Minus never asking | Minus random at its rate | Minus best simple rule | Cheating rule minus best simple (reported) | Questions |
|---|---|---|---|---|---|---|
| 0.0057 | -0.187 | +0.238 ± 0.123 vs never ask (bold) | +0.169 ± 0.065 (rate 0.387) | -0.007 ± 0.046 vs ask everyone | +0.140 | 23.96 |
| 0.0115 | -0.347 | +0.078 ± 0.122 vs never ask (bold) | +0.258 ± 0.070 (rate 0.348) | -0.023 ± 0.047 vs ask everyone | +0.277 | 21.79 |
| 0.0172 | -0.483 | -0.058 ± 0.124 vs never ask (bold) | +0.271 ± 0.072 (rate 0.317) | -0.115 ± 0.080 vs ask the truck only | +0.313 | 20.07 |

Free asking (reported): learner +0.010, minus asking everyone +0.048 ± 0.047, free full information +0.065.

Whom it asks (three prices, all runs): truck 28%, lane 15%, car 24%, west 10%, east 23%.
