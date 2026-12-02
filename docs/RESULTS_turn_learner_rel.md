# Request learner on the connected blind turn

Made by `scripts/eval_turn_ppo.py`: 1,000 new episodes (seeds 730,000+), crash −5, runs rel_s0, rel_s1, rel_s2 (score = mean over the runs), run once. Pass/fail written in `docs/DECISIONS.md` (Dec 2) before training. Differences are paired on the same episodes, mean ± 95% interval.

## Verdict: FAIL

| Bar | Result | |
|---|---|---|
| 1. Crashes no more than the careful driver that never asks | learner 3.8%, never asking 6.0% | **pass** |
| 2. Beats never asking and random asking at its own rate, 2 of 3 prices | 1 of 3 | **fail** |
| 3. Beats the best simple rule, 2 of 3 prices | 0 of 3 | **fail** |

| Price | Learner return | Minus never asking | Minus random at its rate | Minus best simple rule | Cheating rule minus best simple (reported) | Questions |
|---|---|---|---|---|---|---|
| 0.0057 | -0.101 | +0.247 ± 0.123 vs never ask (bold) | +0.183 ± 0.059 (rate 0.389) | -0.024 ± 0.046 vs ask everyone | +0.106 | 23.82 |
| 0.0115 | -0.254 | +0.094 ± 0.124 vs never ask (bold) | +0.239 ± 0.067 (rate 0.323) | -0.034 ± 0.046 vs ask everyone | +0.240 | 20.11 |
| 0.0172 | -0.367 | -0.019 ± 0.124 vs never ask (bold) | +0.270 ± 0.068 (rate 0.290) | -0.043 ± 0.076 vs ask the truck only | +0.337 | 18.25 |

Free asking (reported): learner +0.091, minus asking everyone +0.029 ± 0.042, free full information +0.129.

Whom it asks (three prices, all runs): truck 28%, lane 12%, car 22%, west 15%, east 23%.
