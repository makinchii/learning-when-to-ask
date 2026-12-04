# Dec 4 overnight search on the blind turn

## Stage A: scenes, hand-written rules

| Scene | Change | Knowing everything minus never asking | Asking everyone, free | Price where asking everyone stops paying | ...where the cheating rule stops | Gain at the middle price: cheating / honest who-aware / best two-line | Cheating rule minus best simple rule | Cheating rule's questions | Crashes never / everyone | |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | none | +0.48 ± 0.17 | +0.36 | 0.0150 | 0.269 | +0.29 / +0.35 / -0.28 at 0.060 | +0.29 ± 0.18 vs never ask (bold) | 0.7 an episode: truck 53%, lane 34%, east 7% | 14.0% / 4.4% |  |
| A1 | 1.5x hidden-lane traffic | +0.67 ± 0.17 | +0.55 | 0.0196 | 0.455 | +0.47 / +0.49 / -0.41 at 0.078 | +0.47 ± 0.18 vs never ask (bold) | 0.6 an episode: truck 42%, lane 48%, car 5% | 18.8% / 5.0% |  |
| A2 | waiting costs 3x | +0.25 ± 0.16 | +0.05 | 0.0022 | 0.028 | +0.03 / +0.13 / -0.10 at 0.009 | +0.03 ± 0.17 vs never ask (bold) | 0.7 an episode: truck 53%, lane 34%, east 7% | 14.0% / 4.4% |  |
| A3 | nobody changes their mind | +0.64 ± 0.17 | +0.56 | 0.0228 | 0.423 | +0.45 / +0.47 / -0.39 at 0.091 | +0.45 ± 0.17 vs never ask (bold) | 0.7 an episode: truck 53%, lane 32%, east 7% | 14.4% / 1.4% |  |
| A4 | always blind | +0.59 ± 0.18 | +0.51 | 0.0249 | 0.366 | +0.38 / +0.41 / -0.36 at 0.099 | +0.38 ± 0.18 vs never ask (bold) | 0.8 an episode: truck 55%, lane 32%, east 7% | 16.4% / 4.2% |  |
| A5 | twice the polite cars | +0.34 ± 0.14 | +0.20 | 0.0102 | 0.154 | +0.16 / +0.22 / -0.18 at 0.041 | +0.16 ± 0.15 vs never ask (bold) | 0.8 an episode: truck 45%, lane 42%, east 6% | 9.4% / 3.4% |  |
| A6 | A1 + A3 | +0.69 ± 0.09 | +0.60 | 0.0197 | 0.502 | +0.53 / +0.58 / -0.42 at 0.079 | +0.53 ± 0.08 vs never ask (cautious) | 0.6 an episode: truck 42%, lane 47%, car 5% | 1.0% / 2.0% | chosen (as a fill: did not qualify) |
| A7 | A1 + A3 + A4 | +0.86 ± 0.20 | +0.80 | 0.0325 | 0.579 | +0.61 / +0.63 / -0.55 at 0.130 | +0.61 ± 0.20 vs never ask (bold) | 0.7 an episode: truck 45%, lane 47% | 21.4% / 3.4% | chosen |

## Stage B: learners on tuning seeds

| Scene | Setup | Bar 1 crashes per crossing (learner / never) | Bar 2 | Bar 3 | Price | Minus never asking | Minus random at its rate | Minus best simple rule | Cheating rule minus it | Questions | Whom it asks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A7 | T1 | pass (1.9% / 1.7%) | pass | pass | 0.0649 | +0.38 ± 0.14 | +0.77 ± 0.08 | +0.35 ± 0.06 vs truck, then the first car in line | +0.64 | 3.1 | truck 66%, lane 23%, car 9% |
| | | | | | 0.1298 | +0.18 ± 0.14 | +0.88 ± 0.09 | +0.18 ± 0.14 vs never ask (bold) | +0.58 | 2.2 |  |
| | | | | | 0.2597 | -0.33 ± 0.15 | +0.20 ± 0.03 | -0.33 ± 0.15 vs never ask (bold) | +0.39 | 0.4 |  |
| A7 | T2 | pass (1.8% / 1.7%) | pass | pass | 0.0649 | +0.44 ± 0.14 | +0.84 ± 0.08 | +0.41 ± 0.06 vs truck, then the first car in line | +0.64 | 2.5 | truck 68%, lane 11%, car 18% |
| | | | | | 0.1298 | +0.21 ± 0.14 | +0.83 ± 0.08 | +0.21 ± 0.14 vs never ask (bold) | +0.58 | 1.9 |  |
| | | | | | 0.2597 | -0.12 ± 0.14 | +0.90 ± 0.09 | -0.12 ± 0.14 vs never ask (bold) | +0.39 | 1.6 |  |
| A7 | T3 | pass (2.1% / 1.7%) | FAIL | FAIL | 0.0649 | +0.33 ± 0.14 | +0.69 ± 0.09 | +0.29 ± 0.06 vs truck, then the first car in line | +0.64 | 4.2 | truck 67%, lane 12%, car 21% |
| | | | | | 0.1298 | +0.05 ± 0.14 | +0.88 ± 0.10 | +0.05 ± 0.14 vs never ask (bold) | +0.58 | 3.1 |  |
| | | | | | 0.2597 | -0.34 ± 0.15 | +0.21 ± 0.04 | -0.34 ± 0.15 vs never ask (bold) | +0.39 | 0.5 |  |
| A6 | T1 | pass (1.5% / 1.5%) | pass | pass | 0.0393 | +0.25 ± 0.13 | +0.28 ± 0.06 | +0.10 ± 0.04 vs ask the truck only | +0.43 | 2.6 | truck 89% |
| | | | | | 0.0787 | +0.18 ± 0.13 | +0.30 ± 0.05 | +0.18 ± 0.13 vs never ask (bold) | +0.52 | 1.5 |  |
| | | | | | 0.1574 | +0.03 ± 0.13 | +0.17 ± 0.04 | +0.03 ± 0.13 vs never ask (bold) | +0.42 | 0.6 |  |
| A6 | T2 | pass (1.5% / 1.5%) | pass | pass | 0.0393 | +0.37 ± 0.13 | +0.44 ± 0.06 | +0.23 ± 0.05 vs ask the truck only | +0.43 | 2.9 | truck 72%, car 20% |
| | | | | | 0.0787 | +0.24 ± 0.13 | +0.44 ± 0.06 | +0.24 ± 0.13 vs never ask (bold) | +0.52 | 2.0 |  |
| | | | | | 0.1574 | +0.03 ± 0.14 | +0.09 ± 0.03 | +0.03 ± 0.14 vs never ask (bold) | +0.42 | 0.3 |  |
| A6 | T3 | pass (1.5% / 1.5%) | FAIL | FAIL | 0.0393 | +0.23 ± 0.13 | +0.24 ± 0.05 | +0.08 ± 0.04 vs ask the truck only | +0.43 | 1.7 | truck 89% |
| | | | | | 0.0787 | +0.12 ± 0.13 | +0.23 ± 0.05 | +0.12 ± 0.13 vs never ask (bold) | +0.52 | 1.5 |  |
| | | | | | 0.1574 | +0.03 ± 0.14 | +0.12 ± 0.03 | +0.03 ± 0.14 vs never ask (bold) | +0.42 | 0.5 |  |

## Real test of A7/T2 on seeds 740,000+: PASS

| Scene | Setup | Bar 1 crashes per crossing (learner / never) | Bar 2 | Bar 3 | Price | Minus never asking | Minus random at its rate | Minus best simple rule | Cheating rule minus it | Questions | Whom it asks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A7 | T2 | pass (2.1% / 1.8%) | pass | pass | 0.0649 | +0.53 ± 0.14 | +0.76 ± 0.08 | +0.37 ± 0.06 vs truck, then the first car in line | +0.62 | 2.4 | truck 70%, lane 10%, car 18% |
| | | | | | 0.1298 | +0.32 ± 0.14 | +0.82 ± 0.08 | +0.32 ± 0.14 vs never ask (bold) | +0.70 | 1.8 |  |
| | | | | | 0.2597 | +0.03 ± 0.14 | +0.90 ± 0.09 | +0.03 ± 0.14 vs never ask (bold) | +0.52 | 1.5 |  |

