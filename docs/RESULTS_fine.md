# Results, second cost grid

Made by `scripts/report.py fine`: 1,000 new episodes (seeds 100,000+) per policy and cost level. Return is the mean ± 95% interval.

### Cost 0.0

| Policy | Return | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.49 ± 0.14 | 81% | 17% | 2% | 8.9 s | 0.0 | 0 |
| never ask (cautious) | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| hand-written rule | -0.27 ± 0.10 | 84% | 7% | 10% | 12.0 s | 6.8 | 1288 |
| free full information | 0.11 ± 0.08 | 92% | 4% | 3% | 10.5 s | 0.0 | 0 |
| driver, never asks | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, ask everyone | -0.20 ± 0.11 | 87% | 9% | 4% | 10.7 s | 56.8 | 7947 |
| driver, truck only | -0.32 ± 0.12 | 85% | 10% | 5% | 11.4 s | 4.3 | 692 |
| driver, random (matched rate) | -0.23 ± 0.11 | 87% | 9% | 4% | 11.8 s | 30.7 | 4214 |
| driver, one-step world-model rule | -0.40 ± 0.12 | 84% | 11% | 5% | 12.1 s | 3.4 | 511 |
| driver, PPO (3 seeds) | -0.20 ± 0.06, seed sd 0.08 | 88% | 9% | 3% | 11.3 s | 28.7 | 3692 |

### Cost 0.005

| Policy | Return | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.49 ± 0.14 | 81% | 17% | 2% | 8.9 s | 0.0 | 0 |
| never ask (cautious) | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| hand-written rule | -0.34 ± 0.11 | 84% | 7% | 10% | 12.0 s | 6.8 | 1288 |
| free full information | 0.11 ± 0.08 | 92% | 4% | 3% | 10.5 s | 0.0 | 0 |
| driver, never asks | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, ask everyone | -0.60 ± 0.11 | 87% | 9% | 4% | 10.7 s | 56.8 | 7947 |
| driver, truck only | -0.35 ± 0.12 | 85% | 10% | 5% | 11.4 s | 4.3 | 692 |
| driver, random (matched rate) | -0.40 ± 0.11 | 88% | 9% | 3% | 11.9 s | 28.6 | 3933 |
| driver, one-step world-model rule | -0.60 ± 0.13 | 82% | 13% | 6% | 13.5 s | 1.9 | 272 |
| driver, PPO (3 seeds) | -0.35 ± 0.07, seed sd 0.00 | 88% | 9% | 3% | 11.1 s | 26.9 | 3475 |

### Cost 0.01

| Policy | Return | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.49 ± 0.14 | 81% | 17% | 2% | 8.9 s | 0.0 | 0 |
| never ask (cautious) | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| hand-written rule | -0.40 ± 0.11 | 84% | 7% | 10% | 12.0 s | 6.8 | 1288 |
| free full information | 0.11 ± 0.08 | 92% | 4% | 3% | 10.5 s | 0.0 | 0 |
| driver, never asks | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, ask everyone | -0.99 ± 0.12 | 87% | 9% | 4% | 10.7 s | 56.8 | 7947 |
| driver, truck only | -0.39 ± 0.12 | 85% | 10% | 5% | 11.4 s | 4.3 | 692 |
| driver, random (matched rate) | -0.61 ± 0.11 | 87% | 9% | 3% | 12.1 s | 26.2 | 3616 |
| driver, one-step world-model rule | -0.65 ± 0.13 | 81% | 13% | 6% | 13.8 s | 0.5 | 62 |
| driver, PPO (3 seeds) | -0.48 ± 0.07, seed sd 0.04 | 88% | 9% | 3% | 11.2 s | 24.1 | 3113 |

### Cost 0.02

| Policy | Return | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.49 ± 0.14 | 81% | 17% | 2% | 8.9 s | 0.0 | 0 |
| never ask (cautious) | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| hand-written rule | -0.53 ± 0.11 | 84% | 7% | 10% | 12.0 s | 6.8 | 1288 |
| free full information | 0.11 ± 0.08 | 92% | 4% | 3% | 10.5 s | 0.0 | 0 |
| driver, never asks | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, ask everyone | -1.79 ± 0.14 | 87% | 9% | 4% | 10.7 s | 56.8 | 7947 |
| driver, truck only | -0.46 ± 0.12 | 85% | 10% | 5% | 11.4 s | 4.3 | 692 |
| driver, random (matched rate) | -0.92 ± 0.12 | 87% | 10% | 4% | 12.1 s | 23.0 | 3179 |
| driver, one-step world-model rule | -0.67 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 5 |
| driver, PPO (3 seeds) | -0.77 ± 0.07, seed sd 0.13 | 87% | 9% | 4% | 11.1 s | 21.4 | 2767 |

### Cost 0.03

| Policy | Return | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.49 ± 0.14 | 81% | 17% | 2% | 8.9 s | 0.0 | 0 |
| never ask (cautious) | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| hand-written rule | -0.66 ± 0.12 | 84% | 7% | 10% | 12.0 s | 6.8 | 1288 |
| free full information | 0.11 ± 0.08 | 92% | 4% | 3% | 10.5 s | 0.0 | 0 |
| driver, never asks | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, ask everyone | -2.58 ± 0.16 | 87% | 9% | 4% | 10.7 s | 56.8 | 7947 |
| driver, truck only | -0.52 ± 0.12 | 85% | 10% | 5% | 11.4 s | 4.3 | 692 |
| driver, random (matched rate) | -1.08 ± 0.12 | 87% | 9% | 3% | 12.3 s | 19.6 | 2721 |
| driver, one-step world-model rule | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 1 |
| driver, PPO (3 seeds) | -0.90 ± 0.08, seed sd 0.09 | 88% | 9% | 3% | 11.3 s | 18.1 | 2357 |

### Cost 0.05

| Policy | Return | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.49 ± 0.14 | 81% | 17% | 2% | 8.9 s | 0.0 | 0 |
| never ask (cautious) | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| hand-written rule | -0.92 ± 0.13 | 84% | 7% | 10% | 12.0 s | 6.8 | 1288 |
| free full information | 0.11 ± 0.08 | 92% | 4% | 3% | 10.5 s | 0.0 | 0 |
| driver, never asks | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, ask everyone | -4.17 ± 0.20 | 87% | 9% | 4% | 10.7 s | 56.8 | 7947 |
| driver, truck only | -0.66 ± 0.12 | 85% | 10% | 5% | 11.4 s | 4.3 | 692 |
| driver, random (matched rate) | -1.33 ± 0.13 | 85% | 11% | 4% | 12.6 s | 13.2 | 1849 |
| driver, one-step world-model rule | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, PPO (3 seeds) | -1.12 ± 0.08, seed sd 0.17 | 86% | 10% | 4% | 11.6 s | 12.4 | 1650 |

### Who is asked (share of requests) and when (seconds before committing)

| Policy | Cost | truck | lane | car | west | east | Median s before commit | Within 2 s before | Within 2 s if spread evenly |
|---|---|---|---|---|---|---|---|---|---|
| driver, one-step world-model rule | 0.01 | 0% | 8% | 91% | 0% | 1% | 1.6 | 58% | 19% |
| driver, PPO (3 seeds) | 0.01 | 26% | 12% | 13% | 19% | 29% | 4.4 | 28% | 29% |
| driver, one-step world-model rule | 0.02 | 0% | 6% | 94% | 0% | 0% | 2.0 | 54% | 11% |
| driver, PPO (3 seeds) | 0.02 | 27% | 12% | 14% | 21% | 26% | 4.2 | 29% | 29% |
| driver, one-step world-model rule | 0.03 | 0% | 8% | 92% | 0% | 0% | 2.0 | 55% | 10% |
| driver, PPO (3 seeds) | 0.03 | 28% | 11% | 13% | 23% | 25% | 4.4 | 29% | 29% |

### Stress tests at cost 0.02: return by traffic density and reply delay

| Policy | light | medium | heavy | delay 0.6–0.8 s | delay 1.0–1.4 s |
|---|---|---|---|---|---|
| never ask (bold) | -0.07 | -0.51 | -0.87 | -0.44 | -0.52 |
| never ask (cautious) | -0.26 | -0.58 | -1.16 | -0.55 | -0.77 |
| hand-written rule | 0.12 | -0.59 | -1.09 | -0.49 | -0.55 |
| free full information | 0.45 | 0.20 | -0.29 | 0.21 | 0.05 |
| driver, never asks | -0.26 | -0.58 | -1.16 | -0.55 | -0.77 |
| driver, ask everyone | -0.89 | -1.90 | -2.55 | -1.68 | -1.86 |
| driver, truck only | 0.13 | -0.42 | -1.04 | -0.42 | -0.48 |
| driver, random (matched rate) | -0.36 | -1.01 | -1.37 | -0.90 | -0.93 |
| driver, one-step world-model rule | -0.26 | -0.56 | -1.17 | -0.55 | -0.76 |
| driver, PPO (3 seeds) | -0.15 | -0.76 | -1.38 | -0.68 | -0.84 |

### Pre-registered check: PPO minus baseline, same test episodes (mean ± 95% interval)

| Cost | vs. truck only | vs. random at PPO's rate | Pass | vs. one-step rule | vs. never ask |
|---|---|---|---|---|---|
| 0.01 | -0.09 ± 0.11 | +0.14 ± 0.11 | no | +0.17 ± 0.14 | +0.20 ± 0.14 |
| 0.02 | -0.32 ± 0.11 | +0.15 ± 0.12 | no | -0.10 ± 0.14 | -0.10 ± 0.14 |
| 0.03 | -0.38 ± 0.11 | +0.18 ± 0.12 | no | -0.23 ± 0.15 | -0.23 ± 0.15 |

PPO passes at 0 of 3 costs: **fail** overall.
