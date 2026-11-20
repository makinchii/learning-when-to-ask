# Results

Made by `scripts/report.py` from the final sweep: 1,000 new episodes (seeds 100,000+) per policy and cost level. Return is the mean ± 95% interval.

### Cost 0.0

| Policy | Return | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.49 ± 0.14 | 81% | 17% | 2% | 8.9 s | 0.0 | 0 |
| never ask (cautious) | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| hand-written rule | -0.27 ± 0.10 | 84% | 7% | 10% | 12.0 s | 6.8 | 1288 |
| free full information | 0.11 ± 0.08 | 92% | 4% | 3% | 10.5 s | 0.0 | 0 |
| world-model planner, never asks | -1.12 ± 0.15 | 74% | 22% | 3% | 14.4 s | 0.0 | 0 |
| driver, never asks | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, ask everyone | -0.20 ± 0.11 | 87% | 9% | 4% | 10.7 s | 56.8 | 7947 |
| driver, truck only | -0.32 ± 0.12 | 85% | 10% | 5% | 11.4 s | 4.3 | 692 |
| driver, random (matched rate) | -0.22 ± 0.11 | 87% | 9% | 4% | 11.7 s | 32.7 | 4473 |
| driver, one-step world-model rule | -0.40 ± 0.12 | 84% | 11% | 5% | 12.1 s | 3.4 | 511 |
| driver, PPO (3 seeds) | -0.16 ± 0.06, seed sd 0.04 | 88% | 9% | 3% | 11.1 s | 31.1 | 4414 |

### Cost 0.05

| Policy | Return | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.49 ± 0.14 | 81% | 17% | 2% | 8.9 s | 0.0 | 0 |
| never ask (cautious) | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| hand-written rule | -0.92 ± 0.13 | 84% | 7% | 10% | 12.0 s | 6.8 | 1288 |
| free full information | 0.11 ± 0.08 | 92% | 4% | 3% | 10.5 s | 0.0 | 0 |
| world-model planner, never asks | -1.18 ± 0.15 | 73% | 24% | 3% | 14.5 s | 0.0 | 0 |
| driver, never asks | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, ask everyone | -4.17 ± 0.20 | 87% | 9% | 4% | 10.7 s | 56.8 | 7947 |
| driver, truck only | -0.66 ± 0.12 | 85% | 10% | 5% | 11.4 s | 4.3 | 692 |
| driver, random (matched rate) | -1.27 ± 0.13 | 85% | 11% | 4% | 12.7 s | 12.5 | 1759 |
| driver, one-step world-model rule | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, PPO (3 seeds) | -1.32 ± 0.09, seed sd 0.13 | 84% | 12% | 5% | 12.9 s | 12.8 | 1706 |

### Cost 0.1

| Policy | Return | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.49 ± 0.14 | 81% | 17% | 2% | 8.9 s | 0.0 | 0 |
| never ask (cautious) | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| hand-written rule | -1.56 ± 0.16 | 84% | 7% | 10% | 12.0 s | 6.8 | 1288 |
| free full information | 0.11 ± 0.08 | 92% | 4% | 3% | 10.5 s | 0.0 | 0 |
| world-model planner, never asks | -1.11 ± 0.15 | 75% | 23% | 3% | 14.4 s | 0.0 | 0 |
| driver, never asks | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, ask everyone | -8.15 ± 0.33 | 87% | 9% | 4% | 10.7 s | 56.8 | 7947 |
| driver, truck only | -1.01 ± 0.12 | 85% | 10% | 5% | 11.4 s | 4.3 | 692 |
| driver, random (matched rate) | -0.81 ± 0.13 | 82% | 12% | 6% | 13.7 s | 1.6 | 227 |
| driver, one-step world-model rule | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, PPO (3 seeds) | -0.88 ± 0.08, seed sd 0.08 | 81% | 14% | 6% | 13.8 s | 1.7 | 219 |

### Cost 0.2

| Policy | Return | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.49 ± 0.14 | 81% | 17% | 2% | 8.9 s | 0.0 | 0 |
| never ask (cautious) | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| hand-written rule | -2.85 ± 0.24 | 84% | 7% | 10% | 12.0 s | 6.8 | 1288 |
| free full information | 0.11 ± 0.08 | 92% | 4% | 3% | 10.5 s | 0.0 | 0 |
| world-model planner, never asks | -1.12 ± 0.15 | 74% | 22% | 3% | 14.3 s | 0.0 | 0 |
| driver, never asks | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, ask everyone | -16.09 ± 0.62 | 87% | 9% | 4% | 10.7 s | 56.8 | 7947 |
| driver, truck only | -1.70 ± 0.13 | 85% | 10% | 5% | 11.4 s | 4.3 | 692 |
| driver, random (matched rate) | -0.76 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.3 | 44 |
| driver, one-step world-model rule | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, PPO (3 seeds) | -0.75 ± 0.08, seed sd 0.03 | 80% | 14% | 6% | 13.8 s | 0.3 | 42 |

### Cost 0.5

| Policy | Return | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.49 ± 0.14 | 81% | 17% | 2% | 8.9 s | 0.0 | 0 |
| never ask (cautious) | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| hand-written rule | -6.71 ± 0.49 | 84% | 7% | 10% | 12.0 s | 6.8 | 1288 |
| free full information | 0.11 ± 0.08 | 92% | 4% | 3% | 10.5 s | 0.0 | 0 |
| world-model planner, never asks | -1.20 ± 0.16 | 73% | 24% | 3% | 14.4 s | 0.0 | 0 |
| driver, never asks | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, ask everyone | -39.93 ± 1.49 | 87% | 9% | 4% | 10.7 s | 56.8 | 7947 |
| driver, truck only | -3.78 ± 0.18 | 85% | 10% | 5% | 11.4 s | 4.3 | 692 |
| driver, random (matched rate) | -0.73 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.1 | 10 |
| driver, one-step world-model rule | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, PPO (3 seeds) | -0.73 ± 0.08, seed sd 0.03 | 80% | 14% | 6% | 13.9 s | 0.1 | 12 |

### Cost 1.0

| Policy | Return | Success | Crash | Timeout | Time to arrive | Requests | Bits |
|---|---|---|---|---|---|---|---|
| never ask (bold) | -0.49 ± 0.14 | 81% | 17% | 2% | 8.9 s | 0.0 | 0 |
| never ask (cautious) | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| hand-written rule | -13.15 ± 0.92 | 84% | 7% | 10% | 12.0 s | 6.8 | 1288 |
| free full information | 0.11 ± 0.08 | 92% | 4% | 3% | 10.5 s | 0.0 | 0 |
| world-model planner, never asks | -1.25 ± 0.16 | 72% | 24% | 4% | 14.8 s | 0.0 | 0 |
| driver, never asks | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, ask everyone | -79.67 ± 2.95 | 87% | 9% | 4% | 10.7 s | 56.8 | 7947 |
| driver, truck only | -7.24 ± 0.27 | 85% | 10% | 5% | 11.4 s | 4.3 | 692 |
| driver, random (matched rate) | -0.70 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 3 |
| driver, one-step world-model rule | -0.68 ± 0.13 | 80% | 14% | 6% | 13.9 s | 0.0 | 0 |
| driver, PPO (3 seeds) | -0.72 ± 0.08, seed sd 0.01 | 80% | 14% | 6% | 13.9 s | 0.0 | 5 |

### Who is asked (share of requests) and when (seconds before committing)

| Policy | Cost | truck | lane | car | west | east | Median s before commit | Within 2 s before | Within 2 s if spread evenly |
|---|---|---|---|---|---|---|---|---|---|
| driver, one-step world-model rule | 0.0 | 27% | 23% | 18% | 9% | 23% | 1.2 | 71% | 34% |
| driver, PPO (3 seeds) | 0.0 | 32% | 26% | 12% | 13% | 16% | 4.2 | 28% | 28% |
| driver, one-step world-model rule | 0.05 | 0% | 0% | 100% | 0% | 0% | 2.8 | 0% | 9% |
| driver, PPO (3 seeds) | 0.05 | 33% | 17% | 15% | 17% | 19% | 3.4 | 37% | 25% |

### Stress tests at cost 0.05: return by traffic density and reply delay

| Policy | light | medium | heavy | delay 0.6–0.8 s | delay 1.0–1.4 s |
|---|---|---|---|---|---|
| never ask (bold) | -0.07 | -0.51 | -0.87 | -0.44 | -0.52 |
| never ask (cautious) | -0.26 | -0.58 | -1.16 | -0.55 | -0.77 |
| hand-written rule | -0.16 | -0.97 | -1.58 | -0.91 | -0.92 |
| free full information | 0.45 | 0.20 | -0.29 | 0.21 | 0.05 |
| world-model planner, never asks | -0.67 | -1.40 | -1.47 | -1.18 | -1.19 |
| driver, never asks | -0.26 | -0.58 | -1.16 | -0.55 | -0.77 |
| driver, ask everyone | -2.72 | -4.26 | -5.48 | -4.00 | -4.30 |
| driver, truck only | -0.04 | -0.63 | -1.29 | -0.64 | -0.68 |
| driver, random (matched rate) | -0.59 | -1.42 | -1.79 | -1.17 | -1.34 |
| driver, one-step world-model rule | -0.26 | -0.58 | -1.17 | -0.55 | -0.77 |
| driver, PPO (3 seeds) | -0.57 | -1.37 | -1.98 | -1.19 | -1.41 |
