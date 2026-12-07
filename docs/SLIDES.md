# Slide outline, Dec 7 (draft for An to rewrite in their own words)

The talk is 3 minutes (An, Dec 6): use the three slides right below. The eight numbered slides
after them are the longer version, kept as the source of the numbers and as backup for
questions. Every number is from a saved run named at the end.

# The 3-minute version: three slides, about a minute each

## A. The question and the road (slides 1 and 2 below)
- Show: the picture of the blind turn, with the title on it.
- Say: a car has to turn left across a lane a truck is hiding. It can ask a neighbour what they
  see, but every question costs. Can it learn which neighbour to ask, and when?
- One breath on the setup: built on HighwayEnv; answers are truthful and arrive about a second
  later; the road was adjusted until missing information mattered, as the assignment says to.

## B. Two learned parts (slides 3 and 5 below)
- Show: the diagram. World model -> "crash risk if I go now" -> driver. Same model's state +
  the price -> request policy -> ask nobody, or one neighbour.
- Say: the driver goes when its world model puts the crash risk under 10%. A second policy,
  trained with PPO, only decides the questions.
- One number: with no questions, the world-model driver gets across as often as a driver that
  just goes (79% against 78%) with a seventh of the crashes (3.1% against 21.3%).
- One honest clause: only go-or-wait is the model's; the approach to the line is hand-written.

## C. One good question beats 28 (slides 6 and 7 below)
- Show: one small table, gain over never asking.

  | | Questions an episode | Gain |
  |---|---|---|
  | Ask everyone | 28 | +0.27 |
  | Random | 0.8 | +0.03 |
  | Best possible timing (peeks at the future) | 0.7 | +0.44 |
  | Learned policy (fresh episodes, lowest price) | 6.4 | +0.09 ± 0.07 |

- Say: how many questions matters less than which one and when. Then the learned policy's row.
- The Dec 6 run did not pass its test (1 of 3 checks: it beats random asking at 2 of 3 prices,
  never asking clearly at 1 of 3). The row above is from that test and sits on other episodes
  than the three rows over it. The passing result is the Dec 4 run with the
  hand-written driver (2.4 questions, +0.53 +/- 0.14 over never asking, +0.76 over random at the
  same budget, fresh episodes). That is on different prices and a different driver from the
  rows above, so if you show it, put it under a line and label it.
- Close with one limit: one road, and how much of the best possible the learned policy gets
  (about half on Dec 4; read tonight's share off the table).

# The longer version (source and backup)

The eight slides below were written for 8 to 10 minutes.
"Score" is the average over 1,000 episodes: +1 for getting across, -5 for a crash, -1 for running
out of time (30 s), -0.01 for every step spent waiting, minus what the questions cost.

## 1. Title: Learning When to Ask
- The question: can a connected car learn **which neighbour to ask, and when**, if every question costs?
- One line on the shape: a driver that uses a learned model of the road, and a second learned
  policy that only decides the questions.

## 2. The road: a blind left turn
- Picture needed (none exists yet for this road, see the end).
- The car has to turn left across a lane it cannot see: a truck blocks the view.
- It can ask one neighbour a step: the truck, the first car in the hidden lane, the car it
  already sees, or cars on the cross street. Answers are truthful, arrive 0.6 to 1.4 s later, and
  asking does not change what the other car does.
- Each question costs by the size of the answer. At the three prices tested a typical question
  costs about 0.02, 0.04 or 0.08 points, against +1 for getting across.
- Built on HighwayEnv (its roads, its `IDMVehicle` traffic).
- Say plainly: this is the changed road "A7" (1.5x traffic in the hidden lane, nobody changes
  their mind, always blind). The assignment says to adjust the scenario until missing information
  makes a measurable gap, and this is the road where it did.

## 3. Two models
- Diagram: what the car sees -> world model -> "how likely is a crash if I go now?" -> driver.
  Same world model's state + the price -> request policy (PPO) -> ask nobody, or one neighbour.
- Driver: goes when the world model puts the crash risk of going now under 10%. Three copies of
  the model, it listens to the most worried one.
- Request policy: only chooses while the driver is waiting. Trained with PPO, scored each episode
  against the same road with no questions.
- Say plainly: only the decision to go is the model's. The approach to the stop line is
  hand-written.

## 4. Does information matter here? (the assignment's first check)
- The model-based driver, 1,000 fresh episodes, asking free:

  | | Score | Gets across | Crashes | Runs out of time |
  |---|---|---|---|---|
  | Never asks | -0.41 | 79% | 3.1% | 18% |
  | Asks everyone | -0.10 | 84% | 0.4% | 16% |

- Asking is worth +0.31 +/- 0.08 and cuts crashes from 3.1% to 0.4%. About 28 questions an episode.
- So information helps, but asking everyone is expensive. That is the gap the request policy is for.

## 5. The driver on its own
- Same 1,000 episodes, nobody asks:

  | Driver | Score | Gets across | Crashes |
  |---|---|---|---|
  | Hand-written, bold (just goes) | -0.71 | 78% | 21.3% |
  | Hand-written, careful (waits to see) | -1.07 | 56% | 0.8% |
  | World-model driver | -0.41 | 79% | 3.1% |

- It crosses as often as the bold driver with a seventh of the crashes (+0.30 +/- 0.17 over it).
- Honest line: when both ask everyone, the careful hand-written driver still scores 0.21 higher.

## 6. Is there room for a smart asker?
- Three ways to ask, same 1,000 episodes, gain over never asking (asking free):

  | Rule | Questions an episode | Gain |
  |---|---|---|
  | Ask everyone | 28.2 | +0.27 |
  | Random, under one question | 0.8 | +0.03 |
  | "Cheating" rule: peeks at the future, asks only when the answer lets the car go safely | 0.7 | +0.44 |

- The point: **which question and when** is worth more than how many. One well-timed question
  beats 28.
- Whom the cheating rule asks: the first car in the hidden lane 52%, the truck 42%.
- Say plainly: these are tuning episodes, used to set the prices. The cheating rule is a ceiling,
  not something a real car could do.

## 7. The learned request policy
**The Dec 6 run is in and did not pass its test** (`python scripts/risk_learner.py report`;
numbers in the hindsight of the Dec 6 learner entry in `docs/DECISIONS.md`). What was planned if
it had passed: one table at the three
prices with the four baselines the assignment asks for: no questions, ask everyone, random at
the learner's own rate, the learned policy. Plus questions an episode, whom it asks, and how
much of the cheating rule's +0.4 it gets.

**If it is not in, or did not pass:** show the Dec 4 result, the same request policy with the
hand-written careful driver, 1,000 fresh episodes, three training runs:

| Price | Over never asking | Over random at its rate | Questions an episode |
|---|---|---|---|
| low (0.065) | +0.53 +/- 0.14 | +0.76 +/- 0.08 | 2.4 |
| middle (0.13) | +0.32 +/- 0.14 | +0.82 +/- 0.08 | 1.8 |
| high (0.26) | +0.03 +/- 0.14 | +0.90 +/- 0.09 | 1.5 |

- It asks less as the price goes up, and 70% of its questions go to the truck.
- At the low price it also beats the best hand-written rule (+0.37 +/- 0.06).
- Then say: the model-based driver and the request policy each work; trained together, the
  policy beat random asking but did not clearly beat never asking at 2 of 3 prices.

## 8. What I would tell the next person
- What holds: a learned driver that reads risk from a world model; a request policy that beats
  never asking and random asking at the same budget.
- Limits: one road, changed to make information matter. Only "go or wait" is model-based. The
  learned policy gets about half of what the cheating rule gets.
- How it was run: pass/fail written down before each run, real tests run once on unused episodes.
- One thing you learned that surprised you (yours to pick; candidates: timing beat volume on
  slide 6; a single neighbour's answer made the driver crash more, not less).

## Backup (only if asked)
- A full planner as the driver (plans whole wait-then-go sequences in the model): crept into the
  road, 44% crashes. Its scoring of "wait, then go" was the weak part.
- The other road: the busy right-turn lane, where the request policy also passed on HighwayEnv
  (+1.11 / +0.94 / +0.78 over never asking, no crashes) with a hand-written driver.

## Still missing for the deck
- A picture or short clip of the turn for slide 2. The env can draw itself; one clip of a
  never-asking episode next to a one-question episode would also carry slide 6.

## Where each number comes from
- Slides 4 and 5: `python scripts/risk_turn.py report runs/turn/risk_a7_worst.json` (seeds 46,000,000+).
- Slide 6: `python scripts/room_turn.py report runs/turn/room_a7.json` (tuning seeds 7,906,000+).
- Slide 7 fallback: `docs/RESULTS_turn_night.md`, the real test (seeds 740,000+).
- Backup: `docs/DECISIONS.md` Dec 6 (planner) and Nov 25/26 (lane), `CLAUDE.md` status.
