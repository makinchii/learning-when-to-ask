# Pitch outline, Dec 7 (draft for An to rewrite in their own words)

The format (professor's email, Dec 6): science-fair style. A booth with your laptop for 25
minutes, other groups walking around, and a **5-minute pitch for the professor** when he comes
by, on the main results. There are no slides: the pitch walks down the talk page
(`docs/talk/index.html`). The eight numbered slides further down are the older, longer version,
kept as the source of the numbers and as backup for questions.

## Setting up the booth
- Open `docs/talk/index.html` from disk (no internet needed) and go full screen (F11).
- The replay at the top starts over by itself, so leave it running for people walking up.
  Space pauses, R restarts, S switches between 1x and 2x. "The research" at the bottom right
  jumps down to the rest.
- If it opens paused, the laptop has "reduce motion" switched on: press Space.
- Plug in the charger and turn off screen sleep.
- Checked at a laptop-sized window (1440 x 790 and 1646 x 920): the replay fits one screen.

## The 5-minute pitch, section by section of the page

### 1. The replay: the question (about 45 s)
- Point: the same recorded episode, three ways. Only the questions change.
- Say: the car has to turn left across a lane a truck hides. It can ask a neighbour what they
  see, but every question costs. No questions: it waits. Asks everyone: 53 questions, and the
  bill eats the gain. One well-timed question: across in 10 seconds.
- The question of the project: can it learn which neighbour to ask, and when?
- One clause: the third pane is a rule that peeks at the future. It is the ceiling, not
  something a real car could do.

### 2. Two learned parts (about 45 s)
- Point: the diagram. The two shaded boxes are the learned parts.
- Say: the driver goes when its world model puts the crash risk of going now under 10%. A
  second policy, trained with PPO, only decides the questions. Built on HighwayEnv.
- One honest clause: only go-or-wait is the model's; the approach to the line is hand-written.

### 3. The driver on its own: main result one (about 1 min)
- Point: the three-row table.
- Say: with nobody asking, the world-model driver gets across as often as a driver that just
  goes (79% against 78%) with a seventh of the crashes (3.1% against 21.3%).
- On score it beats the better hand-written driver by +0.30 +/- 0.17, on 1,000 fresh episodes.

### 4. What an answer is worth: main result two (about 1 min)
- Point: the two-row table, then the chart under it.
- Say: free answers are worth +0.31 +/- 0.08 and cut crashes from 3.1% to 0.4%, but that takes
  about 27 questions an episode. At the prices tested, asking everyone scores below never
  asking.
- The line that stays on top is the peeking rule: under one question an episode. How many
  questions matters less than which one, and when.

### 5. The learned request policy: where it stands (about 1 min)
- Point: the first sentence and the "Where this stands" box.
- Say what passed: with the hand-written careful driver, on fresh episodes, the learned policy
  beats never asking by +0.53 +/- 0.14 and random asking at the same rate by +0.76 +/- 0.08,
  with 2.4 questions an episode.
- Say what did not: trained against the world-model driver it passed on tuning episodes and met
  1 of 3 checks on its one final test. It beats random asking, but never asking clearly at only
  one price (+0.09 +/- 0.07 with 6.4 questions).
- Why, in one line (measured Dec 6): it learned how much to ask, not when. Its questions land
  on the right moment about as often as chance would put them there.
- **Tonight's run (fill in from the morning report, or drop this bullet):** a policy first shown
  when the peeking rule asks, then trained on. If you mention it, say in the same breath that
  it was trained with a teacher that sees the future and tested without one.

### 6. Limits and what is next (about 30 s)
- One road, adjusted until missing information mattered, as the assignment says to.
- Each learned part works; together they have not passed yet.
- How it was run: pass/fail written down before each run, final tests run once on unused
  episodes.
- Next: teaching the policy when to ask. (The professor's email mentions extending projects
  into CS 297/298; this is the open part.)

## For people walking by (30 seconds)
- Let one loop of the replay play. "Same road, same traffic. The only thing that changes is
  what the car asks. One question at the right moment beats 53."
- If they stay: section 3's table, then section 5's box.

## Questions the professor may ask (answers are in the longer version below)
- Why this road? Slide 2: the changed road "A7", and why.
- Is the driver really model-based? Slides 3 and 5: go-or-wait is; the approach is not.
- Why did the learner miss? Section 5 above, and the Dec 6 hindsight in `docs/DECISIONS.md`.
- What else was tried? Backup: the full planner as a driver, and the busy right-turn lane.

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
