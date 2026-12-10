# How the project got here

The road in the paper and the README (A11b) is the fifth version of the blind left turn. This
page goes over the versions and methods that didn't work, where each one stopped, and what
changed because of it.

Every test below had its pass/fail checks written down and committed before it ran, and ran
once on episodes nothing else had used. A run that missed a check stopped there.

## The blind left turn, version by version

| Version | What it was | How it ended |
|---|---|---|
| A7 | A van stopped behind the truck, traffic on the cross street | Passed, but barely: the request policy met 1 of 3 checks on its first test (1,000 episodes) and 3 of 3 on a second, larger test of the same policies (4,000 episodes) |
| A8 | A7 with no cross traffic | Stopped three times: at the world model's check, at the driver's crash rate, then at the request policy's crash rate |
| A9 | A8 with cars waiting on the cross street that can see up the hidden lane | Stopped before training: nobody was worth asking except the truck |
| A10 | A9 with a question to the truck three times as expensive | Stopped before training, for the same reason |
| A11 | A8 with the problems found in A8 fixed | First run stopped at the driver's test. The second run (A11b) passed everything and is the reported road |

### A7: a busier turn

The driver went when its world model put the crash risk under 10%. Without questions it got
across in 79% of episodes, crashed in 3.1% and ran out of time in 18%. Free answers were worth
0.31 ± 0.08 to it, but it took about 27 questions an episode to get that.

The request policy's gain over never asking was small: 0.09 ± 0.07 at the lowest price on the
first test, which missed two checks, and 0.13 ± 0.04 on the second. It asked about six
questions an episode, and crashed in about 5% of crossings whether it asked or not. The
traffic was also hard to defend as a real intersection, so the work moved to a simpler road.

### A8: no cross traffic

Taking the cross traffic away should have made things easier. Instead it stopped three times:

1. **The world model's check.** Its ranking of safe and unsafe moments scored 0.783; the check
   asked for 0.80.
2. **The driver's crash rate.** With a 6% risk line the driver crashed in 6 of 966 crossings
   when asking everyone, against 0 of 981 for the careful hand-written driver.
3. **The request policy's crash rate.** With a stricter 4% line the driver passed. The request
   policy then beat never asking on tuning episodes, but crashed in 0.6% of crossings (50 of
   8,412) against 0.1% for never asking (1 of 818).

Replaying the crashes showed why. The van behind the truck hid part of the lane from the truck
itself, so the truck's "I see no car" only covered about 45 m, and a car there arrives in about
3 s while the turn takes 3 to 4 s. In nearly every crash the driver went on a truthful "no car"
from the truck and was hit by a car the truck couldn't see. Two message rules made it worse:
distances were cut off at 60 m, and a question into an empty lane got no answer at all.

The replays also showed why never asking looked so safe: that driver almost only crossed when
an oncoming driver slowed for it. A low crash rate bought by not crossing is a hard baseline
for anything that does cross.

### A9 and A10: someone else to ask

On A8 the policy asked the truck almost every time. To give it a reason to ask someone else,
A9 put a car at each cross-street stop line in half the episodes. Asking that car alone came
close to asking the truck alone (0.08 ± 0.05 worse) but was never better, so nothing was
trained. A10 made a question to the truck three times as expensive. Even then, asking the
waiting car never clearly beat both the truck and never asking, so again nothing was trained.

### A11 and A11b: the fixes

A11 is A8 with the three problems from the replays fixed: no van, distances reported in full,
and an empty lane that answers "no car". Its first run used a smaller world model (2,500
episodes) and stopped at the driver's test: the driver never crashed but waited so long that it
fell behind the bold driver (−0.20 ± 0.16, where the check needed the low end above −0.25).
The second run, A11b, used 4,000 episodes and passed every check.

One check changed along the way. Before A11 ran, the world model's check was narrowed from all
moments to the moments where the lane is hidden and no car is in view, because most of the
remaining errors were cars that nothing on the road could see. A11b's model scores 0.888 there
and 0.788 over all moments, which would still miss the old 0.80.

## Methods that didn't work

- **A full planner as the driver (A7).** Planning every move inside the world model crashed
  more when it had answers and gained nothing from them. The driver became the risk line: the
  world model only decides go or wait, and the approach to the line is hand-written.
- **Teaching the request policy from the peeking rule (A7).** Starting the policy as a copy of
  the rule that peeks at the future, then training it further, met 1 of 4 tuning checks and did
  no better than training from scratch. Its test was never run.
- **Model-based drivers on the right-turn lane.** A planner at the level of the pedals finished
  2 to 4 points behind the hand-written driver, and a planner that chose whole manoeuvres 0.7
  behind. Neither crashed, but neither passed, so the right-turn lane kept its hand-written
  driver (see the README).

## What carried over

On every version, the request policy learned how often to ask and whom was cheapest to ask,
usually the truck. On none did it learn to choose between neighbors who know different things.
That's the main open question.
