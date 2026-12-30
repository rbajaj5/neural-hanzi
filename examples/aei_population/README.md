# Does a population learn to hand off a tray using local sensing alone?

**Only under some assumptions.** With independent false alarms on 0.10% of
unsupported sensor checks, the hybrid reached **97.68%** mean adoption.
Reducing that rate to 0.01% put local sensing at **95.48%**. Even then,
only **35.43%** of robots kept using local sensing throughout the last
100 rounds. A stable aggregate can hide frequent changes by individuals.

**AEI** stands for Ravi Bajaj's proposed *Artificially Efficient Intelligentsia*.
Here it describes a population of simulated givers that copy one another's
handoff strategies. **Juche** (J) is shorthand for relying on the giver's
own sensor when deciding to release. The receiver still participates.
These names have no role in the equations. The model concerns one engineering
decision and makes no inference about societies or political systems.

![Two adoption curves and a table comparing persistence at three scales](results/adoption.png)

## What persisted?

Each row covers 128 independent populations, each with 15 fixed teams of
16 givers. Except in the closed controls below, each giver redraws
its policy uniformly with probability 0.002 per round after imitation.
The main window is rounds 3,901 through 4,000, inclusive.

| Policy and setting | Robots | Teams | Populations | Mean share |
|---|---:|---:|---:|---:|
| J, baseline | 0% | 0% | 0/128 | 1.18% |
| Hybrid, baseline | 47.20% | 60.94% | 107/128 | 97.68% |
| J, tenfold fewer false alarms | 35.43% | 45.31% | 71/128 | 95.48% |
| J, persistent false alarms | 39.95% | 51.46% | 86/128 | 96.56% |
| J, 80% late receipts | 61.92% | 76.46% | 123/128 | 98.84% |
| J, neutral copying | 1.49% | 1.88% | 2/128 | 33.53% |

* **Microscopic** counts givers using the policy in every round of the window.
* **Mesoscopic** counts teams with at least 13 of 16 using it in every round.
  The identities of those 13 can change.
* **Macroscopic** counts runs with at least 216 of 240 using it in every round.
  Mean share averages over all givers, rounds and runs without a threshold.

The thresholds and window are modeling choices. The first two columns
average fractions over runs. The third counts runs. For J the 95% Wilson
interval for sustained population dominance is 0–2.91% at baseline and
46.82–63.79% with tenfold fewer false alarms. Uncertainty describes simulation
variation conditional on the inputs. Replaying four physical seeds does
not create additional independent physical evidence.

At round 1,000 the corresponding J shares over the preceding 100 rounds
were 1.40% and 95.48%. With more accurate sensors, every run reached
unanimous J at least once by round 4,000, but **zero** kept unanimity
throughout the final window. Allowing exploration makes permanent fixation
impossible almost surely. Even from unanimity the probability that all
240 choose that same policy in the next round is only
`(1 - 0.002 × 2/3)^240`. Independent redraws can reach every configuration.

**Turn exploration off** and unanimity is absorbing. At baseline all
128 runs fixed on the hybrid (median first hit at round 91). With tenfold
fewer false alarms all 128 fixed on J (median 166). Under neutral copying
with exploration off, J, receipt and hybrid fixed in 38, 53 and 37 runs by
round 4,000. These counts describe these runs. No policy is guaranteed
to win from a mixed start.

## Why the ranking changes

The [original experiment](../tray_handoff/README.md) compares timeout and
receipt rules. [handoff.py](handoff.py) replays the [ownership ledger](../tray_handoff/protocol.py)
against all [32 archived episodes](../tray_handoff/evidence/summary.json)
and checks release time, abort, retention, completion and unsupported release.
The 16 receipt-policy traces supply matched clocks for the new comparisons.
A premature timeout could itself prevent a later grasp, so timeout outcomes
would give biased clocks. Each trace receives equal weight at baseline.

| Rule | Completion | Premature release | Mean hold | Expected score |
|---|---:|---:|---:|---:|
| J · first positive local check | 74.6769% | 0.91621% | 3.556 s | 0.34539 |
| C · matching support receipt | 75.0000% | 0% | 4.098 s | 0.34025 |
| H · receipt or two consecutive checks after waiting | 74.9998% | 0.000774% | 3.748 s | 0.37516 |

* **J** ignores receipts and checks every 0.2 s from 1.4 through 6.0 s
  after issue. **C** uses the original queue-aware rule. **H** takes a
  matching receipt immediately or starts local checks at 1.8 s and releases
  on two consecutive positive readings. Its earliest local release is 2.0 s.
  Every rule retains the tray if still unresolved at the 6 s deadline.
  As in the original logs, an aborted hold costs the full 7.5 s.
* The logged support commitment marks when support becomes stable. Only
  the sensor generator and outcome scorer see that time. The modeled sensor
  misses 5% of supported readings. Before support it fires spuriously on
  0.10% of checks at baseline. The 1.4 s start, checking interval and error
  rates are hypothetical. A release before commitment counts as premature,
  a later or simultaneous release as successful. No new contact physics,
  physical drops or hardware reliability were measured.
* Score per attempt is **completion − 5 × premature release − 0.1 × hold seconds**.
  The first two terms use binary indicators. The weights are illustrative.
  J saves 0.192 s against H at baseline, but its higher release risk costs
  more than that saving. Across a missed grasp J has 24 chances to fire early.
  With independent errors its probability of doing so is
  `1 − (1 − 0.001)^24`, about 2.37%.
* [audit.py](audit.py) locates a J/H **expected-score crossover** at about
  **0.03544%** false alarms per unsupported check with the other baseline
  assumptions fixed. This is a numerical root of the reward difference.
  At 0.035%, J averaged 52.16% in rounds 901–1,000 and sustained 90% in
  only 11/128 runs. A payoff advantage alone does not establish dominance.

**Error dependence matters.** In the persistent-alarm control one Bernoulli
draw determines every pre-support reading on an attempt. The per-check
false-positive probability is still 0.10%. J loses its repeated opportunities
for independent errors and H loses the benefit of requiring two independent
positives. Both now release prematurely on 0.05% of attempts, and J is faster.
The late-receipt control instead changes the profile weights to 10% timely,
5% late grasp, 80% late receipt and 5% failed grasp. This also changes the
prevalence of failed and late grasps.

## How policies spread

[simulate.py](simulate.py) starts with a random permutation of 80 J, 80 C
and 80 H givers. Each round every giver picks another member of its team with
probability 0.9 or a uniformly chosen giver outside its team otherwise.
For a peer's score minus its own score equal to Δ, the giver copies with
probability `1 / (1 + exp(−4Δ))`. Everyone updates simultaneously, then
exploration occurs. Neutral copying replaces 4 by zero.

The primary comparisons integrate over all sensor outcomes with a
two-state recurrence for consecutive readings. These expected scores
are fixed within a scenario. Agents interact through imitation. Neither
the receiver's behavior nor the handoff payoff changes with policy frequency.
The experiment tests how a specified tradeoff spreads through a population.
It cannot establish that collective intelligence emerged.

For a check with imperfect feedback, each team independently scores all
policies on a fresh panel of the same 16 archived clocks every round,
sampling sensor outcomes independently across policies. The observer's team
scores both policies in each comparison. The final J share was 1.54% at
baseline and 95.20% with more accurate sensors. [Independent sensor replay](check_sensors.py)
also checks the expected scores using 16 million simulated attempts per
policy on the original 16 clocks, with common sensor draws for J and H.

**Collective efficiency.** Weighting each rule by its population share on a
fresh attempt, the baseline expected score rose from 0.35360 to 0.37441.
Mean hold fell from 3.800 to 3.750 s and premature release fell from 0.306%
to 0.0116%. Under the more accurate sensor the score rose while premature
release increased from 0.031% to 0.088%. The score rewards speed as well
as successful transfers. [Population calculations](results/audit.txt)

## Reproduction and evidence

Source revision [2731b25](https://github.com/rbajaj5/neural-hanzi/commit/2731b258a6b8a467b56a35e0b9749a63a368b502).
The CPU run used Python 3.12.16 and NumPy 2.3.5. Only the plot requires
Matplotlib (3.10.8 here). Run from this directory in a checkout with the
sibling tray example. No model downloads or GPU required.

```bash
(cd ../tray_handoff && python -m unittest -v test_protocol)
python -m unittest -v test_aei
python simulate.py --jobs 4 --out run_outputs/replay
for f in summary.csv payoffs.csv; do cmp "results/$f" "run_outputs/replay/$f"; done
for f in replicates.csv.gz paths.csv.gz; do
  gzip -dc "run_outputs/replay/$f" | cmp - <(gzip -dc "results/$f")
done
python check_sensors.py
python audit.py
python plot.py
```

Use Bash for the compressed file comparisons. The last two commands
inspect the committed results and regenerate the figure. The sensor
check and simulation use different random streams. The 20 scenarios use
matched random streams where population sizes agree, with a separate
stream for noisy feedback. Do not pool scenarios or checkpoints as
independent replicates.

* [Design and seeds](results/design.json) and [policy outcomes](results/payoffs.csv)
  include changes to costs, group mixing, population size, sensor errors and starts.
* [Summary](results/summary.csv) contains means, between-run standard errors
  and Wilson intervals for run counts. Every scenario runs for 1,000 rounds,
  with ten extended to 4,000. Each checkpoint uses the last 100 rounds.
* [Replicates](results/replicates.csv.gz) contains the per-run metrics.
  `new_adopters` is persistence among those initially using another rule.
  `first_unanimous` is −1 if never reached. `unanimous` requires all 100 rounds.
  `group_sd` measures variation across time-averaged team shares.
  `switch_rate` is the population-wide proportion changing policy per round.
* [Trajectories](results/paths.csv.gz) record means and 10th/90th percentiles
  across runs every ten rounds. [Sensor check](results/sensor_check.txt)
  reports simulation standard errors on fixed inputs.
