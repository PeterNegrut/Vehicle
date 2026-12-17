# Plan

| Step | What | Status |
|---|---|---|
| 1 | Specification | Done |
| 2 | Estimator, declaration rule, sampler, validation | Done |
| 3 | End-to-end loop: simulation engine, greedy, information gain, replay page | Done |
| 4a | Cheap competitors, corner fixes, declaration threshold | Done |
| 4b | Strongest strategies, plus hybrid with corner escape, at a 99% threshold on fresh development seeds | Next |
| 4c | Lookup that picks a strategy from room size and noise, then a hybrid only if it beats that | |
| 5 | Main benchmark | |
| 6 | Wrong assumptions: softening constant, noise level, drift, outliers | |
| 7 | Demo and write-up. **The project is complete here** | |
| 8 | Optional: "what if" branching, lookahead, known obstacles, RL | |

Each step ends with an updated page in `docs/progress/`.

## Design decisions

- **Benchmark records store readings, not beliefs.** Beliefs are recomputed from
  readings. Replay pages are exported by Python with belief frames included, so
  the estimator is never rewritten in JavaScript.
- **Benchmarks are resumable.** Finished batches are saved and skipped on restart.
- **Random streams are separate** for the world, route, noise, planner and sampler.
- **Step 3 includes** the hybrid's two inputs (confidence and spread) in every
  replay, so its thresholds can be checked by eye before it is built.

Moving sources, uncertain robot position and multiple sources are separate projects.

## Step 4a findings

14 strategies in seven conditions, 200 shared worlds each, plus 300 worlds per condition for
the threshold study. Development seeds, exploratory. Summary in `results/step4_summary.json`.

- **Information gain averages 88.0%**, against 85.4% for sweep-then-approach, 83.8% for greedy
  and 82.8% for Thompson sampling held for 20 readings. Its lead comes from σ = 8. At σ = 4
  sweep-then-approach is level (-0.8 points, -4.8 to +3.3). At σ ≤ 1 Thompson is ahead by
  3.8 points (1.7 to 6.0).
- **Raising the declaration threshold from 90% to 99%** adds 3.8 points for information gain
  (2.9 to 4.7) and 1.6 for greedy (0.8 to 2.3), for fewer than 2 extra readings. Greedy's lead
  at σ ≤ 1 shrinks from 4.2 to 1.9 points. Information gain's lead at σ ≥ 4 is 14.9.
- **Corner escape** cuts timeouts with unused travel from 3.2% to 0.5% but adds only 0.5 points
  of success (0.0 to 1.1). Unused travel is a diagnostic, not a goal. The distant-target
  planner is dropped.
- **There are two kinds of stall** (45 of 1,400 information-gain searches). In 16 the estimate
  was already within 1.5 m of the light but the robot stayed far away: the hybrid rescued 9
  and the corner escape 2. In 29 it was lost: the corner escape rescued 8 and the hybrid 1.
  Combining them is the next candidate.
- **Two-state hybrid** (information gain, then approach): +0.6 points over information gain
  (-0.9 to +2.1). Not established.
- **Greedy must not park**: moving instead is worth 24.5 points. Random and nearest moves are
  equivalent within about 1.6 points.
- **Information gain is not the expensive option end to end.** At 30 m, σ = 4 it used 0.81 s
  per episode, against 1.31 s for greedy and 1.51 s for sweep-then-approach, because it skips
  most searches for the best estimate. Busy machine, so compare ratios only.

## Step 3 findings

Step 3 numbers: 400 paired episodes per condition on development seeds, not corrected
for multiple comparisons. Summary in `results/step3_summary.json`.

- **Information gain clearly wins when the signal is weak**: +18 points of success at
  20 m, σ = 8, +14 at 30 m, σ = 4, and +18 at 30 m, σ = 8. Greedy clearly wins at
  30 m, σ = 1 (6 points) and leans ahead at σ = 0.5 in every room.
- **The gap is timeouts, not wrong declarations.** Both planners' confidence is
  calibrated on their own routes, in all room sizes.
- **Numerical settings:** across seven tested conditions, finer grids and additional samples
  produced small average changes (about 1 point or less). Several individual conditions
  remain sensitive to numerical settings, and their effects require confirmation.
- **Information gain stalls in corners.** 106 of its 258 timeouts left travel unused. All of
  them, and all 198 episodes with five voluntary waits in a row, first did so in a corner.
  Staying really does score highest there, so more samples will not help.
- **In quiet rooms its problem is wrong declarations.** At σ = 0.5 and 1 it made 118, against
  59 for greedy, over 2,400 episodes each.
- **Picking a whole strategy per room gains nothing.** With 12 fresh-noise repeats in each
  of 60 rooms at 30 m, σ = 4, choosing per room on half the repeats and scoring on the
  other half gives 82.5%, against 81.9% for always using information gain. A hybrid has to
  earn its place by switching mid-search.
- **Greedy suffers most from distance.** At 30 m, σ = 4 it succeeds 88% of the time from
  the nearest third of starts and 62% from the farthest. Information gain: 85% and 77%.
- **The engine reproduces the pilot's success status and reading count** on all 4,800
  episodes when given its worlds and random draws (`experiments/migration.py`).

### Corrections

- The +14 points at 30 m, σ = 4 is on the high side. A second set of 400 worlds gave +5.
  Combined: +9.5 (95% interval +6.0 to +13.1).
- Five Step 3 result files came from uncommitted code: the four fresh-noise files and the
  30 m, σ = 8 fine-grid information-gain file. Rerun them before citing them formally.

- The "better of two" figures from Step 2 (96 to 100%) were mostly hindsight about sensor
  noise, not room for a hybrid. A first repeat study (`luck`) held the noise fixed and gave
  a misleading 94%, because greedy is nearly deterministic once the noise is fixed. The
  `noise` study replaced it.
- Step 2 reported that fixing the sampler turned 30 m, σ = 2 into a 4.3 point win for
  information gain. That was mostly luck. With the random-axis sampler it is 0.8 points,
  and in fresh worlds 0.5 to 1.3 points, all inconclusive.
- The first stratified sampler was unbiased on average but chose horizontal moves about
  50% more often than vertical ones in a symmetric position. Walking the grid by rows or
  columns at random fixes it.
