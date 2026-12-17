# Plan

| Step | What | Status |
|---|---|---|
| 1 | Specification | Done |
| 2 | Estimator, declaration rule, sampler, validation | Done |
| 3 | End-to-end loop: simulation engine, greedy, information gain, replay page | Done |
| 4a | Cheap competitors, corner fixes, declaration threshold | Done |
| 4b | Hybrids against a frozen lookup, at 99% on fresh development seeds ([protocol](STEP4B_PROTOCOL.md)) | Done. No hybrid promoted |
| 5 | Main benchmark at 99%, after clean reruns of the 17 files in `results/needs_rerun.json` | Next |
| 6 | Wrong assumptions: softening constant, noise level, drift, outliers | |
| 7 | Demo and write-up. **The project is complete here** | |
| 8 | Optional: "what if" branching, lookahead, known obstacles, RL | |

Each step ends with an updated page in `docs/progress/`.

Alongside the research: the interactive sandbox (`python -m sandbox`). Its first journey, from dragging
the light to replaying a race, is complete and tested. Manual control, branching, obstacles and
learned strategies wait until that has been used and reviewed. Sandbox rooms are chosen by hand, so
they are never evidence about which strategy is better.

## Design decisions

- **Benchmark records store readings, not beliefs.** Beliefs are recomputed from
  readings. Replay pages are exported by Python with belief frames included, so
  the estimator is never rewritten in JavaScript.
- **Benchmarks are resumable.** Finished batches are saved and skipped on restart.
- **Random streams are separate** for the world, route, noise, planner and sampler.
- **Step 3 includes** the hybrid's two inputs (confidence and spread) in every
  replay, so its thresholds can be checked by eye before it is built.

Moving sources, uncertain robot position and multiple sources are separate projects.

## Step 4b findings

400 shared development seeds (9000 to 9399) in ten conditions, 28,000 episodes, protocol
committed first (`68edae8`). At 99% unless stated. Summary in `results/step4b_summary.json`.

| Strategy | Success | Wrong | Timeout | Penalized travel | Readings | Seconds per episode: mean, p95 |
|---|---|---|---|---|---|---|
| Triggered recovery | 94.0 | 0.2 | 5.8 | 40.1% | 79 | 0.28, 0.98 |
| Hybrid + corner escape | 93.8 | 0.3 | 6.0 | 39.1% | 78 | 0.48, 1.84 |
| Existing hybrid | 93.2 | 0.3 | 6.5 | 39.3% | 79 | 0.48, 2.05 |
| Lookup | 93.2 | 0.3 | 6.5 | 41.2% | 82 | 0.25, 0.92 |
| Information gain | 92.9 | 0.2 | 6.9 | 40.4% | 81 | 0.28, 0.99 |
| Sweep, then approach | 91.9 | 0.2 | 7.9 | 47.3% | 96 | 0.41, 1.68 |
| Thompson hold 20 | 89.8 | 0.4 | 9.8 | 46.6% | 93 | 0.18, 0.68 |
| Greedy | 89.1 | 0.3 | 10.7 | 42.4% | 87 | 0.33, 1.41 |

- **No hybrid is promoted.** Against the lookup, with 98.33% intervals, all three are
  practically equivalent on success and penalized travel:

| Hybrid | Success, points | Penalized travel, % of budget | Computation |
|---|---|---|---|
| Triggered recovery | +0.80 (+0.25 to +1.38) | -1.12 (-1.84 to -0.38) | 1.11x |
| Hybrid + corner escape | +0.62 (0.00 to +1.27) | -2.09 (-2.82 to -1.32) | 1.91x |
| Existing hybrid | +0.03 (-0.62 to +0.68) | -1.94 (-2.69 to -1.14) | 1.94x |

- **The lookup does not beat always using information gain** (+0.28, -0.20 to +0.75). At 99%
  every strategy is within about 0.6 points at σ ≤ 1. Thompson's earlier lead there came mostly from
  others declaring too soon.
- **Triggered recovery is the cheapest real improvement.** It adds 1.07 points to information gain
  (0.75 to 1.43) at the same computation, which is below the 2-point margin. It fired in 174 of
  4,000 searches by 99%. Approaching rescued 17 of 28 that would have failed, leaving a corner
  29 of 87, and three searches were made worse.
- **99% is enough.** From 90% to 99% every strategy gains 2.4 to 4.4 points. The median cost is 1
  reading, and the 95th percentile 3 to 7. From 99% to 99.9% no planner gains measurably, at 1.1 to 1.6
  more readings on average. The few runs that reach 90% but never 99% (0.2 to 0.4%) are
  included at the cost they spent.

Caveats:

- Computation comes from 30 seeds per condition. Windows stopped that run for low memory during
  the last room, 30 m σ = 8, and it was resumed from its saved part. Planners were
  interleaved, so ratios hold: leaving that room out changes no verdict.
- All 2,100 timing episodes, which really stop at 99%, match the 99% values read from the main run.
- Which recovery branch fired was worked out after the run, so that split is exploratory.

### Corrections

- Uncommitted code produced 17 saved files, not five. The other 12 are Step 4a tuning runs
  (`sweep_10`, `sweep_15`, `thompson_hold40`, `thompson_arrive`). All are in
  `results/needs_rerun.json`.
- Aggregate intervals treated shared seeds as independent across conditions. They now resample
  whole seeds. Step 4a was recomputed and no conclusion changed.
- A job with `samples` ran plain information gain whatever planner it named. No saved batch
  did this with another planner.
- The claim that information gain only pays off with a noisy sensor was true of the 90%
  rule. At 99% it gives up about half a point at σ ≤ 1.

## Step 4a findings

14 strategies in seven conditions, 200 shared worlds each, plus 300 worlds per condition for
the threshold study. Development seeds, exploratory. Summary in `results/step4_summary.json`.

- **Information gain averages 88.0%**, against 85.4% for sweep-then-approach, 83.8% for greedy
  and 82.8% for Thompson sampling held for 20 readings. Its lead comes from σ = 8. At σ = 4
  sweep-then-approach is level (-0.8 points, -5.0 to +3.5). At σ ≤ 1 Thompson is ahead by
  3.8 points (1.7 to 6.0).
- **Raising the declaration threshold from 90% to 99%** adds 3.8 points for information gain
  (2.9 to 4.8) and 1.6 for greedy (0.8 to 2.3), for fewer than 2 extra readings. Greedy's lead
  at σ ≤ 1 shrinks from 4.2 to 1.9 points. Information gain's lead at σ ≥ 4 is 14.9.
- **Corner escape** cuts timeouts with unused travel from 3.2% to 0.5% but adds only 0.5 points
  of success (-0.1 to 1.1). Unused travel is a diagnostic, not a goal. The distant-target
  planner is dropped.
- **There are two kinds of stall** (45 of 1,400 information-gain searches). In 16 the estimate
  was already within 1.5 m of the light but the robot stayed far away: the hybrid rescued 9
  and the corner escape 2. In 29 it was lost: the corner escape rescued 8 and the hybrid 1.
  Combining them is the next candidate.
- **Two-state hybrid** (information gain, then approach): +0.6 points over information gain
  (-0.9 to +2.0). Not established.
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
