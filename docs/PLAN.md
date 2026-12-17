# Plan

| Step | What | Status |
|---|---|---|
| 1 | Specification | Done |
| 2 | Estimator, declaration rule, sampler, validation | Done |
| 3 | End-to-end loop: simulation engine, greedy, information gain, replay page | Done |
| 4a | Information gain over distant targets, to fix stalling | Next |
| 4b | Hybrid that switches mid-search, kept only if it beats 4a | |
| 4c | Controls: naive greedy, nearest non-stationary greedy, lawnmower, Thompson | |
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

## Findings so far

Step 3 numbers: 400 paired episodes per condition on development seeds, not corrected
for multiple comparisons. Summary in `results/step3_summary.json`.

- **Information gain clearly wins when the signal is weak**: +18 points of success at
  20 m, σ = 8, +14 at 30 m, σ = 4, and +18 at 30 m, σ = 8. Greedy clearly wins at
  30 m, σ = 1 (6 points) and leans ahead at σ = 0.5 in every room.
- **The gap is timeouts, not wrong declarations.** Both planners' confidence is
  calibrated on their own routes, in all room sizes.
- **Grid size and sample count do not drive the results.** Pooled over seven conditions,
  half-size cells and 2,000 samples each moved success by about 1 point or less.
- **Information gain stalls.** 14 of its 34 timeouts at 30 m, σ = 4 left travel unused.
- **Picking a whole strategy per room gains nothing.** With 12 fresh-noise repeats in each
  of 60 rooms at 30 m, σ = 4, choosing per room on half the repeats and scoring on the
  other half gives 82.5%, against 81.9% for always using information gain. A hybrid has to
  earn its place by switching mid-search.
- **Greedy suffers most from distance.** At 30 m, σ = 4 it succeeds 88% of the time from
  the nearest third of starts and 62% from the farthest. Information gain: 85% and 77%.
- **The engine reproduces the pilot** on all 4,800 episodes when given its worlds and
  random draws (`experiments/migration.py`).

### Corrections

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
