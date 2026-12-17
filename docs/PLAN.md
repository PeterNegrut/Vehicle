# Plan

| Step | What | Status |
|---|---|---|
| 1 | Specification | Done |
| 2 | Estimator, declaration rule, sampler, validation | Done |
| 3 | End-to-end loop: simulation engine, greedy, information gain, replay page | Next |
| 4 | Other planners: lawnmower, gradient ascent, naive greedy, ε-greedy, Thompson, gain per cost, hybrid | |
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

Pilot numbers are 400 paired episodes per condition from `experiments/pilot/`.

- **The pilot's sampler was biased.** Evenly spaced samples lined up with grid columns.
  Fixing it moved information gain from 3.3 points behind greedy to 4.3 points ahead
  in the 30 m room at σ = 2.
- **Information gain led on success in both 30 m conditions** (+4.3 points at σ = 2,
  +10.8 at σ = 4). Greedy led at 20 m, σ = 2 (3.5 points). Other conditions were
  inconclusive on success.
- **20 cm cells are overconfident**, partly from cell size and partly from counting
  whole cells in the success disk.
- **500 samples lose 0.4% of available information** pooled over 270 states. The worst
  1% of decisions lose 16% or more, mostly where there is little to gain.
- **At 30 m the belief update and declaration check cost 5.8 ms per step**, against
  1.1 ms for scoring moves. Optimize those next.
