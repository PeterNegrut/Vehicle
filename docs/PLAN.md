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
