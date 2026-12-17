# Step 4b protocol

Frozen and committed before any Step 4b episode was run. Development seeds, so the result
guides the benchmark and does not replace it. Seeds from 100,000 up stay untouched.

**Question:** does any hybrid beat a lookup that picks one existing strategy from the noise level?

## Setup

- **Seeds:** 9000 to 9399 in every condition, the same for every planner. No additions later.
- **Conditions (room, σ):** 10 m: 0.5, 2. 20 m: 1, 2, 4, 8. 30 m: 1, 2, 4, 8. Equal weight.
- **Declaration:** 99% is primary. Each run continues to 99.9% and records 90, 95, 97.5 and 99%
  on the way. Planners never see the threshold, so each level equals a separate run.
- **Planners:**

| Name | Rule |
|---|---|
| `greedy`, `info_gain`, `thompson_hold20`, `sweep_7.5_approach` | As in Step 4a |
| `info_gain_approach` | Existing hybrid: information gain, approach below 1.5 m spread, explore again at 2.5 m |
| `info_gain_corner_approach` | The same, and while exploring it leaves a corner after four waits |
| `info_gain_recover` | Triggered recovery, below |

## Triggered recovery

Plain information gain until it has waited four times in a row by choice and wants to wait again. Then:

1. Spread below 2.5 m: approach the estimate with greedy moves, until the spread is 2.5 m or
   more. Then return to information gain with the wait count at zero.
2. Otherwise, in a corner (within 0.5 m of both walls): four diagonal moves into the room.
3. Otherwise: the most informative move that is not a wait.

The review fixed the four waits, the 2.5 m and the corner branch. Staying in approach until the
spread reaches 2.5 m, and rule 3, are my choices.

## Lookup

| Noise | Strategy | Evidence available before this run |
|---|---|---|
| σ ≤ 1 | `thompson_hold20` | Best in Step 4a, 3.8 points over information gain |
| 1 < σ ≤ 2 | `greedy` | Level with information gain in Step 3, and simpler |
| σ > 2 | `info_gain` | Best or level at σ = 4, best at σ = 8 |

Room size is left out because no earlier result justified a split on it. Results are
reconstructed by taking the chosen planner's episode for each seed and condition.

## Measures, at 99% unless stated

- Success, wrong declarations, timeouts.
- Penalized travel: travel if successful, otherwise the whole budget. As a share of the budget.
- Readings.
- Confirmation cost: extra readings and travel from 90% to 99%, and from 99% to 99.9%. Median,
  90th and 95th percentile. A run that never reaches the higher level counts what it spent until
  readings ran out, and those runs are also counted separately.
- End-to-end computation per episode (update, declaration and planning), from a separate
  single-process run that really stops at 99%, on the first 30 seeds.

## Intervals

Seeds are resampled whole, across all conditions at once, because each seed sets the world in
every condition. Comparisons are paired.

## When a hybrid is promoted

Three hybrids are compared with the lookup, so each interval is 98.33%. Margins come from
[SPEC.md](SPEC.md). A hybrid is promoted only if one of these holds:

1. **Success:** its whole interval is above +2 points, at no more than twice the lookup's computation.
2. **Travel:** its whole success interval is inside ±2 points, and its whole penalized-travel
   interval is better by more than 5% of the budget, at no more than twice the computation.
3. **Computation:** success is inside ±2 points, penalized travel is inside ±5% of the budget,
   and it uses at least 20% less computation.

Fewer stalls count for nothing here. Everything else, including single conditions and
comparisons between hybrids, is exploratory with 95% intervals.
