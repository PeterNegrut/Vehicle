# Problem specification

Numbers used by code live in `src/signal_seeker/spec.py`. This file explains them.

## Research question

When is it worth moving for information instead of toward the best guess, and can
an adaptive planner match or beat both at lower compute cost?

## World

| Item | Value |
|---|---|
| Room | Square, 10, 20 or 30 m, no obstacles |
| Signal | `P / (distance² + 1) + b + noise` |
| Source | Uniform over the room |
| Strength `P` | Normal(100, 30²), redrawn if below 20 |
| Background `b` | Normal(10, 5²) |
| Noise | Gaussian, σ = 0.5, 1, 2, 4 or 8, known to the robot |

The robot's prior uses the same normals without the cutoff at 20. That is a small
deliberate mismatch (0.38% of draws). Estimator validation sets
`min_strength=None`, which makes world and prior match exactly.

### Grid resolution

10 cm cells for σ ≥ 1 and 5 cm cells for σ = 0.5. In a 10 m room, 10 cm cells were
wrong in 10.2% of declarations at σ = 0.5 while claiming 5.2%. At σ ≥ 1 the error
rate matched the claim. Step 3 rechecked this on planner-chosen routes in all room sizes.

## Actions and budget

- Move exactly 0.5 m in one of eight directions, or stay.
- Moves that leave the room or exceed the travel budget are masked.
- One reading at the start, then one after every action. The first one counts.
- Budget: 4 m of travel and 10 readings per metre of room width.
- When travel runs out, staying is still allowed while readings remain.
- Simulated time is logged so stationary readings are not free: travel / 0.5 m/s plus
  1 s per reading. Both values are placeholders, so it stays a secondary metric.
- Order of each step: read, update, check declaration, check readings left, choose, move.
  Nothing happens after the last reading, and declaring on it counts.

Room size changes many things at once: start distance, signal strength, area and
budget. So we also log initial distance and initial signal-to-noise for every
episode, and rerun selected conditions with a fixed budget and with a budget
proportional to area.

## Declaring

The robot declares at the location whose 0.3 m disk holds the most belief, once
that disk holds at least 90%. Cells on the edge of the disk count by the fraction
inside it. If the budget runs out, the same location is recorded as a *forced*
estimate and scored separately. All planners share this rule.

The threshold is under review. 90% stays the reference for every result so far. Step 4a found
that 99% raises success for almost no extra cost. Whichever is chosen will be fixed before the
main benchmark, with the other reported as a sensitivity check.

## Metrics

| Metric | Definition |
|---|---|
| **Success (primary)** | Declared within budget and within 0.3 m of the source |
| Actual distance | Travel over all episodes, with no penalty |
| Penalized distance | Travel if successful, otherwise the full travel budget |
| Wrong declarations | Declared, but more than 0.3 m away |
| Forced error | Error of the final estimate, over all episodes |
| Decision time | Median and 95th percentile |

The main plot is success against budget. Distance is never reported for
successful episodes alone.

## Deciding a winner

- Tune on seeds 0 to 9,999. Report on seeds from 100,000 up.
- Explore with 100 to 200 episodes per condition. Use that to fix the sample size
  of the final run *before* it starts. No adding episodes until a result appears.
- A difference matters if it is at least **2 points of success** or **5% of the
  travel budget** in penalized distance.
- Success decides first. Penalized distance decides only if success is practically
  equivalent, then compute cost. Intervals must clear the margin, not just zero.
- Each map cell is: greedy wins, information gain wins, hybrid wins, practically
  equivalent (interval inside the margin) or not enough evidence.

## Hybrid planner

Two quantities drive it, both independent of grid resolution:

- **confidence**: the largest belief held by any 0.3 m disk
- **spread**: the median distance, in metres, from that disk's center under the belief

| From | To | When |
|---|---|---|
| Explore | Approach | spread < 1.5 m |
| Approach | Explore | spread > 2.5 m |
| Approach | Confirm | robot within 1 m of the estimate |
| Confirm | Approach | robot more than 1.5 m from the estimate |
| Confirm | Explore | spread > 2.5 m |
| Any | Declare | confidence ≥ 90% |

- **Explore** picks the move with the most information gain.
- **Approach** picks the move that ends closest to the estimate.
- **Confirm** picks the most informative move that stays within 1.5 m of the estimate.

The gaps between entry and exit thresholds stop the robot flickering between
modes. These thresholds are starting guesses, to be tuned on development seeds and
then frozen.

Before building it, compare against a **retrospective best-of-two**: for each
episode, whichever of greedy and information gain did better. It shows how much
there is to gain from picking the right whole policy. It is optimistic, because it
also picks up luck, and it is not a ceiling, because a hybrid can switch
mid-episode.
