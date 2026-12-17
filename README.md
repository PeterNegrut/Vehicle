# Signal seeker

A simulated robot looks for a hidden light using one noisy sensor. It only knows
the brightness where it is standing. The question: **when is it worth moving to
learn more, instead of heading for the best guess?**

Status: 14 search strategies compared. Calculating information pays off when the sensor
is very noisy. Elsewhere, much simpler strategies do as well or better.
See [docs/PLAN.md](docs/PLAN.md) and [docs/SPEC.md](docs/SPEC.md).

## Run it

```
pip install -e .[dev]
pytest
python experiments/validate_estimator.py grid 400
python experiments/validate_estimator.py sampler 6
python experiments/validate_estimator.py timing
python experiments/closed_loop.py map 400      # resumable, set WORKERS=4 if memory is tight
python experiments/step4.py controls thompson_hold5 thompson_hold20 sweep_2.5 sweep_7.5_approach
python experiments/step4.py threshold
python viz/build_step4.py
```

Results go to `results/`. `experiments/pilot/` is throwaway code, kept so its
numbers can be reproduced.

## Layout

```
src/signal_seeker/
  spec.py         room, actions, budgets, success rule
  world.py        hidden source, sensor noise, random streams
  estimator.py    where might the source be?
  decision.py     best estimate, and when to declare
  information.py  how much would a reading there teach us?
  planners.py     all search strategies, by name
  engine.py       runs an episode and enforces the rules
experiments/      validation studies
viz/              builds the visual progress pages
docs/progress/    open step4.html in a browser to see the current state
```
