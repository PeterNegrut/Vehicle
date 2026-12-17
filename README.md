# Signal seeker

A simulated robot looks for a hidden light using one noisy sensor. It only knows
the brightness where it is standing. The question: **when is it worth moving to
learn more, instead of heading for the best guess?**

Status: the estimator works and is tested. The robot does not choose its own moves
yet. See [docs/PLAN.md](docs/PLAN.md) and [docs/SPEC.md](docs/SPEC.md).

## Run it

```
pip install -e .[dev]
pytest
python experiments/validate_estimator.py grid 400
python experiments/validate_estimator.py sampler 6
python experiments/validate_estimator.py timing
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
experiments/      validation studies
viz/              builds the visual progress pages
docs/progress/    open step2.html in a browser to see the current state
```
