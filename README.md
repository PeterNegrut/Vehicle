# Signal seeker

A simulated robot looks for a hidden light using one noisy sensor. It only knows
the brightness where it is standing. The question: **when is it worth moving to
learn more, instead of heading for the best guess?**

Status: at a 99% declaration threshold, moving for information is as good as anything tested in
quiet rooms and clearly best in very noisy ones. Hybrids add less than one point of success.
See [docs/PLAN.md](docs/PLAN.md) and [docs/SPEC.md](docs/SPEC.md).

## Try it: the sandbox

```
python -m sandbox
```

Opens a page in your browser where you drag the light and the robot, pick two strategies, and race
them in the same room with the same sensor noise. Then replay it step by step: what each robot
believed, why it made each move, where the two first disagreed, and what would have happened with
a stricter or looser stopping rule. Needs only Python with NumPy and SciPy. Run it from this folder.

Every result comes from the research engine in `src/`, unchanged. One run covers all five stopping
rules, so switching between them recalculates nothing. Settings stay within the range the research
covered: square rooms of 10 to 30 m and noise from 0.5 to 8.

## Run the research

```
pip install -e .[dev]
pytest                                         # includes sandbox against engine
uv run --no-project --with playwright,pytest,numpy==2.4.4,scipy==1.15.3 pytest tests/browser   # needs Chrome
python experiments/validate_estimator.py grid 400
python experiments/validate_estimator.py sampler 6
python experiments/validate_estimator.py timing
python experiments/closed_loop.py map 400      # resumable, set WORKERS=4 if memory is tight
python experiments/step4.py controls thompson_hold5 thompson_hold20 sweep_2.5 sweep_7.5_approach
python experiments/step4.py threshold
python viz/build_step4.py
python experiments/step4b.py main && python experiments/step4b.py timing
python viz/trigger_branches.py && python viz/build_step4b.py
python experiments/provenance.py               # results that still need a clean rerun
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
sandbox/          interactive app: server, background searches, browser page
docs/progress/    open step4b.html in a browser to see the current state
```
