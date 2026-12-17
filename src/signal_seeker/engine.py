"""Runs one episode. Deterministic given its inputs, and the only code that sees the World.

Order of each step: read, update belief, check declaration, check readings left,
mask actions, choose, move. Nothing happens after the last reading.
"""
from dataclasses import asdict, dataclass
from enum import Enum
from time import perf_counter

import numpy as np

from .decision import Estimate, best_estimate, could_declare
from .estimator import BeliefView, GridBelief
from .planners import Planner, PlannerInput
from .spec import ACTIONS, DECLARE_CONFIDENCE, READING_TIME, SPEED, STAY, STEP, SUCCESS_RADIUS, Scenario
from .world import World, start_position, stream

EDGE = 1e-9  # m, tolerance for walls and the travel budget


class Outcome(str, Enum):
    SUCCESS = "success"
    WRONG_DECLARATION = "wrong_declaration"
    BUDGET_EXHAUSTED = "budget_exhausted"


@dataclass(frozen=True)
class Episode:
    seed: int
    planner: str
    scenario: dict
    cell: float
    outcome: str
    error: float  # of the declared location, or of the forced estimate
    confidence: float
    estimate: tuple
    travel: float
    readings: int
    simulated_time: float
    initial_distance: float
    initial_snr: float
    start: tuple
    actions: list
    observations: list
    crossings: list  # first time each watched threshold was met, see run_episode
    seconds: dict  # measured compute time, the only part that is not reproducible

    def as_dict(self) -> dict:
        return asdict(self)


def valid_actions(position, travel_left: float, room: float) -> np.ndarray:
    ends = position + ACTIONS
    valid = ((ends >= -EDGE) & (ends <= room + EDGE)).all(axis=1)
    if travel_left < STEP - EDGE:
        valid[:STAY] = False
    valid[STAY] = True
    return valid


def run_episode(scenario: Scenario, planner: Planner, seed: int, *, cell: float | None = None,
                planner_seed: int | None = None, world: World | None = None, start=None,
                rngs=None, fractional_area: bool = True, observer=None,
                threshold: float = DECLARE_CONFIDENCE, watch: tuple = ()) -> Episode:
    """Run to declaration or until readings run out.

    planner_seed repeats the same world and noise with different planner luck.
    world, start and rngs exist for controlled experiments. observer(state, decision)
    is called each step; decision is None at the end.

    watch lists lower thresholds to record on the way to the real one. Planners never see
    the threshold, so one run at 0.99 shows what every lower threshold would have done.
    """
    cell = cell or scenario.default_cell
    world = world or World.generate(scenario, seed)
    position = np.array(start_position(scenario, seed) if start is None else start, float)
    if rngs is None:
        luck = seed if planner_seed is None else planner_seed
        rngs = stream(luck, "planner"), stream(luck, "sampler")
    planner.reset(*rngs)

    belief = GridBelief(scenario.room, cell, scenario.sigma, scenario.prior)
    first = position.copy()
    travel, actions, history = 0.0, [], []
    seconds = dict(update=0.0, declare=0.0, plan=0.0)
    limit = scenario.reading_budget
    waiting, crossings = sorted({*watch, threshold}), []
    if not 0 < waiting[0] <= waiting[-1] == threshold < 1:
        raise ValueError("thresholds must lie in (0, 1) and none may exceed the declaring one")

    while True:
        reading = world.read(position, len(history))
        history.append(((float(position[0]), float(position[1])), reading))

        t = perf_counter()
        belief.update(position, reading)
        seconds["update"] += perf_counter() - t

        cache: list[Estimate] = []

        def get_estimate() -> Estimate:
            if not cache:
                t0 = perf_counter()
                cache.append(best_estimate(belief, fractional_area=fractional_area))
                seconds["declare"] += perf_counter() - t0
            return cache[0]

        t, before = perf_counter(), seconds["declare"]
        possible = could_declare(belief, fractional_area, waiting[0])
        seconds["declare"] = before + perf_counter() - t
        while possible and waiting and get_estimate().confidence >= waiting[0]:
            e = get_estimate()
            crossings.append(dict(threshold=waiting.pop(0), readings=len(history), travel=travel,
                                  confidence=e.confidence, error=float(np.hypot(*(e.location - world.source)))))
        declared = not waiting
        finished = declared or len(history) == limit

        left = scenario.travel_budget - travel
        valid = valid_actions(position, left, scenario.room)
        shown, mask = position.copy(), valid.copy()
        shown.setflags(write=False)
        mask.setflags(write=False)
        state = PlannerInput(shown, BeliefView(belief), tuple(history), left,
                             limit - len(history), mask, get_estimate)
        if finished:
            if observer:
                observer(state, None)
            break

        t, before = perf_counter(), seconds["declare"]
        decision = planner.choose(state)
        seconds["plan"] += perf_counter() - t - (seconds["declare"] - before)
        a = decision.action
        if not (isinstance(a, (int, np.integer)) and 0 <= a < len(ACTIONS) and valid[a]):
            raise ValueError(f"{planner.name} returned invalid action {a!r}")
        if observer:
            observer(state, decision)
        position = np.clip(position + ACTIONS[a], 0.0, scenario.room)
        travel += 0.0 if a == STAY else STEP
        actions.append(int(a))

    estimate = get_estimate()
    error = float(np.hypot(*(estimate.location - world.source)))
    if not declared:
        outcome = Outcome.BUDGET_EXHAUSTED
    else:
        outcome = Outcome.SUCCESS if error <= SUCCESS_RADIUS else Outcome.WRONG_DECLARATION
    return Episode(
        seed=seed, planner=planner.name, scenario=asdict(scenario), cell=cell, outcome=outcome.value,
        error=error, confidence=estimate.confidence, estimate=tuple(map(float, estimate.location)),
        travel=travel, readings=len(history),
        simulated_time=travel / SPEED + len(history) * READING_TIME,
        initial_distance=float(np.hypot(*(first - world.source))), initial_snr=world.signal_to_noise(first),
        start=tuple(map(float, first)), actions=actions, observations=[z for _, z in history],
        crossings=crossings, seconds=seconds)
