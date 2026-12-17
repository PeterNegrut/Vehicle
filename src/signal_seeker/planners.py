"""Planners choose the next move. They see only PlannerInput, never the World."""
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from .decision import Estimate, spread
from .estimator import BeliefView
from .information import information_gain, sample_cells
from .spec import ACTIONS, STAY, STEP


@dataclass(frozen=True)
class PlannerInput:
    position: np.ndarray
    belief: BeliefView
    history: tuple  # ((x, y), reading) so far, newest last
    travel_left: float
    readings_left: int
    valid: np.ndarray  # bool per action
    get_estimate: Callable[[], Estimate]  # computed on first use, then shared with the engine

    @property
    def estimate(self) -> Estimate:
        return self.get_estimate()

    @property
    def moves(self) -> np.ndarray:
        """Actions that actually move the robot."""
        return np.flatnonzero(self.valid[:STAY])


@dataclass(frozen=True)
class ActionScores:
    values: np.ndarray  # nan for actions that are masked or were not considered
    metric: str
    unit: str
    maximize: bool


@dataclass(frozen=True)
class Decision:
    action: int
    scores: ActionScores | None
    reason: str
    diagnostics: dict = field(default_factory=dict)


class Planner(Protocol):
    name: str

    def reset(self, planner_rng: np.random.Generator, sampler_rng: np.random.Generator) -> None: ...
    def choose(self, state: PlannerInput) -> Decision: ...


def best_action(scores: ActionScores, rng) -> int:
    """Best valid action, choosing at random between exact ties."""
    v = scores.values if scores.maximize else -scores.values
    ties = np.flatnonzero(v >= np.nanmax(v) - 1e-12)
    return int(ties[0] if len(ties) == 1 else rng.choice(ties))


def head_for(state: PlannerInput, target, rng, reason: str, metric: str, may_stay: bool = False) -> Decision:
    """Take the step that ends closest to a target."""
    distance = np.hypot(*(state.position + ACTIONS - target).T)
    allowed = state.valid.copy()
    if not may_stay and len(state.moves):
        allowed[STAY] = False
    scores = ActionScores(np.where(allowed, distance, np.nan), metric, "m", False)
    return Decision(best_action(scores, rng), scores, reason, dict(target=[float(v) for v in target]))


class Greedy:
    """Head for the best estimate.

    parked says what to do when staying put would be closest: "random" makes a random
    move, "nearest" moves as little away as possible, "stay" parks and keeps measuring.
    """

    name = "greedy"

    def __init__(self, parked: str = "random"):
        if parked not in ("random", "nearest", "stay"):
            raise ValueError(f"unknown parked rule {parked!r}")
        self.parked = parked

    def reset(self, planner_rng, sampler_rng):
        self.rng = planner_rng

    def choose(self, state):
        d = head_for(state, state.estimate.location, self.rng, "approach", "distance to best estimate",
                     may_stay=self.parked != "nearest")
        moves = state.moves
        if d.action != STAY or self.parked != "random" or not len(moves):
            return d
        return Decision(int(moves[self.rng.integers(len(moves))]), d.scores, "random escape", d.diagnostics)


class InformationGain:
    """Make the move whose reading should teach the most about the source location.

    stay_limit caps consecutive voluntary stays: 0 never waits, None never forces a move.
    With corner_escape, hitting the cap in a corner instead commits to four diagonal moves
    into the room. With approach_below, hitting the cap while the belief's spread (metres,
    see decision.spread) is under that value instead approaches the estimate like greedy,
    until the spread is no longer under it. Spread is never computed before a cap is hit.
    """

    name = "info_gain"
    CORNER = STEP  # m from both walls

    def __init__(self, samples: int | None = 500, random_axis: bool = True,
                 stay_limit: int | None = None, corner_escape: bool = False,
                 approach_below: float | None = None):
        if (corner_escape or approach_below is not None) and stay_limit is None:
            raise ValueError("corner_escape and approach_below need a stay_limit")
        self.samples, self.random_axis = samples, random_axis
        self.stay_limit, self.corner_escape = stay_limit, corner_escape
        self.approach_below, self.greedy = approach_below, Greedy()

    def reset(self, planner_rng, sampler_rng):
        self.rng, self.sampler = planner_rng, sampler_rng
        self.greedy.reset(planner_rng, sampler_rng)
        self.approaching = False
        self.interrupt()

    def interrupt(self):
        """Another rule is moving the robot: forget waits and any unfinished escape."""
        self.stays, self.queue = 0, []

    def _approach(self, state) -> Decision | None:
        """A greedy move if the belief is concentrated enough, else None."""
        self.approaching = spread(state.belief, state.estimate.location) < self.approach_below
        if not self.approaching:
            return None
        self.interrupt()
        return self.greedy.choose(state)

    def choose(self, state):
        if not len(state.moves):
            return Decision(STAY, None, "no travel left")
        if self.approaching and (d := self._approach(state)):
            return d
        if self.queue:
            a = self.queue.pop()
            if state.valid[a]:
                return Decision(a, None, "leaving the corner")
            self.queue = []
        cells = None
        if self.samples:
            cells = sample_cells(state.belief, self.sampler, self.samples, self.random_axis)
        gains = np.full(len(ACTIONS), np.nan)
        for a in np.flatnonzero(state.valid):
            gains[a] = information_gain(state.belief, state.position + ACTIONS[a], cells)
        scores = ActionScores(gains, "expected information gain", "nats", True)
        action, reason = best_action(scores, self.rng), "explore"
        if action == STAY and self.stay_limit is not None and self.stays >= self.stay_limit:
            if self.approach_below is not None and (d := self._approach(state)):
                return d
            room, p = state.belief.room, state.position
            if self.corner_escape and (np.minimum(p, room - p) <= self.CORNER + 1e-9).all():
                inward = np.where(p < room / 2, 1, -1)
                action = int(np.argmax(ACTIONS[:STAY] @ inward))
                self.queue, reason = [action] * 3, "leaving the corner"
            else:
                moving = ActionScores(np.where(np.arange(len(gains)) == STAY, np.nan, gains), scores.metric, scores.unit, True)
                action, reason = best_action(moving, self.rng), "waited long enough"
        self.stays = self.stays + 1 if action == STAY else 0
        return Decision(action, scores, reason)


class Thompson:
    """Draw a possible source from the belief and walk toward it.

    Keeps each draw for `hold` readings or until it gets there, then draws again.
    """

    name = "thompson"

    def __init__(self, hold: int = 1):
        if hold < 1:
            raise ValueError("hold must be at least 1")
        self.hold = hold

    def reset(self, planner_rng, sampler_rng):
        self.rng, self.sampler, self.age, self.target = planner_rng, sampler_rng, 0, None

    def choose(self, state):
        if self.target is None or self.age >= self.hold or np.hypot(*(self.target - state.position)) < STEP:
            cell = np.searchsorted(np.cumsum(state.belief.weight), self.sampler.random() * state.belief.weight.sum(), side="right")
            row, col = np.divmod(min(cell, state.belief.n**2 - 1), state.belief.n)
            self.target = (np.array([col, row]) + self.sampler.random(2)) * state.belief.cell
            self.age = 0
        self.age += 1
        return head_for(state, self.target, self.rng, "check a possible source", "distance to sampled source")


class Sweep:
    """Cover the room in parallel lanes, starting from the nearest corner, then reverse."""

    name = "sweep"

    def __init__(self, spacing: float = 5.0):
        if not spacing > 0:
            raise ValueError("spacing must be positive")
        self.spacing = spacing

    def reset(self, planner_rng, sampler_rng):
        self.rng, self.path = planner_rng, None

    def _plan(self, position, room):
        lanes = max(1, int(np.ceil(room / self.spacing)))
        edge = room / lanes / 2
        offsets = edge + np.arange(lanes) * room / lanes
        low, high = (edge, room - edge) if lanes > 1 else (0.0, room)
        path = []
        for i, y in enumerate(offsets):
            path += [(low, y), (high, y)] if i % 2 == 0 else [(high, y), (low, y)]
        path = np.array(path)
        options = [np.array([fx * path[:, 0] + (1 - fx) * (room - path[:, 0]), fy * path[:, 1] + (1 - fy) * (room - path[:, 1])]).T
                   for fx in (0, 1) for fy in (0, 1)]
        options += [o[:, ::-1] for o in options]
        return min(options, key=lambda o: np.hypot(*(o[0] - position)))

    def choose(self, state):
        if self.path is None:
            self.path, self.next = self._plan(state.position, state.belief.room), 0
        while np.hypot(*(self.path[self.next] - state.position)) < STEP:
            self.next += 1
            if self.next == len(self.path):
                self.path, self.next = self.path[::-1], 1 if len(self.path) > 1 else 0
        return head_for(state, self.path[self.next], self.rng, "sweep", "distance to next sweep corner")


class Wander:
    """Keep going the same way. Turn at walls, and now and then at random."""

    name = "wander"

    def __init__(self, turn: float = 0.1):
        self.turn = turn

    def reset(self, planner_rng, sampler_rng):
        self.rng, self.heading = planner_rng, None

    def choose(self, state):
        moves = state.moves
        if not len(moves):
            return Decision(STAY, None, "no travel left")
        if self.heading not in moves or self.rng.random() < self.turn:
            self.heading = int(self.rng.choice(moves))
        return Decision(self.heading, None, "wander")


class ExploreThenApproach:
    """Explore one way until the belief is concentrated, then approach like greedy.

    Goes back to exploring if the belief spreads out again. The gap between the two
    thresholds (metres of spread, see decision.spread) prevents flickering. Approaching
    interrupts the explorer, so it never resumes an old escape or an old count of waits.
    """

    def __init__(self, explorer, approach_below: float = 1.5, explore_above: float = 2.5):
        if not 0 < approach_below <= explore_above:
            raise ValueError("need 0 < approach_below <= explore_above")
        self.explorer, self.greedy = explorer, Greedy()
        self.low, self.high = approach_below, explore_above
        self.name = explorer.name + "_approach"

    def reset(self, planner_rng, sampler_rng):
        self.explorer.reset(planner_rng, sampler_rng)
        self.greedy.reset(planner_rng, sampler_rng)
        self.approaching = False

    def choose(self, state):
        s = spread(state.belief, state.estimate.location)
        self.approaching = s < (self.high if self.approaching else self.low)
        if not self.approaching:
            return self.explorer.choose(state)
        if hasattr(self.explorer, "interrupt"):
            self.explorer.interrupt()
        return self.greedy.choose(state)


# Every name an experiment may use. Same name, same behaviour: give variants new names.
REGISTRY: dict[str, Callable[[], Planner]] = {
    "greedy": Greedy,
    "greedy_parks": lambda: Greedy("stay"),
    "greedy_nearest": lambda: Greedy("nearest"),
    "info_gain": InformationGain,
    "info_gain_no_stay": lambda: InformationGain(stay_limit=0),
    "info_gain_wait4": lambda: InformationGain(stay_limit=4),
    "info_gain_corner": lambda: InformationGain(stay_limit=4, corner_escape=True),
    "thompson": Thompson,
    "thompson_hold5": lambda: Thompson(5),
    "thompson_hold20": lambda: Thompson(20),
    "thompson_hold40": lambda: Thompson(40),
    "thompson_arrive": lambda: Thompson(10**9),  # always walks all the way
    "sweep_2.5": lambda: Sweep(2.5),
    "sweep_5": lambda: Sweep(5.0),
    "sweep_7.5": lambda: Sweep(7.5),
    "sweep_2.5_approach": lambda: ExploreThenApproach(Sweep(2.5)),
    "sweep_5_approach": lambda: ExploreThenApproach(Sweep(5.0)),
    "sweep_7.5_approach": lambda: ExploreThenApproach(Sweep(7.5)),
    "sweep_10_approach": lambda: ExploreThenApproach(Sweep(10.0)),
    "sweep_15_approach": lambda: ExploreThenApproach(Sweep(15.0)),
    "wander": Wander,
    "wander_approach": lambda: ExploreThenApproach(Wander()),
    "info_gain_approach": lambda: ExploreThenApproach(InformationGain()),
    "info_gain_corner_approach": lambda: ExploreThenApproach(InformationGain(stay_limit=4, corner_escape=True)),
    "info_gain_recover": lambda: InformationGain(stay_limit=4, corner_escape=True, approach_below=2.5),
}


def make_planner(name: str) -> Planner:
    if name not in REGISTRY:
        raise ValueError(f"unknown planner {name!r}. Known: {', '.join(REGISTRY)}")
    planner = REGISTRY[name]()
    planner.name = name
    return planner
