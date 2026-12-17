"""Planners choose the next move. They see only PlannerInput, never the World."""
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from .decision import Estimate
from .estimator import BeliefView
from .information import information_gain, sample_cells
from .spec import ACTIONS, STAY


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


@dataclass(frozen=True)
class ActionScores:
    values: np.ndarray  # nan for masked actions
    metric: str
    unit: str
    maximize: bool


@dataclass(frozen=True)
class Decision:
    action: int
    scores: ActionScores
    reason: str
    diagnostics: dict = field(default_factory=dict)


class Planner(Protocol):
    name: str

    def reset(self, planner_rng: np.random.Generator, sampler_rng: np.random.Generator) -> None: ...
    def choose(self, state: PlannerInput) -> Decision: ...


def _best(scores: ActionScores, rng) -> int:
    """Best valid action, choosing at random between exact ties."""
    v = scores.values if scores.maximize else -scores.values
    ties = np.flatnonzero(v >= np.nanmax(v) - 1e-12)
    return int(ties[0] if len(ties) == 1 else rng.choice(ties))


class Greedy:
    """Head for the best estimate. Make a random move instead of parking on it."""

    name = "greedy"

    def __init__(self, escape: bool = True):
        self.escape = escape

    def reset(self, planner_rng, sampler_rng):
        self.rng = planner_rng

    def choose(self, state):
        distance = np.hypot(*(state.position + ACTIONS - state.estimate.location).T)
        scores = ActionScores(np.where(state.valid, distance, np.nan), "distance to best estimate", "m", False)
        action = _best(scores, self.rng)
        moves = np.flatnonzero(state.valid[:STAY])
        if action != STAY or not self.escape or not len(moves):
            return Decision(action, scores, "approach")
        return Decision(int(moves[self.rng.integers(len(moves))]), scores, "random escape")


class InformationGain:
    """Make the move whose reading should teach the most about the source location."""

    name = "info_gain"

    def __init__(self, samples: int | None = 500, random_axis: bool = True):
        self.samples, self.random_axis = samples, random_axis

    def reset(self, planner_rng, sampler_rng):
        self.rng, self.sampler = planner_rng, sampler_rng

    def choose(self, state):
        cells = None
        if self.samples:
            cells = sample_cells(state.belief, self.sampler, self.samples, self.random_axis)
        gains = np.full(len(ACTIONS), np.nan)
        for a in np.flatnonzero(state.valid):
            gains[a] = information_gain(state.belief, state.position + ACTIONS[a], cells)
        scores = ActionScores(gains, "expected information gain", "nats", True)
        return Decision(_best(scores, self.rng), scores, "explore")
