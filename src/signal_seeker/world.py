"""The hidden truth. Planners and estimators must never receive a World."""
from dataclasses import dataclass

import numpy as np

from .spec import STEP, Scenario, falloff

STREAMS = ("world", "start", "noise", "planner", "sampler")


def stream(seed: int, name: str) -> np.random.Generator:
    """Independent random stream, so one component's draws never shift another's."""
    return np.random.default_rng([seed, STREAMS.index(name)])


@dataclass(frozen=True)
class World:
    source: np.ndarray
    strength: float
    background: float
    noise: np.ndarray  # standardized, indexed by reading number
    sigma: float

    @classmethod
    def generate(cls, scenario: Scenario, seed: int) -> "World":
        rng, prior = stream(seed, "world"), scenario.prior
        source = rng.uniform(0, scenario.room, 2)
        background = rng.normal(prior.background_mean, prior.background_sd)
        strength = rng.normal(prior.strength_mean, prior.strength_sd)
        while scenario.min_strength is not None and strength < scenario.min_strength:
            strength = rng.normal(prior.strength_mean, prior.strength_sd)
        noise = stream(seed, "noise").standard_normal(scenario.reading_budget)
        return cls(source, strength, background, noise, scenario.sigma)

    def signal_to_noise(self, position) -> float:
        """Strength of the source's own light at a position, in units of sigma."""
        return float(self.strength * falloff(*(np.asarray(position) - self.source)) / self.sigma)

    def mean_signal(self, x, y):
        return self.strength * falloff(x - self.source[0], y - self.source[1]) + self.background

    def read(self, position, index: int) -> float:
        return float(self.mean_signal(*position) + self.sigma * self.noise[index])


def start_position(scenario: Scenario, seed: int) -> np.ndarray:
    return stream(seed, "start").uniform(0, scenario.room, 2)


def random_route(scenario: Scenario, seed: int) -> np.ndarray:
    """One position per reading, visiting random waypoints until travel runs out.

    It ignores the source and the readings, so it is a fair test of the estimator.
    """
    rng = stream(seed, "start")
    here = rng.uniform(0, scenario.room, 2)
    goal, travelled, route = rng.uniform(0, scenario.room, 2), 0.0, [here]
    while len(route) < scenario.reading_budget:
        if travelled + STEP <= scenario.travel_budget + 1e-9:
            while np.hypot(*(goal - here)) < STEP:
                goal = rng.uniform(0, scenario.room, 2)
            here = here + STEP * (goal - here) / np.hypot(*(goal - here))
            travelled += STEP
        route.append(here)
    return np.array(route)
