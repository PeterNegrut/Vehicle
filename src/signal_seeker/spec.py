"""The problem definition. Every number here is explained in docs/SPEC.md."""
from dataclasses import dataclass

import numpy as np

SUCCESS_RADIUS = 0.3  # m, how close a declared location must be
DECLARE_CONFIDENCE = 0.9  # belief needed inside the success radius
STEP = 0.5  # m, length of every move, diagonals included
SOFTENING = 1.0  # m^2, the constant c in the signal equation

_angles = np.arange(8) * np.pi / 4
# Eight compass moves (E, NE, N, NW, W, SW, S, SE), then "stay".
ACTIONS = np.vstack([STEP * np.c_[np.cos(_angles), np.sin(_angles)], [0.0, 0.0]])
ACTION_NAMES = ("E", "NE", "N", "NW", "W", "SW", "S", "SE", "stay")
STAY = 8


@dataclass(frozen=True)
class Prior:
    """What the robot believes about strength P and background b at the start."""

    strength_mean: float = 100.0
    strength_sd: float = 30.0
    background_mean: float = 10.0
    background_sd: float = 5.0


@dataclass(frozen=True)
class Scenario:
    room: float = 10.0  # m, side of the square room
    sigma: float = 2.0  # sensor noise, known to the robot
    prior: Prior = Prior()
    # Draws of P below this are rejected. None = world matches the prior exactly.
    min_strength: float | None = 20.0

    @property
    def travel_budget(self) -> float:
        return 4.0 * self.room

    @property
    def reading_budget(self) -> int:
        return int(round(10 * self.room))


def falloff(dx, dy):
    """Share of the source strength that reaches a sensor offset by (dx, dy)."""
    return 1.0 / (dx * dx + dy * dy + SOFTENING)
