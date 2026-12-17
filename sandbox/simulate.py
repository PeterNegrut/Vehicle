"""One sandbox search: a room chosen by hand, run by the research engine, recorded for replay."""
import base64
import math
import zlib
from dataclasses import asdict, dataclass, replace

import numpy as np

from signal_seeker.decision import spread
from signal_seeker.engine import run_episode
from signal_seeker.planners import REGISTRY, make_planner
from signal_seeker.spec import SOFTENING, SUCCESS_RADIUS, Prior, Scenario
from signal_seeker.world import World

# Searches run to the last level and record the others on the way. Planners never see the
# threshold, so every level is exactly what a search stopping there would have done.
LEVELS = (0.9, 0.95, 0.975, 0.99, 0.999)
LIMITS = dict(room=(10, 30), sigma=(0.5, 8.0), strength=(20, 200), seed=(0, 999_999))  # the range the research checked
PIXELS = 60  # belief maps are averaged down to about this many squares per side

STRATEGIES = [  # name, label, what it does, group
    ("greedy", "Greedy", "Walks to its best guess.", "Main strategies"),
    ("info_gain", "Information gain", "Goes wherever the next reading should teach it the most.", "Main strategies"),
    ("info_gain_recover", "Information gain with recovery", "Information gain, with a way out when it keeps waiting.", "Main strategies"),
    ("info_gain_approach", "Hybrid", "Explores for information, then approaches once the guess is tight.", "Main strategies"),
    ("info_gain_corner_approach", "Hybrid that leaves corners", "The hybrid, and it walks out of a corner after four waits.", "Main strategies"),
    ("thompson_hold20", "Guess and check", "Picks a likely spot from its map and walks there.", "Main strategies"),
    ("sweep_7.5_approach", "Sweep, then approach", "Covers the room in lanes until the guess is tight.", "Main strategies"),
    ("wander_approach", "Wander, then approach", "Wanders at random until the guess is tight.", "Main strategies"),
    ("greedy_parks", "Greedy that parks", "Walks to its best guess and sits there.", "Simpler variants"),
    ("info_gain_no_stay", "Information gain, never waits", "Information gain that must always move.", "Simpler variants"),
    ("thompson", "Guess and check, every reading", "Picks a new likely spot after each reading.", "Simpler variants"),
    ("sweep_5", "Sweep only", "Covers the room in lanes and never approaches.", "Simpler variants"),
    ("wander", "Wander only", "Moves at random.", "Simpler variants"),
]


class Cancelled(Exception):
    """The user stopped this search."""


@dataclass(frozen=True)
class Setup:
    room: float
    sigma: float
    strength: float
    light: tuple
    start: tuple
    seed: int
    background: float = Prior().background_mean

    @classmethod
    def parse(cls, data) -> "Setup":
        """Check and tidy a setup from the browser. Raises ValueError with a readable message."""
        if not isinstance(data, dict):
            raise ValueError("The setup is missing.")

        def number(value, name, low, high):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be a number from {low:g} to {high:g}.")
            return value

        def point(value, name):
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f"{name} needs two coordinates.")
            return tuple(round(float(number(v, f"{name} position", 0, room)), 2) for v in value)

        room = number(data.get("room"), "Room size", *LIMITS["room"])
        seed = number(data.get("seed"), "Noise pattern", *LIMITS["seed"])
        if room != int(room) or seed != int(seed):
            raise ValueError("Room size and noise pattern must be whole numbers.")
        return cls(float(room), round(float(number(data.get("sigma"), "Sensor noise", *LIMITS["sigma"])), 2),
                   round(float(number(data.get("strength"), "Light strength", *LIMITS["strength"])), 1),
                   point(data.get("light"), "Light"), point(data.get("start"), "Robot"), int(seed))

    @property
    def scenario(self) -> Scenario:
        return Scenario(room=self.room, sigma=self.sigma)

    @property
    def world(self) -> World:
        """The chosen room with this seed's sensor noise. Both robots get the same noise, reading by reading."""
        return replace(World.generate(self.scenario, self.seed), source=np.array(self.light, float),
                       strength=self.strength, background=self.background)


def reach(strength: float, sigma: float) -> float:
    """Distance in metres at which the light is exactly as strong as the sensor noise."""
    return math.sqrt(max(strength / sigma - SOFTENING, 0.0))


def shrink(weight: np.ndarray, k: int) -> np.ndarray:
    """Average belief per cell over k x k blocks. Edge blocks may be smaller."""
    edges = np.arange(0, len(weight), k)
    size = np.diff(np.append(edges, len(weight)))
    return np.add.reduceat(np.add.reduceat(weight, edges, 0), edges, 1) / np.outer(size, size)


def pack(frames: list) -> str:
    """Same scheme as viz/export_race.py: each frame stored as its change from the last, then compressed."""
    raw = np.array(frames, np.uint8)
    raw[1:] -= raw[:-1].copy()
    return base64.b64encode(zlib.compress(raw.tobytes(), 6)).decode()


def simulate(setup: Setup, planner: str, on_step=None) -> dict:
    """Run one search and record everything the browser shows. on_step(readings) may raise to stop it."""
    if planner not in REGISTRY:
        raise ValueError(f"Unknown strategy {planner!r}.")
    scenario, world, steps, frames, peaks = setup.scenario, setup.world, [], [], []

    def watch(state, decision):
        if on_step:
            on_step(len(state.history))
        b, e = state.belief, state.estimate
        w = shrink(b.weight, max(1, round(b.n / PIXELS)))
        peak = float(w.max())
        frames.append(np.round(np.sqrt(w / peak) * 255).astype(np.uint8))
        peaks.append(float(f"{peak / b.cell**2:.4g}"))
        scores = decision and decision.scores
        steps.append(dict(
            at=[round(float(v), 4) for v in state.position], reading=round(state.history[-1][1], 3),
            guess=[round(float(v), 4) for v in e.location], confidence=round(e.confidence, 6),
            spread=round(spread(b, e.location), 2), travel=round(scenario.travel_budget - state.travel_left, 6),
            action=None if decision is None else int(decision.action), reason=None if decision is None else decision.reason,
            scores=[None if np.isnan(v) else float(f"{v:.5g}") for v in scores.values] if scores else None,
            metric=scores.metric if scores else None))

    e = run_episode(scenario, make_planner(planner), setup.seed, world=world, start=setup.start,
                    observer=watch, threshold=LEVELS[-1], watch=LEVELS[:-1])
    crossed = {c["threshold"]: c for c in e.crossings}
    stops = []
    for level in LEVELS:
        c = crossed.get(level)
        error = c["error"] if c else e.error
        stops.append(dict(level=level, readings=c["readings"] if c else e.readings, travel=c["travel"] if c else e.travel, error=round(error, 4),
                          outcome="timeout" if not c else "success" if error <= SUCCESS_RADIUS else "wrong"))
    side = frames[0].shape[0]
    cell = scenario.default_cell * max(1, round(scenario.room / scenario.default_cell / PIXELS))
    return dict(planner=planner, setup=dict(asdict(setup), light=list(setup.light), start=list(setup.start)), steps=steps, stops=stops, side=side, pixel=cell, peaks=peaks, frames=pack(frames),
                travel_budget=scenario.travel_budget, reading_budget=scenario.reading_budget)
