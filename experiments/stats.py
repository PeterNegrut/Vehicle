"""Intervals for paired experiments where every condition reuses the same seeds."""
import numpy as np


def seed_bootstrap(values, level: float = 0.95, draws: int = 10_000, seed: int = 0) -> tuple:
    """(mean, low, high) of a [seed, condition] table, with conditions weighted equally.

    A seed sets the room layout, strength, background and noise in every condition, so one
    lucky seed is lucky in several columns at once. Whole rows are resampled to keep that.
    Resampling each column separately would treat them as independent evidence.
    """
    v = np.asarray(values, float)
    rows = v if v.ndim == 1 else v.mean(axis=1)
    rng = np.random.default_rng(seed)
    means = np.concatenate([rows[rng.integers(len(rows), size=(500, len(rows)))].mean(1) for _ in range(draws // 500)])
    return (float(rows.mean()), *map(float, np.quantile(means, [(1 - level) / 2, (1 + level) / 2])))
