"""Expected information gain of a reading, and belief sampling to make it fast."""
import numpy as np


def sample_cells(belief, rng: np.random.Generator, count: int = 500, random_axis: bool = True) -> np.ndarray:
    """Randomized stratified draw of source cells (flat indices).

    Draw once per decision and reuse for every action. Two details keep all
    directions equal: jitter inside each stratum, because evenly spaced quantiles
    lock onto grid columns, and a coin flip between walking the grid by rows or by
    columns, because strata are precise along one axis and loose along the other.
    Without the flip, east/west scores are noisier and win about 50% more often.
    """
    by_column = random_axis and rng.random() < 0.5
    cdf = np.cumsum(belief.weight.T if by_column else belief.weight)
    cdf /= cdf[-1]
    positions = (np.arange(count) + rng.random(count)) / count
    cells = np.minimum(np.searchsorted(cdf, positions, side="right"), cdf.size - 1)
    if by_column:
        col, row = np.divmod(cells, belief.n)
        cells = row * belief.n + col
    return cells


def information_gain(belief, position, cells=None, chunk: int = 4_000_000) -> float:
    """Entropy of the predicted reading minus its average entropy given the source.

    Uncertainty in strength and background stays in the second term, so the
    result is information about the source *location* alone, in nats.
    """
    if cells is None:
        mean, var = belief.predict(position)
        weight = belief.weight.ravel()
    else:
        mean, var = belief.predict(position, cells)
        weight = np.full(len(cells), 1.0 / len(cells))
    sd = np.sqrt(var)
    low, high = (mean - 6 * sd).min(), (mean + 6 * sd).max()
    nodes = int(np.ceil((high - low) / (0.8 * sd.min())))
    width = (high - low) / nodes
    z = low + (np.arange(nodes) + 0.5) * width
    scaled, density = weight / (np.sqrt(2 * np.pi) * sd), np.empty(nodes)
    rows = max(1, chunk // len(mean))
    for i in range(0, nodes, rows):
        density[i : i + rows] = np.exp(-0.5 * ((z[i : i + rows, None] - mean) / sd) ** 2) @ scaled
    entropy = -width * np.sum(density * np.log(np.maximum(density, 1e-300)))
    return float(entropy - 0.5 * np.sum(weight * np.log(2 * np.pi * np.e * var)))
