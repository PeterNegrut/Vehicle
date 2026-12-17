"""When to stop, and where to say the source is."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import fft
from scipy.ndimage import convolve

from .spec import DECLARE_CONFIDENCE, SUCCESS_RADIUS


@lru_cache
def disk_kernel(cell: float, radius: float = SUCCESS_RADIUS, fractional_area: bool = True) -> np.ndarray:
    """How much of each nearby cell lies inside the success disk.

    Measured on a 41 x 41 subgrid, assuming belief is even within a cell.
    fractional_area=False counts a cell fully whenever its center is inside, which
    inflates the disk on coarse grids (by 27% at 20 cm) and so inflates confidence.
    """
    reach = int(np.ceil(radius / cell + 0.5))
    offsets = np.arange(-reach, reach + 1) * cell
    if not fractional_area:
        return (np.hypot(offsets[:, None], offsets) <= radius + 1e-9).astype(float)
    k = 41
    inner = ((np.arange(k) + 0.5) / k - 0.5) * cell
    fine = (offsets[:, None] + inner).ravel()
    inside = np.hypot(fine[:, None], fine) <= radius
    m = len(offsets)
    return inside.reshape(m, k, m, k).mean(axis=(1, 3))


@lru_cache
def _kernel_fft(n: int, cell: float, fractional_area: bool):
    kernel = disk_kernel(cell, fractional_area=fractional_area)
    size = fft.next_fast_len(n + len(kernel) - 1, real=True)
    return size, fft.rfft2(kernel, (size, size))


@dataclass(frozen=True)
class Estimate:
    location: np.ndarray
    confidence: float  # belief within SUCCESS_RADIUS of location

    @property
    def ready(self) -> bool:
        return self.confidence >= DECLARE_CONFIDENCE


def could_declare(belief, fractional_area: bool = True, threshold: float = DECLARE_CONFIDENCE) -> bool:
    """False when no disk can possibly hold enough belief. Much cheaper than the search."""
    area = disk_kernel(belief.cell, fractional_area=fractional_area).sum()
    return bool(belief.weight.max() * area >= threshold - 1e-9)


def best_estimate(belief, fractional_area: bool = True, method: str = "fft") -> Estimate:
    """The grid location most likely to count as a success."""
    if method == "fft":
        n, (size, kernel) = belief.n, _kernel_fft(belief.n, belief.cell, fractional_area)
        reach = len(disk_kernel(belief.cell, fractional_area=fractional_area)) // 2
        full = fft.irfft2(fft.rfft2(belief.weight, (size, size)) * kernel, (size, size))
        mass = full[reach : reach + n, reach : reach + n]
    else:
        mass = convolve(belief.weight, disk_kernel(belief.cell, fractional_area=fractional_area), mode="constant")
    i = np.unravel_index(mass.argmax(), mass.shape)
    return Estimate(np.array([belief.x[i], belief.y[i]]), float(min(mass[i], 1.0)))


def spread(belief, location) -> float:
    """Median distance, in metres, between the source and a location under the belief."""
    d = np.hypot(belief.x - location[0], belief.y - location[1]).ravel()
    bins = np.round(d / belief.cell).astype(int)
    cdf = np.cumsum(np.bincount(bins, belief.weight.ravel()))
    return float(np.searchsorted(cdf, 0.5 * cdf[-1]) * belief.cell)
