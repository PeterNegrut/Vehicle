"""When to stop, and where to say the source is."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import convolve
from scipy.signal import fftconvolve

from .spec import DECLARE_CONFIDENCE, SUCCESS_RADIUS


@lru_cache
def disk_kernel(cell: float, radius: float = SUCCESS_RADIUS, exact_area: bool = True) -> np.ndarray:
    """How much of each nearby cell lies inside the success disk.

    exact_area=False counts a cell fully whenever its center is inside, which
    inflates the disk on coarse grids (by 27% at 20 cm) and so inflates confidence.
    """
    reach = int(np.ceil(radius / cell + 0.5))
    offsets = np.arange(-reach, reach + 1) * cell
    if not exact_area:
        return (np.hypot(offsets[:, None], offsets) <= radius + 1e-9).astype(float)
    k = 41
    inner = ((np.arange(k) + 0.5) / k - 0.5) * cell
    fine = (offsets[:, None] + inner).ravel()
    inside = np.hypot(fine[:, None], fine) <= radius
    m = len(offsets)
    return inside.reshape(m, k, m, k).mean(axis=(1, 3))


@dataclass(frozen=True)
class Estimate:
    location: np.ndarray
    confidence: float  # belief within SUCCESS_RADIUS of location

    @property
    def ready(self) -> bool:
        return self.confidence >= DECLARE_CONFIDENCE


def best_estimate(belief, exact_area: bool = True, method: str = "fft") -> Estimate:
    """The location most likely to count as a success."""
    kernel = disk_kernel(belief.cell, exact_area=exact_area)
    if method == "fft":
        mass = fftconvolve(belief.weight, kernel, mode="same")
    else:
        mass = convolve(belief.weight, kernel, mode="constant")
    i = np.unravel_index(mass.argmax(), mass.shape)
    return Estimate(np.array([belief.x[i], belief.y[i]]), float(min(mass[i], 1.0)))
