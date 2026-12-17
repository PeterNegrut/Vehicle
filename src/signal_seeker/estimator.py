"""Grid Bayes estimator.

Given a source location, the reading is linear in strength P and background b,
so every cell carries its own exact Gaussian over (P, b) plus a location weight.
"""
import numpy as np

from .spec import Prior, falloff

_BLOCK = 8192  # cells updated at a time, so the working set stays in CPU cache


class _Belief:
    """Everything that can be read from a belief."""

    def predict(self, position, cells=slice(None)):
        """Mean and variance of a reading at position, for each assumed source cell."""
        h = falloff(position[0] - self.x.ravel()[cells], position[1] - self.y.ravel()[cells])
        s, b = self.strength.ravel()[cells], self.background.ravel()[cells]
        vs, vb, c = (a.ravel()[cells] for a in (self.var_s, self.var_b, self.cov))
        return s * h + b, np.maximum((vs * h + 2 * c) * h + vb, 0.0) + self.sigma**2


_ARRAYS = ("x", "y", "strength", "background", "var_s", "var_b", "cov", "weight")


class BeliefView(_Belief):
    """Read-only window onto a GridBelief. No copying, no update method."""

    def __init__(self, belief: "GridBelief"):
        self.n, self.room, self.cell, self.sigma = belief.n, belief.room, belief.cell, belief.sigma
        for name in _ARRAYS:
            view = getattr(belief, name).view()
            view.setflags(write=False)
            setattr(self, name, view)


class GridBelief(_Belief):
    def __init__(self, room: float, cell: float, sigma: float, prior: Prior = Prior()):
        self.n = int(round(room / cell))
        self.room, self.cell, self.sigma = room, room / self.n, sigma
        centers = self.cell * (np.arange(self.n) + 0.5)
        self.x, self.y = np.meshgrid(centers, centers)  # arrays are [row=y, col=x]
        shape = self.x.shape
        self.strength = np.full(shape, prior.strength_mean)
        self.background = np.full(shape, prior.background_mean)
        self.var_s = np.full(shape, prior.strength_sd**2)
        self.var_b = np.full(shape, prior.background_sd**2)
        self.cov = np.zeros(shape)
        self.log_weight = np.zeros(shape)
        self.weight = np.full(shape, 1.0 / self.n**2)

    def update(self, position, reading: float) -> None:
        flat = [a.reshape(-1) for a in (self.x, self.y, self.strength, self.background,
                                        self.var_s, self.var_b, self.cov, self.log_weight)]
        for i in range(0, self.n**2, _BLOCK):
            x, y, s, b, vs, vb, c, lw = (a[i : i + _BLOCK] for a in flat)
            h = falloff(position[0] - x, position[1] - y)
            gain_s = h * vs + c
            gain_b = h * c + vb
            var = h * gain_s + gain_b + self.sigma**2
            surprise = (reading - s * h - b) / var
            lw -= 0.5 * (np.log(var) + surprise * surprise * var)
            s += gain_s * surprise
            b += gain_b * surprise
            vs -= gain_s * gain_s / var
            vb -= gain_b * gain_b / var
            c -= gain_s * gain_b / var
        self.log_weight -= self.log_weight.max()
        np.exp(self.log_weight, out=self.weight)
        self.weight /= self.weight.sum()
