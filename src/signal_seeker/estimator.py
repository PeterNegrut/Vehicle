"""Grid Bayes estimator.

Given a source location, the reading is linear in strength P and background b,
so every cell carries its own exact Gaussian over (P, b) plus a location weight.
"""
import numpy as np

from .spec import Prior, falloff


class GridBelief:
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

    def predict(self, position, cells=slice(None)):
        """Mean and variance of a reading at position, for each assumed source cell."""
        h = falloff(position[0] - self.x.ravel()[cells], position[1] - self.y.ravel()[cells])
        s, b = self.strength.ravel()[cells], self.background.ravel()[cells]
        vs, vb, c = (a.ravel()[cells] for a in (self.var_s, self.var_b, self.cov))
        return s * h + b, np.maximum((vs * h + 2 * c) * h + vb, 0.0) + self.sigma**2

    def update(self, position, reading: float) -> None:
        h = falloff(position[0] - self.x, position[1] - self.y)
        gain_s = h * self.var_s + self.cov
        gain_b = h * self.cov + self.var_b
        var = h * gain_s + gain_b + self.sigma**2
        surprise = reading - self.strength * h - self.background
        self.log_weight -= 0.5 * (np.log(var) + surprise**2 / var)
        self.log_weight -= self.log_weight.max()
        self.strength += gain_s * surprise / var
        self.background += gain_b * surprise / var
        self.var_s -= gain_s**2 / var
        self.var_b -= gain_b**2 / var
        self.cov -= gain_s * gain_b / var
        weight = np.exp(self.log_weight)
        self.weight = weight / weight.sum()
