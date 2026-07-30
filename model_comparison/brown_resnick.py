"""Finite-dimensional exact Brown-Resnick simulation.

This module ports the Brown-Resnick branch of ``simu_extrfcts`` from
Oesting and Strokorb's companion R code.  Their ``vario`` object is a
semivariogram v(h), so the underlying Gaussian increment has
Var(W(s) - W(t)) = 2 v(s - t).  Keeping this convention explicit avoids
the common factor-of-two error in Brown-Resnick implementations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import norm


@dataclass(frozen=True)
class BrownResnickParams:
    """Power-semivariogram parameters v(h) = (||h|| / range_) ** alpha."""

    alpha: float
    range_: float

    def validate(self) -> None:
        if not 0.0 < self.alpha < 2.0:
            raise ValueError("alpha must lie strictly between 0 and 2")
        if self.range_ <= 0.0:
            raise ValueError("range_ must be positive")


def power_semivariogram(distances: np.ndarray, params: BrownResnickParams) -> np.ndarray:
    """Return the R-code semivariogram convention v(h)."""
    params.validate()
    return np.power(np.asarray(distances, dtype=float) / params.range_, params.alpha)


def brown_resnick_extremal_coefficient(
    distances: np.ndarray, params: BrownResnickParams
) -> np.ndarray:
    """Theoretical pairwise extremal coefficient under this semivariogram convention.

    Since Var(W(s)-W(t)) = 2 v(s-t), theta(h)=2 Phi(sqrt(v(h))/sqrt(2)).
    """
    semivariogram = power_semivariogram(distances, params)
    return 2.0 * norm.cdf(np.sqrt(semivariogram) / np.sqrt(2.0))


class BrownResnickSampler:
    """Exact finite-dimensional simulator using the extremal-functions algorithm.

    The process has standard unit-Frechet margins.  For a finite set of sites,
    the algorithm simulates only spectral functions that can contribute to the
    pointwise maximum, matching the R function ``simu_extrfcts(...,
    type='brownresnick', rel.subgrid=1)``.
    """

    def __init__(self, locations: np.ndarray, jitter: float = 1e-10):
        locations = np.asarray(locations, dtype=float)
        if locations.ndim != 2 or len(locations) < 1:
            raise ValueError("locations must have shape (n_locations, n_dimensions)")
        if not np.all(np.isfinite(locations)):
            raise ValueError("locations must be finite")
        self.locations = locations
        self.n_locations = locations.shape[0]
        self.jitter = float(jitter)
        self._distance_matrix = cdist(locations, locations)

    def semivariogram_matrix(self, params: BrownResnickParams) -> np.ndarray:
        return power_semivariogram(self._distance_matrix, params)

    def conditional_covariance(self, anchor: int, params: BrownResnickParams) -> np.ndarray:
        """Covariance of Gaussian increments W(s)-W(s_anchor).

        This is exactly the R expression
        ``vario(x_i-x_k)+vario(x_j-x_k)-vario(x_i-x_j)``.
        """
        if not 0 <= anchor < self.n_locations:
            raise IndexError("anchor is outside the location array")
        variogram = self.semivariogram_matrix(params)
        anchor_values = variogram[:, anchor]
        covariance = anchor_values[:, None] + anchor_values[None, :] - variogram
        covariance = 0.5 * (covariance + covariance.T)
        covariance[anchor, :] = 0.0
        covariance[:, anchor] = 0.0
        return covariance

    def conditional_spectral(
        self, anchor: int, params: BrownResnickParams, rng: np.random.Generator
    ) -> np.ndarray:
        """Sample V^(anchor), normalised so V^(anchor)(anchor)=1."""
        covariance = self.conditional_covariance(anchor, params)
        active = np.ones(self.n_locations, dtype=bool)
        active[anchor] = False
        values = np.ones(self.n_locations, dtype=float)
        if not np.any(active):
            return values

        sub_covariance = covariance[np.ix_(active, active)]
        diagonal = np.diag(sub_covariance)
        # A tiny diagonal perturbation only stabilises the Cholesky factor; it
        # is not part of the model and is negligible relative to simulation error.
        sub_covariance = sub_covariance + self.jitter * np.eye(sub_covariance.shape[0])
        gaussian = rng.multivariate_normal(
            mean=np.zeros(sub_covariance.shape[0]), cov=sub_covariance, method="cholesky"
        )
        values[active] = np.exp(gaussian - 0.5 * diagonal)
        return values

    def sample_one(self, params: BrownResnickParams, rng: np.random.Generator) -> np.ndarray:
        """Draw one exact unit-Frechet Brown-Resnick vector."""
        params.validate()
        result = np.zeros(self.n_locations, dtype=float)
        for anchor in range(self.n_locations):
            poisson_time = float(rng.exponential())
            while 1.0 / poisson_time > result[anchor]:
                spectral = self.conditional_spectral(anchor, params, rng)
                candidate = spectral / poisson_time
                if anchor == 0 or np.all(candidate[:anchor] <= result[:anchor]):
                    result = np.maximum(result, candidate)
                poisson_time += float(rng.exponential())
        return result

    def sample(
        self, params: BrownResnickParams, n_samples: int, seed: int | None = None
    ) -> np.ndarray:
        """Draw ``n_samples`` exact independent unit-Frechet fields."""
        if n_samples < 1:
            raise ValueError("n_samples must be at least one")
        rng = np.random.default_rng(seed)
        return np.vstack([self.sample_one(params, rng) for _ in range(n_samples)])
