"""Scoring rules shared by both model classes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist


def energy_score(samples: np.ndarray, observation: np.ndarray, beta: float = 1.0) -> float:
    """Monte-Carlo Energy Score using the actual number of simulated fields."""
    samples = np.asarray(samples, dtype=float)
    observation = np.asarray(observation, dtype=float)
    if samples.ndim != 2 or observation.shape != (samples.shape[1],):
        raise ValueError("samples must be (m, d) and observation must be (d,)")
    if len(samples) < 2:
        raise ValueError("at least two simulated fields are required")
    distances_to_observation = np.linalg.norm(samples - observation[None, :], axis=1) ** beta
    pairwise = cdist(samples, samples) ** beta
    m = len(samples)
    return float(2.0 * distances_to_observation.mean() - (pairwise.sum() - np.trace(pairwise)) / (m * (m - 1)))


def variogram_score(
    samples: np.ndarray,
    observation: np.ndarray,
    locations: np.ndarray,
    p: float = 1.0,
    bandwidth: float | None = None,
) -> float:
    """Distance-weighted variogram score, matching the Chapter 4 convention."""
    samples = np.asarray(samples, dtype=float)
    observation = np.asarray(observation, dtype=float)
    distances = cdist(locations, locations)
    if bandwidth is None:
        bandwidth = float(np.median(distances[distances > 0]))
    weights = np.exp(-distances / bandwidth)
    np.fill_diagonal(weights, 0.0)
    weights /= weights.sum()
    observed = np.abs(observation[:, None] - observation[None, :]) ** p
    expected = np.mean(np.abs(samples[:, :, None] - samples[:, None, :]) ** p, axis=0)
    return float(np.sum(weights * (observed - expected) ** 2))


@dataclass(frozen=True)
class CombinedScorer:
    """Chapter 4 score: alpha_energy * ES + alpha_variogram * VS."""

    alpha_energy: float = 0.5
    alpha_variogram: float = 0.5

    def __post_init__(self) -> None:
        if self.alpha_energy < 0 or self.alpha_variogram < 0:
            raise ValueError("score weights must be non-negative")
        if self.alpha_energy + self.alpha_variogram <= 0:
            raise ValueError("at least one score weight must be positive")

    def score_dataset(
        self, samples: np.ndarray, observations: list[np.ndarray], locations: np.ndarray
    ) -> float:
        values = [
            self.alpha_energy * energy_score(samples, y)
            + self.alpha_variogram * variogram_score(samples, y, locations)
            for y in observations
        ]
        return float(np.mean(values))
