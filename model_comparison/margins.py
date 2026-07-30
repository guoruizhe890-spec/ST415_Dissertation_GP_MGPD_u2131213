"""Common-margin transformations for a dependence-focused model comparison."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import gumbel_r


@dataclass
class EmpiricalGumbelMargin:
    """Map a model's componentwise margins to a common standard-Gumbel margin.

    Brown-Resnick is naturally unit-Frechet, for which log(Z) is standard Gumbel.
    GP-MGPD does not have the same closed-form marginal family.  For a fair
    dependence comparison we use a fixed, independent calibration sample to
    estimate each component's CDF, apply its PIT, and then use Gumbel quantiles.
    This deliberately removes marginal-family advantages from A vs C.
    """

    reference_samples: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.reference_samples, dtype=float)
        if values.ndim != 2 or len(values) < 10:
            raise ValueError("reference_samples must have at least 10 rows")
        if not np.all(np.isfinite(values)):
            raise ValueError("reference samples must be finite")
        self.reference_samples = np.sort(values, axis=0)

    def transform(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        one_vector = values.ndim == 1
        if one_vector:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != self.reference_samples.shape[1]:
            raise ValueError("values have incompatible shape")
        n_reference = len(self.reference_samples)
        uniforms = np.empty_like(values, dtype=float)
        for site in range(values.shape[1]):
            ranks = np.searchsorted(self.reference_samples[:, site], values[:, site], side="right")
            uniforms[:, site] = (ranks + 0.5) / (n_reference + 1.0)
        transformed = gumbel_r.ppf(np.clip(uniforms, 1e-8, 1.0 - 1e-8))
        return transformed[0] if one_vector else transformed


def unit_frechet_to_gumbel(values: np.ndarray) -> np.ndarray:
    """The exact common-margin transformation for Brown-Resnick fields."""
    values = np.asarray(values, dtype=float)
    if np.any(values <= 0) or not np.all(np.isfinite(values)):
        raise ValueError("unit-Frechet values must be finite and positive")
    return np.log(values)
