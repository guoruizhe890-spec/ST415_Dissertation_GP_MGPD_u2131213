"""Scoring-rule fitting for either model with reproducible common random seeds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
from scipy.optimize import differential_evolution, minimize

from .brown_resnick import BrownResnickParams
from .models import GPBCParams
from .scoring import CombinedScorer


@dataclass(frozen=True)
class OptimizerConfig:
    de_maxiter: int
    de_popsize: int
    nm_maxiter: int
    model_samples: int
    fixed_seed: int = 42


@dataclass
class FitResult:
    model: str
    parameters: dict[str, float]
    objective: float
    de_objective: float
    n_evaluations: int


class ScoreFitter:
    """DE + Nelder-Mead fitter shared by GP-MGPD and Brown-Resnick.

    Each objective call uses the same seed.  This is the common-random-numbers
    control required for a stable stochastic score surface.
    """

    def __init__(
        self,
        model_name: str,
        model,
        observations: list[np.ndarray],
        locations: np.ndarray,
        scorer: CombinedScorer,
        config: OptimizerConfig,
    ):
        self.model_name = model_name
        self.model = model
        self.observations = [np.asarray(y, dtype=float) for y in observations]
        self.locations = np.asarray(locations, dtype=float)
        self.scorer = scorer
        self.config = config
        self.n_evaluations = 0

    def _parameter_object(self, vector: np.ndarray, fixed: Mapping[str, float]):
        if self.model_name == "brown_resnick":
            return BrownResnickParams(alpha=float(vector[0]), range_=float(vector[1]))
        if self.model_name == "gp_mgpd":
            return GPBCParams(
                sigma_squared=float(vector[0]),
                length_scale=float(vector[1]),
                sigma=float(fixed["sigma"]),
                gamma=float(fixed["gamma"]),
            )
        raise ValueError(f"unknown model: {self.model_name}")

    def fit(self, bounds: list[tuple[float, float]], fixed: Mapping[str, float] | None = None) -> FitResult:
        fixed = {} if fixed is None else dict(fixed)

        def objective(vector: np.ndarray) -> float:
            self.n_evaluations += 1
            try:
                parameters = self._parameter_object(vector, fixed)
                samples = self.model.sample(
                    parameters, self.config.model_samples, self.config.fixed_seed
                )
                value = self.scorer.score_dataset(samples, self.observations, self.locations)
                return value if np.isfinite(value) else 1e12
            except Exception:
                return 1e12

        de_result = differential_evolution(
            objective,
            bounds=bounds,
            seed=self.config.fixed_seed,
            maxiter=self.config.de_maxiter,
            popsize=self.config.de_popsize,
            workers=1,
            updating="deferred",
            polish=False,
            disp=False,
        )
        nm_result = minimize(
            objective,
            x0=de_result.x,
            method="Nelder-Mead",
            options={"maxiter": self.config.nm_maxiter, "xatol": 1e-4, "fatol": 1e-4},
        )
        best = nm_result if nm_result.fun < de_result.fun else de_result
        if self.model_name == "brown_resnick":
            parameters = {"alpha": float(best.x[0]), "range": float(best.x[1])}
        else:
            parameters = {
                "sigma_squared": float(best.x[0]),
                "length_scale": float(best.x[1]),
                "sigma": float(fixed["sigma"]),
                "gamma": float(fixed["gamma"]),
            }
        return FitResult(
            model=self.model_name,
            parameters=parameters,
            objective=float(best.fun),
            de_objective=float(de_result.fun),
            n_evaluations=self.n_evaluations,
        )
