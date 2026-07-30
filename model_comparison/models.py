"""Adapters exposing GP-MGPD and Brown-Resnick through a common interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import importlib.util

import numpy as np

from .brown_resnick import BrownResnickParams, BrownResnickSampler
from .margins import EmpiricalGumbelMargin, unit_frechet_to_gumbel


@dataclass(frozen=True)
class GPBCParams:
    sigma_squared: float
    length_scale: float
    sigma: float
    gamma: float

    def validate(self) -> None:
        if min(self.sigma_squared, self.length_scale, self.sigma, self.gamma) <= 0:
            raise ValueError("all GP-MGPD parameters must be positive")


def load_gpbc_sampler(project_root: Path):
    """Import GPBCSampler directly from the existing project source file."""
    module_path = Path(project_root) / "GPBC_optimizer.py"
    if not module_path.exists():
        raise FileNotFoundError(f"cannot find existing GPBC source: {module_path}")
    spec = importlib.util.spec_from_file_location("gpbc_reference", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GPBCSampler


class GPBCCommonMarginModel:
    """Existing GP-MGPD sampler with empirical common-Gumbel margins."""

    def __init__(
        self,
        locations: np.ndarray,
        project_root: Path,
        fixed_sigma: float,
        fixed_gamma: float,
        calibration_size: int,
    ):
        self.locations = np.asarray(locations, dtype=float)
        self.project_root = Path(project_root)
        self.fixed_sigma = float(fixed_sigma)
        self.fixed_gamma = float(fixed_gamma)
        self.calibration_size = int(calibration_size)
        self._sampler_cls = load_gpbc_sampler(self.project_root)

    def _raw(self, params: GPBCParams, n_samples: int, seed: int) -> np.ndarray:
        params.validate()
        sampler = self._sampler_cls(self.locations, n_samples=n_samples, seed=seed)
        np.random.seed(seed)
        return sampler.generate_samples(
            params.sigma_squared, params.length_scale, params.sigma, params.gamma
        )

    def sample(self, params: GPBCParams, n_samples: int, seed: int) -> np.ndarray:
        calibration = self._raw(params, self.calibration_size, seed + 10_000_019)
        margin = EmpiricalGumbelMargin(calibration)
        return margin.transform(self._raw(params, n_samples, seed))


class BrownResnickCommonMarginModel:
    """Brown-Resnick already has exact unit-Frechet margins, hence log transform."""

    def __init__(self, locations: np.ndarray):
        self.locations = np.asarray(locations, dtype=float)
        self._sampler = BrownResnickSampler(self.locations)

    def sample(self, params: BrownResnickParams, n_samples: int, seed: int) -> np.ndarray:
        return unit_frechet_to_gumbel(self._sampler.sample(params, n_samples=n_samples, seed=seed))
