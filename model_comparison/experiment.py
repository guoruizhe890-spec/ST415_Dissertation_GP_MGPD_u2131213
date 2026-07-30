"""Resumable 2x2 GP-MGPD versus Brown-Resnick simulation study."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Literal

import numpy as np

from .brown_resnick import BrownResnickParams
from .fitting import OptimizerConfig, ScoreFitter
from .models import BrownResnickCommonMarginModel, GPBCCommonMarginModel, GPBCParams
from .scoring import CombinedScorer, energy_score, variogram_score


ModelName = Literal["gp_mgpd", "brown_resnick"]


@dataclass(frozen=True)
class Scenario:
    name: str
    dgp_model: ModelName
    parameters: dict[str, float]


@dataclass(frozen=True)
class StudyConfig:
    mode: Literal["smoke", "full"]
    locations_per_dimension: int
    n_train_values: tuple[int, ...]
    n_test: int
    replicates: int
    model_samples: int
    calibration_size: int
    de_maxiter: int
    de_popsize: int
    nm_maxiter: int
    seed: int
    scenarios: tuple[Scenario, ...]


def regular_spatial_grid(points_per_dimension: int) -> np.ndarray:
    """Synthetic regular 2D grid with the same spacing as Chapter 4.

    The numerical coordinate range is retained from the original simulation
    notebook solely to preserve its pairwise-distance structure.  It is not
    real geographic data and does not represent an East China analysis.
    """
    longitudes = np.linspace(115.0, 125.0, points_per_dimension)
    latitudes = np.linspace(25.0, 40.0, points_per_dimension)
    longitude_grid, latitude_grid = np.meshgrid(longitudes, latitudes)
    return np.column_stack([longitude_grid.ravel(), latitude_grid.ravel()])


# Kept for compatibility with the first smoke notebook.  New code uses the
# neutral name above.
east_china_grid = regular_spatial_grid


def smoke_config() -> StudyConfig:
    return StudyConfig(
        mode="smoke",
        locations_per_dimension=3,
        n_train_values=(3,),
        n_test=2,
        replicates=1,
        model_samples=6,
        calibration_size=96,
        de_maxiter=1,
        de_popsize=3,
        nm_maxiter=4,
        seed=20250622,
        scenarios=(
            Scenario(
                "gpbc_set1", "gp_mgpd",
                {"sigma_squared": 2.0, "length_scale": 1.5, "sigma": 1.0, "gamma": 0.5},
            ),
            Scenario("br_moderate", "brown_resnick", {"alpha": 1.0, "range": 4.0}),
        ),
    )


def pilot_config() -> StudyConfig:
    """Intermediate 100-site 2x2 study used for inspecting non-smoke output."""

    return StudyConfig(
        mode="pilot",
        locations_per_dimension=10,
        n_train_values=(10, 50),
        n_test=30,
        replicates=3,
        model_samples=15,
        calibration_size=256,
        de_maxiter=3,
        de_popsize=4,
        nm_maxiter=12,
        seed=20240204,
        scenarios=(
            Scenario("gpbc_set1", "gp_mgpd", {"sigma_squared": 2.0, "length_scale": 1.5, "sigma": 1.0, "gamma": 0.5}),
            Scenario("gpbc_set2", "gp_mgpd", {"sigma_squared": 4.2, "length_scale": 1.3, "sigma": 0.65, "gamma": 0.4}),
            Scenario("gpbc_set3", "gp_mgpd", {"sigma_squared": 3.6, "length_scale": 1.1, "sigma": 0.9, "gamma": 0.3}),
            Scenario("br_smooth_long_range", "brown_resnick", {"alpha": 0.6, "range": 5.5}),
            Scenario("br_moderate", "brown_resnick", {"alpha": 1.0, "range": 4.0}),
            Scenario("br_rough_short_range", "brown_resnick", {"alpha": 1.4, "range": 2.5}),
        ),
    )


def chapter4_full_config() -> StudyConfig:
    """Expensive, opt-in protocol matching the Chapter 4 spatial grid/settings.

    This intentionally is not run by the smoke suite.  With exact
    Brown-Resnick simulation, users should consider a staged pilot before
    increasing all three dimensions (locations, replications, optimisation).
    """
    return StudyConfig(
        mode="full",
        locations_per_dimension=10,
        n_train_values=(10, 20, 50, 80, 120),
        n_test=30,
        replicates=20,
        model_samples=30,
        calibration_size=4096,
        de_maxiter=50,
        de_popsize=10,
        nm_maxiter=200,
        seed=20240204,
        scenarios=(
            Scenario("gpbc_set1", "gp_mgpd", {"sigma_squared": 2.0, "length_scale": 1.5, "sigma": 1.0, "gamma": 0.5}),
            Scenario("gpbc_set2", "gp_mgpd", {"sigma_squared": 4.2, "length_scale": 1.3, "sigma": 0.65, "gamma": 0.4}),
            Scenario("gpbc_set3", "gp_mgpd", {"sigma_squared": 3.6, "length_scale": 1.1, "sigma": 0.9, "gamma": 0.3}),
            Scenario("br_smooth", "brown_resnick", {"alpha": 0.6, "range": 5.5}),
            Scenario("br_moderate", "brown_resnick", {"alpha": 1.0, "range": 4.0}),
            Scenario("br_rough", "brown_resnick", {"alpha": 1.4, "range": 2.5}),
        ),
    )


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class ComparisonStudy:
    """Run every cell of the 2x2 design and write one file per completed fit."""

    def __init__(self, project_root: Path, output_dir: Path, config: StudyConfig):
        self.project_root = Path(project_root)
        self.output_dir = Path(output_dir)
        self.config = config
        self.locations = regular_spatial_grid(config.locations_per_dimension)
        self.scorer = CombinedScorer(alpha_energy=0.5, alpha_variogram=0.5)

    def _models(self):
        # The GP-MGPD marginal calibration is parameter-specific.  Fixing its
        # sigma/gamma only during fitting isolates the dependence comparison.
        gp = GPBCCommonMarginModel(
            self.locations,
            self.project_root,
            fixed_sigma=1.0,
            fixed_gamma=0.5,
            calibration_size=self.config.calibration_size,
        )
        br = BrownResnickCommonMarginModel(self.locations)
        return {"gp_mgpd": gp, "brown_resnick": br}

    @staticmethod
    def _parameter_object(scenario: Scenario):
        if scenario.dgp_model == "gp_mgpd":
            return GPBCParams(**scenario.parameters)
        return BrownResnickParams(
            alpha=scenario.parameters["alpha"], range_=scenario.parameters["range"]
        )

    def _fit_bounds_and_fixed(self, model_name: ModelName, scenario: Scenario):
        if model_name == "brown_resnick":
            return [(0.15, 1.95), (0.5, 12.0)], {}
        # sigma and gamma define the GP-MGPD marginal layer.  They are fixed
        # because both models are scored after common-margin standardisation.
        return [(1.0, 6.0), (0.5, 3.0)], {"sigma": 1.0, "gamma": 0.5}

    def _generate_dataset(self, scenario: Scenario, n_train: int, replicate: int):
        models = self._models()
        generator = models[scenario.dgp_model]
        parameters = self._parameter_object(scenario)
        root_seed = self.config.seed + 100_000 * replicate + 10_000 * n_train
        training = generator.sample(parameters, n_train, root_seed + 11)
        validation = generator.sample(parameters, self.config.n_test, root_seed + 29)
        return [row.copy() for row in training], [row.copy() for row in validation]

    @staticmethod
    def _relative_parameter_error(true: dict[str, float], fitted: dict[str, float], names: tuple[str, ...]):
        components = [((fitted[name] - true[name]) / max(abs(true[name]), 1e-12)) ** 2 for name in names]
        return float(np.sqrt(np.mean(components)))

    def _result_path(self, scenario: Scenario, n_train: int, replicate: int, fitted_model: ModelName) -> Path:
        return self.output_dir / "replications" / (
            f"{scenario.name}__n{n_train:03d}__rep{replicate:03d}__fit_{fitted_model}.json"
        )

    def _fit_one(
        self,
        scenario: Scenario,
        n_train: int,
        replicate: int,
        fitted_model: ModelName,
        training: list[np.ndarray],
        validation: list[np.ndarray],
    ) -> dict:
        path = self._result_path(scenario, n_train, replicate, fitted_model)
        if path.exists():
            return _read_json(path)

        models = self._models()
        bounds, fixed = self._fit_bounds_and_fixed(fitted_model, scenario)
        optimizer = OptimizerConfig(
            de_maxiter=self.config.de_maxiter,
            de_popsize=self.config.de_popsize,
            nm_maxiter=self.config.nm_maxiter,
            model_samples=self.config.model_samples,
            fixed_seed=self.config.seed + 1_000 * replicate + (17 if fitted_model == "brown_resnick" else 0),
        )
        started = time.perf_counter()
        fitter = ScoreFitter(fitted_model, models[fitted_model], training, self.locations, self.scorer, optimizer)
        fit = fitter.fit(bounds, fixed=fixed)
        elapsed = time.perf_counter() - started

        if fitted_model == "brown_resnick":
            fitted_parameters = BrownResnickParams(alpha=fit.parameters["alpha"], range_=fit.parameters["range"])
        else:
            fitted_parameters = GPBCParams(**fit.parameters)
        prediction_samples = models[fitted_model].sample(
            fitted_parameters,
            self.config.model_samples,
            optimizer.fixed_seed + 1_000_003,
        )
        validation_energy = float(np.mean([energy_score(prediction_samples, y) for y in validation]))
        validation_variogram = float(
            np.mean([variogram_score(prediction_samples, y, self.locations) for y in validation])
        )
        validation_combined = self.scorer.score_dataset(prediction_samples, validation, self.locations)

        parameter_error = None
        if scenario.dgp_model == fitted_model:
            names = ("alpha", "range") if fitted_model == "brown_resnick" else ("sigma_squared", "length_scale")
            truth = scenario.parameters if fitted_model == "brown_resnick" else scenario.parameters
            parameter_error = self._relative_parameter_error(truth, fit.parameters, names)

        result = {
            "scenario": scenario.name,
            "dgp_model": scenario.dgp_model,
            "dgp_parameters": scenario.parameters,
            "fitted_model": fitted_model,
            "n_train": n_train,
            "n_test": self.config.n_test,
            "replicate": replicate,
            "fitted_parameters": fit.parameters,
            "training_objective": fit.objective,
            "validation_energy_score": validation_energy,
            "validation_variogram_score": validation_variogram,
            "validation_combined_score": validation_combined,
            "same_model_relative_parameter_error": parameter_error,
            "optimizer_evaluations": fit.n_evaluations,
            "elapsed_seconds": elapsed,
            "mode": self.config.mode,
        }
        _write_json_atomic(path, result)
        return result

    def run(self) -> list[dict]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(self.output_dir / "study_config.json", asdict(self.config))
        results = []
        for scenario in self.config.scenarios:
            for n_train in self.config.n_train_values:
                for replicate in range(self.config.replicates):
                    training, validation = self._generate_dataset(scenario, n_train, replicate)
                    for fitted_model in ("gp_mgpd", "brown_resnick"):
                        results.append(
                            self._fit_one(
                                scenario, n_train, replicate, fitted_model, training, validation
                            )
                        )
        _write_json_atomic(self.output_dir / "study_results.json", {"results": results})
        return results
