"""Benchmark orchestration for the real Dataset_floor1 surrogate task."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from wireless_sim.datasets.floor1 import Floor1DatasetConfig, build_floor1_dataset
from wireless_sim.training.baseline import BaselineTrainingConfig, train_baseline_model
from wireless_sim.training.persistence import BaselineModelArtifact, save_baseline_artifact

LOGGER = logging.getLogger(__name__)

FLOOR1_CLASSICAL_MODELS = ("random_forest", "xgboost", "lightgbm", "catboost")


@dataclass(frozen=True, slots=True)
class Floor1BenchmarkConfig:
    """Configuration for one reproducible floor1 benchmark run."""

    dataset: Floor1DatasetConfig = Floor1DatasetConfig()
    output_root: Path = Path("artifacts/floor1")
    run_name: str | None = None
    model_names: tuple[str, ...] = FLOOR1_CLASSICAL_MODELS
    test_size: float = 0.2
    random_state: int = 42
    n_estimators: int = 300
    max_depth: int | None = None
    continue_on_error: bool = True


@dataclass(slots=True)
class Floor1ModelRun:
    """Persisted outputs and metrics for one trained model."""

    model_name: str
    status: str
    metrics: dict[str, float] | None
    model_path: Path | None
    predictions_path: Path | None
    feature_importance_path: Path | None
    training_seconds: float
    error: str | None = None


@dataclass(slots=True)
class Floor1BenchmarkResult:
    """Full benchmark result across all requested models."""

    output_dir: Path
    dataset_rows: int
    simulations: int
    feature_count: int
    runs: list[Floor1ModelRun]
    summary_path: Path


def _run_output_dir(config: Floor1BenchmarkConfig) -> Path:
    if config.run_name:
        return config.output_root / config.run_name
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return config.output_root / f"run_{timestamp}"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _relative_or_none(path: Path | None) -> str | None:
    return str(path) if path is not None else None


def _dataset_config_payload(config: Floor1DatasetConfig) -> dict[str, Any]:
    return {
        "dataset_root": str(config.dataset_root),
        "rssi_dir_name": config.rssi_dir_name,
        "ap_dir_name": config.ap_dir_name,
        "floorplan_name": config.floorplan_name,
        "frequency_mhz": config.frequency_mhz,
        "tx_power_dbm": config.tx_power_dbm,
        "tx_z_m": config.tx_z_m,
        "rx_z_m": config.rx_z_m,
        "max_transmitters": config.max_transmitters,
        "geometry": {
            "width_m": config.geometry.width_m,
            "height_m": config.geometry.height_m,
            "grid_rows": config.geometry.grid_rows,
            "grid_cols": config.geometry.grid_cols,
            "wall_threshold": config.geometry.wall_threshold,
            "wall_attenuation_db": config.geometry.wall_attenuation_db,
            "line_samples": config.geometry.line_samples,
        },
    }


def train_floor1_benchmark(config: Floor1BenchmarkConfig | None = None) -> Floor1BenchmarkResult:
    """Train all requested floor1 surrogate models and persist artifacts.

    Artifacts are written as:

    ``artifacts/floor1/<run>/models/<model>.joblib``
    ``artifacts/floor1/<run>/predictions/<model>_predictions.csv``
    ``artifacts/floor1/<run>/reports/<model>_feature_importance.csv``
    ``artifacts/floor1/<run>/summary.json``
    """

    config = config or Floor1BenchmarkConfig()
    output_dir = _run_output_dir(config)
    models_dir = output_dir / "models"
    predictions_dir = output_dir / "predictions"
    reports_dir = output_dir / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Building Dataset_floor1 supervised table.")
    dataset = build_floor1_dataset(config.dataset)
    simulations = int(dataset.metadata["simulation_id"].nunique())
    feature_columns = list(dataset.features.columns)

    runs: list[Floor1ModelRun] = []
    for model_name in config.model_names:
        LOGGER.info("Training floor1 model: %s", model_name)
        start = time.perf_counter()
        model_path = models_dir / f"{model_name}.joblib"
        predictions_path = predictions_dir / f"{model_name}_predictions.csv"
        feature_importance_path = reports_dir / f"{model_name}_feature_importance.csv"

        try:
            result = train_baseline_model(
                dataset,
                BaselineTrainingConfig(
                    model_name=model_name,
                    test_size=config.test_size,
                    random_state=config.random_state,
                    split_strategy="by_simulation_order",
                    n_estimators=config.n_estimators,
                    max_depth=config.max_depth,
                ),
            )
            save_baseline_artifact(
                BaselineModelArtifact(
                    model_name=model_name,
                    feature_columns=feature_columns,
                    model=result.model,
                ),
                model_path,
            )
            predictions_path.parent.mkdir(parents=True, exist_ok=True)
            result.predictions.to_csv(predictions_path, index=False)
            if result.feature_importance is not None:
                feature_importance_path.parent.mkdir(parents=True, exist_ok=True)
                result.feature_importance.to_csv(feature_importance_path, index=False)
            else:
                feature_importance_path = None

            runs.append(
                Floor1ModelRun(
                    model_name=model_name,
                    status="trained",
                    metrics=result.metrics,
                    model_path=model_path,
                    predictions_path=predictions_path,
                    feature_importance_path=feature_importance_path,
                    training_seconds=time.perf_counter() - start,
                )
            )
        except Exception as exc:
            if not config.continue_on_error:
                raise
            LOGGER.warning("Skipping %s after error: %s", model_name, exc)
            runs.append(
                Floor1ModelRun(
                    model_name=model_name,
                    status="failed",
                    metrics=None,
                    model_path=None,
                    predictions_path=None,
                    feature_importance_path=None,
                    training_seconds=time.perf_counter() - start,
                    error=str(exc),
                )
            )

    summary_path = output_dir / "summary.json"
    summary_rows = [
        {
            "model_name": run.model_name,
            "status": run.status,
            "metrics": run.metrics,
            "model_path": _relative_or_none(run.model_path),
            "predictions_path": _relative_or_none(run.predictions_path),
            "feature_importance_path": _relative_or_none(run.feature_importance_path),
            "training_seconds": run.training_seconds,
            "error": run.error,
        }
        for run in runs
    ]
    _write_json(
        summary_path,
        {
            "dataset": _dataset_config_payload(config.dataset),
            "training": {
                "test_size": config.test_size,
                "split_strategy": "by_simulation_order",
                "random_state": config.random_state,
                "n_estimators": config.n_estimators,
                "max_depth": config.max_depth,
            },
            "rows": int(len(dataset.features)),
            "simulations": simulations,
            "feature_count": len(feature_columns),
            "feature_columns": feature_columns,
            "runs": summary_rows,
        },
    )
    pd.DataFrame(summary_rows).to_csv(output_dir / "model_comparison.csv", index=False)

    return Floor1BenchmarkResult(
        output_dir=output_dir,
        dataset_rows=int(len(dataset.features)),
        simulations=simulations,
        feature_count=len(feature_columns),
        runs=runs,
        summary_path=summary_path,
    )
