"""FastAPI application for training and testing wireless propagation models."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

CACHE_ROOT = PROJECT_ROOT / ".cache"
CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_ROOT / "matplotlib"))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from wireless_sim.data import discover_environment_dirs, load_environments
from wireless_sim.datasets import build_spatial_samples, build_tabular_dataset
from wireless_sim.evaluation import regression_metrics
from wireless_sim.features import build_baseline_feature_row
from wireless_sim.geometry.dxf_parser import DxfFloorPlanParser
from wireless_sim.training import (
    BaselineModelArtifact,
    BaselineTrainingConfig,
    CnnTrainingConfig,
    load_baseline_artifact,
    resolve_torch_device,
    save_baseline_artifact,
    save_cnn_checkpoint,
    train_baseline_model,
    train_unet,
)

import torch

STATIC_DIR = PROJECT_ROOT / "static"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "models"


class BaselineTrainRequest(BaseModel):
    data_root: str = Field(..., min_length=1)
    model: Literal["random_forest", "xgboost"] = "random_forest"
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    split_strategy: Literal["random", "by_environment"] = "random"
    model_out: str | None = None
    predictions_out: str | None = None
    feature_importance_out: str | None = None


class BaselineTestRequest(BaseModel):
    data_root: str = Field(..., min_length=1)
    model_path: str = Field(..., min_length=1)
    predictions_out: str | None = None


class CnnTrainRequest(BaseModel):
    data_root: str = Field(..., min_length=1)
    cell_size: float = Field(default=0.25, gt=0.0)
    epochs: int = Field(default=30, gt=0)
    batch_size: int = Field(default=4, gt=0)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    base_channels: int = Field(default=32, gt=0)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    checkpoint_out: str | None = None


class BaselinePredictRequest(BaseModel):
    model_path: str = Field(..., min_length=1)
    rx_x: float
    rx_y: float
    rx_z: float = 1.2
    tx_x: float
    tx_y: float
    tx_z: float = 1.8
    frequency_mhz: float = Field(default=3500.0, gt=0.0)
    tx_power_dbm: float = 20.0


app = FastAPI(
    title="Wireless Simulation Studio",
    summary="Train and validate indoor wireless models from a browser-based FastAPI control room.",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _to_relative(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _resolve_project_path(raw_path: str, *, must_exist: bool = False) -> Path:
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError("Paths must stay inside the project workspace.") from exc
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Path does not exist: {_to_relative(resolved)}")
    return resolved


def _preview_frame(frame: Any, *, limit: int = 8) -> dict[str, Any]:
    preview = frame.head(limit)
    return {
        "columns": list(preview.columns),
        "rows": preview.to_dict(orient="records"),
        "row_count": int(len(frame)),
        "preview_count": int(len(preview)),
    }


def _nvidia_smi_summary() -> dict[str, Any]:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        )
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        return {"available": False, "error": str(exc)}

    gpus = []
    for line in completed.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3:
            gpus.append({"name": parts[0], "driver_version": parts[1], "memory_total": parts[2]})
    return {"available": True, "gpus": gpus}


def _runtime_summary() -> dict[str, Any]:
    nvidia = _nvidia_smi_summary()
    torch_cuda_build = torch.version.cuda
    torch_cuda_available = torch.cuda.is_available()
    torch_gpus = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]

    if torch_cuda_available:
        cuda_note = "CUDA is available. CNN training can use your GPU."
    elif torch_cuda_build is None:
        cuda_note = "The current PyTorch build is CPU-only, so CUDA cannot be used in this environment."
    elif not nvidia["available"]:
        cuda_note = "PyTorch was built with CUDA support, but the NVIDIA driver is not reachable here."
    else:
        cuda_note = "CUDA support is installed, but PyTorch cannot currently see a usable GPU."

    return {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_cuda_build": torch_cuda_build,
        "torch_cuda_available": torch_cuda_available,
        "recommended_device": resolve_torch_device("auto"),
        "torch_gpu_names": torch_gpus,
        "nvidia_smi": nvidia,
        "cuda_note": cuda_note,
    }


def _workspace_catalog() -> dict[str, Any]:
    data_roots: list[dict[str, Any]] = []
    environment_dirs: list[dict[str, Any]] = []

    ignored_names = {
        ".cache",
        ".conda",
        "__pycache__",
        "artifacts",
        "docs",
        "scripts",
        "src",
        "static",
        "templates",
    }
    for child in sorted(path for path in PROJECT_ROOT.iterdir() if path.is_dir() and path.name not in ignored_names):
        try:
            environments = discover_environment_dirs(child)
            data_roots.append(
                {
                    "path": _to_relative(child),
                    "environment_count": len(environments),
                    "environment_names": [path.name for path in environments],
                }
            )
        except FileNotFoundError as exc:
            if any(child.iterdir()):
                data_roots.append({"path": _to_relative(child), "error": str(exc)})

    seen_envs: set[Path] = set()
    for tx_path in PROJECT_ROOT.rglob("transmitters.csv"):
        env_dir = tx_path.parent
        if env_dir in seen_envs or not (env_dir / "receivers.csv").exists():
            continue
        seen_envs.add(env_dir)
        environment_dirs.append(
            {
                "path": _to_relative(env_dir),
                "has_dxf": any(env_dir.glob("*.dxf")),
                "has_dwg": any(env_dir.glob("*.dwg")),
            }
        )

    baseline_models = [
        _to_relative(path) for path in sorted(ARTIFACTS_DIR.glob("*.joblib")) if path.is_file()
    ]
    cnn_checkpoints = [_to_relative(path) for path in sorted(ARTIFACTS_DIR.glob("*.pt")) if path.is_file()]

    return {
        "data_roots": data_roots,
        "environment_dirs": environment_dirs,
        "baseline_models": baseline_models,
        "cnn_checkpoints": cnn_checkpoints,
    }


def _signal_band(predicted_rssi: float) -> dict[str, str]:
    if predicted_rssi >= -75.0:
        return {"label": "Excellent", "description": "Strong indoor coverage with high link confidence."}
    if predicted_rssi >= -90.0:
        return {"label": "Good", "description": "Healthy signal for most throughput and latency needs."}
    if predicted_rssi >= -105.0:
        return {"label": "Fair", "description": "Usable signal, but sensitive to congestion and walls."}
    if predicted_rssi >= -120.0:
        return {"label": "Weak", "description": "Connection may be unstable or capacity-limited."}
    return {"label": "Poor", "description": "Coverage is likely unreliable without repositioning."}


def _baseline_train_service(payload: BaselineTrainRequest) -> dict[str, Any]:
    data_root = _resolve_project_path(payload.data_root, must_exist=True)
    model_out = _resolve_project_path(
        payload.model_out or f"artifacts/models/{payload.model}.joblib",
        must_exist=False,
    )
    predictions_out = (
        _resolve_project_path(payload.predictions_out, must_exist=False) if payload.predictions_out else None
    )
    feature_importance_out = (
        _resolve_project_path(payload.feature_importance_out, must_exist=False)
        if payload.feature_importance_out
        else None
    )

    environments = load_environments(data_root)
    dataset = build_tabular_dataset(environments)
    result = train_baseline_model(
        dataset,
        BaselineTrainingConfig(
            model_name=payload.model,
            test_size=payload.test_size,
            split_strategy=payload.split_strategy,
        ),
    )

    saved_model = save_baseline_artifact(
        BaselineModelArtifact(
            model_name=payload.model,
            feature_columns=list(dataset.features.columns),
            model=result.model,
        ),
        model_out,
    )

    if predictions_out is not None:
        predictions_out.parent.mkdir(parents=True, exist_ok=True)
        result.predictions.to_csv(predictions_out, index=False)

    if feature_importance_out is not None and result.feature_importance is not None:
        feature_importance_out.parent.mkdir(parents=True, exist_ok=True)
        result.feature_importance.to_csv(feature_importance_out, index=False)

    return {
        "task": "train-baseline",
        "model": payload.model,
        "environment_count": len(environments),
        "environment_names": [environment.name for environment in environments],
        "samples": len(dataset.features),
        "metrics": result.metrics,
        "saved_model": _to_relative(saved_model),
        "predictions_path": _to_relative(predictions_out) if predictions_out is not None else None,
        "feature_importance_path": (
            _to_relative(feature_importance_out) if feature_importance_out is not None else None
        ),
        "prediction_preview": _preview_frame(result.predictions),
        "feature_importance_preview": (
            _preview_frame(result.feature_importance) if result.feature_importance is not None else None
        ),
    }


def _baseline_test_service(payload: BaselineTestRequest) -> dict[str, Any]:
    data_root = _resolve_project_path(payload.data_root, must_exist=True)
    model_path = _resolve_project_path(payload.model_path, must_exist=True)
    predictions_out = (
        _resolve_project_path(payload.predictions_out, must_exist=False) if payload.predictions_out else None
    )

    artifact = load_baseline_artifact(model_path)
    environments = load_environments(data_root)
    dataset = build_tabular_dataset(environments)
    features = dataset.features.loc[:, artifact.feature_columns]
    predictions = artifact.model.predict(features)
    metrics = dict(regression_metrics(dataset.target.to_numpy(), predictions))

    prediction_frame = dataset.metadata.copy()
    prediction_frame["actual_rssi"] = dataset.target.to_numpy()
    prediction_frame["predicted_rssi"] = predictions
    prediction_frame["absolute_error"] = (
        prediction_frame["actual_rssi"] - prediction_frame["predicted_rssi"]
    ).abs()

    if predictions_out is not None:
        predictions_out.parent.mkdir(parents=True, exist_ok=True)
        prediction_frame.to_csv(predictions_out, index=False)

    return {
        "task": "test-baseline",
        "model": artifact.model_name,
        "model_path": _to_relative(model_path),
        "environment_count": len(environments),
        "environment_names": [environment.name for environment in environments],
        "samples": len(dataset.features),
        "metrics": metrics,
        "predictions_path": _to_relative(predictions_out) if predictions_out is not None else None,
        "prediction_preview": _preview_frame(prediction_frame),
    }


def _cnn_train_service(payload: CnnTrainRequest) -> dict[str, Any]:
    data_root = _resolve_project_path(payload.data_root, must_exist=True)
    checkpoint_out = (
        _resolve_project_path(payload.checkpoint_out, must_exist=False)
        if payload.checkpoint_out
        else _resolve_project_path("artifacts/models/cnn.pt", must_exist=False)
    )

    environments = load_environments(data_root)
    samples = build_spatial_samples(environments, parser=DxfFloorPlanParser(cell_size=payload.cell_size))
    result = train_unet(
        samples,
        CnnTrainingConfig(
            epochs=payload.epochs,
            batch_size=payload.batch_size,
            learning_rate=payload.learning_rate,
            device=payload.device,
            base_channels=payload.base_channels,
        ),
    )
    saved_checkpoint = save_cnn_checkpoint(
        output_path=checkpoint_out,
        model_state_dict=result.model.state_dict(),
        input_channels=samples[0].input_channels.shape[0],
        base_channels=payload.base_channels,
        metrics=result.metrics,
        training_losses=result.training_losses,
    )

    return {
        "task": "train-cnn",
        "environment_count": len(environments),
        "environment_names": [environment.name for environment in environments],
        "samples": len(samples),
        "requested_device": payload.device,
        "resolved_device": result.resolved_device,
        "final_training_loss": result.training_losses[-1],
        "loss_curve_tail": result.training_losses[-5:],
        "metrics": result.metrics,
        "checkpoint_path": _to_relative(saved_checkpoint),
    }


def _baseline_predict_service(payload: BaselinePredictRequest) -> dict[str, Any]:
    model_path = _resolve_project_path(payload.model_path, must_exist=True)
    artifact = load_baseline_artifact(model_path)

    feature_frame = build_baseline_feature_row(
        rx_x=payload.rx_x,
        rx_y=payload.rx_y,
        rx_z=payload.rx_z,
        tx_x=payload.tx_x,
        tx_y=payload.tx_y,
        tx_z=payload.tx_z,
        frequency_mhz=payload.frequency_mhz,
        tx_power_dbm=payload.tx_power_dbm,
    )
    feature_row = feature_frame.loc[:, artifact.feature_columns]
    predicted_rssi = float(artifact.model.predict(feature_row)[0])
    signal_band = _signal_band(predicted_rssi)

    return {
        "task": "predict-baseline",
        "model": artifact.model_name,
        "model_path": _to_relative(model_path),
        "predicted_rssi": predicted_rssi,
        "signal_band": signal_band,
        "distance_2d": float(feature_frame.iloc[0]["distance_2d"]),
        "distance_3d": float(feature_frame.iloc[0]["distance_3d"]),
        "feature_preview": _preview_frame(feature_frame),
        "input_summary": {
            "rx": {"x": payload.rx_x, "y": payload.rx_y, "z": payload.rx_z},
            "tx": {"x": payload.tx_x, "y": payload.tx_y, "z": payload.tx_z},
            "frequency_mhz": payload.frequency_mhz,
            "tx_power_dbm": payload.tx_power_dbm,
        },
    }


def _run_service(handler: Any, payload: Any) -> dict[str, Any]:
    try:
        return handler(payload)
    except (FileNotFoundError, ImportError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive fallback for the API surface
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "index.html",
        {"request": request, "title": "Wireless Simulation Studio"},
    )


@app.get("/predictor", response_class=HTMLResponse)
def predictor(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "predictor.html",
        {"request": request, "title": "Live Predictor"},
    )


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    return {
        "project_root": str(PROJECT_ROOT),
        "runtime": _runtime_summary(),
        "catalog": _workspace_catalog(),
    }


@app.post("/api/train/baseline")
def api_train_baseline(payload: BaselineTrainRequest) -> dict[str, Any]:
    return _run_service(_baseline_train_service, payload)


@app.post("/api/test/baseline")
def api_test_baseline(payload: BaselineTestRequest) -> dict[str, Any]:
    return _run_service(_baseline_test_service, payload)


@app.post("/api/train/cnn")
def api_train_cnn(payload: CnnTrainRequest) -> dict[str, Any]:
    return _run_service(_cnn_train_service, payload)


@app.post("/api/predict/baseline")
def api_predict_baseline(payload: BaselinePredictRequest) -> dict[str, Any]:
    return _run_service(_baseline_predict_service, payload)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
