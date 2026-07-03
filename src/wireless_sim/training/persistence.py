"""Model persistence helpers for CLI workflows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib


@dataclass(slots=True)
class BaselineModelArtifact:
    """Serializable baseline model bundle."""

    model_name: str
    feature_columns: list[str]
    model: Any


def save_baseline_artifact(artifact: BaselineModelArtifact, output_path: str | Path) -> Path:
    """Write a baseline model bundle to disk."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return path


def load_baseline_artifact(model_path: str | Path) -> BaselineModelArtifact:
    """Load a baseline model bundle from disk."""

    artifact = joblib.load(Path(model_path))
    if not isinstance(artifact, BaselineModelArtifact):
        raise TypeError(
            f"Unsupported baseline artifact type: {type(artifact)!r}. "
            "Expected a BaselineModelArtifact bundle."
        )
    return artifact


def save_cnn_checkpoint(
    *,
    output_path: str | Path,
    model_state_dict: dict[str, Any],
    input_channels: int,
    base_channels: int,
    metrics: dict[str, float] | None,
    training_losses: list[float],
) -> Path:
    """Persist a CNN checkpoint for later loading or inspection."""

    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required to save CNN checkpoints.") from exc

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "input_channels": input_channels,
            "base_channels": base_channels,
            "model_state_dict": model_state_dict,
            "metrics": metrics,
            "training_losses": training_losses,
        },
        path,
    )
    return path
