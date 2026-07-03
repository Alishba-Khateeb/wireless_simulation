"""Training pipelines with optional PyTorch training imports kept lazy."""

from wireless_sim.training.baseline import (
    BaselineTrainingConfig,
    BaselineTrainingResult,
    train_baseline_model,
)
from wireless_sim.training.persistence import (
    BaselineModelArtifact,
    load_baseline_artifact,
    save_baseline_artifact,
)

__all__ = [
    "BaselineTrainingConfig",
    "BaselineTrainingResult",
    "BaselineModelArtifact",
    "CnnTrainingConfig",
    "CnnTrainingResult",
    "Floor1BenchmarkConfig",
    "Floor1BenchmarkResult",
    "Floor1ModelRun",
    "load_baseline_artifact",
    "resolve_torch_device",
    "save_baseline_artifact",
    "save_cnn_checkpoint",
    "train_baseline_model",
    "train_floor1_benchmark",
    "train_unet",
]


def __getattr__(name: str) -> object:
    if name in {"CnnTrainingConfig", "CnnTrainingResult", "resolve_torch_device", "train_unet"}:
        from wireless_sim.training import cnn

        return getattr(cnn, name)
    if name == "save_cnn_checkpoint":
        from wireless_sim.training.persistence import save_cnn_checkpoint

        return save_cnn_checkpoint
    if name in {
        "Floor1BenchmarkConfig",
        "Floor1BenchmarkResult",
        "Floor1ModelRun",
        "train_floor1_benchmark",
    }:
        from wireless_sim.training import floor1

        return getattr(floor1, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
