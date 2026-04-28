"""Training loop for spatial CNN heatmap prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from wireless_sim.datasets.spatial import SpatialSample
from wireless_sim.evaluation.metrics import regression_metrics
from wireless_sim.models.unet import UNetRegressor


def _pad_to_shape(array: np.ndarray, height: int, width: int) -> np.ndarray:
    padded = np.zeros((array.shape[0], height, width), dtype=array.dtype)
    padded[..., : array.shape[-2], : array.shape[-1]] = array
    return padded


class SpatialTensorDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """PyTorch dataset wrapper around `SpatialSample` objects."""

    def __init__(self, samples: Sequence[SpatialSample]) -> None:
        self.samples = list(samples)
        self.target_height = max(sample.input_channels.shape[-2] for sample in self.samples)
        self.target_width = max(sample.input_channels.shape[-1] for sample in self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        inputs = torch.from_numpy(
            _pad_to_shape(sample.input_channels, self.target_height, self.target_width)
        ).float()
        targets = torch.from_numpy(
            _pad_to_shape(sample.target_grid[None, ...], self.target_height, self.target_width)
        ).float()
        mask = torch.from_numpy(
            _pad_to_shape(sample.target_mask[None, ...], self.target_height, self.target_width)
        ).float()
        return inputs, targets, mask


@dataclass(slots=True)
class CnnTrainingConfig:
    """Runtime settings for U-Net training."""

    epochs: int = 30
    learning_rate: float = 1e-3
    batch_size: int = 4
    device: str = "auto"
    base_channels: int = 32


@dataclass(slots=True)
class CnnTrainingResult:
    """Output of CNN training."""

    model: UNetRegressor
    training_losses: list[float]
    resolved_device: str
    metrics: dict[str, float] | None = None


def resolve_torch_device(device_preference: str = "auto") -> str:
    """Resolve a user-facing device preference to a PyTorch device string."""

    normalized = device_preference.strip().lower()
    if normalized == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(
            "CUDA was requested, but PyTorch cannot access a CUDA device in the current environment."
        )
    return device_preference


def masked_mse_loss(predictions: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean-squared error computed only on valid target cells."""

    squared_error = (predictions - targets) ** 2
    weighted_error = squared_error * mask
    denominator = mask.sum().clamp_min(1.0)
    return weighted_error.sum() / denominator


def train_unet(
    samples: Sequence[SpatialSample],
    config: CnnTrainingConfig | None = None,
) -> CnnTrainingResult:
    """Train a U-Net model against sparse RSSI grids."""

    if not samples:
        raise ValueError("At least one spatial sample is required for CNN training.")

    config = config or CnnTrainingConfig()
    resolved_device = resolve_torch_device(config.device)
    device = torch.device(resolved_device)
    dataset = SpatialTensorDataset(samples)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)

    model = UNetRegressor(input_channels=samples[0].input_channels.shape[0], base_channels=config.base_channels)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    losses: list[float] = []

    for _ in range(config.epochs):
        model.train()
        epoch_losses: list[float] = []
        for inputs, targets, mask in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            mask = mask.to(device)

            optimizer.zero_grad()
            predictions = model(inputs)
            loss = masked_mse_loss(predictions, targets, mask)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))

        losses.append(float(np.mean(epoch_losses)))

    metrics = evaluate_unet(model, samples, device=resolved_device)
    return CnnTrainingResult(
        model=model,
        training_losses=losses,
        resolved_device=resolved_device,
        metrics=metrics,
    )


def evaluate_unet(
    model: UNetRegressor,
    samples: Sequence[SpatialSample],
    *,
    device: str = "cpu",
) -> dict[str, float]:
    """Evaluate a trained model on sparse receiver supervision points."""

    model.eval()
    torch_device = torch.device(device)

    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    with torch.no_grad():
        for sample in samples:
            inputs = torch.from_numpy(sample.input_channels[None, ...]).float().to(torch_device)
            predictions = model(inputs).cpu().numpy()[0, 0]
            mask = sample.target_mask.astype(bool)
            all_true.append(sample.target_grid[mask])
            all_pred.append(predictions[mask])

    y_true = np.concatenate(all_true, axis=0)
    y_pred = np.concatenate(all_pred, axis=0)
    return dict(regression_metrics(y_true, y_pred))
