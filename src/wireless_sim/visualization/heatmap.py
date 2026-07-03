"""Heatmap generation utilities for coordinate-function propagation models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wireless_sim.datasets.floor1 import Floor1DatasetConfig, build_floor1_inference_frame


@dataclass(slots=True)
class HeatmapPrediction:
    """Dense RSSI prediction and its receiver-grid coordinate metadata."""

    rssi_grid: np.ndarray
    receiver_x: np.ndarray
    receiver_y: np.ndarray


def predict_floor1_heatmap(
    model: object,
    tx_locations: list[tuple[float, float]] | tuple[tuple[float, float], ...],
    *,
    config: Floor1DatasetConfig | None = None,
) -> HeatmapPrediction:
    """Predict a full floor1 RSSI heatmap for arbitrary AP coordinates.

    The model must expose a scikit-learn compatible ``predict(DataFrame)``
    method.  Neural models can use the same feature builder and perform tensor
    conversion in their serving adapter.
    """

    config = config or Floor1DatasetConfig()
    features, metadata = build_floor1_inference_frame(tx_locations, config)
    if not hasattr(model, "predict"):
        raise TypeError("model must provide a predict(features) method.")

    predictions = np.asarray(model.predict(features), dtype=np.float32)
    rows = metadata["receiver_row"].to_numpy(dtype=np.int32)
    cols = metadata["receiver_col"].to_numpy(dtype=np.int32)

    rssi_grid = np.full(
        (config.geometry.grid_rows, config.geometry.grid_cols),
        np.nan,
        dtype=np.float32,
    )
    receiver_x = np.full_like(rssi_grid, np.nan)
    receiver_y = np.full_like(rssi_grid, np.nan)
    rssi_grid[rows, cols] = predictions
    receiver_x[rows, cols] = metadata["rx_x"].to_numpy(dtype=np.float32)
    receiver_y[rows, cols] = metadata["rx_y"].to_numpy(dtype=np.float32)
    return HeatmapPrediction(rssi_grid=rssi_grid, receiver_x=receiver_x, receiver_y=receiver_y)
