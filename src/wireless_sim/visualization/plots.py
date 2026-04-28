"""Plotting helpers for floorplans and RSSI maps."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_wall_mask(wall_mask: np.ndarray, *, title: str = "Wall Mask") -> None:
    """Visualize a rasterized floorplan."""

    plt.figure(figsize=(6, 6))
    plt.imshow(wall_mask, origin="lower", cmap="gray_r")
    plt.title(title)
    plt.xlabel("Grid X")
    plt.ylabel("Grid Y")
    plt.tight_layout()


def plot_heatmap(values: np.ndarray, *, title: str = "RSSI Heatmap") -> None:
    """Visualize a dense or sparse RSSI heatmap."""

    plt.figure(figsize=(6, 6))
    plt.imshow(values, origin="lower", cmap="viridis")
    plt.colorbar(label="RSSI (dBm)")
    plt.title(title)
    plt.xlabel("Grid X")
    plt.ylabel("Grid Y")
    plt.tight_layout()

