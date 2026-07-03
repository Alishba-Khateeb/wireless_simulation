"""Physics-aware feature engineering for indoor propagation surrogates.

The functions in this module intentionally operate on coordinates and cached
floorplan geometry, not on training-time images.  The current implementation
uses a rasterized wall prior from the floorplan PNG; the public interface is
kept geometry-centric so vector wall/material layers can be added later without
changing model-training code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class RasterGeometryConfig:
    """Coordinate system and rasterization settings for one floorplan."""

    width_m: float = 35.0
    height_m: float = 35.0
    grid_rows: int = 40
    grid_cols: int = 40
    wall_threshold: int = 128
    wall_attenuation_db: float = 5.0
    line_samples: int = 96


@dataclass(slots=True)
class RasterFloorGeometry:
    """Preprocessed floorplan geometry used to derive path features."""

    wall_mask: np.ndarray
    config: RasterGeometryConfig

    @property
    def cell_width_m(self) -> float:
        return self.config.width_m / self.config.grid_cols

    @property
    def cell_height_m(self) -> float:
        return self.config.height_m / self.config.grid_rows

    @classmethod
    def from_floorplan_png(
        cls,
        floorplan_path: Path,
        config: RasterGeometryConfig | None = None,
    ) -> "RasterFloorGeometry":
        """Load and cache a binary wall mask from the floorplan image."""

        config = config or RasterGeometryConfig()
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError("Pillow is required to load floorplan PNG files.") from exc

        if not floorplan_path.exists():
            raise FileNotFoundError(f"Floorplan image not found: {floorplan_path}")

        image = Image.open(floorplan_path).convert("L")
        image = image.resize((config.grid_cols, config.grid_rows), Image.Resampling.NEAREST)
        pixels = np.asarray(image, dtype=np.uint8)
        wall_mask = pixels < config.wall_threshold
        return cls(wall_mask=wall_mask.astype(bool), config=config)

    def receiver_grid(self, z_m: float = 1.5) -> pd.DataFrame:
        """Return receiver coordinates at the center of every raster cell."""

        cols = np.arange(self.config.grid_cols, dtype=np.float32)
        rows = np.arange(self.config.grid_rows, dtype=np.float32)
        xx, yy_row = np.meshgrid(cols, rows)
        rx_x = (xx + 0.5) * self.cell_width_m
        rx_y = self.config.height_m - (yy_row + 0.5) * self.cell_height_m
        return pd.DataFrame(
            {
                "receiver_row": yy_row.ravel().astype(np.int16),
                "receiver_col": xx.ravel().astype(np.int16),
                "rx_x": rx_x.ravel(),
                "rx_y": rx_y.ravel(),
                "rx_z": np.full(rx_x.size, z_m, dtype=np.float32),
            }
        )

    def path_features(
        self,
        tx_x: np.ndarray,
        tx_y: np.ndarray,
        rx_x: np.ndarray,
        rx_y: np.ndarray,
        *,
        prefix: str = "",
    ) -> pd.DataFrame:
        """Compute raster line-of-sight and wall-intersection features.

        A ray is sampled uniformly between transmitter and receiver.  Wall
        crossings are counted as outside-to-inside wall transitions; wall path
        length is approximated as occupied sample fraction times 2D distance.
        """

        tx_x_arr = np.asarray(tx_x, dtype=np.float32)
        tx_y_arr = np.asarray(tx_y, dtype=np.float32)
        rx_x_arr = np.asarray(rx_x, dtype=np.float32)
        rx_y_arr = np.asarray(rx_y, dtype=np.float32)
        if not (tx_x_arr.shape == tx_y_arr.shape == rx_x_arr.shape == rx_y_arr.shape):
            raise ValueError("TX/RX coordinate arrays must have identical shapes.")

        delta_x = rx_x_arr - tx_x_arr
        delta_y = rx_y_arr - tx_y_arr
        distance_2d = np.hypot(delta_x, delta_y).astype(np.float32)

        t = np.linspace(0.0, 1.0, self.config.line_samples, dtype=np.float32)
        xs = tx_x_arr[:, None] + delta_x[:, None] * t[None, :]
        ys = tx_y_arr[:, None] + delta_y[:, None] * t[None, :]

        cols = np.floor(xs / self.cell_width_m).astype(np.int32)
        rows = np.floor((self.config.height_m - ys) / self.cell_height_m).astype(np.int32)
        valid = (
            (rows >= 0)
            & (rows < self.config.grid_rows)
            & (cols >= 0)
            & (cols < self.config.grid_cols)
        )
        rows = np.clip(rows, 0, self.config.grid_rows - 1)
        cols = np.clip(cols, 0, self.config.grid_cols - 1)

        occupied = self.wall_mask[rows, cols] & valid
        wall_count = np.count_nonzero(occupied[:, 1:] & ~occupied[:, :-1], axis=1).astype(np.int16)
        wall_fraction = occupied.mean(axis=1).astype(np.float32)
        wall_path_length = (wall_fraction * distance_2d).astype(np.float32)
        los = wall_count == 0

        name = f"{prefix}_" if prefix else ""
        return pd.DataFrame(
            {
                f"{name}los": los.astype(np.float32),
                f"{name}wall_count": wall_count,
                f"{name}wall_fraction": wall_fraction,
                f"{name}wall_path_length_m": wall_path_length,
                f"{name}material_attenuation_db": (
                    wall_count.astype(np.float32) * self.config.wall_attenuation_db
                ),
            }
        )


def add_coordinate_features(
    frame: pd.DataFrame,
    *,
    tx_prefix: str = "tx",
    rx_prefix: str = "rx",
    output_prefix: str = "",
) -> pd.DataFrame:
    """Add vectorized distance and angle features for one TX/RX pairing."""

    tx_x = frame[f"{tx_prefix}_x"].astype(float)
    tx_y = frame[f"{tx_prefix}_y"].astype(float)
    tx_z = frame[f"{tx_prefix}_z"].astype(float)
    rx_x = frame[f"{rx_prefix}_x"].astype(float)
    rx_y = frame[f"{rx_prefix}_y"].astype(float)
    rx_z = frame[f"{rx_prefix}_z"].astype(float)

    delta_x = rx_x - tx_x
    delta_y = rx_y - tx_y
    delta_z = rx_z - tx_z
    distance_2d = np.sqrt(delta_x**2 + delta_y**2)
    distance_3d = np.sqrt(delta_x**2 + delta_y**2 + delta_z**2)
    azimuth = np.arctan2(delta_y, delta_x)

    name = f"{output_prefix}_" if output_prefix else ""
    return pd.DataFrame(
        {
            f"{name}delta_x": delta_x,
            f"{name}delta_y": delta_y,
            f"{name}delta_z": delta_z,
            f"{name}distance_2d": distance_2d,
            f"{name}distance_3d": distance_3d,
            f"{name}log_distance_3d": np.log1p(distance_3d),
            f"{name}azimuth_sin": np.sin(azimuth),
            f"{name}azimuth_cos": np.cos(azimuth),
        }
    )
