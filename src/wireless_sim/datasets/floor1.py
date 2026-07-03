"""Dataset_floor1 tabular surrogate dataset builder.

This module converts the real floor1 deployment format into a unified
supervised table:

    AP coordinates + receiver coordinates + physics features -> RSSI/RSRP

The floorplan is consumed once to derive geometric priors.  Models never see
the image directly.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from wireless_sim.datasets.tabular import TabularDataset
from wireless_sim.features.physics import (
    RasterFloorGeometry,
    RasterGeometryConfig,
    add_coordinate_features,
)

LOGGER = logging.getLogger(__name__)


FLOOR1_FEATURE_COLUMNS = (
    "tx_x",
    "tx_y",
    "tx_z",
    "rx_x",
    "rx_y",
    "rx_z",
    "delta_x",
    "delta_y",
    "delta_z",
    "distance_2d",
    "distance_3d",
    "log_distance_3d",
    "azimuth_sin",
    "azimuth_cos",
    "los",
    "wall_count",
    "wall_fraction",
    "wall_path_length_m",
    "material_attenuation_db",
    "frequency_mhz",
    "tx_power_dbm",
    "tx2_present",
    "tx2_x",
    "tx2_y",
    "tx2_z",
    "tx2_delta_x",
    "tx2_delta_y",
    "tx2_delta_z",
    "tx2_distance_2d",
    "tx2_distance_3d",
    "tx2_log_distance_3d",
    "tx2_azimuth_sin",
    "tx2_azimuth_cos",
    "tx2_los",
    "tx2_wall_count",
    "tx2_wall_fraction",
    "tx2_wall_path_length_m",
    "tx2_material_attenuation_db",
    "nearest_ap_distance_3d",
    "farthest_ap_distance_3d",
    "ap_distance_ratio",
    "tx1_fspl_db",
    "tx2_fspl_db",
    "tx1_physics_rx_power_dbm",
    "tx2_physics_rx_power_dbm",
    "strongest_physics_rx_power_dbm",
    "combined_physics_rx_power_dbm",
    "physics_power_delta_db",
)


@dataclass(frozen=True, slots=True)
class Floor1DatasetConfig:
    """Configuration for converting Dataset_floor1 into tabular examples."""

    dataset_root: Path = Path("Dataset_floor1")
    rssi_dir_name: str = "RSSI_Matrices"
    ap_dir_name: str = "AP_Coordinates"
    floorplan_name: str = "foorplan1.png"
    frequency_mhz: float = 2400.0
    tx_power_dbm: float = 0.0
    tx_z_m: float = 2.0
    rx_z_m: float = 1.5
    max_transmitters: int = 2
    geometry: RasterGeometryConfig = RasterGeometryConfig()

    @property
    def rssi_dir(self) -> Path:
        return self.dataset_root / self.rssi_dir_name

    @property
    def ap_dir(self) -> Path:
        return self.dataset_root / self.ap_dir_name

    @property
    def floorplan_path(self) -> Path:
        return self.dataset_root / self.floorplan_name


def _simulation_id(path: Path) -> int:
    match = re.search(r"(\d+)", path.stem)
    if match is None:
        raise ValueError(f"Could not infer simulation id from filename: {path.name}")
    return int(match.group(1))


def _read_rssi_matrix(path: Path, rows: int, cols: int) -> np.ndarray:
    matrix = np.loadtxt(path, delimiter=",", dtype=np.float32)
    expected_shape = (rows, cols)
    if matrix.shape != expected_shape:
        raise ValueError(f"Expected RSSI matrix {expected_shape}, got {matrix.shape}: {path}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"RSSI matrix contains NaN/Inf values: {path}")
    return matrix


def _read_ap_locations(path: Path, *, max_transmitters: int, tx_z_m: float) -> pd.DataFrame:
    values = np.loadtxt(path, delimiter=",", dtype=np.float32)
    values = np.atleast_2d(values)
    if values.shape[1] < 2:
        raise ValueError(f"AP coordinate file must contain at least x,y columns: {path}")
    if values.shape[0] > max_transmitters:
        LOGGER.warning(
            "AP file %s has %d transmitters; keeping the first %d.",
            path,
            values.shape[0],
            max_transmitters,
        )
    values = values[:max_transmitters, :2]
    return pd.DataFrame(
        {
            "ap_index": np.arange(1, len(values) + 1, dtype=np.int16),
            "x": values[:, 0],
            "y": values[:, 1],
            "z": np.full(len(values), tx_z_m, dtype=np.float32),
        }
    )


def _fspl_db(distance_m: pd.Series, frequency_mhz: pd.Series | float) -> pd.Series:
    """Free-space path loss in dB for distance in metres and frequency in MHz."""

    distance_km = np.maximum(distance_m.astype(float), 1e-3) / 1000.0
    return 32.44 + 20.0 * np.log10(distance_km) + 20.0 * np.log10(frequency_mhz)


def _combine_dbm(first_dbm: pd.Series, second_dbm: pd.Series) -> pd.Series:
    """Combine two received powers in dBm via linear milliwatt addition."""

    first_mw = np.power(10.0, first_dbm.astype(float) / 10.0)
    second_mw = np.power(10.0, second_dbm.astype(float) / 10.0)
    return 10.0 * np.log10(np.maximum(first_mw + second_mw, 1e-12))


def _add_two_ap_physics_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add physically motivated two-transmitter propagation priors."""

    tx1_fspl = _fspl_db(frame["distance_3d"], frame["frequency_mhz"])
    tx2_fspl = _fspl_db(frame["tx2_distance_3d"], frame["frequency_mhz"])
    tx1_rx = frame["tx_power_dbm"] - tx1_fspl - frame["material_attenuation_db"]
    tx2_rx = frame["tx_power_dbm"] - tx2_fspl - frame["tx2_material_attenuation_db"]

    nearest = np.minimum(frame["distance_3d"], frame["tx2_distance_3d"])
    farthest = np.maximum(frame["distance_3d"], frame["tx2_distance_3d"])
    return pd.DataFrame(
        {
            "nearest_ap_distance_3d": nearest,
            "farthest_ap_distance_3d": farthest,
            "ap_distance_ratio": nearest / np.maximum(farthest, 1e-6),
            "tx1_fspl_db": tx1_fspl,
            "tx2_fspl_db": tx2_fspl,
            "tx1_physics_rx_power_dbm": tx1_rx,
            "tx2_physics_rx_power_dbm": tx2_rx,
            "strongest_physics_rx_power_dbm": np.maximum(tx1_rx, tx2_rx),
            "combined_physics_rx_power_dbm": _combine_dbm(tx1_rx, tx2_rx),
            "physics_power_delta_db": np.abs(tx1_rx - tx2_rx),
        }
    )


def _discover_simulation_files(config: Floor1DatasetConfig) -> list[tuple[int, Path, Path]]:
    if not config.rssi_dir.exists():
        raise FileNotFoundError(f"RSSI directory not found: {config.rssi_dir}")
    if not config.ap_dir.exists():
        raise FileNotFoundError(f"AP coordinate directory not found: {config.ap_dir}")

    rssi_files = {_simulation_id(path): path for path in config.rssi_dir.glob("*.csv")}
    ap_files = {_simulation_id(path): path for path in config.ap_dir.glob("*.csv")}
    common_ids = sorted(rssi_files.keys() & ap_files.keys())
    if not common_ids:
        raise FileNotFoundError(
            f"No matching RSSI/AP CSV pairs found in {config.rssi_dir} and {config.ap_dir}"
        )

    missing_ap = sorted(rssi_files.keys() - ap_files.keys())
    missing_rssi = sorted(ap_files.keys() - rssi_files.keys())
    if missing_ap:
        LOGGER.warning("Skipping RSSI files without AP locations: %s", missing_ap[:10])
    if missing_rssi:
        LOGGER.warning("Skipping AP files without RSSI matrices: %s", missing_rssi[:10])

    return [(sim_id, rssi_files[sim_id], ap_files[sim_id]) for sim_id in common_ids]


def build_floor1_inference_frame(
    tx_locations: list[tuple[float, float]] | tuple[tuple[float, float], ...],
    config: Floor1DatasetConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build dense-grid features for arbitrary AP coordinates on floor1.

    Returns
    -------
    features:
        Model-ready feature frame with ``FLOOR1_FEATURE_COLUMNS``.
    metadata:
        Receiver row/column and world coordinates for reshaping predictions.
    """

    config = config or Floor1DatasetConfig()
    if not tx_locations:
        raise ValueError("At least one transmitter location is required.")
    if len(tx_locations) > config.max_transmitters:
        raise ValueError(
            f"Received {len(tx_locations)} transmitters, but max_transmitters="
            f"{config.max_transmitters}."
        )

    geometry = RasterFloorGeometry.from_floorplan_png(config.floorplan_path, config.geometry)
    frame = geometry.receiver_grid(z_m=config.rx_z_m)
    frame["simulation_id"] = -1
    frame["tx_x"] = float(tx_locations[0][0])
    frame["tx_y"] = float(tx_locations[0][1])
    frame["tx_z"] = config.tx_z_m
    frame["frequency_mhz"] = config.frequency_mhz
    frame["tx_power_dbm"] = config.tx_power_dbm
    frame = pd.concat([frame, add_coordinate_features(frame)], axis=1)
    frame = pd.concat(
        [
            frame,
            geometry.path_features(
                frame["tx_x"].to_numpy(),
                frame["tx_y"].to_numpy(),
                frame["rx_x"].to_numpy(),
                frame["rx_y"].to_numpy(),
            ),
        ],
        axis=1,
    )

    if len(tx_locations) >= 2:
        frame["tx2_present"] = 1.0
        frame["tx2_x"] = float(tx_locations[1][0])
        frame["tx2_y"] = float(tx_locations[1][1])
        frame["tx2_z"] = config.tx_z_m
        frame = pd.concat(
            [
                frame,
                add_coordinate_features(frame, tx_prefix="tx2", output_prefix="tx2"),
                geometry.path_features(
                    frame["tx2_x"].to_numpy(),
                    frame["tx2_y"].to_numpy(),
                    frame["rx_x"].to_numpy(),
                    frame["rx_y"].to_numpy(),
                    prefix="tx2",
                ),
            ],
            axis=1,
        )
    else:
        for column in FLOOR1_FEATURE_COLUMNS:
            if column.startswith("tx2_") or column == "tx2_present":
                frame[column] = 0.0

    frame = pd.concat([frame, _add_two_ap_physics_features(frame)], axis=1)

    metadata = frame[["receiver_row", "receiver_col", "rx_x", "rx_y", "rx_z"]].copy()
    return frame.loc[:, FLOOR1_FEATURE_COLUMNS].astype(np.float32), metadata


def build_floor1_dataset(config: Floor1DatasetConfig | None = None) -> TabularDataset:
    """Build the model-ready tabular floor1 dataset."""

    config = config or Floor1DatasetConfig()
    geometry = RasterFloorGeometry.from_floorplan_png(config.floorplan_path, config.geometry)
    receiver_grid = geometry.receiver_grid(z_m=config.rx_z_m)
    simulation_files = _discover_simulation_files(config)

    feature_frames: list[pd.DataFrame] = []
    target_frames: list[pd.Series] = []
    metadata_frames: list[pd.DataFrame] = []

    for simulation_id, rssi_path, ap_path in simulation_files:
        rssi = _read_rssi_matrix(
            rssi_path,
            rows=config.geometry.grid_rows,
            cols=config.geometry.grid_cols,
        )
        aps = _read_ap_locations(
            ap_path,
            max_transmitters=config.max_transmitters,
            tx_z_m=config.tx_z_m,
        )
        primary = aps.iloc[0]

        frame = receiver_grid.copy()
        frame["simulation_id"] = simulation_id
        frame["tx_x"] = float(primary.x)
        frame["tx_y"] = float(primary.y)
        frame["tx_z"] = float(primary.z)
        frame["frequency_mhz"] = config.frequency_mhz
        frame["tx_power_dbm"] = config.tx_power_dbm

        frame = pd.concat([frame, add_coordinate_features(frame)], axis=1)
        frame = pd.concat(
            [
                frame,
                geometry.path_features(
                    frame["tx_x"].to_numpy(),
                    frame["tx_y"].to_numpy(),
                    frame["rx_x"].to_numpy(),
                    frame["rx_y"].to_numpy(),
                ),
            ],
            axis=1,
        )

        if len(aps) >= 2:
            secondary = aps.iloc[1]
            frame["tx2_present"] = 1.0
            frame["tx2_x"] = float(secondary.x)
            frame["tx2_y"] = float(secondary.y)
            frame["tx2_z"] = float(secondary.z)
            tx2_coord = add_coordinate_features(frame, tx_prefix="tx2", output_prefix="tx2")
            tx2_path = geometry.path_features(
                frame["tx2_x"].to_numpy(),
                frame["tx2_y"].to_numpy(),
                frame["rx_x"].to_numpy(),
                frame["rx_y"].to_numpy(),
                prefix="tx2",
            )
            frame = pd.concat([frame, tx2_coord, tx2_path], axis=1)
        else:
            for column in FLOOR1_FEATURE_COLUMNS:
                if column.startswith("tx2_") or column == "tx2_present":
                    frame[column] = 0.0

        frame = pd.concat([frame, _add_two_ap_physics_features(frame)], axis=1)

        target = pd.Series(rssi.ravel(), name="rssi", dtype="float32")
        metadata = frame[
            ["simulation_id", "receiver_row", "receiver_col", "rx_x", "rx_y", "rx_z"]
        ].copy()
        metadata["environment"] = "floor1"
        metadata["num_transmitters"] = len(aps)
        metadata["rssi_path"] = str(rssi_path)
        metadata["ap_path"] = str(ap_path)

        feature_frames.append(frame.loc[:, FLOOR1_FEATURE_COLUMNS].astype(np.float32))
        target_frames.append(target)
        metadata_frames.append(metadata)

    return TabularDataset(
        features=pd.concat(feature_frames, axis=0, ignore_index=True),
        target=pd.concat(target_frames, axis=0, ignore_index=True),
        metadata=pd.concat(metadata_frames, axis=0, ignore_index=True),
    )
