"""Feature engineering for baseline tabular models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wireless_sim.data.schemas import EnvironmentData

BASELINE_FEATURE_COLUMNS = (
    "rx_x",
    "rx_y",
    "rx_z",
    "tx_x",
    "tx_y",
    "tx_z",
    "delta_x",
    "delta_y",
    "delta_z",
    "distance_2d",
    "distance_3d",
    "log_distance_3d",
    "frequency_mhz",
    "tx_power_dbm",
    "azimuth_sin",
    "azimuth_cos",
)


def build_baseline_feature_row(
    *,
    rx_x: float,
    rx_y: float,
    rx_z: float,
    tx_x: float,
    tx_y: float,
    tx_z: float,
    frequency_mhz: float,
    tx_power_dbm: float,
    include_angle_features: bool = True,
) -> pd.DataFrame:
    """Build one model-ready feature row for manual baseline inference."""

    delta_x = rx_x - tx_x
    delta_y = rx_y - tx_y
    delta_z = rx_z - tx_z
    distance_2d = float(np.sqrt(delta_x**2 + delta_y**2))
    distance_3d = float(np.sqrt(delta_x**2 + delta_y**2 + delta_z**2))
    log_distance_3d = float(np.log1p(distance_3d))

    feature_row = pd.DataFrame(
        [
            {
                "rx_x": rx_x,
                "rx_y": rx_y,
                "rx_z": rx_z,
                "tx_x": tx_x,
                "tx_y": tx_y,
                "tx_z": tx_z,
                "delta_x": delta_x,
                "delta_y": delta_y,
                "delta_z": delta_z,
                "distance_2d": distance_2d,
                "distance_3d": distance_3d,
                "log_distance_3d": log_distance_3d,
                "frequency_mhz": frequency_mhz,
                "tx_power_dbm": tx_power_dbm,
            }
        ]
    )

    if include_angle_features:
        azimuth = float(np.arctan2(delta_y, delta_x))
        feature_row["azimuth_sin"] = float(np.sin(azimuth))
        feature_row["azimuth_cos"] = float(np.cos(azimuth))
    else:
        feature_row["azimuth_sin"] = 0.0
        feature_row["azimuth_cos"] = 1.0

    return feature_row.loc[:, BASELINE_FEATURE_COLUMNS]


def build_baseline_feature_frame(
    environment: EnvironmentData,
    *,
    include_angle_features: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Join receivers with transmitters and compute baseline regression features."""

    merged = environment.receivers.merge(
        environment.transmitters,
        on="tx_id",
        how="inner",
        suffixes=("_rx", "_tx"),
        validate="many_to_one",
    )

    delta_x = merged["x_rx"] - merged["x_tx"]
    delta_y = merged["y_rx"] - merged["y_tx"]
    delta_z = merged["z_rx"] - merged["z_tx"]
    distance_2d = np.sqrt(delta_x**2 + delta_y**2)
    distance_3d = np.sqrt(delta_x**2 + delta_y**2 + delta_z**2)
    log_distance_3d = np.log1p(distance_3d)

    features = pd.DataFrame(
        {
            "rx_x": merged["x_rx"],
            "rx_y": merged["y_rx"],
            "rx_z": merged["z_rx"],
            "tx_x": merged["x_tx"],
            "tx_y": merged["y_tx"],
            "tx_z": merged["z_tx"],
            "delta_x": delta_x,
            "delta_y": delta_y,
            "delta_z": delta_z,
            "distance_2d": distance_2d,
            "distance_3d": distance_3d,
            "log_distance_3d": log_distance_3d,
            "frequency_mhz": merged["frequency"],
            "tx_power_dbm": merged["power"],
        }
    )

    if include_angle_features:
        azimuth = np.arctan2(delta_y, delta_x)
        features["azimuth_sin"] = np.sin(azimuth)
        features["azimuth_cos"] = np.cos(azimuth)
    else:
        features["azimuth_sin"] = 0.0
        features["azimuth_cos"] = 1.0

    target = merged["rssi"].astype(float).rename("rssi")
    metadata = pd.DataFrame(
        {
            "environment": environment.name,
            "tx_id": merged["tx_id"],
            "rx_x": merged["x_rx"],
            "rx_y": merged["y_rx"],
            "rx_z": merged["z_rx"],
        }
    )
    return features.loc[:, BASELINE_FEATURE_COLUMNS], target, metadata
