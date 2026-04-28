"""Tabular dataset builder for baseline models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from wireless_sim.data.schemas import EnvironmentData
from wireless_sim.features.baseline import build_baseline_feature_frame


@dataclass(slots=True)
class TabularDataset:
    """Model-ready tabular dataset for RSSI regression."""

    features: pd.DataFrame
    target: pd.Series
    metadata: pd.DataFrame


def build_tabular_dataset(
    environments: Sequence[EnvironmentData],
    *,
    include_angle_features: bool = True,
) -> TabularDataset:
    """Combine one or more environments into a tabular regression dataset."""

    feature_frames: list[pd.DataFrame] = []
    target_frames: list[pd.Series] = []
    metadata_frames: list[pd.DataFrame] = []

    for environment in environments:
        features, target, metadata = build_baseline_feature_frame(
            environment,
            include_angle_features=include_angle_features,
        )
        feature_frames.append(features)
        target_frames.append(target)
        metadata_frames.append(metadata)

    if not feature_frames:
        raise ValueError("At least one environment is required to build a dataset.")

    return TabularDataset(
        features=pd.concat(feature_frames, axis=0, ignore_index=True),
        target=pd.concat(target_frames, axis=0, ignore_index=True),
        metadata=pd.concat(metadata_frames, axis=0, ignore_index=True),
    )

