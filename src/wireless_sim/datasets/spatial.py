"""Spatial dataset construction for CNN-based propagation models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from wireless_sim.data.schemas import EnvironmentData
from wireless_sim.geometry.dxf_parser import DxfFloorPlanParser, FloorPlanGrid


@dataclass(slots=True)
class SpatialSample:
    """Single transmitter-conditioned spatial training sample."""

    environment: str
    tx_id: str
    input_channels: np.ndarray
    target_grid: np.ndarray
    target_mask: np.ndarray
    floorplan: FloorPlanGrid


def _build_target_grid(
    environment: EnvironmentData,
    tx_id: str,
    floorplan: FloorPlanGrid,
) -> tuple[np.ndarray, np.ndarray]:
    rows = environment.receivers.loc[environment.receivers["tx_id"] == tx_id].reset_index(drop=True)
    target_sum = np.zeros_like(floorplan.wall_mask, dtype=np.float32)
    counts = np.zeros_like(floorplan.wall_mask, dtype=np.float32)

    for receiver in rows.itertuples(index=False):
        row, col = floorplan.world_to_grid(receiver.x, receiver.y)
        target_sum[row, col] += float(receiver.rssi)
        counts[row, col] += 1.0

    target_grid = np.zeros_like(target_sum, dtype=np.float32)
    non_zero = counts > 0
    target_grid[non_zero] = target_sum[non_zero] / counts[non_zero]
    return target_grid, non_zero.astype(np.float32)


def build_spatial_samples(
    environments: Sequence[EnvironmentData],
    *,
    parser: DxfFloorPlanParser | None = None,
) -> list[SpatialSample]:
    """Convert environment data into sparse spatial supervision samples."""

    parser = parser or DxfFloorPlanParser()
    samples: list[SpatialSample] = []

    for environment in environments:
        if environment.layout_path is None:
            dwg_candidates = sorted(environment.root_dir.glob("*.dwg"))
            if dwg_candidates:
                raise FileNotFoundError(
                    f"Environment {environment.name} contains DWG floorplans ({dwg_candidates}), "
                    "but CNN training requires a DXF file. Convert the desired layout to DXF or "
                    "rename a DXF export to layout.dxf."
                )
            raise FileNotFoundError(
                f"Environment {environment.name} does not contain layout.dxf required for CNN training."
            )

        reference_points = [
            *(zip(environment.transmitters["x"], environment.transmitters["y"], strict=False)),
            *(zip(environment.receivers["x"], environment.receivers["y"], strict=False)),
        ]
        floorplan = parser.parse(environment.layout_path, reference_points=reference_points)

        for transmitter in environment.transmitters.itertuples(index=False):
            tx_channel = np.zeros_like(floorplan.wall_mask, dtype=np.float32)
            row, col = floorplan.world_to_grid(float(transmitter.x), float(transmitter.y))
            tx_channel[row, col] = 1.0

            target_grid, target_mask = _build_target_grid(environment, str(transmitter.tx_id), floorplan)
            input_channels = np.stack([floorplan.wall_mask, tx_channel], axis=0)
            samples.append(
                SpatialSample(
                    environment=environment.name or environment.root_dir.name,
                    tx_id=str(transmitter.tx_id),
                    input_channels=input_channels,
                    target_grid=target_grid,
                    target_mask=target_mask,
                    floorplan=floorplan,
                )
            )

    return samples
