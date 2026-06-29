"""Spatial dataset construction for CNN-based propagation models.

Supports both legacy 2-channel input (wall + TX) and the new multi-channel
geometry input (walls + doors + windows + TX).  The number of channels is
determined automatically from the floorplan parsed by DxfFloorPlanParser.

Note: geometry imports (DxfFloorPlanParser, FloorPlanGrid, EnvironmentData)
are only needed by the legacy DXF/CData pipeline. The CSV-only Dataset_floor1
pipeline does NOT import or use them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    # Only imported for type-checker / IDEs.  Not executed at runtime unless
    # the legacy DXF pipeline is actually used (avoids ezdxf ImportError).
    from wireless_sim.data.schemas import EnvironmentData
    from wireless_sim.geometry.dxf_parser import DxfFloorPlanParser, FloorPlanGrid


@dataclass(slots=True)
class SpatialSample:
    """Single transmitter-conditioned spatial training sample.

    Attributes
    ----------
    environment:
        Name of the source environment directory.
    tx_id:
        Transmitter identifier string.
    input_channels:
        Float array of shape (C, H, W) where C = geometry_channels + 1 (TX).
        With multi-channel geometry: C = 4 (wall, door, window, TX).
        With legacy 2-channel (CSV pipeline): C = 3 (wall, AP1, AP2).
    target_grid:
        Float (H, W) RSSI heatmap normalised to [0, 1].
        0 at unmeasured cells (for the legacy pipeline); all cells measured
        in the dense CSV pipeline.
    target_mask:
        Float (H, W) binary mask – 1 where measurements exist.
    floorplan:
        The parsed ``FloorPlanGrid`` used to build this sample, or ``None``
        when using the CSV-only pipeline (Dataset_floor1).
    """

    environment: str
    tx_id: str
    input_channels: np.ndarray
    target_grid: np.ndarray
    target_mask: np.ndarray
    floorplan: FloorPlanGrid | None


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
    """Convert environment data into sparse spatial supervision samples.

    **Legacy DXF/CData pipeline only.**  For the Dataset_floor1 CSV pipeline
    use ``scripts/ingest_floor1_csv.py`` or ``load_floor1_samples()`` instead.

    Each (environment, transmitter) pair produces one :class:`SpatialSample`.
    Input channels are built from the geometry available in the floorplan:

    - Multi-channel (preferred): 3 geometry channels (wall/door/window) + 1 TX
    - Legacy: 1 wall mask channel + 1 TX channel

    The U-Net ``input_channels`` parameter is set automatically from the first
    sample's shape, so the model adapts to whichever mode is active.
    """
    # Defer heavy imports to call-time so the CSV pipeline never triggers them.
    from wireless_sim.data.schemas import EnvironmentData as _EnvironmentData  # noqa: F401
    from wireless_sim.geometry.dxf_parser import DxfFloorPlanParser as _Parser, FloorPlanGrid as _FPG  # noqa: F401
    if parser is None:
        parser = _Parser()

    samples: list[SpatialSample] = []

    for environment in environments:
        if environment.layout_path is None:
            dwg_candidates = sorted(environment.root_dir.glob("*.dwg"))
            if dwg_candidates:
                raise FileNotFoundError(
                    f"Environment {environment.name} contains DWG floorplans "
                    f"({dwg_candidates}), but CNN training requires a DXF file. "
                    "Convert the desired layout to DXF first:\n"
                    "  python scripts/convert_dwg_to_dxf.py "
                    f"--input \"{dwg_candidates[0]}\" --output-dir data/cdata/dxf"
                )
            raise FileNotFoundError(
                f"Environment {environment.name} does not contain layout.dxf required for CNN training."
            )

        reference_points = [
            *(zip(environment.transmitters["x"], environment.transmitters["y"], strict=False)),
            *(zip(environment.receivers["x"], environment.receivers["y"], strict=False)),
        ]
        floorplan = parser.parse(environment.layout_path, reference_points=reference_points)

        # geometry_input: shape (G, H, W) — G=3 if multi-channel, G=1 if legacy
        geometry_input = floorplan.input_geometry  # property on FloorPlanGrid

        for transmitter in environment.transmitters.itertuples(index=False):
            tx_channel = np.zeros(
                (1, floorplan.wall_mask.shape[0], floorplan.wall_mask.shape[1]),
                dtype=np.float32,
            )
            row, col = floorplan.world_to_grid(float(transmitter.x), float(transmitter.y))
            tx_channel[0, row, col] = 1.0

            target_grid, target_mask = _build_target_grid(
                environment, str(transmitter.tx_id), floorplan
            )

            # Stack: [geometry channels | TX channel]
            input_channels = np.concatenate([geometry_input, tx_channel], axis=0)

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
