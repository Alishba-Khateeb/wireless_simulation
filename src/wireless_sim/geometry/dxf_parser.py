"""DXF parsing and rasterization for spatial signal models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from wireless_sim.geometry.grid import GridDefinition


@dataclass(slots=True)
class LineSegment:
    """Simple 2D line segment extracted from CAD geometry."""

    start_x: float
    start_y: float
    end_x: float
    end_y: float


@dataclass(slots=True)
class FloorPlanGrid:
    """Rasterized floorplan representation."""

    definition: GridDefinition
    wall_mask: np.ndarray

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        col = int(round((x - self.definition.x_min) / self.definition.cell_size))
        row = int(round((y - self.definition.y_min) / self.definition.cell_size))
        col = max(0, min(self.definition.width - 1, col))
        row = max(0, min(self.definition.height - 1, row))
        return row, col


def _pairwise(points: Sequence[tuple[float, float]]) -> Iterable[tuple[tuple[float, float], tuple[float, float]]]:
    for index in range(len(points) - 1):
        yield points[index], points[index + 1]


def _extract_segments(layout_path: Path) -> list[LineSegment]:
    try:
        import ezdxf
    except ImportError as exc:
        raise ImportError(
            "ezdxf is required for floorplan parsing. Install dependencies from environment.yml."
        ) from exc

    document = ezdxf.readfile(layout_path)
    modelspace = document.modelspace()
    segments: list[LineSegment] = []

    for entity in modelspace:
        dxftype = entity.dxftype()
        if dxftype == "LINE":
            segments.append(
                LineSegment(
                    start_x=float(entity.dxf.start.x),
                    start_y=float(entity.dxf.start.y),
                    end_x=float(entity.dxf.end.x),
                    end_y=float(entity.dxf.end.y),
                )
            )
        elif dxftype == "LWPOLYLINE":
            points = [(float(point[0]), float(point[1])) for point in entity.get_points()]
            for start, end in _pairwise(points):
                segments.append(LineSegment(start_x=start[0], start_y=start[1], end_x=end[0], end_y=end[1]))
            if entity.closed and points:
                start = points[-1]
                end = points[0]
                segments.append(LineSegment(start_x=start[0], start_y=start[1], end_x=end[0], end_y=end[1]))
        elif dxftype == "POLYLINE":
            points = [(float(vertex.dxf.location.x), float(vertex.dxf.location.y)) for vertex in entity.vertices]
            for start, end in _pairwise(points):
                segments.append(LineSegment(start_x=start[0], start_y=start[1], end_x=end[0], end_y=end[1]))
            if entity.is_closed and points:
                start = points[-1]
                end = points[0]
                segments.append(LineSegment(start_x=start[0], start_y=start[1], end_x=end[0], end_y=end[1]))

    if not segments:
        raise ValueError(f"No supported line entities found in {layout_path}")
    return segments


def _infer_grid_definition(
    segments: Sequence[LineSegment],
    *,
    cell_size: float,
    padding: float,
    reference_points: Sequence[tuple[float, float]] | None = None,
) -> GridDefinition:
    xs = [value for segment in segments for value in (segment.start_x, segment.end_x)]
    ys = [value for segment in segments for value in (segment.start_y, segment.end_y)]

    if reference_points:
        xs.extend(point[0] for point in reference_points)
        ys.extend(point[1] for point in reference_points)

    x_min = min(xs) - padding
    y_min = min(ys) - padding
    x_max = max(xs) + padding
    y_max = max(ys) + padding
    return GridDefinition(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max, cell_size=cell_size)


def _bresenham_line(row0: int, col0: int, row1: int, col1: int) -> Iterable[tuple[int, int]]:
    d_col = abs(col1 - col0)
    d_row = -abs(row1 - row0)
    step_col = 1 if col0 < col1 else -1
    step_row = 1 if row0 < row1 else -1
    error = d_col + d_row

    while True:
        yield row0, col0
        if col0 == col1 and row0 == row1:
            break
        doubled = 2 * error
        if doubled >= d_row:
            error += d_row
            col0 += step_col
        if doubled <= d_col:
            error += d_col
            row0 += step_row


def rasterize_segments(
    segments: Sequence[LineSegment],
    *,
    definition: GridDefinition,
) -> np.ndarray:
    """Rasterize line segments into a binary wall mask."""

    mask = np.zeros((definition.height, definition.width), dtype=np.float32)
    for segment in segments:
        row0 = int(round((segment.start_y - definition.y_min) / definition.cell_size))
        col0 = int(round((segment.start_x - definition.x_min) / definition.cell_size))
        row1 = int(round((segment.end_y - definition.y_min) / definition.cell_size))
        col1 = int(round((segment.end_x - definition.x_min) / definition.cell_size))
        for row, col in _bresenham_line(row0, col0, row1, col1):
            if 0 <= row < definition.height and 0 <= col < definition.width:
                mask[row, col] = 1.0
    return mask


class DxfFloorPlanParser:
    """Parse a DXF floorplan into a raster grid."""

    def __init__(self, *, cell_size: float = 0.25, padding: float = 1.0) -> None:
        self.cell_size = cell_size
        self.padding = padding

    def parse(
        self,
        layout_path: str | Path,
        *,
        reference_points: Sequence[tuple[float, float]] | None = None,
    ) -> FloorPlanGrid:
        path = Path(layout_path)
        segments = _extract_segments(path)
        definition = _infer_grid_definition(
            segments,
            cell_size=self.cell_size,
            padding=self.padding,
            reference_points=reference_points,
        )
        wall_mask = rasterize_segments(segments, definition=definition)
        return FloorPlanGrid(definition=definition, wall_mask=wall_mask)

