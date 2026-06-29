"""DXF parsing and rasterization for spatial signal models.

Supports:
- Single-channel (wall mask only) for backward compatibility
- Multi-channel geometry: walls, doors, windows extracted by DXF layer name
- Transparent DWG input: auto-converts via ezdxf.addons.odafc when ODA File Converter
  is installed; raises a helpful error with install instructions otherwise.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from wireless_sim.geometry.grid import GridDefinition

# ──────────────────────────────────────────────────────────────────────────────
# Layer-name heuristics for geometry channel classification
# ──────────────────────────────────────────────────────────────────────────────
# Any layer whose name contains one of these keywords (case-insensitive)
# is mapped to a channel.  Layers not matching any rule fall into CHANNEL_WALL.
_DOOR_KEYWORDS = ("door", "porta", "porte", "tuer", "deur", "a-door", "a-glaz")
_WINDOW_KEYWORDS = ("window", "fenetre", "fenster", "raam", "glazing", "glaz", "a-wind")

CHANNEL_WALL = 0
CHANNEL_DOOR = 1
CHANNEL_WINDOW = 2
NUM_GEOMETRY_CHANNELS = 3


# ──────────────────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(slots=True)
class LineSegment:
    """Simple 2D line segment extracted from CAD geometry."""

    start_x: float
    start_y: float
    end_x: float
    end_y: float
    layer: str = "0"  # DXF layer name


@dataclass(slots=True)
class FloorPlanGrid:
    """Rasterized floorplan representation.

    Attributes
    ----------
    definition:
        Grid coordinate system.
    wall_mask:
        Binary (H, W) array where 1 = wall cell. Kept for backward compatibility.
    geometry_channels:
        Float (3, H, W) array with channels for walls, doors, windows.
        Present only when the floorplan was parsed with multi-channel extraction.
    """

    definition: GridDefinition
    wall_mask: np.ndarray
    geometry_channels: np.ndarray | None = None  # shape (NUM_GEOMETRY_CHANNELS, H, W)

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        col = int(round((x - self.definition.x_min) / self.definition.cell_size))
        row = int(round((y - self.definition.y_min) / self.definition.cell_size))
        col = max(0, min(self.definition.width - 1, col))
        row = max(0, min(self.definition.height - 1, row))
        return row, col

    @property
    def input_geometry(self) -> np.ndarray:
        """Return the best available geometry array.

        Returns multi-channel (3, H, W) if available, else wall_mask (1, H, W).
        """
        if self.geometry_channels is not None:
            return self.geometry_channels
        return self.wall_mask[np.newaxis, ...]


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────

def _pairwise(
    points: Sequence[tuple[float, float]],
) -> Iterable[tuple[tuple[float, float], tuple[float, float]]]:
    for index in range(len(points) - 1):
        yield points[index], points[index + 1]


def _layer_to_channel(layer_name: str) -> int:
    """Map a DXF layer name to a geometry channel index."""
    lname = layer_name.lower()
    for kw in _DOOR_KEYWORDS:
        if kw in lname:
            return CHANNEL_DOOR
    for kw in _WINDOW_KEYWORDS:
        if kw in lname:
            return CHANNEL_WINDOW
    return CHANNEL_WALL


def _resolve_dwg(path: Path) -> Path:
    """If *path* is a DWG file, attempt to produce a sibling DXF via odafc.

    First checks for a pre-existing DXF with the same stem in the same directory.
    If not found, tries ezdxf.addons.odafc (requires ODA File Converter).
    """
    if path.suffix.lower() != ".dwg":
        return path  # already DXF/other format, let ezdxf handle it

    # Check for pre-existing DXF in the same directory
    candidate = path.with_suffix(".dxf")
    if candidate.exists():
        return candidate

    # Check in a sibling 'dxf' subfolder
    sibling_dir = path.parent / "dxf"
    candidate2 = sibling_dir / path.with_suffix(".dxf").name
    if candidate2.exists():
        return candidate2

    # Try odafc conversion
    try:
        from ezdxf.addons import odafc

        if not odafc.is_installed():
            raise EnvironmentError("not_installed")

        # Convert into the same directory as the DWG
        os.makedirs(str(path.parent), exist_ok=True)
        doc = odafc.readfile(path)
        dxf_out = path.with_suffix(".dxf")
        doc.saveas(dxf_out)
        return dxf_out

    except EnvironmentError:
        raise FileNotFoundError(
            f"Cannot open DWG file '{path}'.\n"
            "\n"
            "ezdxf cannot read DWG natively — conversion via ODA File Converter is needed.\n"
            "\n"
            "Option 1 – Install ODA File Converter:\n"
            "  Download from: https://www.opendesign.com/guestfiles/oda_file_converter\n"
            "  On Ubuntu: sudo dpkg -i ODAFileConverter_*.deb\n"
            "  Then run this script again.\n"
            "\n"
            "Option 2 – Convert manually first:\n"
            "  python scripts/convert_dwg_to_dxf.py \\\n"
            f"    --input \"{path}\" \\\n"
            "    --output-dir data/cdata/dxf\n"
            "\n"
            f"Then pass the resulting .dxf file instead of '{path.name}'."
        )


def _extract_segments(layout_path: Path) -> list[LineSegment]:
    """Extract all line segments from a DXF file, tagged by layer."""
    try:
        import ezdxf
    except ImportError as exc:
        raise ImportError(
            "ezdxf is required for floorplan parsing. Install dependencies from environment.yml."
        ) from exc

    layout_path = _resolve_dwg(layout_path)
    document = ezdxf.readfile(layout_path)
    modelspace = document.modelspace()
    segments: list[LineSegment] = []

    for entity in modelspace:
        layer = getattr(entity.dxf, "layer", "0") or "0"
        dxftype = entity.dxftype()

        if dxftype == "LINE":
            segments.append(
                LineSegment(
                    start_x=float(entity.dxf.start.x),
                    start_y=float(entity.dxf.start.y),
                    end_x=float(entity.dxf.end.x),
                    end_y=float(entity.dxf.end.y),
                    layer=layer,
                )
            )
        elif dxftype == "LWPOLYLINE":
            points = [(float(p[0]), float(p[1])) for p in entity.get_points()]
            for start, end in _pairwise(points):
                segments.append(
                    LineSegment(
                        start_x=start[0], start_y=start[1],
                        end_x=end[0], end_y=end[1],
                        layer=layer,
                    )
                )
            if entity.closed and points:
                segments.append(
                    LineSegment(
                        start_x=points[-1][0], start_y=points[-1][1],
                        end_x=points[0][0], end_y=points[0][1],
                        layer=layer,
                    )
                )
        elif dxftype == "POLYLINE":
            points = [
                (float(v.dxf.location.x), float(v.dxf.location.y))
                for v in entity.vertices
            ]
            for start, end in _pairwise(points):
                segments.append(
                    LineSegment(
                        start_x=start[0], start_y=start[1],
                        end_x=end[0], end_y=end[1],
                        layer=layer,
                    )
                )
            if entity.is_closed and points:
                segments.append(
                    LineSegment(
                        start_x=points[-1][0], start_y=points[-1][1],
                        end_x=points[0][0], end_y=points[0][1],
                        layer=layer,
                    )
                )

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
    xs = [v for s in segments for v in (s.start_x, s.end_x)]
    ys = [v for s in segments for v in (s.start_y, s.end_y)]

    if reference_points:
        xs.extend(p[0] for p in reference_points)
        ys.extend(p[1] for p in reference_points)

    return GridDefinition(
        x_min=min(xs) - padding,
        y_min=min(ys) - padding,
        x_max=max(xs) + padding,
        y_max=max(ys) + padding,
        cell_size=cell_size,
    )


def _bresenham_line(
    row0: int, col0: int, row1: int, col1: int
) -> Iterable[tuple[int, int]]:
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
    """Rasterize line segments into a binary wall mask (backward-compatible)."""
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


def rasterize_multi_channel(
    segments: Sequence[LineSegment],
    *,
    definition: GridDefinition,
) -> np.ndarray:
    """Rasterize segments into a (NUM_GEOMETRY_CHANNELS, H, W) array.

    Channel 0 – walls (all segments not classified as doors/windows)
    Channel 1 – doors
    Channel 2 – windows
    """
    channels = np.zeros(
        (NUM_GEOMETRY_CHANNELS, definition.height, definition.width), dtype=np.float32
    )
    for segment in segments:
        ch = _layer_to_channel(segment.layer)
        row0 = int(round((segment.start_y - definition.y_min) / definition.cell_size))
        col0 = int(round((segment.start_x - definition.x_min) / definition.cell_size))
        row1 = int(round((segment.end_y - definition.y_min) / definition.cell_size))
        col1 = int(round((segment.end_x - definition.x_min) / definition.cell_size))
        for row, col in _bresenham_line(row0, col0, row1, col1):
            if 0 <= row < definition.height and 0 <= col < definition.width:
                channels[ch, row, col] = 1.0
    return channels


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

class DxfFloorPlanParser:
    """Parse a DXF (or DWG, if ODA converter is available) floorplan into a raster grid.

    Parameters
    ----------
    cell_size:
        Grid resolution in world units (metres). Default 0.25.
    padding:
        Extra border around the geometry bounding box. Default 1.0.
    multi_channel:
        When True, extract separate channels for walls, doors, and windows.
        The result is stored in ``FloorPlanGrid.geometry_channels``.
        Default True.
    """

    def __init__(
        self,
        *,
        cell_size: float = 0.25,
        padding: float = 1.0,
        multi_channel: bool = True,
    ) -> None:
        self.cell_size = cell_size
        self.padding = padding
        self.multi_channel = multi_channel

    def parse(
        self,
        layout_path: str | Path,
        *,
        reference_points: Sequence[tuple[float, float]] | None = None,
    ) -> FloorPlanGrid:
        """Parse *layout_path* and return a ``FloorPlanGrid``.

        Accepts both `.dxf` and `.dwg` paths. DWG files are automatically
        converted via ODA File Converter when available (see module docstring).
        """
        path = Path(layout_path)
        segments = _extract_segments(path)
        definition = _infer_grid_definition(
            segments,
            cell_size=self.cell_size,
            padding=self.padding,
            reference_points=reference_points,
        )
        wall_mask = rasterize_segments(segments, definition=definition)

        geometry_channels: np.ndarray | None = None
        if self.multi_channel:
            geometry_channels = rasterize_multi_channel(segments, definition=definition)

        return FloorPlanGrid(
            definition=definition,
            wall_mask=wall_mask,
            geometry_channels=geometry_channels,
        )
