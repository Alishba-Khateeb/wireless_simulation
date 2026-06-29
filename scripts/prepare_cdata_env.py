"""Prepare a training environment from a DXF floorplan or boundary polygon CSV.

Given a DXF layout (or the 1floor.csv boundary polygon), this script:
  1. Determines the bounding box of the floorplan
  2. Rasterizes the wall geometry
  3. Places transmitters at specified (x, y, z) positions
  4. Generates a dense grid of synthetic receiver measurements using
     a dual-slope path-loss model with wall-crossing penalty
  5. Writes transmitters.csv and receivers.csv in the format the
     training pipeline expects

Usage
-----
  # From a converted DXF file
  python scripts/prepare_cdata_env.py \\
      --dxf data/cdata/dxf/FINAL_CLEANED_FIRST_FLOOR.dxf \\
      --output-dir data/cdata/first_floor

  # From the boundary polygon CSV (e.g. 1floor.csv)
  python scripts/prepare_cdata_env.py \\
      --boundary 1floor.csv \\
      --output-dir data/cdata/first_floor

  # Multiple transmitters + finer grid
  python scripts/prepare_cdata_env.py \\
      --boundary 1floor.csv \\
      --output-dir data/cdata/first_floor \\
      --transmitters "17,16,1.8" "5,5,1.8" \\
      --grid-spacing 0.5
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


class Transmitter(NamedTuple):
    tx_id: str
    x: float
    y: float
    z: float
    frequency: float = 3500.0
    power: float = 23.0  # dBm, typical LTE small cell


# ──────────────────────────────────────────────────────────────────────────────
# Geometry loading
# ──────────────────────────────────────────────────────────────────────────────

def _load_boundary_polygon(csv_path: Path) -> list[tuple[float, float]]:
    """Load x,y polygon vertices from a headerless CSV (e.g. 1floor.csv)."""
    points: list[tuple[float, float]] = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            row = [c.strip() for c in row if c.strip()]
            if len(row) >= 2:
                try:
                    points.append((float(row[0]), float(row[1])))
                except ValueError:
                    continue
    return points


def _bounding_box(points: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _build_wall_mask_from_dxf(
    dxf_path: Path,
    cell_size: float,
) -> tuple[np.ndarray, object]:
    """Rasterize wall segments from a DXF to a binary mask + GridDefinition."""
    from wireless_sim.geometry.dxf_parser import _extract_segments, rasterize_segments
    from wireless_sim.geometry.grid import GridDefinition

    segments = _extract_segments(dxf_path)
    xs = [v for s in segments for v in (s.start_x, s.end_x)]
    ys = [v for s in segments for v in (s.start_y, s.end_y)]
    padding = cell_size

    definition = GridDefinition(
        x_min=min(xs) - padding,
        y_min=min(ys) - padding,
        x_max=max(xs) + padding,
        y_max=max(ys) + padding,
        cell_size=cell_size,
    )
    mask = rasterize_segments(segments, definition=definition)
    return mask, definition


def _build_wall_mask_from_polygon(
    polygon: list[tuple[float, float]],
    cell_size: float,
) -> tuple[np.ndarray, object]:
    """Rasterize the boundary polygon outline as walls."""
    from wireless_sim.geometry.dxf_parser import LineSegment, rasterize_segments
    from wireless_sim.geometry.grid import GridDefinition

    segments = [
        LineSegment(
            start_x=polygon[i][0], start_y=polygon[i][1],
            end_x=polygon[(i + 1) % len(polygon)][0],
            end_y=polygon[(i + 1) % len(polygon)][1],
        )
        for i in range(len(polygon))
    ]
    x_min, y_min, x_max, y_max = _bounding_box(polygon)
    padding = cell_size

    definition = GridDefinition(
        x_min=x_min - padding,
        y_min=y_min - padding,
        x_max=x_max + padding,
        y_max=y_max + padding,
        cell_size=cell_size,
    )
    mask = rasterize_segments(segments, definition=definition)
    return mask, definition


# ──────────────────────────────────────────────────────────────────────────────
# Physics model
# ──────────────────────────────────────────────────────────────────────────────

def _count_wall_crossings(
    rx_x: float,
    rx_y: float,
    tx_x: float,
    tx_y: float,
    wall_mask: np.ndarray,
    definition,
) -> int:
    """Count approximate wall crossings along the TX→RX ray."""
    cell = definition.cell_size
    dist = math.sqrt((rx_x - tx_x) ** 2 + (rx_y - tx_y) ** 2)
    steps = max(2, int(dist / (cell * 0.5)))
    crossings = 0
    prev_val = 0
    for step in range(steps + 1):
        t = step / steps
        sx = tx_x + t * (rx_x - tx_x)
        sy = tx_y + t * (rx_y - tx_y)
        col = int(round((sx - definition.x_min) / cell))
        row = int(round((sy - definition.y_min) / cell))
        row = max(0, min(wall_mask.shape[0] - 1, row))
        col = max(0, min(wall_mask.shape[1] - 1, col))
        val = int(wall_mask[row, col])
        if val == 1 and prev_val == 0:
            crossings += 1
        prev_val = val
    return crossings


def _path_loss_rssi(
    distance_3d: float,
    frequency_mhz: float,
    tx_power_dbm: float,
    wall_crossings: int,
    rng: np.random.Generator,
) -> float:
    """Dual-slope indoor path loss (ITU-R P.1238 inspired) with log-normal shadowing."""
    distance_3d = max(distance_3d, 0.5)
    n = 30.0 if distance_3d <= 5.0 else 37.0
    pl_db = 20.0 * math.log10(frequency_mhz) + n * math.log10(distance_3d) - 28.0
    pl_db += wall_crossings * 12.0  # ~12 dB per concrete wall
    shadow_db = rng.normal(0.0, 5.0)   # log-normal shadowing σ = 5 dB
    return float(np.clip(tx_power_dbm - pl_db + shadow_db, -130.0, -20.0))


# ──────────────────────────────────────────────────────────────────────────────
# Environment generator
# ──────────────────────────────────────────────────────────────────────────────

def prepare_environment(
    output_dir: Path,
    transmitters: list[Transmitter],
    wall_mask: np.ndarray,
    definition,
    *,
    grid_spacing: float = 1.0,
    seed: int = 42,
) -> tuple[int, int]:
    """Write transmitters.csv and receivers.csv into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cell = definition.cell_size
    rx_z = 1.2

    with (output_dir / "transmitters.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["tx_id", "x", "y", "z", "frequency", "power"])
        for tx in transmitters:
            writer.writerow([tx.tx_id, tx.x, tx.y, tx.z, tx.frequency, tx.power])

    xs = np.arange(definition.x_min + cell, definition.x_max, grid_spacing)
    ys = np.arange(definition.y_min + cell, definition.y_max, grid_spacing)

    receivers: list[tuple] = []
    for rx_y in ys:
        for rx_x in xs:
            # Skip wall cells
            col = int(round((rx_x - definition.x_min) / cell))
            row = int(round((rx_y - definition.y_min) / cell))
            row = max(0, min(wall_mask.shape[0] - 1, row))
            col = max(0, min(wall_mask.shape[1] - 1, col))
            if wall_mask[row, col] > 0.5:
                continue

            for tx in transmitters:
                d3 = math.sqrt(
                    (rx_x - tx.x) ** 2 + (rx_y - tx.y) ** 2 + (rx_z - tx.z) ** 2
                )
                walls = _count_wall_crossings(rx_x, rx_y, tx.x, tx.y, wall_mask, definition)
                rssi = _path_loss_rssi(d3, tx.frequency, tx.power, walls, rng)
                receivers.append(
                    (round(rx_x, 4), round(rx_y, 4), rx_z, round(rssi, 3), tx.tx_id)
                )

    with (output_dir / "receivers.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["x", "y", "z", "rssi", "tx_id"])
        writer.writerows(receivers)

    return len(transmitters), len(receivers)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--dxf", type=Path, help="DXF floorplan file.")
    src.add_argument(
        "--boundary", type=Path,
        help="Boundary polygon CSV (headerless, rows of x,y). E.g. 1floor.csv.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--transmitters", nargs="+", default=["17,16,1.8"], metavar="X,Y,Z",
        help="Transmitter positions as 'x,y,z'. Repeat for multiple. (default: 17,16,1.8)",
    )
    parser.add_argument(
        "--grid-spacing", type=float, default=1.0,
        help="Receiver grid spacing in metres. (default: 1.0)",
    )
    parser.add_argument("--frequency", type=float, default=3500.0)
    parser.add_argument("--power", type=float, default=23.0, help="TX power in dBm.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    cell_size = min(args.grid_spacing / 2.0, 0.5)

    # Parse transmitters
    transmitters: list[Transmitter] = []
    for idx, spec in enumerate(args.transmitters, start=1):
        parts = [s.strip() for s in spec.split(",")]
        if len(parts) != 3:
            sys.exit(f"[ERROR] Transmitter spec must be 'x,y,z', got: {spec!r}")
        transmitters.append(
            Transmitter(
                tx_id=f"tx_{idx}",
                x=float(parts[0]), y=float(parts[1]), z=float(parts[2]),
                frequency=args.frequency, power=args.power,
            )
        )

    # Build wall mask
    if args.dxf:
        path = args.dxf if args.dxf.is_absolute() else PROJECT_ROOT / args.dxf
        print(f"Loading DXF: {path}")
        wall_mask, definition = _build_wall_mask_from_dxf(path, cell_size)
    else:
        path = args.boundary if args.boundary.is_absolute() else PROJECT_ROOT / args.boundary
        print(f"Loading boundary polygon: {path}")
        polygon = _load_boundary_polygon(path)
        if not polygon:
            sys.exit("[ERROR] No polygon points found in boundary CSV.")
        x_min, y_min, x_max, y_max = _bounding_box(polygon)
        print(f"  {len(polygon)} points, bbox: x=[{x_min:.1f},{x_max:.1f}] y=[{y_min:.1f},{y_max:.1f}]")
        wall_mask, definition = _build_wall_mask_from_polygon(polygon, cell_size)

    print(f"  Wall mask: {wall_mask.shape[0]}×{wall_mask.shape[1]}, {int(wall_mask.sum())} wall cells")
    print(f"Generating grid (spacing={args.grid_spacing} m) ...")

    n_tx, n_rx = prepare_environment(
        output_dir, transmitters, wall_mask, definition,
        grid_spacing=args.grid_spacing, seed=args.seed,
    )

    print(f"\nDone:")
    print(f"  Transmitters : {n_tx}")
    print(f"  Receivers    : {n_rx}")
    print(f"  Output       : {output_dir}")


if __name__ == "__main__":
    main()
