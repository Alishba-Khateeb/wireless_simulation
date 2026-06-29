"""Ingest Dataset_floor1 CSV files into SpatialSample objects.

Usage
-----
    python scripts/ingest_floor1_csv.py \\
        --csv-dir  Dataset_floor1/Dataset_floor1 \\
        --floorplan Dataset_floor1/foorplan1.png \\
        --output   data/floor1_samples.pkl

Each exportdataN.csv is a 40x40 grid of combined RSSI values (dBm) from two
APs whose locations are hard-coded (or read from Data_parameters.txt if present).

Output
------
A pickle containing a dict with keys:
  "samples"  : list[SpatialSample]  — one entry per CSV file
  "norm_stats": RSSINormStats       — min/max used for [0,1] normalisation

Each sample has:
  input_channels  : float32 (3, 40, 40)
                     ch0 = wall mask  (from floorplan PNG, resized to 40x40)
                     ch1 = AP-1 impulse (1 at nearest grid cell, 0 elsewhere)
                     ch2 = AP-2 impulse
  target_grid     : float32 (40, 40)  — RSSI values NORMALISED to [0, 1]
  target_mask     : float32 (40, 40)  — all ones (every cell is measured)
"""

from __future__ import annotations

import argparse
import logging
import pickle
import re
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

# ---------------------------------------------------------------------------
# path setup so we can import wireless_sim without installing the package
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wireless_sim.datasets.spatial import SpatialSample  # noqa: E402
from wireless_sim.datasets.augmentation import RSSINormStats  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# The floorplan covers a 35 x 35 metre area; the CSV grid is 40 x 40 cells.
FLOOR_W_M: float = 35.0   # metres (x-axis)
FLOOR_H_M: float = 35.0   # metres (y-axis)
GRID_COLS: int = 40
GRID_ROWS: int = 40
CELL_W: float = FLOOR_W_M / GRID_COLS   # 0.875 m/cell
CELL_H: float = FLOOR_H_M / GRID_ROWS   # 0.875 m/cell

# AP locations from Data_parameters.txt (world coords [x, y] in metres).
# Keyed by experiment index 1-6.
AP_LOCATIONS: dict[int, list[tuple[float, float]]] = {
    1: [(9.0, 5.0),  (22.0, 10.0)],
    2: [(9.0, 9.0),  (22.0, 5.0)],
    3: [(9.0, 20.0), (26.0, 5.0)],
    4: [(19.0, 22.0),(29.0, 10.0)],
    5: [(5.0, 17.0), (30.0, 15.0)],
    6: [(5.0, 5.0),  (29.0, 29.0)],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def detect_ap_locations_from_rssi(
    rssi_grid: np.ndarray,
    n_aps: int = 2,
    exclusion_radius: int = 5,
) -> list[tuple[float, float]]:
    """Estimate AP world-coordinates by finding the N strongest RSSI peaks.

    Strategy
    --------
    The cell nearest an AP receives the strongest signal.
    1. Find the global max cell  → AP-1 candidate.
    2. Zero-out a ``exclusion_radius``-cell neighbourhood around AP-1.
    3. Find the next global max  → AP-2 candidate.
    4. Convert (row, col) back to world (x, y) in metres.

    Parameters
    ----------
    rssi_grid        : float32 (40, 40) RSSI grid in dBm.
    n_aps            : number of APs to detect (default 2).
    exclusion_radius : cells to suppress around each found peak (default 5).

    Returns
    -------
    list of (x_m, y_m) world-coordinate tuples, one per AP.
    """
    grid = rssi_grid.copy()
    ap_locations: list[tuple[float, float]] = []

    for _ in range(n_aps):
        # find peak
        flat_idx = int(np.argmax(grid))
        peak_row, peak_col = divmod(flat_idx, GRID_COLS)

        # convert grid (row, col) → world (x, y)
        x_m = (peak_col + 0.5) * CELL_W
        y_m = FLOOR_H_M - (peak_row + 0.5) * CELL_H
        ap_locations.append((round(x_m, 2), round(y_m, 2)))

        # suppress neighbourhood so the next peak is a different AP
        r0 = max(0, peak_row - exclusion_radius)
        r1 = min(GRID_ROWS, peak_row + exclusion_radius + 1)
        c0 = max(0, peak_col - exclusion_radius)
        c1 = min(GRID_COLS, peak_col + exclusion_radius + 1)
        grid[r0:r1, c0:c1] = grid.min() - 1.0   # push below all real values

    return ap_locations

class GridCoord(NamedTuple):
    row: int
    col: int


def world_to_grid(x_m: float, y_m: float) -> GridCoord:
    """Convert world (x, y) in metres to (row, col) in the 40x40 grid.

    The CSV origin convention:
      row 0   = top of the floorplan  (high y)
      col 0   = left of the floorplan (low  x)

    So: col = x / cell_w,  row = (FLOOR_H_M - y) / cell_h
    """
    col = int(round(x_m / CELL_W))
    row = int(round((FLOOR_H_M - y_m) / CELL_H))
    col = max(0, min(GRID_COLS - 1, col))
    row = max(0, min(GRID_ROWS - 1, row))
    return GridCoord(row=row, col=col)


def load_wall_mask(png_path: Path) -> np.ndarray:
    """Return a float32 (40, 40) binary wall mask from the floorplan PNG.

    Dark pixels (grayscale < 128) are treated as walls → 1.0.
    The image is resized to GRID_ROWS × GRID_COLS using nearest-neighbour
    interpolation to avoid blurring wall boundaries.
    """
    try:
        from PIL import Image
    except ImportError:
        raise ImportError(
            "Pillow is required for floorplan loading.  "
            "Install it with:  pip install Pillow"
        )

    img = Image.open(png_path).convert("L")          # grayscale
    img = img.resize((GRID_COLS, GRID_ROWS), Image.NEAREST)
    arr = np.array(img, dtype=np.float32)
    wall_mask = (arr < 128).astype(np.float32)        # dark = wall
    return wall_mask


def make_ap_impulse(ap_x: float, ap_y: float) -> np.ndarray:
    """Return a float32 (40, 40) array with 1 at the AP grid cell, 0 elsewhere."""
    impulse = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    gc = world_to_grid(ap_x, ap_y)
    impulse[gc.row, gc.col] = 1.0
    return impulse


def load_csv_rssi(csv_path: Path) -> np.ndarray:
    """Load a 40x40 RSSI grid from a CSV file.

    The CSV has no header and no row/column indices — just 40 rows of
    40 comma-separated floats (dBm values, typically –78 to –116).
    """
    grid = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
    if grid.shape != (GRID_ROWS, GRID_COLS):
        raise ValueError(
            f"Expected CSV shape ({GRID_ROWS}, {GRID_COLS}), got {grid.shape} for {csv_path}"
        )
    return grid


def parse_ap_locations_from_txt(txt_path: Path) -> dict[int, list[tuple[float, float]]]:
    """Optionally re-parse AP locations from Data_parameters.txt.

    Returns the same structure as AP_LOCATIONS.  Falls back to the
    hard-coded AP_LOCATIONS dict if parsing fails.
    """
    pattern = re.compile(
        r"export data (\d+).*?AP location[:\s]*\[([^\]]+)\]",
        re.IGNORECASE | re.DOTALL,
    )
    result: dict[int, list[tuple[float, float]]] = {}
    try:
        text = txt_path.read_text(encoding="utf-8", errors="replace")
        for m in pattern.finditer(text):
            idx = int(m.group(1))
            coords_str = m.group(2).strip()
            # Format: "x1 y1;x2 y2"
            pairs = [p.strip() for p in coords_str.split(";")]
            ap_list: list[tuple[float, float]] = []
            for pair in pairs:
                nums = [float(v) for v in pair.split()]
                if len(nums) >= 2:
                    ap_list.append((nums[0], nums[1]))
            if ap_list:
                result[idx] = ap_list
    except Exception as exc:
        log.warning("Could not parse %s (%s), using hard-coded AP locations.", txt_path, exc)
    return result or AP_LOCATIONS


# ---------------------------------------------------------------------------
# Core loader
# ---------------------------------------------------------------------------

def load_floor1_samples(
    csv_dir: Path,
    floorplan_path: Path,
) -> tuple[list[SpatialSample], RSSINormStats]:
    """Load all Dataset_floor1 CSVs and return samples + normalisation stats."""

    # --- wall mask (shared across all samples) ---
    log.info("Loading floorplan from %s …", floorplan_path)
    wall_mask = load_wall_mask(floorplan_path)   # (40, 40)

    # --- try to refine AP locations from accompanying txt ---
    txt_path = csv_dir / "Data_parameters.txt"
    ap_locs = parse_ap_locations_from_txt(txt_path) if txt_path.exists() else AP_LOCATIONS
    log.info("AP location source: %s", txt_path if txt_path.exists() else "hard-coded defaults")

    # --- discover CSV files ---
    csv_files = sorted(csv_dir.glob("exportdata*.csv")) + sorted(csv_dir.glob("exportData_*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No exportdata*.csv files found in {csv_dir}")
    log.info("Found %d CSV file(s): %s", len(csv_files), [f.name for f in csv_files])

    # --- first pass: compute global RSSI min/max for normalisation ---
    raw_grids: list[np.ndarray] = []
    for csv_path in csv_files:
        raw_grids.append(load_csv_rssi(csv_path))
    global_min = float(min(g.min() for g in raw_grids))
    global_max = float(max(g.max() for g in raw_grids))
    norm_stats = RSSINormStats(rssi_min=global_min, rssi_max=global_max)
    log.info("RSSI range: [%.2f, %.2f] dBm  →  normalised to [0, 1]", global_min, global_max)

    samples: list[SpatialSample] = []

    for csv_path, rssi_grid_raw in zip(csv_files, raw_grids):
        # infer experiment index from filename (exportdata1.csv → 1)
        m = re.search(r"(\d+)", csv_path.stem)
        exp_idx = int(m.group(1)) if m else -1

        if exp_idx in ap_locs:
            # Use known AP locations from Data_parameters.txt
            aps = list(ap_locs[exp_idx])
            ap_source = "Data_parameters.txt"
        else:
            # ── AUTO-DETECT from RSSI peaks ──────────────────────────────
            aps = detect_ap_locations_from_rssi(rssi_grid_raw, n_aps=2)
            ap_source = "auto-detected (RSSI peak)"

        if len(aps) < 2:
            log.warning("Experiment %d has fewer than 2 APs, padding with zeros.", exp_idx)
            while len(aps) < 2:
                aps.append((0.0, 0.0))

        ap1_x, ap1_y = aps[0]
        ap2_x, ap2_y = aps[1]

        # --- build input channels ---
        ap1_ch = make_ap_impulse(ap1_x, ap1_y)      # (40, 40)
        ap2_ch = make_ap_impulse(ap2_x, ap2_y)      # (40, 40)
        input_channels = np.stack(
            [wall_mask, ap1_ch, ap2_ch], axis=0
        ).astype(np.float32)                         # (3, 40, 40)

        # --- normalised target RSSI grid ---
        rssi_grid_norm = norm_stats.normalise(rssi_grid_raw)  # (40, 40) in [0,1]
        target_mask = np.ones_like(rssi_grid_norm)            # all cells measured

        sample = SpatialSample(
            environment="floor1",
            tx_id=f"exp{exp_idx:02d}",
            input_channels=input_channels,
            target_grid=rssi_grid_norm,
            target_mask=target_mask,
            floorplan=None,
        )
        samples.append(sample)
        log.info(
            "  [exp %02d] %-26s  AP1=(%.1f,%.1f)  AP2=(%.1f,%.1f)",
            exp_idx, f"[{ap_source}]", ap1_x, ap1_y, ap2_x, ap2_y,
        )

    log.info("Loaded %d sample(s) total.", len(samples))
    return samples, norm_stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--csv-dir",
        type=Path,
        default=PROJECT_ROOT / "Dataset_floor1" / "Dataset_floor1",
        help="Directory containing exportdataN.csv files (default: Dataset_floor1/Dataset_floor1).",
    )
    p.add_argument(
        "--floorplan",
        type=Path,
        default=PROJECT_ROOT / "Dataset_floor1" / "foorplan1.png",
        help="Path to foorplan1.png (default: Dataset_floor1/foorplan1.png).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "floor1_samples.pkl",
        help="Output pickle path (default: data/floor1_samples.pkl).",
    )
    return p


def main() -> None:
    args = _build_parser().parse_args()

    samples, norm_stats = load_floor1_samples(
        csv_dir=args.csv_dir,
        floorplan_path=args.floorplan,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"samples": samples, "norm_stats": norm_stats}
    with open(args.output, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

    log.info("Saved %d sample(s) → %s", len(samples), args.output)
    print(f"\nSummary")
    print(f"  Samples       : {len(samples)}")
    print(f"  Input shape   : {samples[0].input_channels.shape}  (channels, rows, cols)")
    print(f"  Target shape  : {samples[0].target_grid.shape}")
    print(f"  RSSI range    : [{norm_stats.rssi_min:.1f},  {norm_stats.rssi_max:.1f}] dBm  (raw)")
    print(f"  Target values : [0, 1]  (normalised)")
    print(f"  Output file   : {args.output}")


if __name__ == "__main__":
    main()
