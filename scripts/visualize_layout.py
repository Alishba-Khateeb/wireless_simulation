"""Visualize a DXF floorplan as a binary wall grid."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wireless_sim.geometry.dxf_parser import DxfFloorPlanParser
from wireless_sim.visualization.plots import plot_wall_mask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, required=True, help="Path to layout.dxf")
    parser.add_argument("--cell-size", type=float, default=0.25, help="Grid cell size in world units.")
    args = parser.parse_args()

    floorplan = DxfFloorPlanParser(cell_size=args.cell_size).parse(args.layout)
    plot_wall_mask(floorplan.wall_mask, title=args.layout.name)

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required for visualization.") from exc
    plt.show()


if __name__ == "__main__":
    main()
