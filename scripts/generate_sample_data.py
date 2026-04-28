"""Generate a small synthetic environment for smoke testing."""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path


def _ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _generate_receivers() -> list[tuple[float, float, float, float, str]]:
    rng = random.Random(7)
    tx_x, tx_y, tx_z = 4.0, 4.0, 1.8
    rows: list[tuple[float, float, float, float, str]] = []
    for x_idx in range(1, 10):
        for y_idx in range(1, 10):
            x = float(x_idx)
            y = float(y_idx)
            z = 1.2
            distance = math.sqrt((x - tx_x) ** 2 + (y - tx_y) ** 2 + (z - tx_z) ** 2)
            wall_penalty = 8.0 if x >= 6.0 else 0.0
            noise = rng.uniform(-1.2, 1.2)
            rssi = -32.0 - 18.0 * math.log10(distance + 1.0) - wall_penalty + noise
            rows.append((x, y, z, round(rssi, 3), "tx_1"))
    return rows


def _generate_layout(output_dir: Path) -> bool:
    try:
        import ezdxf
    except ImportError:
        return False

    document = ezdxf.new()
    modelspace = document.modelspace()

    outer = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    modelspace.add_lwpolyline(outer, close=True)
    modelspace.add_line((6.0, 1.0), (6.0, 9.0))

    document.saveas(output_dir / "layout.dxf")
    return True


def generate_sample_dataset(output_dir: Path) -> None:
    _ensure_directory(output_dir)

    with (output_dir / "transmitters.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tx_id", "x", "y", "z", "frequency", "power"])
        writer.writerow(["tx_1", 4.0, 4.0, 1.8, 3500.0, 20.0])

    with (output_dir / "receivers.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x", "y", "z", "rssi", "tx_id"])
        writer.writerows(_generate_receivers())

    _generate_layout(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/generated/sample_env"),
        help="Directory where synthetic CSV files should be written.",
    )
    args = parser.parse_args()
    generate_sample_dataset(args.output_dir)
    print(f"Sample dataset written to {args.output_dir}")


if __name__ == "__main__":
    main()
