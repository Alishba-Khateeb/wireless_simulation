"""Train a U-Net RSSI heatmap predictor from DXF-backed environments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wireless_sim.data import load_environments
from wireless_sim.datasets.spatial import build_spatial_samples
from wireless_sim.geometry.dxf_parser import DxfFloorPlanParser
from wireless_sim.training.cnn import CnnTrainingConfig, train_unet


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Environment directory or dataset root.")
    parser.add_argument("--cell-size", type=float, default=0.25, help="Grid cell size in world units.")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Optimizer learning rate.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PyTorch device string or 'auto' to prefer CUDA when available.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    environments = load_environments(args.data_root)
    samples = build_spatial_samples(environments, parser=DxfFloorPlanParser(cell_size=args.cell_size))
    result = train_unet(
        samples,
        CnnTrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            device=args.device,
        ),
    )
    print("CNN training complete")
    print(f"Samples: {len(samples)}")
    print(f"Device: {result.resolved_device}")
    print(f"Final training loss: {result.training_losses[-1]:.6f}")
    if result.metrics is not None:
        print(f"MAE:  {result.metrics['mae']:.4f}")
        print(f"RMSE: {result.metrics['rmse']:.4f}")


if __name__ == "__main__":
    main()
