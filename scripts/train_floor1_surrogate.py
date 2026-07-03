"""Train and benchmark all floor1 propagation surrogate models.

Default usage:

    python scripts/train_floor1_surrogate.py

This trains every supported classical model that is installed in the current
environment and writes model weights, predictions, feature importance, and a
summary report under ``artifacts/floor1/<run_name>/``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wireless_sim.datasets.floor1 import Floor1DatasetConfig
from wireless_sim.training.floor1 import FLOOR1_CLASSICAL_MODELS, Floor1BenchmarkConfig, train_floor1_benchmark


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "Dataset_floor1")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=FLOOR1_CLASSICAL_MODELS,
        default=list(FLOOR1_CLASSICAL_MODELS),
        help="Models to train. Default: all supported classical models.",
    )
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "artifacts" / "floor1")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--frequency-mhz", type=float, default=3500.0)
    parser.add_argument("--tx-power-dbm", type=float, default=0.0)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=None)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    args = _build_parser().parse_args()

    result = train_floor1_benchmark(
        Floor1BenchmarkConfig(
            dataset=Floor1DatasetConfig(
                dataset_root=args.dataset_root,
                frequency_mhz=args.frequency_mhz,
                tx_power_dbm=args.tx_power_dbm,
            ),
            output_root=args.output_root,
            run_name=args.run_name,
            model_names=tuple(args.models),
            test_size=args.test_size,
            random_state=args.random_state,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
        )
    )

    print("Floor1 benchmark complete")
    print(f"Output directory: {result.output_dir}")
    print(f"Rows: {result.dataset_rows}")
    print(f"Simulations: {result.simulations}")
    print(f"Features: {result.feature_count}")
    print(f"Summary: {result.summary_path}")
    print()
    for run in result.runs:
        if run.status == "trained" and run.metrics is not None:
            print(
                f"{run.model_name:14s} MAE={run.metrics['mae']:.4f} dB  "
                f"RMSE={run.metrics['rmse']:.4f} dB  R2={run.metrics['r2']:.4f}  "
                f"artifact={run.model_path}"
            )
        else:
            print(f"{run.model_name:14s} FAILED: {run.error}")


if __name__ == "__main__":
    main()
