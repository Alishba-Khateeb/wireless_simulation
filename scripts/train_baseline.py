"""Train a baseline RSSI predictor from one or more environments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wireless_sim.data import load_environments
from wireless_sim.datasets import build_tabular_dataset
from wireless_sim.training import BaselineTrainingConfig, train_baseline_model


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Environment directory or directory containing multiple environments.",
    )
    parser.add_argument(
        "--model",
        choices=("random_forest", "xgboost"),
        default="random_forest",
        help="Baseline regressor to train.",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Hold-out fraction.")
    parser.add_argument(
        "--split-strategy",
        choices=("random", "by_environment", "by_simulation", "by_simulation_order"),
        default="random",
        help="How to create train and test splits.",
    )
    parser.add_argument(
        "--predictions-out",
        type=Path,
        default=None,
        help="Optional path to write hold-out predictions as CSV.",
    )
    parser.add_argument(
        "--feature-importance-out",
        type=Path,
        default=None,
        help="Optional path to write feature importance as CSV.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    environments = load_environments(args.data_root)
    dataset = build_tabular_dataset(environments)
    result = train_baseline_model(
        dataset,
        BaselineTrainingConfig(
            model_name=args.model,
            test_size=args.test_size,
            split_strategy=args.split_strategy,
        ),
    )

    print("Baseline training complete")
    print(f"Model: {args.model}")
    print(f"Samples: {len(dataset.features)}")
    print(f"MAE:  {result.metrics['mae']:.4f}")
    print(f"RMSE: {result.metrics['rmse']:.4f}")

    if args.predictions_out is not None:
        args.predictions_out.parent.mkdir(parents=True, exist_ok=True)
        result.predictions.to_csv(args.predictions_out, index=False)
        print(f"Predictions saved to {args.predictions_out}")

    if args.feature_importance_out is not None and result.feature_importance is not None:
        args.feature_importance_out.parent.mkdir(parents=True, exist_ok=True)
        result.feature_importance.to_csv(args.feature_importance_out, index=False)
        print(f"Feature importance saved to {args.feature_importance_out}")


if __name__ == "__main__":
    main()
