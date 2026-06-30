"""End-to-end training script for the Dataset_floor1 wireless RSSI dataset.

Usage
-----
    # Quickest path — reads CSVs inline, trains for 50 epochs:
    python scripts/train_floor1.py \\
        --csv-dir  Dataset_floor1/Dataset_floor1 \\
        --floorplan Dataset_floor1/foorplan1.png \\
        --epochs 100

    # Use pre-ingested pickle (faster start):
    python scripts/train_floor1.py \\
        --samples-pkl data/floor1_samples.pkl \\
        --epochs 100 --batch-size 8 --lr 5e-4

    # Disable augmentation (for debugging):
    python scripts/train_floor1.py \\
        --csv-dir  Dataset_floor1/Dataset_floor1 \\
        --floorplan Dataset_floor1/foorplan1.png \\
        --no-aug --epochs 20

    # Dry-run: load + augment only, skip training:
    python scripts/train_floor1.py \\
        --csv-dir  Dataset_floor1/Dataset_floor1 \\
        --floorplan Dataset_floor1/foorplan1.png \\
        --dry-run

Pipeline
--------
  1. Load base SpatialSamples from CSV files (or a pre-saved pickle).
  2. Split into train / validation sets (default 80 / 20 of base samples).
  3. Apply augmentation to the TRAINING split only.
  4. Train UNetRegressor via wireless_sim.training.cnn.train_unet().
  5. Evaluate on the un-augmented VALIDATION split.
  6. Save the model checkpoint to --output (default: artifacts/floor1_unet.pt).
"""

from __future__ import annotations

import argparse
import logging
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# path bootstrap
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wireless_sim.datasets.augmentation import augment_samples, augmentation_summary  # noqa: E402
from wireless_sim.datasets.spatial import SpatialSample  # noqa: E402
from wireless_sim.training.cnn import (  # noqa: E402
    CnnTrainingConfig,
    CnnTrainingResult,
    evaluate_unet,
    resolve_torch_device,
    train_unet,
)
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_base_samples(args: argparse.Namespace):
    """Load base samples from a pickle or directly from CSV files.

    Returns (samples, norm_stats) where norm_stats may be None if ingested inline
    without a --samples-pkl save location.
    """
    # import here so the script can run without the ingestor on the sys.path
    # when starting from a pre-built pickle
    norm_stats = None

    if args.samples_pkl and args.samples_pkl.exists():
        log.info("Loading pre-ingested samples from %s …", args.samples_pkl)
        with open(args.samples_pkl, "rb") as fh:
            payload = pickle.load(fh)
        # support both old list format and new dict format
        if isinstance(payload, dict):
            samples: list[SpatialSample] = payload["samples"]
            norm_stats = payload.get("norm_stats")
        else:
            samples = payload  # legacy list
        log.info("  → %d sample(s) loaded.", len(samples))
        return samples, norm_stats

    # inline ingestion
    log.info("Ingesting CSVs from %s …", args.csv_dir)
    # Add scripts/ to path so we can import ingest_floor1_csv
    scripts_dir = str(PROJECT_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from ingest_floor1_csv import load_floor1_samples  # type: ignore[import]
    samples, norm_stats = load_floor1_samples(
        csv_dir=args.csv_dir,
        floorplan_path=args.floorplan,
    )
    # optionally persist for future runs
    if args.samples_pkl:
        args.samples_pkl.parent.mkdir(parents=True, exist_ok=True)
        payload = {"samples": samples, "norm_stats": norm_stats}
        with open(args.samples_pkl, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        log.info("  Saved ingested samples → %s", args.samples_pkl)
    return samples, norm_stats


def _split_samples(
    samples: list[SpatialSample],
    val_split: float,
) -> tuple[list[SpatialSample], list[SpatialSample]]:
    """Deterministic train/val split (no shuffle — preserves experiment order)."""
    n_val = max(1, math.ceil(len(samples) * val_split))
    n_train = len(samples) - n_val
    if n_train < 1:
        raise ValueError(
            f"Not enough samples ({len(samples)}) for val_split={val_split:.2f}. "
            "Lower --val-split or add more data."
        )
    train = samples[:n_train]
    val = samples[n_train:]
    return train, val


def _print_section(title: str) -> None:
    width = 60
    log.info("=" * width)
    log.info("  %s", title)
    log.info("=" * width)


def _print_metrics(label: str, metrics: dict[str, float]) -> None:
    log.info("  %-8s  MAE = %.4f dBm  |  RMSE = %.4f dBm", label, metrics["mae"], metrics["rmse"])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _build_parser().parse_args()

    # ── 1. Load base samples ──────────────────────────────────────────────
    _print_section("1. Loading Dataset_floor1")
    base_samples, norm_stats = _load_base_samples(args)
    n_base = len(base_samples)
    log.info(
        "  Samples: %d  |  Input shape: %s  |  Target shape: %s",
        n_base,
        base_samples[0].input_channels.shape,
        base_samples[0].target_grid.shape,
    )

    # ── 2. Train / val split ──────────────────────────────────────────────
    _print_section("2. Train / Validation Split")
    train_base, val_samples = _split_samples(base_samples, val_split=args.val_split)
    log.info("  Train base : %d samples", len(train_base))
    log.info("  Val        : %d samples", len(val_samples))

    # ── 3. Augmentation ───────────────────────────────────────────────────
    _print_section("3. Augmentation")
    if args.no_aug:
        train_samples = train_base
        log.info("  Augmentation DISABLED (--no-aug).  Train = %d", len(train_samples))
    else:
        log.info("  Expected augmentation breakdown (based on %d train samples):", len(train_base))
        log.info(augmentation_summary(len(train_base), noise_copies=args.noise_copies))
        train_samples = augment_samples(
            train_base,
            noise_copies=args.noise_copies,
            noise_sigma=args.noise_sigma,
            seed=args.seed,
        )
        log.info("  After augmentation: %d training samples", len(train_samples))

    # ── dry-run exit ──────────────────────────────────────────────────────
    if args.dry_run:
        _print_section("DRY-RUN complete — skipping training.")
        log.info("  Would train with %d samples for %d epochs.", len(train_samples), args.epochs)
        return

    # ── 4. Training ───────────────────────────────────────────────────────
    _print_section("4. Training U-Net")
    resolved_device = resolve_torch_device(args.device)
    log.info("  Device   : %s", resolved_device)
    log.info("  Epochs   : %d", args.epochs)
    log.info("  Batch    : %d", args.batch_size)
    log.info("  LR       : %g", args.lr)

    config = CnnTrainingConfig(
        epochs=args.epochs,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        device=args.device,
        base_channels=args.base_channels,
    )

    t0 = time.perf_counter()
    result: CnnTrainingResult = train_unet(train_samples, config)
    elapsed = time.perf_counter() - t0

    # print loss curve (sampled to ≤ 20 points for readability)
    losses = result.training_losses
    step = max(1, len(losses) // 20)
    log.info("  Loss curve (every %d epoch(s)):", step)
    for i in range(0, len(losses), step):
        log.info("    epoch %3d / %d  →  loss = %.6f", i + 1, len(losses), losses[i])
    log.info("    epoch %3d / %d  →  loss = %.6f (final)", len(losses), len(losses), losses[-1])
    log.info("  Training time: %.1f s", elapsed)

    # ── 5. Evaluation ─────────────────────────────────────────────────────
    _print_section("5. Evaluation")
    train_metrics = evaluate_unet(result.model, train_samples, device=resolved_device)
    val_metrics   = evaluate_unet(result.model, val_samples,   device=resolved_device)

    if norm_stats is not None:
        # convert normalised-space metrics back to dBm
        span = norm_stats.rssi_max - norm_stats.rssi_min
        for m in (train_metrics, val_metrics):
            m["mae"]  = m["mae"]  * span
            m["rmse"] = m["rmse"] * span
        log.info("  (Metrics denormalised from [0,1] space back to dBm)")

    _print_metrics("Train", train_metrics)
    _print_metrics("Val",   val_metrics)

    # ── 6. Save checkpoint ────────────────────────────────────────────────
    _print_section("6. Saving Checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict":  result.model.state_dict(),
            "input_channels":    train_samples[0].input_channels.shape[0],
            "base_channels":     args.base_channels,
            "epochs":            args.epochs,
            "final_train_loss":  losses[-1],
            "train_metrics":     train_metrics,
            "val_metrics":       val_metrics,
            "config":            vars(args),
            # norm_stats are needed at inference time to convert [0,1] → dBm
            "norm_stats": {
                "rssi_min": norm_stats.rssi_min,
                "rssi_max": norm_stats.rssi_max,
            } if norm_stats is not None else None,
        },
        args.output,
    )
    log.info("  Checkpoint saved → %s", args.output)

    # ── Summary ───────────────────────────────────────────────────────────
    _print_section("Summary")
    print(f"\n{'─'*100}")
    print(f"  Base samples       : {n_base}")
    print(f"  Train (augmented)  : {len(train_samples)}")
    print(f"  Val                : {len(val_samples)}")
    print(f"  Epochs             : {args.epochs}")
    print(f"  Final train loss   : {losses[-1]:.6f}")
    print(f"  Train MAE          : {train_metrics['mae']:.4f} dBm")
    print(f"  Val   MAE          : {val_metrics['mae']:.4f} dBm")
    print(f"  Train RMSE         : {train_metrics['rmse']:.4f} dBm")
    print(f"  Val   RMSE         : {val_metrics['rmse']:.4f} dBm")
    print(f"  Checkpoint         : {args.output}")
    print(f"{'─'*50}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── data sources ──────────────────────────────────────────────────────
    data_grp = p.add_argument_group("Data sources")
    data_grp.add_argument(
        "--csv-dir",
        type=Path,
        default=PROJECT_ROOT / "Dataset_floor1" / "Dataset_floor1",
        help="Directory containing exportdataN.csv files.",
    )
    data_grp.add_argument(
        "--floorplan",
        type=Path,
        default=PROJECT_ROOT / "Dataset_floor1" / "foorplan1.png",
        help="Path to foorplan1.png.",
    )
    data_grp.add_argument(
        "--samples-pkl",
        type=Path,
        default=None,
        help=(
            "Path to pre-ingested pickle.  If given and the file exists it is "
            "loaded directly (fast).  If given but missing, samples are ingested "
            "and saved here for future runs."
        ),
    )

    # ── split ─────────────────────────────────────────────────────────────
    split_grp = p.add_argument_group("Train/val split")
    split_grp.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Fraction of BASE samples reserved for validation (default: 0.2 → 1 of 6).",
    )

    # ── augmentation ──────────────────────────────────────────────────────
    aug_grp = p.add_argument_group("Augmentation")
    aug_grp.add_argument("--no-aug",      action="store_true",    help="Disable all augmentation.")
    aug_grp.add_argument("--noise-copies",type=int,  default=2,   help="Noise copies per geometric variant (default: 2).")
    aug_grp.add_argument("--noise-sigma", type=float,default=1.0, help="Gaussian noise std-dev in dBm (default: 1.0).")
    aug_grp.add_argument("--seed",        type=int,  default=42,  help="RNG seed for augmentation (default: 42).")
    aug_grp.add_argument(
        "--dry-run",
        action="store_true",
        help="Load + augment only, then exit without training.",
    )

    # ── training ──────────────────────────────────────────────────────────
    train_grp = p.add_argument_group("Training")
    train_grp.add_argument("--epochs",       type=int,   default=100,   help="Training epochs (default: 50).")
    train_grp.add_argument("--batch-size",   type=int,   default=8,    help="Batch size (default: 8).")
    train_grp.add_argument("--lr",           type=float, default=1e-3, help="Learning rate (default: 1e-3).")
    train_grp.add_argument("--base-channels",type=int,   default=32,   help="U-Net base channels (default: 32).")
    train_grp.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PyTorch device ('auto', 'cpu', 'cuda') (default: auto).",
    )

    # ── output ────────────────────────────────────────────────────────────
    p.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "floor1_unet.pt",
        help="Checkpoint output path (default: artifacts/floor1_unet.pt).",
    )

    return p


if __name__ == "__main__":
    main()
