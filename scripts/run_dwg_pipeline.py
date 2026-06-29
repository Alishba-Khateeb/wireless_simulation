"""End-to-end DWG+CSV → RadioUNet training pipeline.

Orchestrates the full flow:
  DWG (optional, needs ODA) / DXF  →  geometry extraction
  boundary CSV (always works)       →  wall mask + bounding box
                                    →  prepare synthetic measurement CSVs
                                    →  build multi-channel spatial samples
                                    →  train U-Net
                                    →  save checkpoint + heatmap PNG

Usage
-----
  # Using a DXF (after DWG conversion) — full pipeline
  python scripts/run_dwg_pipeline.py \\
      --dxf data/cdata/dxf/FINAL_CLEANED_FIRST_FLOOR.dxf \\
      --output-dir data/cdata/first_floor \\
      --epochs 50 --device auto

  # Using the boundary polygon (no DWG conversion needed at all)
  python scripts/run_dwg_pipeline.py \\
      --boundary 1floor.csv \\
      --output-dir data/cdata/first_floor \\
      --epochs 50 --device auto

  # Multiple transmitters, finer grid
  python scripts/run_dwg_pipeline.py \\
      --boundary 1floor.csv \\
      --output-dir data/cdata/first_floor \\
      --transmitters "17,16,1.8" "5,5,1.8" "28,28,1.8" \\
      --grid-spacing 0.5 \\
      --epochs 100 \\
      --checkpoint-out artifacts/models/cnn_firstfloor.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prepare_cdata_env import (
    Transmitter,
    _bounding_box,
    _build_wall_mask_from_dxf,
    _build_wall_mask_from_polygon,
    _load_boundary_polygon,
    prepare_environment,
)


def _print_header(title: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


def run_pipeline(
    *,
    dxf_path: Path | None,
    boundary_path: Path | None,
    output_dir: Path,
    transmitters: list[Transmitter],
    grid_spacing: float,
    cell_size: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: str,
    base_channels: int,
    checkpoint_out: Path,
    heatmap_out: Path | None,
    seed: int,
) -> None:
    from wireless_sim.data import load_environment
    from wireless_sim.datasets.spatial import build_spatial_samples
    from wireless_sim.geometry.dxf_parser import DxfFloorPlanParser
    from wireless_sim.training.cnn import CnnTrainingConfig, train_unet
    from wireless_sim.training.persistence import save_cnn_checkpoint
    from wireless_sim.visualization.plots import save_heatmap_png

    t0 = time.time()

    # ── Step 1: Build wall mask ───────────────────────────────────────────────
    _print_header("Step 1 / 4 — Geometry Extraction")
    if dxf_path is not None:
        print(f"  Source   : DXF  → {dxf_path}")
        wall_mask, definition = _build_wall_mask_from_dxf(dxf_path, cell_size)
    else:
        print(f"  Source   : Boundary polygon → {boundary_path}")
        polygon = _load_boundary_polygon(boundary_path)  # type: ignore[arg-type]
        if not polygon:
            sys.exit("[ERROR] No polygon points found in boundary CSV.")
        x_min, y_min, x_max, y_max = _bounding_box(polygon)
        print(f"  Polygon  : {len(polygon)} pts, bbox x=[{x_min:.1f},{x_max:.1f}] y=[{y_min:.1f},{y_max:.1f}]")
        wall_mask, definition = _build_wall_mask_from_polygon(polygon, cell_size)

    print(f"  Grid     : {wall_mask.shape[1]}×{wall_mask.shape[0]} cells @ {cell_size} m/cell")
    print(f"  Walls    : {int(wall_mask.sum())} cells")

    # ── Step 2: Generate synthetic measurements ───────────────────────────────
    _print_header("Step 2 / 4 — Generating Measurements")
    print(f"  Transmitters : {len(transmitters)}")
    print(f"  Grid spacing : {grid_spacing} m")
    n_tx, n_rx = prepare_environment(
        output_dir, transmitters, wall_mask, definition,
        grid_spacing=grid_spacing, seed=seed,
    )
    print(f"  Receivers    : {n_rx}")
    print(f"  CSVs written : {output_dir}")

    # Copy DXF into env dir as layout.dxf so the loader finds it
    if dxf_path is not None:
        import shutil
        layout_target = output_dir / "layout.dxf"
        if not layout_target.exists():
            shutil.copy2(dxf_path, layout_target)
            print(f"  layout.dxf   : copied to {layout_target}")

    # ── Step 3: Build spatial samples ─────────────────────────────────────────
    _print_header("Step 3 / 4 — Building Spatial Samples")
    environment = load_environment(output_dir)
    parser = DxfFloorPlanParser(cell_size=cell_size, multi_channel=(dxf_path is not None))
    samples = build_spatial_samples([environment], parser=parser)

    print(f"  Samples      : {len(samples)}")
    print(f"  Input shape  : {samples[0].input_channels.shape}  (channels × H × W)")
    n_geometry_ch = samples[0].input_channels.shape[0] - 1  # exclude TX channel
    ch_labels = {1: "wall only", 3: "wall + door + window"}.get(n_geometry_ch, f"{n_geometry_ch}-ch")
    print(f"  Geometry     : {ch_labels}")

    # ── Step 4: Train U-Net ───────────────────────────────────────────────────
    _print_header("Step 4 / 4 — Training U-Net")
    config = CnnTrainingConfig(
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        device=device,
        base_channels=base_channels,
    )
    print(f"  Epochs       : {epochs}")
    print(f"  Device       : {config.device}")
    print(f"  Base channels: {base_channels}")
    print()

    result = train_unet(samples, config)

    # Loss summary
    losses = result.training_losses
    for ep, loss in enumerate(losses, start=1):
        if ep == 1 or ep % max(1, epochs // 10) == 0 or ep == epochs:
            print(f"  Epoch {ep:4d}/{epochs}  loss={loss:.5f}")

    # ── Save checkpoint ───────────────────────────────────────────────────────
    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    save_cnn_checkpoint(
        output_path=checkpoint_out,
        model_state_dict=result.model.state_dict(),
        input_channels=samples[0].input_channels.shape[0],
        base_channels=base_channels,
        metrics=result.metrics,
        training_losses=result.training_losses,
    )

    # ── Save heatmap PNG ──────────────────────────────────────────────────────
    if heatmap_out is not None:
        import torch
        sample = samples[0]
        result.model.eval()
        device_obj = torch.device(result.resolved_device)
        inp = torch.from_numpy(sample.input_channels[None, ...]).float().to(device_obj)
        with torch.no_grad():
            pred = result.model(inp).cpu().numpy()[0, 0]
        heatmap_out.parent.mkdir(parents=True, exist_ok=True)
        save_heatmap_png(
            pred,
            heatmap_out,
            wall_mask=sample.floorplan.wall_mask,
            title=f"Predicted RSSI — TX {sample.tx_id}",
        )
        print(f"\n  Heatmap PNG  : {heatmap_out}")

    elapsed = time.time() - t0
    print(f"\n{'─' * 60}")
    print("  Pipeline complete")
    print(f"  Checkpoint   : {checkpoint_out}")
    if result.metrics:
        print(f"  MAE          : {result.metrics['mae']:.3f} dBm")
        print(f"  RMSE         : {result.metrics['rmse']:.3f} dBm")
    print(f"  Elapsed      : {elapsed:.1f} s")
    print(f"{'─' * 60}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--dxf", type=Path, help="DXF floorplan (converted from DWG).")
    src.add_argument("--boundary", type=Path, help="Boundary polygon CSV (e.g. 1floor.csv).")

    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory for generated CSVs and copied layout.")
    parser.add_argument(
        "--transmitters", nargs="+", default=["17,16,1.8"], metavar="X,Y,Z",
        help="Transmitter positions as 'x,y,z'. (default: 17,16,1.8)",
    )
    parser.add_argument("--grid-spacing", type=float, default=1.0,
                        help="Receiver measurement grid spacing in metres. (default: 1.0)")
    parser.add_argument("--cell-size", type=float, default=0.25,
                        help="Rasterization cell size in metres. (default: 0.25)")
    parser.add_argument("--frequency", type=float, default=3500.0,
                        help="Carrier frequency in MHz. (default: 3500.0)")
    parser.add_argument("--power", type=float, default=23.0,
                        help="TX power in dBm. (default: 23.0)")
    parser.add_argument("--seed", type=int, default=42)

    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto",
                        help="PyTorch device: auto | cpu | cuda")
    parser.add_argument("--base-channels", type=int, default=32,
                        help="U-Net base channel multiplier. (default: 32)")

    # Outputs
    parser.add_argument(
        "--checkpoint-out", type=Path,
        default=Path("artifacts/models/cnn_dwg_pipeline.pt"),
    )
    parser.add_argument(
        "--heatmap-out", type=Path, default=None,
        help="Optional path to save predicted RSSI heatmap PNG.",
    )

    args = parser.parse_args()

    def _resolve(p: Path | None) -> Path | None:
        if p is None:
            return None
        return p if p.is_absolute() else PROJECT_ROOT / p

    dxf_path = _resolve(args.dxf)
    boundary_path = _resolve(args.boundary)
    output_dir = _resolve(args.output_dir)  # type: ignore[arg-type]
    checkpoint_out = _resolve(args.checkpoint_out)  # type: ignore[arg-type]
    heatmap_out = _resolve(args.heatmap_out)

    cell_size = args.cell_size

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

    run_pipeline(
        dxf_path=dxf_path,
        boundary_path=boundary_path,
        output_dir=output_dir,  # type: ignore[arg-type]
        transmitters=transmitters,
        grid_spacing=args.grid_spacing,
        cell_size=cell_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device,
        base_channels=args.base_channels,
        checkpoint_out=checkpoint_out,  # type: ignore[arg-type]
        heatmap_out=heatmap_out,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
