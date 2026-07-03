"""
unet_floor1.py - Improved version with better physics modeling

Image-to-image RSSI heatmap regression for a FIXED floorplan with a
VARIABLE number/position of APs.

Input tensor (7 x 40 x 40):
    channel 0: wall mask       (1.0 = wall cell, 0.0 = free space) - constant
    channel 1: AP position map (sum of small Gaussian bumps at each AP's grid cell)
    channel 2: distance to AP1 (normalized)
    channel 3: distance to AP2 (normalized)
    channel 4: distance to AP3 (normalized, zeros if no AP3)
    channel 5: distance to AP4 (normalized, zeros if no AP4)
    channel 6: wall crossings map (estimated signal attenuation through walls)

Output tensor (1 x 40 x 40):
    predicted RSSI heatmap in dBm, normalized during training and
    de-normalized at inference.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


GRID_SIZE = 40
FLOOR_EXTENT_M = 35.0
AP_SIGMA_CELLS = 1.2


# --------------------------------------------------------------------------
# 1. Data structures
# --------------------------------------------------------------------------

@dataclass
class Simulation:
    """One training example: a floorplan (shared) + AP placement + ground truth."""
    sim_id: str
    ap_positions_m: list[tuple[float, float]]
    rssi_grid: np.ndarray
    wall_mask: np.ndarray
    base_sim_id: str = ""


def load_all_simulations(
    dataset_root: str | Path,
    coords_dirname: str = "AP_locations",
    rssi_dirname: str = "RSSI_matrix",
    wall_segments: list[tuple[float, float, float, float]] | None = None,
    grid_size: int = GRID_SIZE,
    floor_extent_m: float = FLOOR_EXTENT_M,
) -> list[Simulation]:
    dataset_root = Path(dataset_root)
    coords_dir = dataset_root / coords_dirname
    rssi_dir = dataset_root / rssi_dirname

    if not coords_dir.is_dir():
        raise FileNotFoundError(f"Coordinates folder not found: {coords_dir}")
    if not rssi_dir.is_dir():
        raise FileNotFoundError(f"RSSI folder not found: {rssi_dir}")

    def _index_of(path: Path) -> str:
        m = re.search(r"(\d+)(?=\.csv$)", path.name)
        if not m:
            raise ValueError(f"Could not find a trailing number in filename: {path.name}")
        return m.group(1)

    coords_files = {_index_of(p): p for p in coords_dir.glob("*.csv")}
    rssi_files = {_index_of(p): p for p in rssi_dir.glob("*.csv")}

    common = sorted(set(coords_files) & set(rssi_files), key=int)
    missing_rssi = sorted(set(coords_files) - set(rssi_files), key=int)
    missing_coords = sorted(set(rssi_files) - set(coords_files), key=int)
    if missing_rssi:
        print(f"WARNING: {len(missing_rssi)} coordinate file(s) have no matching RSSI file, skipped: {missing_rssi}")
    if missing_coords:
        print(f"WARNING: {len(missing_coords)} RSSI file(s) have no matching coordinate file, skipped: {missing_coords}")

    if wall_segments is not None:
        wall_mask = rasterize_walls(wall_segments, grid_size, floor_extent_m)
    else:
        wall_mask = np.zeros((grid_size, grid_size), dtype=np.float32)
        print("WARNING: no wall_segments passed in -> wall_mask is all zeros.")

    sims: list[Simulation] = []
    for idx in common:
        ap_df = pd.read_csv(coords_files[idx], header=None)
        if ap_df.shape[1] < 2:
            raise ValueError(f"sim {idx}: expected at least 2 columns (x,y) in {coords_files[idx].name}, got shape {ap_df.shape}")
        ap_positions = list(zip(ap_df[0].astype(float), ap_df[1].astype(float)))

        rssi_grid = np.flipud(pd.read_csv(rssi_files[idx], header=None).to_numpy(dtype=float))
        if rssi_grid.shape != (grid_size, grid_size):
            raise ValueError(f"sim {idx}: RSSI grid in {rssi_files[idx].name} has shape {rssi_grid.shape}, expected ({grid_size}, {grid_size})")

        sims.append(Simulation(
            sim_id=f"sim_{idx}",
            ap_positions_m=ap_positions,
            rssi_grid=rssi_grid,
            wall_mask=wall_mask,
        ))

    print(f"Loaded {len(sims)} simulations from {dataset_root} ({coords_dirname}/ + {rssi_dirname}/)")
    return sims


def rasterize_walls(
    wall_segments: list[tuple[float, float, float, float]],
    grid_size: int = GRID_SIZE,
    floor_extent_m: float = FLOOR_EXTENT_M,
    line_thickness_cells: int = 1,
) -> np.ndarray:
    mask = np.zeros((grid_size, grid_size), dtype=np.float32)
    cell_m = floor_extent_m / grid_size

    def to_cell(x_m, y_m):
        cx = int(np.clip(x_m / cell_m, 0, grid_size - 1))
        cy = int(np.clip(y_m / cell_m, 0, grid_size - 1))
        return cx, cy

    for x1, y1, x2, y2 in wall_segments:
        cx1, cy1 = to_cell(x1, y1)
        cx2, cy2 = to_cell(x2, y2)
        n_steps = max(abs(cx2 - cx1), abs(cy2 - cy1), 1) * 2
        for t in np.linspace(0, 1, n_steps + 1):
            cx = int(round(cx1 + t * (cx2 - cx1)))
            cy = int(round(cy1 + t * (cy2 - cy1)))
            for dx in range(-(line_thickness_cells - 1), line_thickness_cells):
                for dy in range(-(line_thickness_cells - 1), line_thickness_cells):
                    xx, yy = cx + dx, cy + dy
                    if 0 <= xx < grid_size and 0 <= yy < grid_size:
                        mask[yy, xx] = 1.0
    return mask


def ap_position_map(
    ap_positions_m: list[tuple[float, float]],
    grid_size: int = GRID_SIZE,
    floor_extent_m: float = FLOOR_EXTENT_M,
    sigma_cells: float = AP_SIGMA_CELLS,
) -> np.ndarray:
    cell_m = floor_extent_m / grid_size
    yy, xx = np.mgrid[0:grid_size, 0:grid_size]
    out = np.zeros((grid_size, grid_size), dtype=np.float32)

    for ap_x_m, ap_y_m in ap_positions_m:
        cx = ap_x_m / cell_m
        cy = ap_y_m / cell_m
        out += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma_cells ** 2))

    return np.clip(out, 0, 1).astype(np.float32)


def distance_to_each_ap(
    ap_positions_m: list[tuple[float, float]],
    grid_size: int = GRID_SIZE,
    floor_extent_m: float = FLOOR_EXTENT_M,
    max_aps: int = 4,
) -> np.ndarray:
    """Create distance maps to each AP (up to max_aps APs)."""
    cell_m = floor_extent_m / grid_size
    yy, xx = np.mgrid[0:grid_size, 0:grid_size]
    yy_m = yy * cell_m
    xx_m = xx * cell_m
    
    channels = []
    for i in range(max_aps):
        if i < len(ap_positions_m):
            ap_x_m, ap_y_m = ap_positions_m[i]
            dist = np.sqrt((xx_m - ap_x_m) ** 2 + (yy_m - ap_y_m) ** 2)
            max_dist = np.sqrt(floor_extent_m ** 2 + floor_extent_m ** 2)
            channels.append(np.clip(dist / max_dist, 0, 1).astype(np.float32))
        else:
            channels.append(np.ones((grid_size, grid_size), dtype=np.float32))
    
    return np.stack(channels, axis=0)


def wall_crossing_map(
    ap_positions_m: list[tuple[float, float]],
    wall_mask: np.ndarray,
    grid_size: int = GRID_SIZE,
    floor_extent_m: float = FLOOR_EXTENT_M,
) -> np.ndarray:
    """Estimate wall crossings using line-of-sight sampling."""
    cell_m = floor_extent_m / grid_size
    yy, xx = np.mgrid[0:grid_size, 0:grid_size]
    yy_m = yy * cell_m
    xx_m = xx * cell_m
    
    wall_crossings = np.zeros((grid_size, grid_size), dtype=np.float32)
    
    for ap_x_m, ap_y_m in ap_positions_m:
        ap_crossings = np.zeros((grid_size, grid_size), dtype=np.float32)
        for r in range(grid_size):
            for c in range(grid_size):
                x1, y1 = ap_x_m, ap_y_m
                x2, y2 = xx_m[r, c], yy_m[r, c]
                n_samples = 20
                crossings = 0
                for t in np.linspace(0, 1, n_samples):
                    x = x1 + t * (x2 - x1)
                    y = y1 + t * (y2 - y1)
                    cx = int(np.clip(x / cell_m, 0, grid_size - 1))
                    cy = int(np.clip(y / cell_m, 0, grid_size - 1))
                    if wall_mask[cy, cx] > 0.5:
                        crossings += 1
                ap_crossings[r, c] = crossings / n_samples
        wall_crossings = np.maximum(wall_crossings, ap_crossings)
    
    return wall_crossings


# --------------------------------------------------------------------------
# 2. PyTorch Dataset
# --------------------------------------------------------------------------

class Floor1HeatmapDataset(Dataset):
    def __init__(
        self,
        simulations: list[Simulation],
        rssi_min: float = -130.0,
        rssi_max: float = -30.0,
    ):
        self.sims = simulations
        self.rssi_min = rssi_min
        self.rssi_max = rssi_max

    def __len__(self):
        return len(self.sims)

    def _normalize_rssi(self, grid: np.ndarray) -> np.ndarray:
        return (grid - self.rssi_min) / (self.rssi_max - self.rssi_min)

    def denormalize_rssi(self, grid: np.ndarray) -> np.ndarray:
        return grid * (self.rssi_max - self.rssi_min) + self.rssi_min

    def __getitem__(self, idx):
        sim = self.sims[idx]
        ap_map = ap_position_map(sim.ap_positions_m)
        dist_maps = distance_to_each_ap(sim.ap_positions_m)
        wall_crossings = wall_crossing_map(sim.ap_positions_m, sim.wall_mask)

        # 7 channels: wall_mask, ap_map, dist_to_ap1, dist_to_ap2, dist_to_ap3, dist_to_ap4, wall_crossings
        x = np.concatenate([
            sim.wall_mask[np.newaxis],
            ap_map[np.newaxis],
            dist_maps,
            wall_crossings[np.newaxis]
        ], axis=0)
        
        y = self._normalize_rssi(sim.rssi_grid)[None, :, :]

        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


# --------------------------------------------------------------------------
# 3. Improved U-Net (Larger capacity for better accuracy)
# --------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ResConvBlock(nn.Module):
    """Residual convolution block with skip connection."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.net(x) + self.skip(x))


class SmallUNet(nn.Module):
    def __init__(self, in_channels=7, out_channels=1, base=32):
        super().__init__()
        self.enc1 = ResConvBlock(in_channels, base)
        self.enc2 = ResConvBlock(base, base * 2)
        self.enc3 = ResConvBlock(base * 2, base * 4)

        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout2d(0.1)

        self.bottleneck = ResConvBlock(base * 4, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ResConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ResConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ResConvBlock(base * 2, base)

        self.head = nn.Conv2d(base, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))
        b = self.dropout(b)

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        out = self.head(d1)
        return out


# --------------------------------------------------------------------------
# 4. Training loop
# --------------------------------------------------------------------------

def format_time(seconds: float) -> str:
    """Helper to convert runtime seconds into HH:MM:SS format."""
    ints = int(seconds)
    h = ints // 3600
    m = (ints % 3600) // 60
    s = ints % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def train_unet(
    train_sims: list[Simulation],
    val_sims: list[Simulation],
    base_sims_count: int,
    all_sims_count: int,
    epochs: int = 150,
    batch_size: int = 8,
    lr: float = 1e-3,
    patience: int = 25,
    device: str | None = None,
    checkpoint_path: str | Path = "unet_floor1.pt",
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("DEVICE HARDWARE PROFILE")
    print("=" * 70)
    print(f"Target Device : {device}")
    if torch.cuda.is_available():
        print(f"GPU Engine    : {torch.cuda.get_device_name(0)}")
        print(f"CUDA Toolset  : {torch.version.cuda}")
    else:
        print("Running Architecture: CPU Execution mode")
    print("=" * 70 + "\n")

    print("=" * 70)
    print("DATASET COMPOSITION SUMMARY")
    print("=" * 70)
    print(f"Original Base Simulations : {base_sims_count}")
    print(f"Total Simulations         : {all_sims_count}")
    print(f"Training samples          : {len(train_sims)}")
    print(f"Validation samples        : {len(val_sims)}")
    print(f"Train Step Iterations     : {math.ceil(len(train_sims) / batch_size)}")
    print(f"Validation Iterations     : {math.ceil(len(val_sims) / batch_size)}")
    print("=" * 70 + "\n")

    train_ds = Floor1HeatmapDataset(train_sims)
    val_ds = Floor1HeatmapDataset(val_sims)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = SmallUNet(in_channels=7, base=32).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("=" * 70)
    print("NETWORK ARCHITECTURE STRUCTURAL HIGHLIGHTS")
    print("=" * 70)
    print(f"Input Channels            : 7")
    print(f"Base Channels             : 32")
    print(f"Total Parameters          : {total_params:,}")
    print(f"Trainable Parameters      : {trainable_params:,}")
    print("=" * 70 + "\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    loss_fn = nn.L1Loss()

    best_val = math.inf
    early_stop_counter = 0
    start_time = time.time()

    print("Beginning Training Pipeline Execution Phase...\n")

    for epoch in range(epochs):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        model.train()
        train_loss = 0.0
        train_mae_accum = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1:02d}/{epochs:02d}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            pred = torch.clamp(model(x), 0.0, 1.0)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * x.size(0)
            
            pred_db = train_ds.denormalize_rssi(pred.detach().cpu().numpy())
            true_db = train_ds.denormalize_rssi(y.cpu().numpy())
            train_mae_accum += np.abs(pred_db - true_db).sum()

            pbar.set_postfix(loss=f"{loss.item():.5f}", lr=f"{current_lr:.6f}")

        train_loss /= len(train_ds)
        train_mae = train_mae_accum / (len(train_ds) * GRID_SIZE * GRID_SIZE)

        model.eval()
        val_loss = 0.0
        val_mae_accum = 0.0
        val_mse_accum = 0.0
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = torch.clamp(model(x), 0.0, 1.0)
                
                val_loss += loss_fn(pred, y).item() * x.size(0)
                val_mse_accum += F.mse_loss(pred, y).item() * x.size(0)
                
                pred_db = train_ds.denormalize_rssi(pred.cpu().numpy())
                true_db = train_ds.denormalize_rssi(y.cpu().numpy())
                val_mae_accum += np.abs(pred_db - true_db).sum()

        val_loss /= len(val_ds)
        val_mse = val_mse_accum / len(val_ds)
        val_rmse = math.sqrt(val_mse)
        val_mae = val_mae_accum / (len(val_ds) * GRID_SIZE * GRID_SIZE)
        
        scheduler.step()

        epoch_elapsed = time.time() - epoch_start
        total_elapsed = time.time() - start_time
        
        avg_epoch_time = total_elapsed / (epoch + 1)
        remaining_epochs = epochs - (epoch + 1)
        eta_seconds = avg_epoch_time * remaining_epochs
        eta_str = format_time(eta_seconds)

        model_updated_flag = " "
        if val_loss < best_val:
            best_val = val_loss
            early_stop_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            model_updated_flag = " ✓ Best model checkpoint updated!"
        else:
            early_stop_counter += 1

        print("=" * 90)
        print(f"Epoch {epoch + 1:02d}/{epochs:02d} | active Learning Rate: {current_lr:.6f}{model_updated_flag}")
        print("-" * 90)
        print(f"  Train Metrics -> Loss (L1): {train_loss:.5f} | Precision MAE: {train_mae:.2f} dBm")
        print(f"  Val Metrics   -> Loss (L1): {val_loss:.5f} | Precision MAE: {val_mae:.2f} dBm | RMSE: {val_rmse:.5f}")
        print(f"  Patience State-> Tracking Counter: {early_stop_counter}/{patience} | Best Target Validation Loss: {best_val:.5f}")
        print(f"  Timing State  -> Step Profile Execution: {epoch_elapsed:.2f}s | Current Frame ETA: {eta_str}")
        print("=" * 90)

        if early_stop_counter >= patience:
            print(f"\n[Early Stopping Triggered] Target objective flattened across past {patience} epochs.")
            break

    print(f"\nPipeline closed down. Target metrics minimum validation tracking score achieved: {best_val:.5f}.")
    print(f"Target distribution path written out to: {checkpoint_path}")
    return model


# --------------------------------------------------------------------------
# 5. Inference helper
# --------------------------------------------------------------------------

def _infer_model_input_channels(model: nn.Module) -> int:
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            return module.in_channels
    raise ValueError("Unable to determine the expected input channels from the model.")


def predict_heatmap(
    model: nn.Module,
    wall_mask: np.ndarray,
    ap_positions_m: list[tuple[float, float]],
    rssi_min: float = -130.0,
    rssi_max: float = -30.0,
    device: str | None = None,
) -> np.ndarray:
    """
    Predict RSSI heatmap from AP positions using a trained U-Net model.
    Supports 7 input channels with physics-based features.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    torch.manual_seed(42)
    np.random.seed(42)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    model.eval()
    model.to(device)

    ap_map = ap_position_map(ap_positions_m)
    dist_maps = distance_to_each_ap(ap_positions_m)
    wall_crossings = wall_crossing_map(ap_positions_m, wall_mask)

    expected_channels = _infer_model_input_channels(model)
    
    # Build 7 channels
    channels = [wall_mask, ap_map]
    channels.extend([dist_maps[i] for i in range(dist_maps.shape[0])])
    channels.append(wall_crossings)
    
    # Match expected channels (should be 7)
    if len(channels) > expected_channels:
        channels = channels[:expected_channels]
    elif len(channels) < expected_channels:
        while len(channels) < expected_channels:
            channels.append(np.zeros_like(wall_mask))

    x = np.stack(channels, axis=0)[None, :, :, :]
    x = torch.from_numpy(x).float().to(device)

    with torch.no_grad():
        pred = model(x).cpu().numpy()[0, 0]
        
    pred = np.clip(pred, 0.0, 1.0)
    return pred * (rssi_max - rssi_min) + rssi_min


# --------------------------------------------------------------------------
# 6. Entry point
# --------------------------------------------------------------------------

my_floor1_walls = [
    (0.5, 0.5, 34.5, 0.5), (0.5, 35.5, 34.5, 35.5), (0.5, 0.5, 0.5, 35.5), (34.5, 0.5, 34.5, 35.5),
    (21.5, 6.5, 28.5, 6.5), (7.5, 7.5, 13.5, 7.5), (7.5, 11.5, 13.5, 11.5), (30.0, 11.5, 34.5, 11.5),
    (24.5, 13.5, 34.5, 13.5), (7.5, 16.0, 13.5, 16.0), (16.0, 17.5, 21.5, 17.5), (30.0, 17.5, 34.5, 17.5),
    (24.5, 18.0, 28.5, 18.0), (0.5, 19.5, 13.5, 19.5), (16.0, 20.5, 21.5, 20.5), (24.5, 22.0, 34.5, 22.0),
    (19.5, 22.5, 21.5, 22.5), (13.5, 23.0, 14.5, 23.0), (4.5, 24.0, 12.5, 24.0), (16.0, 24.5, 19.5, 24.5),
    (19.5, 25.0, 22.5, 25.0), (24.5, 25.0, 28.5, 25.0), (4.5, 26.0, 14.5, 26.0), (16.0, 26.0, 19.5, 26.0),
    (30.0, 26.5, 34.5, 26.5), (16.0, 28.0, 19.5, 28.0), (16.0, 29.0, 19.5, 29.0), (16.0, 30.5, 19.5, 30.5),
    (0.5, 31.0, 3.5, 31.0), (4.5, 31.0, 8.0, 31.0), (13.5, 31.0, 33.0, 31.0), (28.5, 34.0, 33.0, 34.0),
    (4.5, 22.5, 4.5, 26.0), (8.0, 7.5, 8.0, 10.0), (8.0, 11.5, 8.0, 14.5), (8.0, 16.0, 8.0, 18.0), (8.0, 26.0, 8.0, 31.0),
    (12.5, 0.5, 12.5, 6.5), (12.5, 24.0, 12.5, 31.5), (13.5, 7.5, 13.5, 20.5), (14.5, 23.0, 14.5, 31.5),
    (16.0, 17.5, 16.0, 32.0), (17.5, 20.5, 17.5, 22.5), (18.5, 20.5, 18.5, 22.5), (19.5, 20.5, 19.5, 22.5),
    (21.5, 0.5, 21.5, 6.5), (21.5, 8.0, 21.5, 16.0), (21.5, 19.0, 21.5, 23.5), (21.5, 28.0, 21.5, 32.0),
    (22.5, 25.0, 22.5, 27.0), (24.5, 8.0, 24.5, 16.5), (24.5, 18.0, 24.5, 32.0), (26.0, 32.0, 26.0, 36.0),
    (28.5, 18.0, 28.5, 23.5), (28.5, 27.5, 28.5, 31.0), (30.0, 0.5, 30.0, 7.5), (30.0, 8.0, 30.0, 11.5),
    (30.0, 13.0, 30.0, 17.5), (30.0, 18.0, 30.0, 22.5), (30.0, 23.5, 30.0, 31.0), (30.0, 32.0, 30.0, 36.0)
]

if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path as _Path
    from sklearn.model_selection import GroupShuffleSplit

    sys.path.insert(0, str(_Path(__file__).resolve().parent))

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, default="Dataset_floor1")
    parser.add_argument("--coords-dirname", type=str, default="AP_Coordinates")
    parser.add_argument("--rssi-dirname", type=str, default="RSSI_Matrices")
    parser.add_argument("--epochs", type=int, default=150, help="Number of training epochs")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience threshold counter flag")
    args = parser.parse_args()
    
    base_sims = load_all_simulations(
        args.dataset_root,
        coords_dirname=args.coords_dirname,
        rssi_dirname=args.rssi_dirname,
        wall_segments=my_floor1_walls,
    )

    all_sims = base_sims
    for s in all_sims:
        s.base_sim_id = s.sim_id
    
    groups = [s.base_sim_id for s in all_sims]
    splitter = GroupShuffleSplit(n_splits=1, test_size=args.val_fraction, random_state=args.random_state)
    train_idx, val_idx = next(splitter.split(all_sims, groups=groups))
    train_sims = [all_sims[i] for i in train_idx]
    val_sims = [all_sims[i] for i in val_idx]

    train_unet(
        train_sims=train_sims,
        val_sims=val_sims,
        base_sims_count=len(base_sims),
        all_sims_count=len(all_sims),
        epochs=args.epochs,
        patience=args.patience
    )