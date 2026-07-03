"""
unet_floor1.py

Image-to-image RSSI heatmap regression for a FIXED floorplan with a
VARIABLE number/position of APs.

Input tensor (2 x 40 x 40):
    channel 0: wall mask       (1.0 = wall cell, 0.0 = free space) - constant
    channel 1: AP position map (sum of small Gaussian bumps at each AP's
               grid cell) - varies per simulation, works for any AP count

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


GRID_SIZE = 40          # matches your 40x40 heatmap
FLOOR_EXTENT_M = 35.0    # your floor is 35 x 35 m
AP_SIGMA_CELLS = 1.2     # width of the Gaussian bump marking an AP


# --------------------------------------------------------------------------
# 1. Data structures
# --------------------------------------------------------------------------

@dataclass
class Simulation:
    """One training example: a floorplan (shared) + AP placement + ground truth."""
    sim_id: str
    ap_positions_m: list[tuple[float, float]]   # [(x, y), ...] in metres
    rssi_grid: np.ndarray                        # shape (40, 40), dBm, ground truth
    wall_mask: np.ndarray                        # shape (40, 40), 0/1 (can be shared across sims)
    base_sim_id: str = ""                        # id of the original (pre-augmentation) sim;
                                                   # used to keep all symmetric copies of a sim
                                                   # on the same side of the train/val split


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
            base_sim_id=f"sim_{idx}",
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


def fspl_distance_map(
    ap_positions_m: list[tuple[float, float]],
    grid_size: int = GRID_SIZE,
    floor_extent_m: float = FLOOR_EXTENT_M,
) -> np.ndarray:
    """Create a distance map: normalized distance from each cell to nearest AP."""
    cell_m = floor_extent_m / grid_size
    yy, xx = np.mgrid[0:grid_size, 0:grid_size]
    yy_m = yy * cell_m
    xx_m = xx * cell_m
    
    min_dist = np.full((grid_size, grid_size), np.inf, dtype=np.float32)
    for ap_x_m, ap_y_m in ap_positions_m:
        dist = np.sqrt((xx_m - ap_x_m) ** 2 + (yy_m - ap_y_m) ** 2)
        min_dist = np.minimum(min_dist, dist)
    
    max_dist = np.sqrt(floor_extent_m ** 2 + floor_extent_m ** 2)
    normalized = np.clip(min_dist / max_dist, 0, 1).astype(np.float32)
    return normalized


# --------------------------------------------------------------------------
# 1b. Data augmentation
# --------------------------------------------------------------------------
#
# The floor is square (40x40 cells, 35x35 m), so the 8 symmetries of a
# square (identity, 3 rotations, and their mirror images - the "dihedral
# group D4") turn one labelled simulation into 8. This is safe because we
# transform the walls, the AP positions, AND the RSSI ground truth together:
# it's still the exact same physical room and the exact same RF propagation,
# just re-labelled which direction we call "x". Nothing is invented.
#
# k = number of 90-degree CCW rotations (0-3), flip = mirror across x after
# rotating. Point transform below is the exact continuous analogue of
# np.rot90(..., k) [+ np.fliplr] applied to the grid arrays (verified to
# line up with the array transform to within floating point error).

def _dihedral_transform_point(
    x: float, y: float, k: int, flip: bool, floor_extent_m: float, grid_size: int,
) -> tuple[float, float]:
    m = floor_extent_m - (floor_extent_m / grid_size)  # exact mirror constant, matches (N-1)*cell
    if k == 0:
        xr, yr = (x, y) if not flip else (m - x, y)
    elif k == 1:
        xr, yr = (y, m - x) if not flip else (m - y, m - x)
    elif k == 2:
        xr, yr = (m - x, m - y) if not flip else (x, m - y)
    elif k == 3:
        xr, yr = (m - y, x) if not flip else (y, x)
    else:
        raise ValueError("k must be in {0, 1, 2, 3}")
    return xr, yr


def dihedral_transform(
    sim: Simulation,
    k: int,
    flip: bool,
    grid_size: int = GRID_SIZE,
    floor_extent_m: float = FLOOR_EXTENT_M,
) -> Simulation:
    """Apply one of the 8 square symmetries to a simulation (walls + APs + RSSI together)."""
    wall_t = np.rot90(sim.wall_mask, k)
    rssi_t = np.rot90(sim.rssi_grid, k)
    if flip:
        wall_t = np.fliplr(wall_t)
        rssi_t = np.fliplr(rssi_t)
    wall_t = np.ascontiguousarray(wall_t, dtype=np.float32)
    rssi_t = np.ascontiguousarray(rssi_t, dtype=np.float64)

    aps_t = [
        _dihedral_transform_point(x, y, k, flip, floor_extent_m, grid_size)
        for x, y in sim.ap_positions_m
    ]

    tag = f"_rot{k * 90}{'_flip' if flip else ''}"
    return Simulation(
        sim_id=sim.sim_id + tag,
        ap_positions_m=aps_t,
        rssi_grid=rssi_t,
        wall_mask=wall_t,
        base_sim_id=sim.base_sim_id or sim.sim_id,
    )


def augment_dihedral(sims: list[Simulation], grid_size: int = GRID_SIZE, floor_extent_m: float = FLOOR_EXTENT_M) -> list[Simulation]:
    """Expand each simulation into all 8 rotation/mirror symmetries (8x more training data, no risk of unrealistic samples)."""
    out: list[Simulation] = []
    for sim in sims:
        for k in range(4):
            for flip in (False, True):
                out.append(dihedral_transform(sim, k, flip, grid_size, floor_extent_m))
    return out


# --------------------------------------------------------------------------
# 2. PyTorch Dataset
# --------------------------------------------------------------------------

class Floor1HeatmapDataset(Dataset):
    def __init__(
        self,
        simulations: list[Simulation],
        rssi_min: float = -130.0,
        rssi_max: float = -30.0,
        augment: bool = False,
        ap_jitter_std_m: float = 0.15,
        rssi_noise_std_db: float = 1.5,
        grid_size: int = GRID_SIZE,
        floor_extent_m: float = FLOOR_EXTENT_M,
    ):
        """
        augment: if True, applies small random perturbations on every __getitem__ call
            (a fresh random draw each epoch, not baked into the dataset):
              - AP position jitter: real APs are never mounted at the exact millimetre
                a floorplan says, and installers/measurement rigs have placement error.
              - RSSI additive noise: real RSSI readings are noisy (multipath fading,
                receiver calibration, timing), the simulator's ground truth is not.
            Both are small and centered at zero so they nudge the model toward
            robustness to real-world measurement/placement error, without changing
            the physical scenario (unlike the dihedral transforms, which are exact).
            Only use augment=True for the training split - never for validation.
        """
        self.sims = simulations
        self.rssi_min = rssi_min
        self.rssi_max = rssi_max
        self.augment = augment
        self.ap_jitter_std_m = ap_jitter_std_m
        self.rssi_noise_std_db = rssi_noise_std_db
        self.grid_size = grid_size
        self.floor_extent_m = floor_extent_m

    def __len__(self):
        return len(self.sims)

    def _normalize_rssi(self, grid: np.ndarray) -> np.ndarray:
        return (grid - self.rssi_min) / (self.rssi_max - self.rssi_min)

    def denormalize_rssi(self, grid: np.ndarray) -> np.ndarray:
        return grid * (self.rssi_max - self.rssi_min) + self.rssi_min

    def __getitem__(self, idx):
        sim = self.sims[idx]
        ap_positions = sim.ap_positions_m
        rssi_grid = sim.rssi_grid

        if self.augment:
            if self.ap_jitter_std_m > 0:
                jitter = np.random.normal(0.0, self.ap_jitter_std_m, size=(len(ap_positions), 2))
                ap_positions = [
                    (
                        float(np.clip(x + dx, 0.0, self.floor_extent_m)),
                        float(np.clip(y + dy, 0.0, self.floor_extent_m)),
                    )
                    for (x, y), (dx, dy) in zip(ap_positions, jitter)
                ]
            if self.rssi_noise_std_db > 0:
                noise = np.random.normal(0.0, self.rssi_noise_std_db, size=rssi_grid.shape)
                rssi_grid = rssi_grid + noise

        ap_map = ap_position_map(ap_positions, grid_size=self.grid_size, floor_extent_m=self.floor_extent_m)
        fspl_map = fspl_distance_map(ap_positions, grid_size=self.grid_size, floor_extent_m=self.floor_extent_m)

        x = np.stack([sim.wall_mask, ap_map, fspl_map], axis=0)          # (3, 40, 40)
        y = self._normalize_rssi(rssi_grid)[None, :, :]                  # (1, 40, 40)

        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


# --------------------------------------------------------------------------
# 3. Small U-Net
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
    def __init__(self, in_channels=3, out_channels=1, base=16):
        super().__init__()
        self.enc1 = ResConvBlock(in_channels, base)
        self.enc2 = ResConvBlock(base, base * 2)
        self.enc3 = ResConvBlock(base * 2, base * 4)

        self.pool = nn.MaxPool2d(2)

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

        d3 = self.up3(b)                    
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)                   
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)                   
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        out = self.head(d1)
        return torch.sigmoid(out)   


# --------------------------------------------------------------------------
# 3b. Big U-Net (deeper + wider variant of SmallUNet)
# --------------------------------------------------------------------------
#
# Differences vs SmallUNet:
#   - base channels doubled (32 vs 16)               -> wider
#   - 4 encoder/decoder resolution levels vs 3        -> deeper
#   - bottleneck is 2 stacked ResConvBlocks vs 1      -> deeper
#   - upsampling uses explicit-size bilinear interpolation instead of
#     ConvTranspose2d, so it stays correct even though 40x40 doesn't divide
#     evenly by 2 four times (40->20->10->5->2, and back up 2->5->10->20->40).

class UpBlock(nn.Module):
    """Upsamples to an explicit target spatial size, then projects channels.
    Using an explicit target size (rather than a fixed stride-2 transpose
    conv) keeps this correct at any depth, even where the encoder's pooling
    involved a floor() (e.g. 5x5 -> 2x2)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.reduce = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
        x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        return self.reduce(x)


class BigUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base=32):
        super().__init__()
        self.enc1 = ResConvBlock(in_channels, base)        # 40x40
        self.enc2 = ResConvBlock(base, base * 2)            # 20x20
        self.enc3 = ResConvBlock(base * 2, base * 4)        # 10x10
        self.enc4 = ResConvBlock(base * 4, base * 8)        #  5x5

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = nn.Sequential(
            ResConvBlock(base * 8, base * 16),               #  2x2
            ResConvBlock(base * 16, base * 16),
        )

        self.up4 = UpBlock(base * 16, base * 8)
        self.dec4 = ResConvBlock(base * 16, base * 8)
        self.up3 = UpBlock(base * 8, base * 4)
        self.dec3 = ResConvBlock(base * 8, base * 4)
        self.up2 = UpBlock(base * 4, base * 2)
        self.dec2 = ResConvBlock(base * 4, base * 2)
        self.up1 = UpBlock(base * 2, base)
        self.dec1 = ResConvBlock(base * 2, base)

        self.head = nn.Conv2d(base, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)                    # 40
        e2 = self.enc2(self.pool(e1))         # 20
        e3 = self.enc3(self.pool(e2))         # 10
        e4 = self.enc4(self.pool(e3))         #  5

        b = self.bottleneck(self.pool(e4))    #  2

        d4 = self.up4(b, target_size=e4.shape[-2:])
        d4 = self.dec4(torch.cat([d4, e4], dim=1))
        d3 = self.up3(d4, target_size=e3.shape[-2:])
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3, target_size=e2.shape[-2:])
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2, target_size=e1.shape[-2:])
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        out = self.head(d1)
        return torch.sigmoid(out)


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
    epochs: int = 80,
    batch_size: int = 8,
    lr: float = 1e-3,
    patience: int = 15,
    device: str | None = None,
    checkpoint_path: str | Path = "unet_floor1.pt",
    model_class: type[nn.Module] = BigUNet,
    model_kwargs: dict | None = None,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # --- 3. Show GPU Information ---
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

    # --- 2. Print Dataset Statistics ---
    print("=" * 70)
    print("DATASET COMPOSITION SUMMARY")
    print("=" * 70)
    print(f"Total Simulations         : {base_sims_count}")
    print(f"Training Array Splitting  : {len(train_sims)} samples")
    print(f"Validation Target Group   : {len(val_sims)} samples")
    print(f"Train Step Iterations     : {math.ceil(len(train_sims) / batch_size)}")
    print(f"Validation Iterations     : {math.ceil(len(val_sims) / batch_size)}")
    print("=" * 70 + "\n")

    train_ds = Floor1HeatmapDataset(train_sims, augment=True)
    val_ds = Floor1HeatmapDataset(val_sims, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = model_class(in_channels=3, **(model_kwargs or {})).to(device)

    # --- 4. Print Model Information ---
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("=" * 70)
    print("NETWORK ARCHITECTURE STRUCTURAL HIGHLIGHTS")
    print("=" * 70)
    print(f"Architecture               : {model_class.__name__}")
    print(f"Total Structural Nodes     : {total_params:,}")
    print(f"Trainable Active Parameters: {trainable_params:,}")
    print("=" * 70 + "\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=7, factor=0.5)
    loss_fn = nn.SmoothL1Loss()

    best_val = math.inf
    early_stop_counter = 0
    start_time = time.time()

    print("Beginning Training Pipeline Execution Phase...\n")

    for epoch in range(epochs):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        # --- Train Loop ---
        model.train()
        train_loss = 0.0
        train_mae_accum = 0.0

        # --- 11. Use tqdm Progress Bar ---
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1:02d}/{epochs:02d}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * x.size(0)
            
            # --- 7. Add Train MAE ---
            pred_db = train_ds.denormalize_rssi(pred.detach().cpu().numpy())
            true_db = train_ds.denormalize_rssi(y.cpu().numpy())
            train_mae_accum += np.abs(pred_db - true_db).sum()

            pbar.set_postfix(loss=f"{loss.item():.5f}", lr=f"{current_lr:.6f}")

        train_loss /= len(train_ds)
        train_mae = train_mae_accum / (len(train_ds) * GRID_SIZE * GRID_SIZE)

        # --- Evaluation Loop ---
        model.eval()
        val_loss = 0.0
        val_mae_accum = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_loss += loss_fn(pred, y).item() * x.size(0)
                
                pred_db = train_ds.denormalize_rssi(pred.cpu().numpy())
                true_db = train_ds.denormalize_rssi(y.cpu().numpy())
                val_mae_accum += np.abs(pred_db - true_db).sum()

        val_loss /= len(val_ds)
        val_mae = val_mae_accum / (len(val_ds) * GRID_SIZE * GRID_SIZE)
        
        # --- 8. Add Validation RMSE ---
        val_rmse = math.sqrt(val_loss)

        scheduler.step(val_loss)

        # Track runtime metric steps
        epoch_elapsed = time.time() - epoch_start
        total_elapsed = time.time() - start_time
        
        # --- 10. Show ETA ---
        avg_epoch_time = total_elapsed / (epoch + 1)
        remaining_epochs = epochs - (epoch + 1)
        eta_seconds = avg_epoch_time * remaining_epochs
        eta_str = format_time(eta_seconds)

        # --- 9. Best Model State Handling and Output updates ---
        model_updated_flag = " "
        if val_loss < best_val:
            best_val = val_loss
            early_stop_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            model_updated_flag = " ✓ Best model checkpoint updated!"
        else:
            early_stop_counter += 1

        # --- 5, 6, 12. Complete Telemetry Matrix Print Strategy ---
        print("=" * 90)
        print(f"Epoch {epoch + 1:02d}/{epochs:02d} | active Learning Rate: {current_lr:.6f}{model_updated_flag}")
        print("-" * 90)
        print(f"  Train Metrics -> Loss (MSE): {train_loss:.5f} | Precision MAE: {train_mae:.2f} dBm")
        print(f"  Val Metrics   -> Loss (MSE): {val_loss:.5f} | Precision MAE: {val_mae:.2f} dBm | RMSE: {val_rmse:.5f}")
        print(f"  Patience State-> Tracking Counter: {early_stop_counter}/{patience} | Best Target Validation Loss: {best_val:.5f}")
        print(f"  Timing State  -> Step Profile Execution: {epoch_elapsed:.2f}s | Current Frame ETA: {eta_str}")
        print("=" * 90)

        # --- 13. Early stopping ---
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
    Deterministic: same input always produces same output.
    """
    import torch
    
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    # ─ Enforce deterministic behavior ─
    torch.manual_seed(42)
    np.random.seed(42)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    model.eval()
    model.to(device)

    ap_map = ap_position_map(ap_positions_m)
    fspl_map = fspl_distance_map(ap_positions_m)
    expected_channels = _infer_model_input_channels(model)
    channels = [wall_mask, ap_map, fspl_map]
    if expected_channels == 2:
        channels = channels[:2]
    elif expected_channels != 3:
        raise ValueError(
            f"Unsupported model input channel count: {expected_channels}. "
            "Expected 2 or 3 channels for this floor1 U-Net model."
        )

    x = np.stack(channels, axis=0)[None, :, :, :]
    x = torch.from_numpy(x).float().to(device)

    with torch.no_grad():
        pred = model(x).cpu().numpy()[0, 0]  # (40, 40), normalized

    return pred * (rssi_max - rssi_min) + rssi_min  # back to dBm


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
    from sklearn.model_selection import GroupShuffleSplit

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, default="Dataset_floor1")
    parser.add_argument("--coords-dirname", type=str, default="AP_Coordinates")
    parser.add_argument("--rssi-dirname", type=str, default="RSSI_Matrices")
    parser.add_argument("--epochs", type=int, default=None, help="Overrides automated execution cap limits")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience threshold counter flag")
    parser.add_argument("--no-augment", action="store_true", help="Disable the 8x dihedral (rotate/mirror) augmentation")
    parser.add_argument(
        "--model", type=str, default="big", choices=["small", "big"],
        help="'small' = original 3-level/base16 SmallUNet, 'big' = deeper/wider 4-level/base32 BigUNet",
    )
    parser.add_argument("--checkpoint-path", type=str, default=None, help="Overrides the default per-model checkpoint filename")
    args = parser.parse_args()

    model_class = BigUNet if args.model == "big" else SmallUNet
    checkpoint_path = args.checkpoint_path or f"unet_floor1_{args.model}.pt"

    base_sims = load_all_simulations(
        args.dataset_root,
        coords_dirname=args.coords_dirname,
        rssi_dirname=args.rssi_dirname,
        wall_segments=my_floor1_walls,
    )

    if args.no_augment:
        all_sims = base_sims
    else:
        all_sims = augment_dihedral(base_sims)
        print(f"Dihedral augmentation: {len(base_sims)} base simulations -> {len(all_sims)} training examples (8x)")

    # Group split on base_sim_id so all 8 symmetric copies of the same room
    # end up on the same side of the split (otherwise the model could "see"
    # a mirror image of a validation room during training - leakage).
    groups = [s.base_sim_id for s in all_sims]
    splitter = GroupShuffleSplit(n_splits=1, test_size=args.val_fraction, random_state=args.random_state)
    train_idx, val_idx = next(splitter.split(all_sims, groups=groups))
    train_sims = [all_sims[i] for i in train_idx]
    val_sims = [all_sims[i] for i in val_idx]

    # --- 1. Automatically choose epochs if not provided ---
    if args.epochs is None:
        num_base = len(base_sims)
        if num_base < 100:
            chosen_epochs = 80
        elif num_base < 300:
            chosen_epochs = 60
        elif num_base < 1000:
            chosen_epochs = 40
        else:
            chosen_epochs = 25
    else:
        chosen_epochs = args.epochs

    train_unet(
        train_sims=train_sims,
        val_sims=val_sims,
        base_sims_count=len(base_sims),
        epochs=chosen_epochs,
        patience=args.patience,
        model_class=model_class,
        checkpoint_path=checkpoint_path,
    )