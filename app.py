"""FastAPI application for training and testing wireless propagation models."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.ndimage
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

# Setup Project Paths
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Directories
STATIC_DIR = PROJECT_ROOT / "static"
TEMPLATES_DIR = PROJECT_ROOT / "templates"

# --- Request Models ---

class Floor1UnetTrainRequest(BaseModel):
    dataset_root: str = "Dataset_floor1"
    coords_dirname: str = Field(default="AP_Coordinates", min_length=1)
    rssi_dirname: str = Field(default="RSSI_Matrices", min_length=1)
    epochs: int = Field(default=150, gt=0)
    batch_size: int = Field(default=16, gt=0)          # Updated default for stability
    learning_rate: float = Field(default=3e-4, gt=0.0) # Updated default for small dataset
    patience: int = Field(default=20, gt=0)            # Added early stopping patience
    val_fraction: float = Field(default=0.2, gt=0.0, lt=1.0)
    random_state: int = 42
    device: Literal["auto", "cpu", "cuda"] = "auto"
    checkpoint_out: str | None = None

class Floor1UnetPredictRequest(BaseModel):
    checkpoint_path: str = Field(default="artifacts/unet_floor1.pt", min_length=1)
    dataset_root: str = Field(default="Dataset_floor1", min_length=1)
    coords_dirname: str = Field(default="AP_Coordinates", min_length=1)
    rssi_dirname: str = Field(default="RSSI_Matrices", min_length=1)
    ap1_x: float
    ap1_y: float
    ap2_x: float
    ap2_y: float
    device: Literal["auto", "cpu", "cuda"] = "auto"

# --- App Setup ---
app = FastAPI(title="Wireless Simulation Studio")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# --- THE COORDINATE TRUTH ---
# Floor: 35m x 35m. Visualization Target: 400x400 pixels.
_EXTENT = 35.0
_RES = 400

def _to_relative(path: Path) -> str:
    try: return str(path.relative_to(PROJECT_ROOT))
    except ValueError: return str(path)

def _resolve_project_path(raw_path: str, *, must_exist: bool = False) -> Path:
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute(): candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve(strict=False)
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Path does not exist: {raw_path}")
    return resolved

def _ensure_scripts_path() -> None:
    scripts_dir = PROJECT_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

def _world_to_pixel(x_m: float, y_m: float) -> tuple[int, int]:
    """
    Standardizes coordinate mapping:
    - X maps to Columns (0 to 399)
    - Y maps to Rows, but Flipped (World 0 is Bottom, Image 0 is Top)
    This aligns perfectly with np.flipud() used in the data loader.
    """
    col = (x_m / _EXTENT) * (_RES - 1)
    row = (_RES - 1) - (y_m / _EXTENT) * (_RES - 1)
    return int(np.clip(row, 0, _RES-1)), int(np.clip(col, 0, _RES-1))

# --- Core Services ---

def _load_floor1_unet_model(model_path: Path, device: str) -> tuple[object, str]:
    import torch
    _ensure_scripts_path()
    import unet_floor1

    resolved_device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load state dict
    try:
        state_dict = torch.load(model_path, map_location=resolved_device)
    except Exception as e:
        raise ValueError(f"Failed to load checkpoint at {model_path}: {e}")

    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]

    # Detect channels and base from weight shape
    try:
        first_key = next(k for k in state_dict.keys() if "enc1.net.0.weight" in k)
        weight = state_dict[first_key]
        detected_base = weight.shape[0]
        detected_channels = weight.shape[1]
    except Exception:
        # Updated defaults to match the new optimized smaller U-Net architecture
        detected_base, detected_channels = 8, 3 

    model = unet_floor1.SmallUNet(in_channels=detected_channels, base=detected_base)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model.to(resolved_device)
    return model, resolved_device

def _floor1_unet_predict_service(payload: Floor1UnetPredictRequest) -> dict[str, Any]:
    _ensure_scripts_path()
    import torch
    import unet_floor1

    # 1. Load Single Model from specified checkpoint (Removed ensemble logic)
    model_path = _resolve_project_path(payload.checkpoint_path, must_exist=True)
    model, dev = _load_floor1_unet_model(model_path, payload.device)

    # 2. Prepare AI Input (40x40)
    # AI needs the walls to predict correctly (physics/shadowing)
    wall_mask_40 = unet_floor1.rasterize_walls(unet_floor1.my_floor1_walls)
    aps_m = [(payload.ap1_x, payload.ap1_y), (payload.ap2_x, payload.ap2_y)]

    # Inference
    avg_40 = unet_floor1.predict_heatmap(model, wall_mask_40, aps_m, device=dev)

    # 3. PRO VISUALIZATION PIPELINE (Smoothing)
    # Stage A: Pre-zoom blur (sigma 0.8 blends the 40x40 squares)
    pre_blur = scipy.ndimage.gaussian_filter(avg_40, sigma=0.8)
    # Stage B: Zoom to 400x400 (Cubic order=3 for liquid transitions)
    smooth_400 = scipy.ndimage.zoom(pre_blur, zoom=10, order=3)
    # Stage C: Polish blur (sigma 1.2 removes zoom artifacts)
    final_rssi = scipy.ndimage.gaussian_filter(smooth_400, sigma=1.2)
    # Stage D: Clamping (Standard RF jet color range)
    final_rssi = np.clip(final_rssi, -110.0, -40.0)

    # 4. THIN-LINE RASTERIZATION (High-Res Walls)
    # Drawing directly at 400x400 ensures sharp 1-2px black lines
    high_res_walls = np.zeros((_RES, _RES), dtype=np.float32)
    for x1, y1, x2, y2 in unet_floor1.my_floor1_walls:
        r1, c1 = _world_to_pixel(x1, y1)
        r2, c2 = _world_to_pixel(x2, y2)
        # Line points based on pixel distance
        pts = max(abs(r2-r1), abs(c2-c1)) * 2
        for t in np.linspace(0, 1, int(pts) + 1):
            rr, cc = int(r1 + t*(r2-r1)), int(c1 + t*(c2-c1))
            high_res_walls[rr, cc] = 1.0
            if rr+1 < _RES: high_res_walls[rr+1, cc] = 1.0 # 2px wide

    # 5. FIXED AP MARKER COORDINATES (Aligned to 400x400)
    ap1_r, ap1_c = _world_to_pixel(payload.ap1_x, payload.ap1_y)
    ap2_r, ap2_c = _world_to_pixel(payload.ap2_x, payload.ap2_y)

    # Backup CSV for debugging
    np.savetxt("predicted_heatmap_smooth.csv", final_rssi, delimiter=",", fmt="%.5f")

    return {
        "task": "predict-floor1-unet-smooth",
        "grid_rows": _RES,
        "grid_cols": _RES,
        "heatmap_dbm": final_rssi.tolist(),
        "wall_mask": high_res_walls.tolist(),
        "rssi_min_dbm": float(final_rssi.min()),
        "rssi_max_dbm": float(final_rssi.max()),
        "ap_markers": [
            {
                "x_m": payload.ap1_x, "y_m": payload.ap1_y, 
                "row": ap1_r, "col": ap1_c, "label": "AP1"
            },
            {
                "x_m": payload.ap2_x, "y_m": payload.ap2_y, 
                "row": ap2_r, "col": ap2_c, "label": "AP2"
            },
        ],
    }

def _floor1_unet_train_service(payload: Floor1UnetTrainRequest) -> dict[str, Any]:
    from sklearn.model_selection import GroupShuffleSplit
    _ensure_scripts_path()
    import unet_floor1

    dataset_root = _resolve_project_path(payload.dataset_root, must_exist=True)
    checkpoint_out = _resolve_project_path(payload.checkpoint_out or "artifacts/unet_floor1.pt")

    # Load and Prepare Data
    base_sims = unet_floor1.load_all_simulations(
        dataset_root, payload.coords_dirname, payload.rssi_dirname, 
        wall_segments=unet_floor1.my_floor1_walls
    )
    
    # No Augmentation (Using raw 100 samples as per optimized pipeline)
    all_sims = base_sims
    for s in all_sims:
        s.base_sim_id = s.sim_id

    # Split (Group-based to prevent leakage)
    groups = [s.base_sim_id for s in all_sims]
    splitter = GroupShuffleSplit(n_splits=1, test_size=payload.val_fraction, random_state=payload.random_state)
    train_idx, val_idx = next(splitter.split(all_sims, groups=groups))
    
    # Training Loop (L1 Loss + AdamW + Reduced Capacity)
    unet_floor1.train_unet(
        train_sims=[all_sims[i] for i in train_idx],
        val_sims=[all_sims[i] for i in val_idx],
        base_sims_count=len(base_sims),
        all_sims_count=len(all_sims),
        epochs=payload.epochs,
        batch_size=payload.batch_size,
        lr=payload.learning_rate,
        patience=payload.patience,
        device=None if payload.device == "auto" else payload.device,
        checkpoint_path=checkpoint_out
    )

    return {"status": "success", "checkpoint": _to_relative(checkpoint_out)}

# --- API Endpoints ---

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    # FIX: Pass `request` as the first argument, and remove it from the context dict
    return templates.TemplateResponse(
        request, 
        "index.html", 
        {"title": "Simulation Studio"}
    )

@app.get("/heatmap", response_class=HTMLResponse)
def heatmap_page(request: Request):
    # FIX: Pass `request` as the first argument, and remove it from the context dict
    return templates.TemplateResponse(
        request, 
        "heatmap.html", 
        {"title": "Heatmap Predictor"}
    )
@app.post("/api/train/floor1/unet")
def api_train_unet(payload: Floor1UnetTrainRequest):
    try: return _floor1_unet_train_service(payload)
    except Exception as e: raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/predict/floor1/unet")
def api_predict_unet(payload: Floor1UnetPredictRequest):
    try: return _floor1_unet_predict_service(payload)
    except Exception as e: raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)