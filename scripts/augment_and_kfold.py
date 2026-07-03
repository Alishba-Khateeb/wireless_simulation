"""
augment_and_kfold.py

Two things:

1. AUGMENTATION: your floor is 35 x 35 m -> SQUARE. That means mirror
   (x-flip, y-flip) and 90-degree rotations are all valid physics-preserving
   transforms as long as you apply the SAME transform to the wall segments,
   AP positions, AND the RSSI grid together. This turns ~100 simulations
   into up to 800 (100 * 4 rotations * 2 mirrors) without any new data
   collection.

2. GROUPED K-FOLD: augmented copies of the same base simulation MUST stay
   together in the same fold. If a mirrored copy of sim_017 ends up in the
   training fold while the original sim_017 is in the test fold, your test
   score is contaminated (near-duplicate leakage) and will look better than
   it really is. GroupKFold with group=base_sim_id fixes this.

Also included: stratified error reporting by distance-to-AP and LOS/NLOS,
so "Fair, MAE=X dB" turns into something you can actually act on.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


FLOOR_EXTENT_M = 35.0   # must be square for rotations to be valid
GRID_SIZE = 40


# --------------------------------------------------------------------------
# 0. Load raw simulations from your two-folder layout and expand each
#    40x40 grid into one row per receiver cell (what RF/XGBoost need).
#
#    Dataset_floor1/
#        AP_locations/   AP_locations_1.csv, AP_locations_2.csv, ...
#            each file: 2 rows of "x,y" (one row per AP), no header
#        RSSI_matrix/    exportData_1.csv, exportData_2.csv, ...
#            each file: 40x40 grid of RSSI values (dBm), no header
#
#    Files are matched by the trailing number in the filename, same as
#    unet_floor1.py's load_all_simulations().
# --------------------------------------------------------------------------

def _index_of(path: Path) -> str:
    m = re.search(r"(\d+)(?=\.csv$)", path.name)
    if not m:
        raise ValueError(f"Could not find a trailing number in filename: {path.name}")
    return m.group(1)


def build_tabular_dataframe(
    dataset_root: str | Path,
    coords_dirname: str = "AP_Coordinates",
    rssi_dirname: str = "RSSI_matrix",
    grid_size: int = GRID_SIZE,
    floor_extent_m: float = FLOOR_EXTENT_M,
) -> pd.DataFrame:
    """
    Returns one row per (simulation, receiver grid cell) with columns:
        sim_id, rx_x, rx_y, ap1_x, ap1_y, ap2_x, ap2_y, rssi
    (extra ap3_x/ap3_y... columns are added automatically if a simulation
    has more than 2 APs).

    This is the raw geometry only — distance/angle/wall-crossing/LOS
    features must still be computed by your existing feature-building code
    on top of this (that logic lives in your wireless_sim package, not
    here). Run augmentation BEFORE recomputing those derived features,
    since augmentation moves rx_x/rx_y/ap*_x/ap*_y and any derived feature
    computed beforehand would now be stale.
    """
    dataset_root = Path(dataset_root)
    coords_dir = dataset_root / coords_dirname
    rssi_dir = dataset_root / rssi_dirname

    if not coords_dir.is_dir():
        raise FileNotFoundError(f"Coordinates folder not found: {coords_dir}")
    if not rssi_dir.is_dir():
        raise FileNotFoundError(f"RSSI folder not found: {rssi_dir}")

    coords_files = {_index_of(p): p for p in coords_dir.glob("*.csv")}
    rssi_files = {_index_of(p): p for p in rssi_dir.glob("*.csv")}
    common = sorted(set(coords_files) & set(rssi_files), key=int)

    if not common:
        raise ValueError(
            f"No matching sim indices found between {coords_dir} and {rssi_dir}. "
            f"Check that filenames share a trailing number, e.g. "
            f"AP_locations_1.csv <-> exportData_1.csv."
        )

    cell_m = floor_extent_m / grid_size
    # cell-center coordinates in metres for a (grid_size, grid_size) grid
    centers = (np.arange(grid_size) + 0.5) * cell_m
    grid_x, grid_y = np.meshgrid(centers, centers)  # both (grid_size, grid_size)

    rows = []
    for idx in common:
        ap_df = pd.read_csv(coords_files[idx], header=None)
        ap_positions = list(zip(ap_df[0].astype(float), ap_df[1].astype(float)))

        rssi_grid = pd.read_csv(rssi_files[idx], header=None).to_numpy(dtype=float)
        if rssi_grid.shape != (grid_size, grid_size):
            raise ValueError(
                f"sim {idx}: RSSI grid shape {rssi_grid.shape} != "
                f"expected ({grid_size}, {grid_size})"
            )

        base = {
            "sim_id": f"sim_{idx}",
            "rx_x": grid_x.ravel(),
            "rx_y": grid_y.ravel(),
            "rssi": rssi_grid.ravel(),
        }
        for ap_i, (ap_x, ap_y) in enumerate(ap_positions, start=1):
            base[f"ap{ap_i}_x"] = ap_x
            base[f"ap{ap_i}_y"] = ap_y

        rows.append(pd.DataFrame(base))

    df = pd.concat(rows, ignore_index=True)
    print(f"Built tabular dataframe: {len(common)} simulations, {len(df)} rows "
          f"({grid_size}x{grid_size} cells each)")
    return df


# --------------------------------------------------------------------------
# 0b. Geometry -> physics features (distance_m, wall_crossings, ...)
#
#     Bridges the gap between raw coordinates (what build_tabular_dataframe
#     gives you) and what physics_residual.py / run_grouped_cv expect.
#     Uses the NEAREST AP per receiver cell, since a single RSSI grid with
#     multiple APs almost always represents the combined/strongest-server
#     signal, not one AP's individual field. If your RSSI grid instead
#     represents a single specific AP's field, pass ap_index explicitly
#     instead of using nearest-AP logic.
# --------------------------------------------------------------------------

def _line_wall_features(
    rx: np.ndarray, ry: np.ndarray,
    ap_x: np.ndarray, ap_y: np.ndarray,
    wall_mask: np.ndarray,
    grid_size: int = GRID_SIZE,
    floor_extent_m: float = FLOOR_EXTENT_M,
    n_samples: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized line-sampling between each (rx, ry) and its (ap_x, ap_y),
    counting wall crossings and estimating wall path length using wall_mask.

    wall_crossings: number of times the sampled line transitions from free
                     space into a wall cell (rising edges) - approximates
                     "how many distinct walls does this path cross".
    wall_path_length: fraction of samples inside a wall cell * total line
                     length in metres - approximates how much of the path
                     is spent inside wall material.

    This is a straight-line proxy, same approximation your original
    pipeline description used (LOS/NLOS proxy, wall crossings). If you have
    a proper raytracer already, prefer that over this — this exists so the
    pipeline runs end-to-end even without one.
    """
    cell_m = floor_extent_m / grid_size
    t = np.linspace(0.0, 1.0, n_samples)[None, :]                 # (1, S)
    xs = rx[:, None] + t * (ap_x[:, None] - rx[:, None])           # (N, S)
    ys = ry[:, None] + t * (ap_y[:, None] - ry[:, None])           # (N, S)

    cxs = np.clip((xs / cell_m).astype(int), 0, grid_size - 1)
    cys = np.clip((ys / cell_m).astype(int), 0, grid_size - 1)

    wall_vals = wall_mask[cys, cxs]                                 # (N, S), 0/1

    line_length_m = np.hypot(ap_x - rx, ap_y - ry)
    wall_path_length = wall_vals.mean(axis=1) * line_length_m

    diffs = np.diff(wall_vals.astype(int), axis=1)
    wall_crossings = (diffs == 1).sum(axis=1).astype(float)

    return wall_crossings, wall_path_length


def compute_geometry_features(
    df: pd.DataFrame,
    wall_mask: np.ndarray | None = None,
    grid_size: int = GRID_SIZE,
    floor_extent_m: float = FLOOR_EXTENT_M,
    min_distance_m: float = 0.25,
) -> pd.DataFrame:
    """
    Adds, using the NEAREST AP per row:
        distance_m, wall_crossings, wall_path_length, angle_sin, angle_cos,
        nearest_ap_index

    Run this AFTER augment_tabular_df() (features depend on rx/ap
    coordinates, which augmentation moves), and BEFORE calibrate_path_loss_params
    / run_grouped_cv / model training.

    wall_mask: (grid_size, grid_size) binary array from your digitized
    floorplan (see rasterize_walls() in unet_floor1.py). If None, wall
    features are all zero — the pipeline still runs, but loses the wall
    signal entirely.
    """
    ap_x_cols = sorted(c for c in df.columns if re.match(r"ap\d+_x$", c))
    ap_y_cols = sorted(c for c in df.columns if re.match(r"ap\d+_y$", c))
    if not ap_x_cols:
        raise ValueError("No ap*_x / ap*_y columns found in dataframe.")

    if wall_mask is None:
        wall_mask = np.zeros((grid_size, grid_size), dtype=np.float32)
        print("WARNING: no wall_mask passed to compute_geometry_features() -> "
              "wall_crossings / wall_path_length will be all zero.")

    rx = df["rx_x"].to_numpy(dtype=float)
    ry = df["rx_y"].to_numpy(dtype=float)

    ap_x_arr = np.stack([df[c].to_numpy(dtype=float) for c in ap_x_cols], axis=1)  # (N, n_ap)
    ap_y_arr = np.stack([df[c].to_numpy(dtype=float) for c in ap_y_cols], axis=1)

    all_dist = np.hypot(ap_x_arr - rx[:, None], ap_y_arr - ry[:, None])  # (N, n_ap)
    nearest_idx = all_dist.argmin(axis=1)
    row_idx = np.arange(len(df))

    distance_m = np.clip(all_dist[row_idx, nearest_idx], min_distance_m, None)
    nearest_ap_x = ap_x_arr[row_idx, nearest_idx]
    nearest_ap_y = ap_y_arr[row_idx, nearest_idx]

    wall_crossings, wall_path_length = _line_wall_features(
        rx, ry, nearest_ap_x, nearest_ap_y, wall_mask, grid_size, floor_extent_m
    )

    angle = np.arctan2(nearest_ap_y - ry, nearest_ap_x - rx)

    out = df.copy()
    out["distance_m"] = distance_m
    out["wall_crossings"] = wall_crossings
    out["wall_path_length"] = wall_path_length
    out["angle_sin"] = np.sin(angle)
    out["angle_cos"] = np.cos(angle)
    out["nearest_ap_index"] = nearest_idx
    return out


# --------------------------------------------------------------------------
# 1. Geometric transforms
# --------------------------------------------------------------------------

def _mirror_x(x: float, extent: float) -> float:
    return extent - x


def _mirror_y(y: float, extent: float) -> float:
    return extent - y


def _rotate90(x: float, y: float, extent: float) -> tuple[float, float]:
    """Rotate a point 90 deg counter-clockwise about the floor center, then
    shift back into [0, extent]. Only valid for a square floor."""
    # rotate about origin: (x, y) -> (-y, x), then translate to stay in bounds
    return y, extent - x


def transform_point(x: float, y: float, mode: str, extent: float = FLOOR_EXTENT_M):
    if mode == "identity":
        return x, y
    if mode == "mirror_x":
        return _mirror_x(x, extent), y
    if mode == "mirror_y":
        return x, _mirror_y(y, extent)
    if mode == "mirror_xy":
        return _mirror_x(x, extent), _mirror_y(y, extent)
    if mode == "rot90":
        return _rotate90(x, y, extent)
    if mode == "rot180":
        x1, y1 = _rotate90(x, y, extent)
        return _rotate90(x1, y1, extent)
    if mode == "rot270":
        x1, y1 = _rotate90(x, y, extent)
        x2, y2 = _rotate90(x1, y1, extent)
        return _rotate90(x2, y2, extent)
    if mode == "mirror_x_rot90":
        x1, y1 = _mirror_x(x, extent), y
        return _rotate90(x1, y1, extent)
    raise ValueError(f"Unknown transform mode: {mode}")


# All 8 symmetries of a square (dihedral group D4)
ALL_MODES = [
    "identity", "mirror_x", "mirror_y", "mirror_xy",
    "rot90", "rot180", "rot270", "mirror_x_rot90",
]


def transform_grid(grid: np.ndarray, mode: str) -> np.ndarray:
    """Apply the matching transform to a (40, 40) array (wall mask or RSSI grid)."""
    if mode == "identity":
        return grid.copy()
    if mode == "mirror_x":
        return np.fliplr(grid)
    if mode == "mirror_y":
        return np.flipud(grid)
    if mode == "mirror_xy":
        return np.flipud(np.fliplr(grid))
    if mode == "rot90":
        return np.rot90(grid, k=1)
    if mode == "rot180":
        return np.rot90(grid, k=2)
    if mode == "rot270":
        return np.rot90(grid, k=3)
    if mode == "mirror_x_rot90":
        return np.rot90(np.fliplr(grid), k=1)
    raise ValueError(f"Unknown transform mode: {mode}")


# --------------------------------------------------------------------------
# 2. Apply to a full simulation (works with the `Simulation` dataclass from
#    unet_floor1.py, or with plain tabular rows — see augment_tabular_df below)
# --------------------------------------------------------------------------

def augment_simulation(sim, modes: list[str] | None = None):
    """
    sim: an object with .sim_id, .ap_positions_m, .rssi_grid, .wall_mask
         (matches the `Simulation` dataclass in unet_floor1.py)
    Returns a list of augmented copies, each tagged with a new sim_id like
    "sim_017__mirror_x" and a `base_sim_id` field for GroupKFold grouping.
    """
    modes = modes or ALL_MODES
    out = []
    for mode in modes:
        new_ap_positions = [
            transform_point(x, y, mode) for (x, y) in sim.ap_positions_m
        ]
        new_rssi_grid = transform_grid(sim.rssi_grid, mode)
        new_wall_mask = transform_grid(sim.wall_mask, mode)

        aug = replace(
            sim,
            sim_id=f"{sim.sim_id}__{mode}",
            ap_positions_m=new_ap_positions,
            rssi_grid=new_rssi_grid,
            wall_mask=new_wall_mask,
        )
        # tag base id for grouping (dataclasses.replace won't add new fields,
        # so we attach it as a plain attribute)
        aug.base_sim_id = sim.sim_id
        out.append(aug)
    return out


def augment_all(simulations: list, modes: list[str] | None = None) -> list:
    augmented = []
    for sim in simulations:
        if not hasattr(sim, "base_sim_id"):
            sim.base_sim_id = sim.sim_id  # tag originals too, for consistent grouping
        augmented.extend(augment_simulation(sim, modes))
    return augmented


# --------------------------------------------------------------------------
# 2b. Tabular version — if you're staying with RF/XGBoost per-cell rows
#     instead of the U-Net, augment the dataframe directly.
# --------------------------------------------------------------------------

def augment_tabular_df(
    df: pd.DataFrame,
    sim_id_col: str = "sim_id",
    x_col: str = "rx_x",
    y_col: str = "rx_y",
    ap_x_cols: list[str] | None = None,
    ap_y_cols: list[str] | None = None,
    extent: float = FLOOR_EXTENT_M,
    modes: list[str] | None = None,
) -> pd.DataFrame:
    """
    Augments a per-row tabular feature dataframe (one row per receiver grid
    cell) by transforming rx and AP coordinates. Distance/angle/wall
    features must be RECOMPUTED after this (their raw x/y inputs changed) —
    this function only produces the transformed coordinates; re-run your
    existing feature-building step afterward.

    Adds a `base_sim_id` column so GroupKFold can group augmented copies
    with their originals.
    """
    if ap_x_cols is None:
        ap_x_cols = sorted(c for c in df.columns if re.match(r"ap\d+_x$", c))
    if ap_y_cols is None:
        ap_y_cols = sorted(c for c in df.columns if re.match(r"ap\d+_y$", c))
    if not ap_x_cols:
        raise ValueError(
            "No AP coordinate columns found/specified. Pass ap_x_cols/ap_y_cols "
            "explicitly, or ensure your dataframe has columns named ap1_x, ap1_y, "
            "ap2_x, ap2_y, ... (this is what build_tabular_dataframe() produces)."
        )

    modes = modes or ALL_MODES
    frames = []
    for mode in modes:
        d = df.copy()
        d[x_col], d[y_col] = zip(*[
            transform_point(x, y, mode, extent) for x, y in zip(df[x_col], df[y_col])
        ])
        for ax_col, ay_col in zip(ap_x_cols, ap_y_cols):
            d[ax_col], d[ay_col] = zip(*[
                transform_point(x, y, mode, extent) for x, y in zip(df[ax_col], df[ay_col])
            ])
        d["base_sim_id"] = df[sim_id_col]
        d[sim_id_col] = df[sim_id_col].astype(str) + f"__{mode}"
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# 3. Leakage-safe GroupKFold
# --------------------------------------------------------------------------

def grouped_kfold_indices(df: pd.DataFrame, group_col: str = "base_sim_id", n_splits: int = 5):
    """
    Yields (train_idx, val_idx) pairs where every augmented copy of a given
    base simulation stays entirely in train or entirely in val — never split
    across both.
    """
    gkf = GroupKFold(n_splits=n_splits)
    groups = df[group_col].to_numpy()
    for train_idx, val_idx in gkf.split(df, groups=groups):
        yield train_idx, val_idx


def run_grouped_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model_factory,
    group_col: str = "base_sim_id",
    n_splits: int = 5,
):
    """
    model_factory: a zero-arg callable returning a fresh, unfit model
                   (e.g. lambda: RandomForestRegressor(n_estimators=300))

    Returns a list of per-fold metric dicts plus an aggregated summary.
    Reports MAE/RMSE overall AND stratified by distance-to-AP and LOS/NLOS
    if those columns exist in df.
    """
    results = []
    for fold_i, (train_idx, val_idx) in enumerate(grouped_kfold_indices(df, group_col, n_splits)):
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]

        model = model_factory()
        model.fit(train_df[feature_cols], train_df[target_col])
        pred = model.predict(val_df[feature_cols])

        err = pred - val_df[target_col].to_numpy()
        mae = np.abs(err).mean()
        rmse = np.sqrt((err ** 2).mean())

        fold_result = {"fold": fold_i, "mae": mae, "rmse": rmse, "n_val_rows": len(val_df)}

        # Stratify by distance bins, if present
        if "distance_m" in val_df.columns:
            bins = pd.cut(val_df["distance_m"], bins=[0, 5, 10, 20, 35, np.inf])
            strat = pd.DataFrame({"abs_err": np.abs(err), "bin": bins}).groupby("bin", observed=True)["abs_err"].mean()
            fold_result["mae_by_distance_bin"] = strat.to_dict()

        # Stratify by LOS/NLOS, if present
        if "los" in val_df.columns:
            strat_los = pd.DataFrame({"abs_err": np.abs(err), "los": val_df["los"]}).groupby("los")["abs_err"].mean()
            fold_result["mae_by_los"] = strat_los.to_dict()

        results.append(fold_result)
        print(f"fold {fold_i}: MAE={mae:.3f} dB  RMSE={rmse:.3f} dB  (n={len(val_df)})")

    overall_mae = np.mean([r["mae"] for r in results])
    overall_rmse = np.mean([r["rmse"] for r in results])
    print(f"\nMean across {n_splits} folds: MAE={overall_mae:.3f} dB  RMSE={overall_rmse:.3f} dB")

    return results


# --------------------------------------------------------------------------
# 4. Example usage
# --------------------------------------------------------------------------

if __name__ == "__main__":
    """
    End-to-end example against your actual Dataset_floor1/AP_locations +
    Dataset_floor1/RSSI_matrix layout.
    """
    import argparse
    from sklearn.ensemble import RandomForestRegressor

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, default="Dataset_floor1")
    parser.add_argument("--coords-dirname", type=str, default="AP_Coordinates")
    parser.add_argument("--rssi-dirname", type=str, default="RSSI_Matrices")
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args()

    # 1. Load raw geometry + RSSI from your two folders
    df = build_tabular_dataframe(
        args.dataset_root,
        coords_dirname=args.coords_dirname,
        rssi_dirname=args.rssi_dirname,
    )

    # 2. Augment via the 8 square-floor symmetries BEFORE feature engineering
    augmented_df = augment_tabular_df(df)

    # 3. Turn raw coordinates into physics features (distance_m,
    #    wall_crossings, wall_path_length, angle_sin/cos), using the
    #    nearest AP per cell.
    #    TODO: pass your digitized floorplan wall segments here via
    #    unet_floor1.rasterize_walls(wall_segments) -> wall_mask, instead
    #    of leaving wall_mask=None (which zeroes out the wall features).
    augmented_df = compute_geometry_features(augmented_df, wall_mask=None)

    # 4. Leakage-safe cross-validation, grouped by base_sim_id
    run_grouped_cv(
        augmented_df,
        feature_cols=["distance_m", "wall_crossings", "wall_path_length",
                       "angle_sin", "angle_cos"],
        target_col="rssi",
        model_factory=lambda: RandomForestRegressor(n_estimators=300, random_state=42),
        n_splits=args.n_splits,
    )