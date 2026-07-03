"""
physics_residual.py

Turns raw RSSI regression into RESIDUAL regression against a physics
baseline (log-distance path loss + wall attenuation). This grounds the
model in propagation physics so it can't produce nonsensical predictions
far from any AP, and gives the ML model an easier job: learn the *correction*
to a sane baseline, not the absolute value from scratch.

Usage pattern:
    1. Fit (or hand-set) the path-loss exponent `n` and wall attenuation
       `wall_db` on your training data with `calibrate_path_loss_params`.
    2. Add `rssi_baseline` and `rssi_residual` columns to your feature
       dataframe with `add_residual_columns`.
    3. Train your RF/XGBoost model to predict `rssi_residual` instead of
       `rssi`.
    4. At inference time, reconstruct the real prediction with
       `reconstruct_prediction`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


# --------------------------------------------------------------------------
# Core physics model
# --------------------------------------------------------------------------

def log_distance_path_loss_db(
    distance_m: np.ndarray,
    freq_mhz: float,
    path_loss_exponent: float,
    ref_distance_m: float = 1.0,
) -> np.ndarray:
    """
    Standard log-distance path loss model, referenced to free-space loss
    at `ref_distance_m`.

    PL(d) = PL(d0) + 10 * n * log10(d / d0)

    Free-space path loss at d0 (Friis, in dB):
        PL(d0) = 20*log10(d0) + 20*log10(f_MHz) + 32.44   (d0 in km... we
        use the metre/MHz form below instead, which is the common
        engineering shorthand)
    """
    distance_m = np.clip(np.asarray(distance_m, dtype=float), ref_distance_m, None)

    # Free-space path loss in dB, d in metres, f in MHz
    # PL_fs(d)[dB] = 20*log10(d) + 20*log10(f_MHz) - 27.55
    pl_fs_d0 = 20 * np.log10(ref_distance_m) + 20 * np.log10(freq_mhz) - 27.55

    pl = pl_fs_d0 + 10 * path_loss_exponent * np.log10(distance_m / ref_distance_m)
    return pl


def physics_baseline_rssi(
    distance_m: np.ndarray,
    wall_crossings: np.ndarray,
    freq_mhz: float,
    tx_power_dbm: float,
    path_loss_exponent: float = 2.2,
    wall_attenuation_db: float = 5.0,
) -> np.ndarray:
    """
    Baseline predicted RSSI = TxPower - PathLoss - (walls * per-wall attenuation)
    """
    distance_m = np.asarray(distance_m, dtype=float)
    wall_crossings = np.asarray(wall_crossings, dtype=float)

    pl = log_distance_path_loss_db(distance_m, freq_mhz, path_loss_exponent)
    baseline = tx_power_dbm - pl - wall_attenuation_db * wall_crossings
    return baseline


# --------------------------------------------------------------------------
# Calibration: fit n (path-loss exponent) and wall_attenuation_db to YOUR data
# instead of guessing them. This alone often removes a big chunk of bias.
# --------------------------------------------------------------------------

def calibrate_path_loss_params(
    df: pd.DataFrame,
    distance_col: str = "distance_m",
    wall_col: str = "wall_crossings",
    rssi_col: str = "rssi",
    freq_mhz: float = 3500.0,
    tx_power_dbm: float = 0.0,
    initial_guess: tuple[float, float] = (2.2, 5.0),
) -> dict:
    """
    Fits path_loss_exponent (n) and wall_attenuation_db by least squares
    against the *training* rows only. Returns a dict you pass into
    add_residual_columns / reconstruct_prediction.

    IMPORTANT: fit this on the TRAIN split only, never on val/test, or you
    leak information into your "physics" baseline.
    """
    d = df[distance_col].to_numpy(dtype=float)
    w = df[wall_col].to_numpy(dtype=float)
    y = df[rssi_col].to_numpy(dtype=float)

    def model(_, n, wall_db):
        return physics_baseline_rssi(d, w, freq_mhz, tx_power_dbm, n, wall_db)

    popt, _ = curve_fit(model, xdata=np.zeros_like(y), ydata=y, p0=initial_guess)
    n_fit, wall_db_fit = popt

    residual = y - model(None, n_fit, wall_db_fit)
    print(f"Calibrated path_loss_exponent = {n_fit:.3f}")
    print(f"Calibrated wall_attenuation_db = {wall_db_fit:.3f}")
    print(f"Residual std after baseline    = {residual.std():.3f} dB  "
          f"(compare to raw RSSI std = {y.std():.3f} dB)")

    return {
        "path_loss_exponent": float(n_fit),
        "wall_attenuation_db": float(wall_db_fit),
        "freq_mhz": freq_mhz,
        "tx_power_dbm": tx_power_dbm,
    }


# --------------------------------------------------------------------------
# Apply to a feature dataframe
# --------------------------------------------------------------------------

def add_residual_columns(
    df: pd.DataFrame,
    params: dict,
    distance_col: str = "distance_m",
    wall_col: str = "wall_crossings",
    rssi_col: str = "rssi",
) -> pd.DataFrame:
    """
    Adds:
      - rssi_baseline : physics-model prediction (no ML)
      - rssi_residual : true RSSI - baseline  <-- train your model on THIS
    """
    df = df.copy()
    df["rssi_baseline"] = physics_baseline_rssi(
        df[distance_col].to_numpy(dtype=float),
        df[wall_col].to_numpy(dtype=float),
        params["freq_mhz"],
        params["tx_power_dbm"],
        params["path_loss_exponent"],
        params["wall_attenuation_db"],
    )
    df["rssi_residual"] = df[rssi_col] - df["rssi_baseline"]
    return df


def reconstruct_prediction(
    predicted_residual: np.ndarray,
    distance_m: np.ndarray,
    wall_crossings: np.ndarray,
    params: dict,
) -> np.ndarray:
    """
    Turns a model's residual prediction back into an absolute RSSI value.
    Use this at inference time in your heatmap-generation endpoint.
    """
    baseline = physics_baseline_rssi(
        distance_m,
        wall_crossings,
        params["freq_mhz"],
        params["tx_power_dbm"],
        params["path_loss_exponent"],
        params["wall_attenuation_db"],
    )
    return baseline + np.asarray(predicted_residual, dtype=float)


# --------------------------------------------------------------------------
# Drop-in example of how to wire this into your existing training script
# --------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Runs against your real Dataset_floor1/AP_Coordinates + RSSI_matrix
    layout (via augment_and_kfold.py's loaders), not a pre-built CSV —
    distance_m / wall_crossings don't exist in your raw data, they're
    computed here.
    """
    import argparse
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from augment_and_kfold import build_tabular_dataframe, compute_geometry_features

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, default="Dataset_floor1")
    parser.add_argument("--coords-dirname", type=str, default="AP_Coordinates")
    parser.add_argument("--rssi-dirname", type=str, default="RSSI_Matrices")
    parser.add_argument("--freq-mhz", type=float, default=3500.0)
    parser.add_argument("--tx-power-dbm", type=float, default=0.0)
    args = parser.parse_args()

    df = build_tabular_dataframe(
        args.dataset_root,
        coords_dirname=args.coords_dirname,
        rssi_dirname=args.rssi_dirname,
    )
    # TODO: pass wall_mask=... (from unet_floor1.rasterize_walls) once you
    # have digitized wall segments — right now wall features are all zero.
    df = compute_geometry_features(df, wall_mask=None)

    # Calibrate physics baseline on this data (in a real run, fit only on
    # your train split — see the calibrate_path_loss_params docstring).
    params = calibrate_path_loss_params(
        df, freq_mhz=args.freq_mhz, tx_power_dbm=args.tx_power_dbm
    )
    df = add_residual_columns(df, params)

    print(df[["distance_m", "wall_crossings", "rssi",
              "rssi_baseline", "rssi_residual"]].head())
    print("\nNow train your RandomForest/XGBoost model with y = rssi_residual "
          "instead of y = rssi, and use reconstruct_prediction() at inference time.")