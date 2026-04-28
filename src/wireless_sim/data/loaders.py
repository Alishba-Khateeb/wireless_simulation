"""Load and validate transmitter and receiver tables."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from wireless_sim.data.schemas import EnvironmentData, REQUIRED_RX_COLUMNS, REQUIRED_TX_COLUMNS

NUMERIC_TX_COLUMNS = ("x", "y", "z", "frequency", "power")
NUMERIC_RX_COLUMNS = ("x", "y", "z", "rssi")
NON_TABULAR_DATA_SUFFIXES = frozenset({".dwg", ".dxf", ".pdf", ".png", ".jpg", ".jpeg"})


def _validate_columns(frame: pd.DataFrame, required: Iterable[str], path: Path) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def _coerce_numeric(frame: pd.DataFrame, columns: Iterable[str], path: Path) -> pd.DataFrame:
    coerced = frame.copy()
    for column in columns:
        coerced[column] = pd.to_numeric(coerced[column], errors="raise")
    return coerced


def _load_csv(path: Path, required: Iterable[str], numeric_columns: Iterable[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    frame = pd.read_csv(path)
    _validate_columns(frame, required, path)
    frame = _coerce_numeric(frame, numeric_columns, path)
    frame["tx_id"] = frame["tx_id"].astype(str)
    return frame


def _discover_layout_path(environment_dir: Path) -> Path | None:
    canonical_layout = environment_dir / "layout.dxf"
    if canonical_layout.exists():
        return canonical_layout

    dxf_candidates = sorted(environment_dir.glob("*.dxf"))
    if len(dxf_candidates) == 1:
        return dxf_candidates[0]
    if len(dxf_candidates) > 1:
        raise ValueError(
            f"Environment {environment_dir} contains multiple DXF files: {dxf_candidates}. "
            "Rename the intended floorplan to layout.dxf to disambiguate it."
        )
    return None


def discover_environment_dirs(data_root: str | Path) -> list[Path]:
    """Return directories that contain both transmitter and receiver CSV files."""

    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Data root does not exist: {root}")

    direct_match = root / "transmitters.csv"
    if direct_match.exists() and (root / "receivers.csv").exists():
        return [root]

    environment_dirs = sorted(
        {
            tx_path.parent
            for tx_path in root.rglob("transmitters.csv")
            if (tx_path.parent / "receivers.csv").exists()
        }
    )
    if not environment_dirs:
        discovered_suffixes = sorted(
            {
                path.suffix.lower()
                for path in root.rglob("*")
                if path.is_file() and path.suffix.lower() in NON_TABULAR_DATA_SUFFIXES
            }
        )
        if discovered_suffixes:
            suffix_list = ", ".join(discovered_suffixes)
            raise FileNotFoundError(
                f"No environment directories found under {root}. Expected transmitters.csv and "
                f"receivers.csv. Found non-tabular assets with suffixes: {suffix_list}. "
                "Those files are useful as floorplan references, but training still requires the "
                "measurement CSV tables."
            )
        raise FileNotFoundError(
            f"No environment directories found under {root}. "
            "Expected transmitters.csv and receivers.csv."
        )
    return environment_dirs


def load_environment(environment_dir: str | Path) -> EnvironmentData:
    """Load one environment directory into validated tables."""

    env_dir = Path(environment_dir)
    transmitters = _load_csv(env_dir / "transmitters.csv", REQUIRED_TX_COLUMNS, NUMERIC_TX_COLUMNS)
    receivers = _load_csv(env_dir / "receivers.csv", REQUIRED_RX_COLUMNS, NUMERIC_RX_COLUMNS)

    unknown_tx_ids = set(receivers["tx_id"]) - set(transmitters["tx_id"])
    if unknown_tx_ids:
        raise ValueError(
            f"Environment {env_dir} contains receiver rows for unknown tx_id values: "
            f"{sorted(unknown_tx_ids)}"
        )

    return EnvironmentData(
        root_dir=env_dir,
        transmitters=transmitters.sort_values("tx_id").reset_index(drop=True),
        receivers=receivers.reset_index(drop=True),
        layout_path=_discover_layout_path(env_dir),
        name=env_dir.name,
    )


def load_environments(data_root: str | Path) -> list[EnvironmentData]:
    """Load every discovered environment under a root directory."""

    return [load_environment(path) for path in discover_environment_dirs(data_root)]
