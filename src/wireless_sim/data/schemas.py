"""Shared data structures for wireless environments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REQUIRED_TX_COLUMNS = ("tx_id", "x", "y", "z", "frequency", "power")
REQUIRED_RX_COLUMNS = ("x", "y", "z", "rssi", "tx_id")


@dataclass(slots=True)
class EnvironmentData:
    """Container for one indoor environment and its measurements."""

    root_dir: Path
    transmitters: pd.DataFrame
    receivers: pd.DataFrame
    layout_path: Path | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if self.name is None:
            self.name = self.root_dir.name

    @property
    def transmitter_ids(self) -> set[str]:
        return set(self.transmitters["tx_id"].astype(str))

    @property
    def receiver_tx_ids(self) -> set[str]:
        return set(self.receivers["tx_id"].astype(str))

