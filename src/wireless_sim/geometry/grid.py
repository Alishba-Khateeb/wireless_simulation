"""Grid definitions shared by spatial dataset builders."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class GridDefinition:
    """Defines a regular 2D grid in world coordinates."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    cell_size: float

    @property
    def width(self) -> int:
        return int(round((self.x_max - self.x_min) / self.cell_size)) + 1

    @property
    def height(self) -> int:
        return int(round((self.y_max - self.y_min) / self.cell_size)) + 1

