"""Common evaluation metrics."""

from __future__ import annotations

from typing import Mapping

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Mapping[str, float]:
    """Return a compact metric dictionary for regression tasks."""

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }

