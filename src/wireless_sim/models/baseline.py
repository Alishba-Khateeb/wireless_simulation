"""Factories for tabular surrogate regressors."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestRegressor


def create_baseline_regressor(
    model_name: str,
    *,
    random_state: int = 42,
    n_estimators: int = 300,
    max_depth: int | None = None,
) -> Any:
    """Create a supported baseline regressor."""

    if model_name == "random_forest":
        return RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )

    if model_name == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError(
                "xgboost is not installed. Install the optional dependency or use random_forest."
            ) from exc

        return XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth if max_depth is not None else 8,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=-1,
        )

    if model_name == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:
            raise ImportError(
                "lightgbm is not installed. Install it or choose another baseline."
            ) from exc

        return LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth if max_depth is not None else -1,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )

    if model_name == "catboost":
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:
            raise ImportError(
                "catboost is not installed. Install it or choose another baseline."
            ) from exc

        return CatBoostRegressor(
            iterations=n_estimators,
            depth=max_depth if max_depth is not None else 8,
            learning_rate=0.05,
            loss_function="RMSE",
            random_seed=random_state,
            verbose=False,
            allow_writing_files=False,
        )

    raise ValueError(f"Unsupported baseline model: {model_name}")
