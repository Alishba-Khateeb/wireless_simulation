"""End-to-end training pipeline for baseline regressors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from wireless_sim.datasets.tabular import TabularDataset
from wireless_sim.evaluation.metrics import regression_metrics
from wireless_sim.models.baseline import create_baseline_regressor


@dataclass(slots=True)
class BaselineTrainingConfig:
    """Runtime configuration for baseline regression training."""

    model_name: str = "random_forest"
    test_size: float = 0.2
    random_state: int = 42
    split_strategy: str = "random"
    n_estimators: int = 300
    max_depth: int | None = None


@dataclass(slots=True)
class BaselineTrainingResult:
    """Artifacts produced by the baseline trainer."""

    model: Any
    metrics: dict[str, float]
    predictions: pd.DataFrame
    feature_importance: pd.DataFrame | None


def _split_dataset(
    dataset: TabularDataset,
    *,
    test_size: float,
    random_state: int,
    split_strategy: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    if split_strategy == "random":
        return train_test_split(
            dataset.features,
            dataset.target,
            dataset.metadata,
            test_size=test_size,
            random_state=random_state,
        )

    if split_strategy in {"by_environment", "by_simulation"}:
        group_column = "environment" if split_strategy == "by_environment" else "simulation_id"
        if group_column not in dataset.metadata:
            raise ValueError(
                f"Split strategy '{split_strategy}' requires metadata column '{group_column}'."
            )
        groups = dataset.metadata[group_column]
        unique_groups = list(groups.drop_duplicates())
        if len(unique_groups) < 2:
            raise ValueError(
                f"Split strategy '{split_strategy}' requires at least 2 groups, "
                f"but found {len(unique_groups)} ({unique_groups}). Use 'random' for a "
                "single group."
            )
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        try:
            train_index, test_index = next(splitter.split(dataset.features, dataset.target, groups))
        except ValueError as exc:
            raise ValueError(
                "Unable to split by environment. Adjust test_size or provide more distinct "
                f"groups. Found {len(unique_groups)} groups: {unique_groups}."
            ) from exc
        return (
            dataset.features.iloc[train_index].reset_index(drop=True),
            dataset.features.iloc[test_index].reset_index(drop=True),
            dataset.target.iloc[train_index].reset_index(drop=True),
            dataset.target.iloc[test_index].reset_index(drop=True),
            dataset.metadata.iloc[train_index].reset_index(drop=True),
            dataset.metadata.iloc[test_index].reset_index(drop=True),
        )

    if split_strategy == "by_simulation_order":
        group_column = "simulation_id"
        if group_column not in dataset.metadata:
            raise ValueError(
                "Split strategy 'by_simulation_order' requires metadata column 'simulation_id'."
            )
        unique_groups = sorted(dataset.metadata[group_column].drop_duplicates())
        if len(unique_groups) < 2:
            raise ValueError("'by_simulation_order' requires at least 2 simulations.")

        test_group_count = max(1, int(round(len(unique_groups) * test_size)))
        if test_group_count >= len(unique_groups):
            raise ValueError(
                "test_size leaves no training simulations. Reduce test_size for ordered split."
            )
        test_groups = set(unique_groups[-test_group_count:])
        test_mask = dataset.metadata[group_column].isin(test_groups).to_numpy()
        train_mask = ~test_mask

        return (
            dataset.features.loc[train_mask].reset_index(drop=True),
            dataset.features.loc[test_mask].reset_index(drop=True),
            dataset.target.loc[train_mask].reset_index(drop=True),
            dataset.target.loc[test_mask].reset_index(drop=True),
            dataset.metadata.loc[train_mask].reset_index(drop=True),
            dataset.metadata.loc[test_mask].reset_index(drop=True),
        )

    raise ValueError(f"Unsupported split strategy: {split_strategy}")


def _feature_importance_frame(model: Any, feature_names: list[str]) -> pd.DataFrame | None:
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return None

    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def train_baseline_model(
    dataset: TabularDataset,
    config: BaselineTrainingConfig | None = None,
) -> BaselineTrainingResult:
    """Train a baseline regressor and evaluate it on a hold-out split."""

    config = config or BaselineTrainingConfig()
    x_train, x_test, y_train, y_test, meta_train, meta_test = _split_dataset(
        dataset,
        test_size=config.test_size,
        random_state=config.random_state,
        split_strategy=config.split_strategy,
    )

    model = create_baseline_regressor(
        config.model_name,
        random_state=config.random_state,
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = dict(regression_metrics(y_test.to_numpy(), predictions))

    prediction_frame = meta_test.copy()
    prediction_frame["actual_rssi"] = y_test.to_numpy()
    prediction_frame["predicted_rssi"] = predictions
    prediction_frame["absolute_error"] = (prediction_frame["actual_rssi"] - predictions).abs()

    return BaselineTrainingResult(
        model=model,
        metrics=metrics,
        predictions=prediction_frame,
        feature_importance=_feature_importance_frame(model, list(x_train.columns)),
    )
