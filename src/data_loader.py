"""Data loading and preprocessing utilities for GA-ANFIS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


@dataclass(frozen=True)
class DatasetSplit:
    """Container for scaled train/test arrays and metadata."""

    x_train: object
    x_test: object
    y_train: object
    y_test: object
    feature_names: list[str]
    scaler: MinMaxScaler


def load_heart_failure_data(
    csv_path: str | Path,
    target_column: str = "DEATH_EVENT",
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetSplit:
    """Loads, scales, and stratifies the heart failure dataset.

    Args:
        csv_path: Path to the CSV dataset.
        target_column: Name of the binary target column.
        test_size: Fraction of samples assigned to the test split.
        random_state: Deterministic seed for reproducible splitting.

    Returns:
        A DatasetSplit containing NumPy arrays, feature names, and scaler.

    Raises:
        FileNotFoundError: If the CSV file is missing.
        ValueError: If the target column is absent.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    x, y = load_feature_frame(csv_path, target_column)

    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = MinMaxScaler()
    x_train = scaler.fit_transform(x_train_raw)
    x_test = scaler.transform(x_test_raw)

    return DatasetSplit(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train.to_numpy(),
        y_test=y_test.to_numpy(),
        feature_names=x.columns.tolist(),
        scaler=scaler,
    )


def load_feature_frame(csv_path: str | Path, target_column: str = "DEATH_EVENT") -> tuple[pd.DataFrame, pd.Series]:
    """Loads raw data and adds safe derived features before fold scaling.

    Args:
        csv_path: Path to the CSV dataset.
        target_column: Name of the binary target column.

    Returns:
        Feature dataframe and target series.

    Raises:
        FileNotFoundError: If the CSV file is missing.
        ValueError: If the target column is absent.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    data = pd.read_csv(csv_path)
    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' not found in {csv_path}")

    x = add_derived_features(data.drop(columns=[target_column]))
    y = data[target_column].astype(int)
    return x, y


def add_derived_features(features: pd.DataFrame) -> pd.DataFrame:
    """Adds medically plausible derived features without using target data.

    Args:
        features: Raw input feature dataframe.

    Returns:
        Feature dataframe with derived columns.
    """
    engineered = features.copy()
    if {"age", "ejection_fraction"}.issubset(engineered.columns):
        denominator = engineered["ejection_fraction"].replace(0, 1e-6)
        engineered["age_over_ejection_fraction"] = engineered["age"] / denominator
    if {"serum_creatinine", "age"}.issubset(engineered.columns):
        engineered["creatinine_age_product"] = engineered["serum_creatinine"] * engineered["age"]
    return engineered


def scale_train_validation(
    x_train_raw: pd.DataFrame,
    x_validation_raw: pd.DataFrame,
) -> tuple[object, object, MinMaxScaler]:
    """Fits MinMaxScaler on train fold and transforms validation fold.

    Args:
        x_train_raw: Unscaled training fold features.
        x_validation_raw: Unscaled validation fold features.

    Returns:
        Scaled train features, scaled validation features, and fitted scaler.
    """
    scaler = MinMaxScaler()
    x_train = scaler.fit_transform(x_train_raw)
    x_validation = scaler.transform(x_validation_raw)
    return x_train, x_validation, scaler
