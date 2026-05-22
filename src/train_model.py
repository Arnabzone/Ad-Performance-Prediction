from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_preprocessing import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMNS,
    load_and_prepare_data,
    split_features_targets,
)


def build_pipeline(random_state: int = 42) -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def evaluate(y_true: pd.DataFrame, y_pred) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for index, target in enumerate(TARGET_COLUMNS):
        metrics[target] = {
            "mae": float(mean_absolute_error(y_true[target], y_pred[:, index])),
            "rmse": float(np.sqrt(mean_squared_error(y_true[target], y_pred[:, index]))),
            "r2": float(r2_score(y_true[target], y_pred[:, index])),
        }
    return metrics


def train(
    data_path: str | Path = "data.csv",
    model_path: str | Path = "models/ad_performance_model.joblib",
    metrics_path: str | Path = "reports/metrics.json",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    df = load_and_prepare_data(data_path)
    x, y = split_features_targets(df)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )

    pipeline = build_pipeline(random_state=random_state)
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    metrics = evaluate(y_test, predictions)

    model_path = Path(model_path)
    metrics_path = Path(metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": FEATURE_COLUMNS,
            "target_columns": TARGET_COLUMNS,
            "training_rows": int(len(df)),
        },
        model_path,
    )
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the digital ad performance model.")
    parser.add_argument("--data", default="data.csv", help="Path to raw campaign CSV.")
    parser.add_argument("--model", default="models/ad_performance_model.joblib")
    parser.add_argument("--metrics", default="reports/metrics.json")
    args = parser.parse_args()

    metrics = train(args.data, args.model, args.metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
