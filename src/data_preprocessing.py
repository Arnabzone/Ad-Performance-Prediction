from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_COLUMNS = ["age", "gender", "interest1", "interest2", "interest3", "spent"]
TARGET_COLUMNS = ["ctr", "conversion_rate", "performance_score"]
NUMERIC_FEATURES = ["interest1", "interest2", "interest3", "spent"]
CATEGORICAL_FEATURES = ["age", "gender"]


def load_and_prepare_data(csv_path: str | Path) -> pd.DataFrame:
    """Load raw campaign data, repair shifted rows, and add ML targets."""
    df = pd.read_csv(csv_path)
    df = _repair_shifted_rows(df)
    df = _coerce_types(df)

    df = df[df["impressions"] > 0].copy()
    df["ctr"] = df["clicks"] / df["impressions"]
    df["conversion_rate"] = df["approved_conversion"] / df["impressions"]
    df["cost_per_click"] = np.where(df["clicks"] > 0, df["spent"] / df["clicks"], 0.0)
    df["cost_per_conversion"] = np.where(
        df["approved_conversion"] > 0, df["spent"] / df["approved_conversion"], 0.0
    )

    ctr_score = _percentile_score(df["ctr"])
    conversion_score = _percentile_score(df["conversion_rate"])
    cost_score = 100 - _percentile_score(df["cost_per_click"])
    df["performance_score"] = (0.45 * ctr_score) + (0.35 * conversion_score) + (0.20 * cost_score)

    numeric_columns = df.select_dtypes(include=[np.number]).columns
    df[numeric_columns] = df[numeric_columns].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=FEATURE_COLUMNS + TARGET_COLUMNS)
    return df


def split_features_targets(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMNS].copy()


def _repair_shifted_rows(df: pd.DataFrame) -> pd.DataFrame:
    fixed = df.copy().astype(object)

    shifted = fixed["gender"].astype(str).str.upper().isin(["M", "F"]).eq(False) & fixed[
        "fb_campaign_id"
    ].astype(str).str.upper().isin(["M", "F"])

    fixed.loc[shifted, "approved_conversion"] = fixed.loc[shifted, "spent"]
    fixed.loc[shifted, "total_conversion"] = fixed.loc[shifted, "clicks"]
    fixed.loc[shifted, "spent"] = fixed.loc[shifted, "impressions"]
    fixed.loc[shifted, "clicks"] = fixed.loc[shifted, "interest3"]
    fixed.loc[shifted, "impressions"] = fixed.loc[shifted, "interest2"]
    fixed.loc[shifted, "interest3"] = fixed.loc[shifted, "interest1"]
    fixed.loc[shifted, "interest2"] = fixed.loc[shifted, "gender"]
    fixed.loc[shifted, "interest1"] = fixed.loc[shifted, "age"]
    fixed.loc[shifted, "gender"] = fixed.loc[shifted, "fb_campaign_id"]
    fixed.loc[shifted, "age"] = fixed.loc[shifted, "campaign_id"]
    fixed.loc[shifted, ["campaign_id", "fb_campaign_id"]] = "unknown"
    return fixed


def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    typed = df.copy()
    typed["age"] = typed["age"].astype(str)
    typed["gender"] = typed["gender"].astype(str).str.upper()

    numeric_columns = [
        "interest1",
        "interest2",
        "interest3",
        "impressions",
        "clicks",
        "spent",
        "total_conversion",
        "approved_conversion",
    ]
    for column in numeric_columns:
        typed[column] = pd.to_numeric(typed[column], errors="coerce")

    typed[["total_conversion", "approved_conversion"]] = typed[
        ["total_conversion", "approved_conversion"]
    ].fillna(0)
    return typed


def _percentile_score(series: pd.Series) -> pd.Series:
    return series.rank(pct=True, method="average") * 100
