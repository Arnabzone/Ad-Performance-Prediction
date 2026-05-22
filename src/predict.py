from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd


def predict_ad(
    age: str,
    gender: str,
    interest1: float,
    interest2: float,
    interest3: float,
    spent: float,
    model_path: str | Path = "models/ad_performance_model.joblib",
) -> dict[str, float]:
    artifact = joblib.load(model_path)
    row = pd.DataFrame(
        [
            {
                "age": age,
                "gender": gender.upper(),
                "interest1": interest1,
                "interest2": interest2,
                "interest3": interest3,
                "spent": spent,
            }
        ]
    )
    prediction = artifact["pipeline"].predict(row)[0]
    result = dict(zip(artifact["target_columns"], prediction))
    result["ctr_percent"] = result["ctr"] * 100
    result["conversion_rate_percent"] = result["conversion_rate"] * 100
    result["performance_label"] = _label_score(result["performance_score"])
    return result


def _label_score(score: float) -> str:
    if score >= 70:
        return "High"
    if score >= 40:
        return "Medium"
    return "Low"


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict ad performance for one planned ad.")
    parser.add_argument("--age", required=True, help="Audience age bucket, e.g. 30-34.")
    parser.add_argument("--gender", required=True, choices=["M", "F", "m", "f"])
    parser.add_argument("--interest1", required=True, type=float)
    parser.add_argument("--interest2", required=True, type=float)
    parser.add_argument("--interest3", required=True, type=float)
    parser.add_argument("--spent", required=True, type=float, help="Planned or expected ad spend.")
    parser.add_argument("--model", default="models/ad_performance_model.joblib")
    args = parser.parse_args()

    result = predict_ad(
        age=args.age,
        gender=args.gender,
        interest1=args.interest1,
        interest2=args.interest2,
        interest3=args.interest3,
        spent=args.spent,
        model_path=args.model,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
