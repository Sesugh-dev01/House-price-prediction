"""
Make predictions with the trained house-price model.

Loads the pipeline saved by ``src/train.py`` and predicts on a CSV of houses
with the same columns as the training data (the SalePrice column is optional).

Usage
-----
    python src/predict.py data/train.csv
    python src/predict.py data/new_houses.csv --output predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict house sale prices.")
    parser.add_argument("input_csv", help="CSV of houses to score.")
    parser.add_argument(
        "--output", default=None, help="Where to write predictions (optional)."
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found. Run `python src/train.py` first.")

    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(args.input_csv).drop(columns=["Id", "SalePrice"], errors="ignore")

    preds = model.predict(df)
    out = pd.DataFrame({"PredictedSalePrice": preds.round(0)})

    if args.output:
        out.to_csv(args.output, index=False)
        print(f"Wrote {len(out):,} predictions to {args.output}")
    else:
        print(out.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
