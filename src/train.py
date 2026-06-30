"""
House Price Prediction — model training pipeline.

Trains and compares several regression models on the Ames Housing dataset and
saves the best one to disk. Designed to be reproducible: a fixed random seed,
a single scikit-learn Pipeline (preprocessing + model) and cross-validated
model selection.

Usage
-----
    python src/train.py

Outputs
-------
    models/best_model.joblib       fitted preprocessing + model pipeline
    reports/figures/*.png          evaluation plots
    reports/metrics.csv            cross-validation + holdout scores
"""

from __future__ import annotations

import os

# Cap numeric-library threads before importing numpy/sklearn so OpenBLAS/MKL
# don't over-allocate memory on constrained machines.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "SalePrice"

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train.csv"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
REPORTS_DIR = ROOT / "reports"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw dataset and drop the non-predictive Id column."""
    df = pd.read_csv(path)
    return df.drop(columns=["Id"], errors="ignore")


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a preprocessing pipeline that handles numeric and categorical columns.

    Numeric  -> median imputation + standard scaling.
    Category -> most-frequent imputation + one-hot encoding.

    Doing this inside a ColumnTransformer (rather than ad-hoc ``fillna(0)``)
    means the exact same transformation is applied at train and inference time,
    and nothing leaks from the test fold into the fit.
    """
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def get_models() -> dict[str, object]:
    """Return the candidate regressors to compare."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=10.0, random_state=RANDOM_STATE),
        "Lasso": Lasso(alpha=0.001, random_state=RANDOM_STATE, max_iter=10_000),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=1
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def rmse(y_true, y_pred) -> float:
    """Root mean squared error in the original (pound) units."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------- #
    # 1. Load and split
    # ----------------------------------------------------------------- #
    df = load_data()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    print(f"Loaded {len(df):,} rows and {X.shape[1]} features.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(X)

    # ----------------------------------------------------------------- #
    # 2. Compare models with cross-validation
    #
    # SalePrice is right-skewed, so we train on log(SalePrice) via
    # TransformedTargetRegressor. Scores are reported back in pounds.
    # ----------------------------------------------------------------- #
    results = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, estimator in get_models().items():
        model = TransformedTargetRegressor(
            regressor=estimator, func=np.log1p, inverse_func=np.expm1
        )
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", model)])

        cv_rmse = -cross_val_score(
            pipe,
            X_train,
            y_train,
            scoring="neg_root_mean_squared_error",
            cv=3,
            n_jobs=1,
        )

        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        results.append(
            {
                "model": name,
                "cv_rmse_mean": cv_rmse.mean(),
                "cv_rmse_std": cv_rmse.std(),
                "holdout_rmse": rmse(y_test, preds),
                "holdout_mae": mean_absolute_error(y_test, preds),
                "holdout_r2": r2_score(y_test, preds),
            }
        )
        fitted_pipelines[name] = pipe
        print(
            f"{name:<20} CV RMSE = {cv_rmse.mean():>10,.0f} "
            f"(+/- {cv_rmse.std():,.0f})"
        )

    results_df = (
        pd.DataFrame(results).sort_values("cv_rmse_mean").reset_index(drop=True)
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(REPORTS_DIR / "metrics.csv", index=False)

    print("\n=== Model comparison (sorted by CV RMSE) ===")
    print(results_df.to_string(index=False))

    # ----------------------------------------------------------------- #
    # 3. Pick the best model and report holdout performance
    # ----------------------------------------------------------------- #
    best_name = results_df.iloc[0]["model"]
    best_pipe = fitted_pipelines[best_name]
    best_row = results_df.iloc[0]
    print(
        f"\nBest model: {best_name}\n"
        f"  Holdout RMSE : £{best_row['holdout_rmse']:,.0f}\n"
        f"  Holdout MAE  : £{best_row['holdout_mae']:,.0f}\n"
        f"  Holdout R²   : {best_row['holdout_r2']:.3f}"
    )

    joblib.dump(best_pipe, MODEL_DIR / "best_model.joblib")
    print(f"\nSaved best model to {MODEL_DIR / 'best_model.joblib'}")

    _save_plots(best_pipe, best_name, X_test, y_test, results_df)


def _save_plots(best_pipe, best_name, X_test, y_test, results_df) -> None:
    """Save evaluation figures used in the README."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    preds = best_pipe.predict(X_test)

    # Predicted vs actual
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, preds, alpha=0.4, edgecolor="none")
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    ax.plot(lims, lims, "r--", linewidth=1)
    ax.set_xlabel("Actual sale price (£)")
    ax.set_ylabel("Predicted sale price (£)")
    ax.set_title(f"Predicted vs actual — {best_name}")
    ax.ticklabel_format(style="plain")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "predicted_vs_actual.png", dpi=120)
    plt.close(fig)

    # Model comparison bar chart
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(results_df["model"], results_df["cv_rmse_mean"], color="#4C72B0")
    ax.invert_yaxis()
    ax.set_xlabel("Cross-validated RMSE (£, lower is better)")
    ax.set_title("Model comparison")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_comparison.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
