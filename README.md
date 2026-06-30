# House Price Prediction 🏠

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
[![View notebook](https://img.shields.io/badge/notebook-nbviewer-F37726?logo=jupyter&logoColor=white)](https://nbviewer.org/github/Sesugh-dev01/house-price-prediction/blob/main/notebooks/house-price-prediction.ipynb)

Predicting residential house sale prices from property characteristics — size,
quality, year built, number of bathrooms, and more — using regression models in
scikit-learn.

This is the **regression** companion to my
[Titanic Survival Analysis](https://github.com/Sesugh-dev01/titanic-survival-analysis)
classification project. It walks through a complete, reproducible machine-learning
workflow: data cleaning, exploratory analysis, feature preprocessing, model
comparison, and evaluation.

> **Author:** Sesugh Barnabas Kwaghmande — Junior Data Scientist
> **Portfolio:** [sesugh-dev01.github.io](https://sesugh-dev01.github.io) ·
> **GitHub:** [Sesugh-dev01](https://github.com/Sesugh-dev01)

---

## Problem

Given 79 features describing a residential property, estimate its sale price.
Accurate price estimates support buyers, sellers, and lenders in making
data-driven decisions and spotting over- or under-priced listings.

This is framed as a **supervised regression** problem and evaluated with RMSE,
MAE, and R².

## Dataset

The [Ames Housing dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
(`data/train.csv`) — 1,460 homes sold in Ames, Iowa, with 79 explanatory
features (lot size, living area, overall quality, year built, garage, basement,
neighbourhood, etc.) and the target `SalePrice`.

## Approach

1. **Clean & prepare** — drop the non-predictive `Id`, separate numeric and
   categorical columns.
2. **Preprocess in a pipeline** — median imputation + scaling for numeric
   features; most-frequent imputation + one-hot encoding for categoricals, all
   wrapped in a scikit-learn `ColumnTransformer` so the *same* transformation is
   applied at train and inference time with **no data leakage**.
3. **Handle target skew** — `SalePrice` is right-skewed, so models are trained on
   `log(SalePrice)` via `TransformedTargetRegressor` and scored back in pounds.
4. **Compare models with 5-fold cross-validation** — Linear Regression, Ridge,
   Lasso, Random Forest, and Gradient Boosting.
5. **Evaluate** the best model on a held-out 20% test set and inspect predictions.

## Results

Models ranked by **3-fold cross-validated RMSE** (lower is better):

| Model              | CV RMSE (£)      | Holdout RMSE (£) | Holdout MAE (£) | Holdout R² |
|--------------------|-----------------:|-----------------:|----------------:|-----------:|
| **Gradient Boosting** | **27,337 ± 3,103** | 30,020 | 16,927 | 0.883 |
| Random Forest      | 30,267 ± 3,385   | 29,964 | 17,713 | 0.883 |
| Ridge              | 48,565 ± 28,014  | 25,059 | 16,416 | 0.918 |
| Lasso              | 52,733 ± 34,276  | 25,156 | 16,332 | 0.917 |
| Linear Regression  | 80,217 ± 67,924  | 22,740 | 14,899 | 0.933 |

**Gradient Boosting** is the most reliable model. Although the linear models post
lower error on this *single* holdout split, their cross-validation RMSE swings
wildly between folds (Linear Regression: ±£68k) — they are unstable and
over-sensitive to rare one-hot categories. The tree ensembles have far tighter CV
spreads (±£3k), so they generalise more dependably. This is exactly why model
selection here is driven by **cross-validation rather than a single train/test
split**.

On unseen data, the chosen model predicts sale prices within roughly **£17k on
average (MAE)** and explains **~88% of price variance (R²)**.

| Model comparison | Predicted vs actual |
|---|---|
| ![Model comparison](reports/figures/model_comparison.png) | ![Predicted vs actual](reports/figures/predicted_vs_actual.png) |

## Project structure

```
housingpricePrediction/
├── data/
│   └── train.csv                # Ames Housing dataset
├── notebooks/
│   └── house-price-prediction.ipynb   # end-to-end analysis (EDA → model)
├── src/
│   ├── train.py                 # reproducible training pipeline
│   └── predict.py               # score new houses with the saved model
├── reports/
│   ├── figures/                 # generated plots
│   └── metrics.csv              # model comparison scores
├── models/                      # saved model (created by train.py)
├── requirements.txt
└── README.md
```

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train and compare models (writes model + figures + metrics)
python src/train.py

# 3. Predict on new houses
python src/predict.py data/train.csv --output predictions.csv
```

Or open the notebook for the full narrative walkthrough:

```bash
jupyter notebook notebooks/house-price-prediction.ipynb
```

## What I practised

- Building leakage-free preprocessing with `ColumnTransformer` and `Pipeline`
- Target transformation for skewed regression targets
- Cross-validation for **robust** model selection (not just one split)
- Comparing linear models against tree-based ensembles
- Regression evaluation: RMSE, MAE, R² and residual inspection
- Packaging a project into a reproducible, documented repository

## Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter

## Data

The dataset is the **Ames Housing** data from the Kaggle competition
[House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
(file: `data/train.csv`). It is US data, so prices are in USD; figures in this
project are labelled `£` for a UK audience but the underlying values are the
original dollar amounts.

## License

Released under the [MIT License](LICENSE) — free to use, modify, and share with
attribution.
