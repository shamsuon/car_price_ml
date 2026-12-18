from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from data.features import PreparePriceFrame, VEHICLES_FILE, build_or_load_price_priors


MODEL_FILE = Path(__file__).resolve().parent / "model.joblib"

INPUT_FEATURES = [
    "year", "manufacturer", "model", "condition", "cylinders", "fuel",
    "odometer", "title_status", "transmission", "drive", "type",
    "paint_color", "state", "region", "lat", "long", "seller_type",
    "odometer_broken", "odometer_rolled_over",
]
EXTRA_RAW = ["description", "VIN", "image_count"]
TARGET = "price"

TEXT_FEATURES = [
    "manufacturer", "model", "make_model", "condition", "cylinders", "fuel",
    "title_status", "transmission", "drive", "type", "paint_color",
    "state", "region", "seller_type",
]
NUMERIC_FEATURES = [
    "year", "odometer", "lat", "long", "miles_per_year", "car_age",
    "description_len", "has_vin", "image_count",
    "ext_cc_mmy_med", "ext_cc_mm_med", "ext_auc_mmy_med", "ext_auc_mm_med",
]
CATEGORICAL_FEATURES = TEXT_FEATURES + ["odometer_broken", "odometer_rolled_over"]


def main():
    df = pd.read_csv(
        VEHICLES_FILE,
        usecols=INPUT_FEATURES + EXTRA_RAW + [TARGET],
        low_memory=False,
    )
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df[(df["price"] > 0) & (df["price"] <= 100_000)].copy()
    print(f"Rows after price filter: {len(df):,}")

    X = df[INPUT_FEATURES + [c for c in EXTRA_RAW if c in df.columns]]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
    )

    print(f"Training samples: {len(X_train):,}")
    print(f"Testing samples: {len(X_test):,}")

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            (
                "model_price",
                TargetEncoder(target_type="continuous", smooth="auto", cv=5),
                ["model", "make_model"],
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=np.nan,
                                max_categories=255,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )

    n_num_out = len(NUMERIC_FEATURES) + 2
    n_cat_out = len(CATEGORICAL_FEATURES)
    categorical_mask = [False] * n_num_out + [True] * n_cat_out

    model = HistGradientBoostingRegressor(
        max_iter=4000,
        max_leaf_nodes=511,
        learning_rate=0.03,
        min_samples_leaf=10,
        l2_regularization=0.5,
        early_stopping=True,
        n_iter_no_change=60,
        categorical_features=categorical_mask,
        random_state=42,
    )

    model_pipeline = Pipeline(
        steps=[
            ("prepare", PreparePriceFrame()),
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    print("\nBuilding/loading external price priors...")
    build_or_load_price_priors()

    print("\nTraining model...")
    model_pipeline.fit(X_train, y_train)
    print("Model training completed.")
    print("Boosting rounds:", model_pipeline.named_steps["model"].n_iter_)

    y_pred = model_pipeline.predict(X_test).clip(0, 100_000)
    print("\nPrediction check:")
    print("Min:", y_pred.min(), "Max:", y_pred.max(), "Mean:", f"{y_pred.mean():,.0f}")
    print("Actual - Min:", y_test.min(), "Max:", y_test.max(), "Mean:", f"{y_test.mean():,.0f}")

    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("\nModel Evaluation:")
    print(f"MAE: ${mae:,.2f}")
    print(f"RMSE: ${rmse:,.2f}")
    print(f"R2 Score: {r2:.4f}")

    joblib.dump(model_pipeline, MODEL_FILE)
    print(f"\nModel saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()
