from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from data.features import (
    PreparePriceNNFrame,
    VEHICLES_FILE,
    build_or_load_price_priors,
)

MODEL_FILE = Path(__file__).resolve().parent / "model.joblib"

INPUT_FEATURES = [
    "year", "manufacturer", "model", "condition", "cylinders", "fuel",
    "odometer", "title_status", "transmission", "drive", "type",
    "paint_color", "state", "region", "lat", "long", "seller_type",
    "odometer_broken", "odometer_rolled_over",
]
EXTRA_RAW = ["description", "VIN", "image_count"]
TARGET = "price"

HIGH_CARDINALITY_FEATURES = [
    "manufacturer", "model", "make_model", "region", "state",
]
LOW_CARDINALITY_FEATURES = [
    "condition", "cylinders", "fuel", "title_status", "transmission",
    "drive", "type", "paint_color", "seller_type",
    "odometer_broken", "odometer_rolled_over",
]
NUMERIC_FEATURES = [
    "year", "odometer", "lat", "long", "miles_per_year", "car_age",
    "description_len", "has_vin", "image_count",
    "ext_cc_mmy_med", "ext_cc_mm_med", "ext_auc_mmy_med", "ext_auc_mm_med",
    "log_odometer", "log_miles_per_year", "log_description_len",
    "ext_mean_prior", "ext_has_prior",
]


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

    print("\nBuilding/loading external price priors...")
    build_or_load_price_priors()

    encoder_cv = KFold(n_splits=5, shuffle=True, random_state=42)
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "high_card",
                TargetEncoder(target_type="continuous", smooth="auto", cv=encoder_cv),
                HIGH_CARDINALITY_FEATURES,
            ),
            (
                "low_card",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
                    ]
                ),
                LOW_CARDINALITY_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )

    mlp = MLPRegressor(
        hidden_layer_sizes=(512, 256, 128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=512,
        learning_rate="adaptive",
        learning_rate_init=1e-3,
        max_iter=120,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=12,
        random_state=42,
    )

    model = TransformedTargetRegressor(
        regressor=mlp,
        transformer=StandardScaler(),
    )

    model_pipeline = Pipeline(
        steps=[
            ("prepare", PreparePriceNNFrame()),
            ("preprocessor", preprocessor),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )

    print("\nTraining price neural network...")
    model_pipeline.fit(X_train, y_train)
    print("Training completed.")
    print("Iterations used:", model_pipeline.named_steps["model"].regressor_.n_iter_)

    y_pred = model_pipeline.predict(X_test).clip(0, 100_000)
    print("\nPrediction check:")
    print("Min:", y_pred.min(), "Max:", y_pred.max(), "Mean:", f"{y_pred.mean():,.0f}")
    print("Actual - Min:", y_test.min(), "Max:", y_test.max(), "Mean:", f"{y_test.mean():,.0f}")

    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("\nPrice Neural Network Evaluation:")
    print(f"MAE: ${mae:,.2f}")
    print(f"RMSE: ${rmse:,.2f}")
    print(f"R2 Score: {r2:.4f}")

    joblib.dump(model_pipeline, MODEL_FILE)
    print(f"\nPrice neural network saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()
