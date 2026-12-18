from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from data.features import (
    PrepareTypeFrame,
    VEHICLES_FILE,
    load_external_type_data,
    normalize_text,
)

MODEL_FILE = Path(__file__).resolve().parent / "model.joblib"

FEATURES = [
    "manufacturer",
    "model",
    "year",
    "cylinders",
    "fuel",
    "transmission",
    "drive",
    "condition",
    "odometer",
]
EXTRA_FEATURES = [
    "paint_color",
    "title_status",
    "state",
    "lat",
    "long",
    "seller_type",
]
CATEGORICAL_FEATURES = [
    "manufacturer",
    "model",
    "cylinders",
    "fuel",
    "transmission",
    "drive",
    "condition",
    "paint_color",
    "title_status",
    "state",
    "seller_type",
]
NUMERIC_FEATURES = ["year", "odometer", "miles_per_year", "lat", "long"]
TARGET = "type"
HIGH_CARDINALITY_FEATURES = ["model"]
EXTERNAL_WEIGHT = 0.2


def load_primary_data():
    df = pd.read_csv(
        VEHICLES_FILE,
        usecols=FEATURES + EXTRA_FEATURES + [TARGET],
        low_memory=False,
    )
    for column in CATEGORICAL_FEATURES + [TARGET]:
        df[column] = df[column].map(normalize_text)
    for column in ("year", "odometer", "lat", "long"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.dropna(subset=[TARGET])


def resolve_duplicate_inputs(df):
    extras = EXTRA_FEATURES
    first_extras = df.groupby(FEATURES, dropna=False, observed=True)[extras].first().reset_index()
    label_counts = (
        df.groupby(FEATURES + [TARGET], dropna=False, observed=True)
        .size()
        .rename("count")
        .reset_index()
    )
    input_group_sizes = label_counts.groupby(
        FEATURES,
        dropna=False,
        observed=True,
    ).size()
    conflicting_groups = int((input_group_sizes > 1).sum())

    label_counts["max_count"] = label_counts.groupby(
        FEATURES,
        dropna=False,
        observed=True,
    )["count"].transform("max")
    winners = label_counts[label_counts["count"] == label_counts["max_count"]].copy()
    winners["winner_count"] = winners.groupby(
        FEATURES,
        dropna=False,
        observed=True,
    )[TARGET].transform("size")
    tied_groups = int(
        (
            winners.groupby(FEATURES, dropna=False, observed=True)
            .size()
            > 1
        ).sum()
    )
    clean = winners.loc[
        winners["winner_count"] == 1,
        FEATURES + [TARGET],
    ].reset_index(drop=True)
    clean = clean.merge(first_extras, on=FEATURES, how="left")

    print(f"Labeled rows before cleanup: {len(df):,}")
    print(f"Repeated input/label combinations removed: {len(df) - len(label_counts):,}")
    print(f"Inputs with conflicting labels resolved by majority: {conflicting_groups:,}")
    print(f"Tied inputs removed: {tied_groups:,}")
    print(f"Unique cleaned inputs: {len(clean):,}")
    return clean


def main():
    df = load_primary_data()
    print(f"Original labeled rows: {len(df):,}")
    df = resolve_duplicate_inputs(df)

    X = df[FEATURES + EXTRA_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    ext_df = load_external_type_data()
    if not ext_df.empty:
        print(f"External training augmentation rows: {len(ext_df):,} (weight={EXTERNAL_WEIGHT})")
        X_train_fit = pd.concat([X_train, ext_df[FEATURES + EXTRA_FEATURES]], ignore_index=True)
        y_train_fit = pd.concat([y_train, ext_df[TARGET]], ignore_index=True)
        sample_weight = np.concatenate([
            np.ones(len(X_train), dtype=np.float64),
            np.full(len(ext_df), EXTERNAL_WEIGHT, dtype=np.float64),
        ])
    else:
        X_train_fit = X_train
        y_train_fit = y_train
        sample_weight = None

    encoder_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            (
                "model_type",
                TargetEncoder(
                    target_type="multiclass",
                    smooth="auto",
                    cv=encoder_cv,
                ),
                HIGH_CARDINALITY_FEATURES,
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

    categorical_mask = (
        [False] * (len(NUMERIC_FEATURES) + y_train.nunique())
        + [True] * len(CATEGORICAL_FEATURES)
    )
    model = HistGradientBoostingClassifier(
        max_iter=600,
        learning_rate=0.05,
        max_leaf_nodes=255,
        l2_regularization=0.5,
        min_samples_leaf=8,
        early_stopping=True,
        n_iter_no_change=30,
        categorical_features=categorical_mask,
        random_state=42,
    )

    model_pipeline = Pipeline(
        steps=[
            ("prepare", PrepareTypeFrame()),
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    print("\nTraining classifier...")
    model_pipeline.fit(X_train_fit, y_train_fit, model__sample_weight=sample_weight)
    print("Training completed.")
    print("Boosting rounds:", model_pipeline.named_steps["model"].n_iter_)

    y_pred = model_pipeline.predict(X_test)
    classes = model_pipeline.named_steps["model"].classes_

    print("\nClassification metrics on unique cleaned inputs:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(y_test, y_pred):.4f}")
    print(f"Macro F1: {f1_score(y_test, y_pred, average='macro'):.4f}")
    print(f"Weighted F1: {f1_score(y_test, y_pred, average='weighted'):.4f}")
    print("\nPer-class results:")
    print(classification_report(y_test, y_pred, labels=classes, zero_division=0))

    matrix = confusion_matrix(y_test, y_pred, labels=classes)
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(matrix, index=classes, columns=classes).to_string())

    joblib.dump(model_pipeline, MODEL_FILE)
    print(f"\nClassifier saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()
