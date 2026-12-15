import pandas as pd
import numpy as np

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


FILE = "vehicles.csv"


FEATURES = [
    "year",
    "manufacturer",
    "model",
    "condition",
    "cylinders",
    "fuel",
    "odometer",
    "title_status",
    "transmission",
    "drive",
    "type",
    "paint_color",
    "state",
]

TARGET = "price"


# Load data
df = pd.read_csv(
    FILE,
    usecols=FEATURES + [TARGET],
    low_memory=False,
)

# Convert numeric columns
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["odometer"] = pd.to_numeric(df["odometer"], errors="coerce")

# Remove invalid prices
# Remove invalid and unrealistic prices
df = df[
    (df["price"] > 0) &
    (df["price"] <= 100_000)
].copy()

# Separate features and target
X = df[FEATURES]
y = df[TARGET]


CATEGORICAL_FEATURES = [
    "manufacturer",
    "model",
    "condition",
    "cylinders",
    "fuel",
    "title_status",
    "transmission",
    "drive",
    "type",
    "paint_color",
    "state",
]

NUMERIC_FEATURES = ["year", "odometer"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            SimpleImputer(strategy="median"),
            NUMERIC_FEATURES,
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


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

print("Total samples:", len(X))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


model = HistGradientBoostingRegressor(
    max_iter=2500,
    max_leaf_nodes=255,
    learning_rate=0.05,
    l2_regularization=1.0,
    categorical_features=[False, False] + [True] * len(CATEGORICAL_FEATURES),
    early_stopping=False,
    random_state=42,
)

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ]
)

print("\nTraining model...")
model_pipeline.fit(X_train, y_train)
print("Model training completed.")


# Make predictions
y_pred = model_pipeline.predict(X_test).clip(0)
print("\nPrediction check:")
print("Minimum prediction:", y_pred.min())
print("Maximum prediction:", y_pred.max())
print("Mean prediction:", y_pred.mean())

print("\nActual prices:")
print("Minimum price:", y_test.min())
print("Maximum price:", y_test.max())
print("Mean price:", y_test.mean())

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print(f"MAE: ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"R² Score: {r2:.4f}")

# Save trained model
joblib.dump(model_pipeline, "car_price_model.joblib")

print("\nModel saved successfully!")