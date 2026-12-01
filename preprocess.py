import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
# Categorical preprocessing
categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
            ),
        ),
    ]
)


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


# Load dataset
df = pd.read_csv(
    FILE,
    usecols=FEATURES + [TARGET],
    low_memory=False,
)


# Convert numeric columns
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["odometer"] = pd.to_numeric(df["odometer"], errors="coerce")


# Remove invalid target values
df = df[df["price"] > 0].copy()


# Split features and target
X = df[FEATURES]
y = df[TARGET]


# Numerical features
NUMERIC_FEATURES = [
    "year",
    "odometer",
]


# Categorical features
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


# Numerical preprocessing
numeric_transformer = SimpleImputer(
    strategy="median"
)


# Categorical preprocessing
categorical_transformer = (
    SimpleImputer(strategy="most_frequent")
)


# Combine preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_transformer,
            NUMERIC_FEATURES,
        ),
        (
            "categorical",
            categorical_transformer,
            CATEGORICAL_FEATURES,
        ),
    ]
)


print("Rows:", len(df))
print("Features:", len(FEATURES))
print("Target:", TARGET)

print("\nNumeric features:")
print(NUMERIC_FEATURES)

print("\nCategorical features:")
print(CATEGORICAL_FEATURES)