from pathlib import Path
import pandas as pd

FILE = Path(__file__).resolve().parents[1] / "Dataset" / "vehicles.csv"

features = [
    "price",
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
    "size",
    "type",
    "paint_color",
    "state",
]

df = pd.read_csv(FILE, usecols=features, low_memory=False)

print("Original shape:")
print(df.shape)

df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["odometer"] = pd.to_numeric(df["odometer"], errors="coerce")
df = df.drop(columns=["size"])

print("\nColumns after removing useless columns:")
print(df.columns.tolist())

df = df[df["price"] > 0].copy()

print("\nAfter removing invalid prices:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nData types:")
print(df.dtypes)
