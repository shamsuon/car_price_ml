from pathlib import Path
import pandas as pd

FILE = Path(__file__).resolve().parents[1] / "Dataset" / "vehicles.csv"

df = pd.read_csv(FILE, nrows=10_000)

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nPrice statistics:")
print(df["price"].describe())

print("\nLowest prices:")
print(df["price"].nsmallest(10).to_list())

print("\nHighest prices:")
print(df["price"].nlargest(10).to_list())
