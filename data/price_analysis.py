from pathlib import Path
import pandas as pd

FILE = Path(__file__).resolve().parents[1] / "Dataset" / "vehicles.csv"

prices = pd.read_csv(
    FILE,
    usecols=["price"],
    dtype=str,
)["price"]

print("\nData type:")
print(prices.dtype)

print("\nSample unique values:")
print(prices.dropna().drop_duplicates().head(30).to_list())

print("\nNon-numeric price values:")

numeric_prices = pd.to_numeric(prices, errors="coerce")
invalid = prices[numeric_prices.isna()]

print("Count:", len(invalid))
print(invalid.drop_duplicates().head(30).to_list())
