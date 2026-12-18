"""Download and harmonize external car datasets for augmentation.

Sources (all free, no auth):
- KTHESAT usa-used-car-market-cars-com (1.6M US Cars.com listings, CC BY 4.0)
- Used Car Auction Prices (558k US auction records, CC0)
- Rebrowser CarGurus daily CSV sample (CC BY-NC 4.0)

Harmonized to the local Dataset/vehicles.csv column vocabulary and written to
Dataset/external/external_*.csv with a `source` column.
"""
from pathlib import Path
import urllib.request

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "Dataset"
OUT_DIR = DATASET_DIR / "external"

CARS_COM_PARQUET = "https://huggingface.co/datasets/KTHESAT/usa-used-car-market-cars-com/resolve/main/usa_used_cars_carscom_1_6m.parquet"
AUCTION_CSV = "https://raw.githubusercontent.com/bagusganjarl/used-car-auction-prices/main/car_prices.csv"
CARGURUS_CSV = "https://raw.githubusercontent.com/rebrowser/carguruscom-dataset/main/car-listings/data/2026-11-02.csv"
CARFAX_ZENODO = "https://zenodo.org/api/records/22651147/files/car-listings_data_2026-08-13.csv/content"
CARS_COM_ZENODO = "https://zenodo.org/api/records/22651780/files/car-listings_data_2026-08-13.csv/content"
AUTOTRADER_ZENODO = "https://zenodo.org/api/records/22651140/files/car-listings_data_2026-08-13.csv/content"


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"cached: {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    print(f"saved {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
    return dest


def harmonize_carscom():
    path = download(CARS_COM_PARQUET, OUT_DIR / "carscom_1_6m.parquet")
    df = pd.read_parquet(path)
    out = pd.DataFrame({
        "price": pd.to_numeric(df.get("price_usd"), errors="coerce"),
        "year": pd.to_numeric(df.get("year"), errors="coerce"),
        "manufacturer": df.get("make"),
        "model": df.get("model"),
        "odometer": pd.to_numeric(df.get("mileage_miles"), errors="coerce"),
        "transmission": df.get("transmission"),
        "fuel": df.get("fuel"),
        "drive": df.get("drivetrain"),
        "type_raw": df.get("body_type"),
        "paint_color": df.get("exterior_color"),
        "condition": df.get("cpo").map(lambda v: "cpo" if str(v).lower() in ("true", "1") else pd.NA),
        "state": df.get("seller_zip").astype(str).str[:0].map(lambda _: pd.NA),
        "source": "cars.com (KTHESAT HF)",
    })
    out = out[(out["price"] > 0) & (out["price"] <= 100_000) & out["year"].between(1940, 2026)]
    out.to_csv(OUT_DIR / "external_carscom.csv", index=False)
    print(f"cars.com harmonized: {len(out):,} rows")
    return out


def harmonize_auction():
    path = download(AUCTION_CSV, OUT_DIR / "auction_car_prices.csv")
    df = pd.read_csv(path, low_memory=False, on_bad_lines="skip")
    out = pd.DataFrame({
        "price": pd.to_numeric(df.get("sellingprice"), errors="coerce"),
        "year": pd.to_numeric(df.get("year"), errors="coerce"),
        "manufacturer": df.get("make"),
        "model": df.get("model"),
        "odometer": pd.to_numeric(df.get("odometer"), errors="coerce"),
        "transmission": df.get("transmission"),
        "fuel": pd.NA,
        "drive": pd.NA,
        "type_raw": df.get("body"),
        "paint_color": df.get("color"),
        "condition_raw": df.get("condition"),
        "state": df.get("state"),
        "source": "auction (CC0)",
    })
    out = out[(out["price"] > 0) & (out["price"] <= 100_000) & out["year"].between(1940, 2026)]
    out.to_csv(OUT_DIR / "external_auction.csv", index=False)
    print(f"auction harmonized: {len(out):,} rows")
    return out


def harmonize_cargurus():
    path = download(CARGURUS_CSV, OUT_DIR / "cargurus_sample.csv")
    df = pd.read_csv(path, low_memory=False)
    out = pd.DataFrame({
        "price": pd.to_numeric(df.get("price"), errors="coerce"),
        "year": pd.to_numeric(df.get("year"), errors="coerce"),
        "manufacturer": df.get("make"),
        "model": df.get("model"),
        "odometer": pd.to_numeric(df.get("mileage"), errors="coerce"),
        "transmission": df.get("transmission"),
        "fuel": df.get("fuelType"),
        "drive": df.get("drivetrain"),
        "type_raw": df.get("bodyStyle"),
        "paint_color": df.get("exteriorColor"),
        "state": df.get("sellerState"),
        "source": "cargurus sample (CC BY-NC)",
    })
    out = out[(out["price"] > 0) & (out["price"] <= 100_000) & out["year"].between(1940, 2026)]
    out.to_csv(OUT_DIR / "external_cargurus.csv", index=False)
    print(f"cargurus harmonized: {len(out):,} rows")
    return out


def harmonize_samples():
    """Carfax/Cars.com/AutoTrader Zenodo daily samples (CC BY-NC 4.0)."""
    specs = [
        ("carfax_sample.csv", CARFAX_ZENODO, "currentPrice", "bodyStyle", "make", "model", "mileage", "transmission", "fuelType", "drivetrain", "exteriorColor", "sellerState", "carfax"),
        ("carscom_sample.csv", CARS_COM_ZENODO, "price", "bodyStyle", "make", "model", "mileage", "transmission", "fuelType", "drivetrain", "exteriorColor", "sellerState", "cars.com sample"),
        ("autotrader_sample.csv", AUTOTRADER_ZENODO, "salePrice", "bodyStyle", "makeName", "modelName", "mileage", "transmission", "fuelType", "drivetrain", "exteriorColor", "sellerState", "autotrader sample"),
    ]
    frames = []
    for fname, url, price, body, make, model, mileage, trans, fuel, drive, color, state, src in specs:
        path = download(url, OUT_DIR / fname)
        df = pd.read_csv(path, low_memory=False)
        out = pd.DataFrame({
            "price": pd.to_numeric(df.get(price), errors="coerce"),
            "year": pd.to_numeric(df.get("year"), errors="coerce"),
            "manufacturer": df.get(make),
            "model": df.get(model),
            "odometer": pd.to_numeric(df.get(mileage), errors="coerce"),
            "transmission": df.get(trans),
            "fuel": df.get(fuel),
            "drive": df.get(drive),
            "type_raw": df.get(body),
            "paint_color": df.get(color),
            "state": df.get(state),
            "source": src,
        })
        out = out[(out["price"] > 0) & (out["price"] <= 100_000) & out["year"].between(1940, 2026)]
        frames.append(out)
        print(f"{src}: {len(out):,} rows")
    allf = pd.concat(frames, ignore_index=True)
    allf.to_csv(OUT_DIR / "external_samples.csv", index=False)
    print(f"external samples total: {len(allf):,} rows")
    return allf


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (harmonize_carscom, harmonize_auction, harmonize_cargurus, harmonize_samples):
        try:
            fn()
        except Exception as exc:
            print(f"FAILED {fn.__name__}: {exc}")
