"""Shared feature-preparation classes and external-data helpers for all car models."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "Dataset"
VEHICLES_FILE = DATASET_DIR / "vehicles.csv"
EXTERNAL_DIR = DATASET_DIR / "external"
PRICE_PRIORS_FILE = EXTERNAL_DIR / "price_priors.joblib"

PRICE_TEXT_FEATURES = [
    "manufacturer", "model", "condition", "cylinders", "fuel",
    "title_status", "transmission", "drive", "type", "paint_color",
    "state", "region", "seller_type",
]
TYPE_CATEGORICAL_FEATURES = [
    "manufacturer", "model", "cylinders", "fuel", "transmission", "drive",
    "condition", "paint_color", "title_status", "state", "seller_type",
]
TYPE_BASE_FEATURES = [
    "manufacturer", "model", "year", "cylinders", "fuel",
    "transmission", "drive", "condition", "odometer",
]
TYPE_EXTRA_FEATURES = ["paint_color", "title_status", "state", "lat", "long", "seller_type"]


def normalize_text(value):
    if pd.isna(value):
        return np.nan
    value = str(value).strip().lower()
    return value if value else np.nan


def normalize_flag(value):
    if pd.isna(value):
        return np.nan
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        value = str(value).strip().lower()
        return value if value else np.nan


def map_external_type(raw_type, is_carscom=False):
    """Map external body-style labels onto the Dataset/vehicles.csv vocabulary."""
    if pd.isna(raw_type):
        return np.nan
    s = str(raw_type).strip().lower()
    if "sedan" in s:
        return "sedan"
    if "suv" in s or "crossover" in s:
        return "suv"
    if "hatch" in s:
        return "hatchback"
    if "minivan" in s or "mini-van" in s:
        return "mini-van"
    if "van" in s:
        return "van"
    if "coupe" in s or "koup" in s:
        return "coupe"
    if "convertible" in s or "convert" in s:
        return "convertible"
    if "wagon" in s:
        return "wagon"
    if "cab" in s or "supercrew" in s or "pickup" in s:
        return "pickup"
    if not is_carscom and "truck" in s:
        return "truck"
    if "bus" in s:
        return "bus"
    if "offroad" in s:
        return "offroad"
    return np.nan


def build_or_load_price_priors(ext_dir=EXTERNAL_DIR, force_rebuild=False):
    """Build or load median market price priors from external Cars.com and auction data."""
    ext_dir = Path(ext_dir)
    priors_path = ext_dir / "price_priors.joblib"
    if priors_path.exists() and not force_rebuild:
        return joblib.load(priors_path)

    priors = {}
    for key, fname in [("cc", "external_carscom.csv"), ("auc", "external_auction.csv")]:
        csv_path = ext_dir / fname
        if not csv_path.exists():
            continue
        d = pd.read_csv(csv_path, usecols=["manufacturer", "model", "year", "price"], low_memory=False)
        d["manufacturer"] = d["manufacturer"].map(normalize_text)
        d["model"] = d["model"].map(normalize_text)
        d["year"] = pd.to_numeric(d["year"], errors="coerce")
        d["price"] = pd.to_numeric(d["price"], errors="coerce")
        d = d.dropna(subset=["manufacturer", "model", "price"])
        priors[f"{key}_mmy"] = d.groupby(["manufacturer", "model", "year"])["price"].median()
        priors[f"{key}_mm"] = d.groupby(["manufacturer", "model"])["price"].median()

    if priors:
        ext_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(priors, priors_path)
    return priors


def load_external_type_data(ext_dir=EXTERNAL_DIR):
    """Load harmonized external vehicle-type rows for classifier training augmentation."""
    ext_dir = Path(ext_dir)
    frames = []
    for fname in ("external_carscom.csv", "external_auction.csv"):
        csv_path = ext_dir / fname
        if not csv_path.exists():
            continue
        is_cc = "carscom" in fname
        d = pd.read_csv(csv_path, low_memory=False)
        out = pd.DataFrame({
            "manufacturer": d["manufacturer"].map(normalize_text),
            "model": d["model"].map(normalize_text),
            "year": pd.to_numeric(d["year"], errors="coerce"),
            "cylinders": np.nan,
            "fuel": d["fuel"].map(normalize_text) if "fuel" in d.columns else np.nan,
            "transmission": d["transmission"].map(normalize_text),
            "drive": d["drive"].map(normalize_text) if "drive" in d.columns else np.nan,
            "condition": np.nan,
            "odometer": pd.to_numeric(d["odometer"], errors="coerce"),
            "paint_color": d["paint_color"].map(normalize_text),
            "title_status": np.nan,
            "state": d["state"].map(normalize_text) if "state" in d.columns else np.nan,
            "lat": np.nan,
            "long": np.nan,
            "seller_type": np.nan,
            "type": d["type_raw"].map(lambda s: map_external_type(s, is_carscom=is_cc)),
        })
        out = out.dropna(subset=["type", "manufacturer", "model"])
        out = out.drop_duplicates(
            subset=["manufacturer", "model", "year", "fuel", "transmission", "drive", "type"]
        )
        frames.append(out)
    if not frames:
        return pd.DataFrame(columns=TYPE_BASE_FEATURES + TYPE_EXTRA_FEATURES + ["type"])
    return pd.concat(frames, ignore_index=True)


class PreparePriceFrame:
    def __init__(self, priors_path=PRICE_PRIORS_FILE):
        self.priors_path = str(priors_path)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        for column in PRICE_TEXT_FEATURES:
            frame[column] = frame[column].map(normalize_text)
        frame["make_model"] = (
            frame["manufacturer"].fillna("unknown") + "_" + frame["model"].fillna("unknown")
        )
        for column in ("odometer_broken", "odometer_rolled_over"):
            frame[column] = frame[column].map(normalize_flag)
        for column in ("year", "odometer", "lat", "long"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame.loc[(frame["year"] < 1940) | (frame["year"] > 2026), "year"] = np.nan
        frame.loc[(frame["odometer"] < 0) | (frame["odometer"] > 400_000), "odometer"] = np.nan
        frame.loc[(frame["lat"] < 15) | (frame["lat"] > 72), "lat"] = np.nan
        frame.loc[(frame["long"] < -170) | (frame["long"] > -60), "long"] = np.nan
        frame["miles_per_year"] = frame["odometer"] / (2026 - frame["year"]).clip(lower=1)
        frame["car_age"] = 2026 - frame["year"]
        if "description" in frame.columns:
            frame["description_len"] = frame["description"].fillna("").astype(str).str.len()
            frame["has_vin"] = frame["VIN"].notna().astype(int)
            frame["image_count"] = pd.to_numeric(frame["image_count"], errors="coerce").fillna(0)
            frame = frame.drop(columns=["description", "VIN"], errors="ignore")
        else:
            frame["description_len"] = 0
            frame["has_vin"] = 0
            frame["image_count"] = 0.0

        priors = None
        p_path = Path(self.priors_path)
        if not p_path.exists():
            p_path = PRICE_PRIORS_FILE
        if p_path.exists():
            priors = joblib.load(p_path)
        if priors:
            mmy_idx = pd.MultiIndex.from_frame(frame[["manufacturer", "model", "year"]])
            mm_idx = pd.MultiIndex.from_frame(frame[["manufacturer", "model"]])
            for key in ("cc", "auc"):
                mmy = priors.get(f"{key}_mmy")
                mm = priors.get(f"{key}_mm")
                frame[f"ext_{key}_mmy_med"] = mmy.reindex(mmy_idx).to_numpy() if mmy is not None else np.nan
                frame[f"ext_{key}_mm_med"] = mm.reindex(mm_idx).to_numpy() if mm is not None else np.nan
        else:
            for col in ("ext_cc_mmy_med", "ext_cc_mm_med", "ext_auc_mmy_med", "ext_auc_mm_med"):
                frame[col] = np.nan
        return frame

    def get_feature_names_out(self, input_features=None):
        return None


class PreparePriceNNFrame(PreparePriceFrame):
    """Extends PreparePriceFrame with log-scaled and summary features for neural networks."""

    def transform(self, X):
        frame = super().transform(X)
        frame["log_odometer"] = np.log1p(frame["odometer"].clip(lower=0))
        frame["log_miles_per_year"] = np.log1p(frame["miles_per_year"].clip(lower=0))
        frame["log_description_len"] = np.log1p(frame["description_len"].clip(lower=0))
        prior_cols = ["ext_cc_mmy_med", "ext_cc_mm_med", "ext_auc_mmy_med", "ext_auc_mm_med"]
        frame["ext_mean_prior"] = frame[prior_cols].mean(axis=1)
        frame["ext_has_prior"] = frame[prior_cols].notna().any(axis=1).astype(float)
        return frame


class PrepareTypeFrame:
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        for column in TYPE_CATEGORICAL_FEATURES:
            frame[column] = frame[column].map(normalize_text)
        for column in ("year", "odometer", "lat", "long"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame.loc[(frame["year"] < 1940) | (frame["year"] > 2026), "year"] = np.nan
        frame.loc[(frame["odometer"] < 0) | (frame["odometer"] > 400_000), "odometer"] = np.nan
        frame["miles_per_year"] = frame["odometer"] / (2026 - frame["year"]).clip(lower=1)
        return frame

    def get_feature_names_out(self, input_features=None):
        return None
