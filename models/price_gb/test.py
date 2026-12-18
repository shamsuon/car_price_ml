from pathlib import Path
import sys

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

MODEL_FILE = Path(__file__).resolve().parent / "model.joblib"
model = joblib.load(MODEL_FILE)

car = pd.DataFrame([{
    "year": 2010,
    "manufacturer": "toyota",
    "model": "camry",
    "condition": "excellent",
    "cylinders": "5 cylinders",
    "fuel": "gas",
    "odometer": 50000,
    "title_status": "clean",
    "transmission": "automatic",
    "drive": "fwd",
    "type": "sedan",
    "paint_color": "brown",
    "state": "ny",
    "region": "new york city",
    "lat": 40.7128,
    "long": -74.006,
    "seller_type": "dealer",
    "odometer_broken": 0,
    "odometer_rolled_over": 0,
    "description": "",
    "VIN": "",
    "image_count": 0,
}])

predicted_price = min(100_000, max(0, model.predict(car)[0]))
print(f"Predicted Car Price (Price GB): ${predicted_price:,.2f}")
