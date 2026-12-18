from pathlib import Path
import sys

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

MODEL_FILE = Path(__file__).resolve().parent / "model.joblib"

model = joblib.load(MODEL_FILE)
car = pd.DataFrame(
    [
        {
            "manufacturer": "toyota",
            "model": "camry",
            "year": 2015,
            "cylinders": "4 cylinders",
            "fuel": "gas",
            "transmission": "automatic",
            "drive": "fwd",
            "condition": "excellent",
            "odometer": 80000,
            "paint_color": "white",
            "title_status": "clean",
            "state": "ca",
            "lat": 34.05,
            "long": -118.24,
            "seller_type": "dealer",
        }
    ]
)

predicted_type = model.predict(car)[0]
probabilities = model.predict_proba(car)[0]
classes = model.named_steps["model"].classes_
top_indices = probabilities.argsort()[::-1][:3]

print(f"Predicted vehicle type (Type GB): {predicted_type}")
print("Top estimated class probabilities:")
for index in top_indices:
    print(f"{classes[index]}: {probabilities[index]:.1%}")
