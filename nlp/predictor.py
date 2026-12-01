from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "car_price_model.joblib"
)


model = joblib.load(MODEL_PATH)


def predict_price(car_data: dict) -> float:
    car = pd.DataFrame([car_data])

    predicted_price = model.predict(car)[0]

    predicted_price = max(0, predicted_price)

    return round(float(predicted_price), 2)