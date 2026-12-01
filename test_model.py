import joblib
import pandas as pd

# Load trained model
model = joblib.load("car_price_model.joblib")

# Car information
car = pd.DataFrame([{
    "year": 2018,
    "manufacturer": "toyota",
    "model": "camry",
    "condition": "excellent",
    "cylinders": "4 cylinders",
    "fuel": "gas",
    "odometer": 60000,
    "title_status": "clean",
    "transmission": "automatic",
    "drive": "fwd",
    "type": "sedan",
    "paint_color": "white",
    "state": "ca",
}])

# Predict car price
predicted_price = model.predict(car)[0]

# Display result
predicted_price = max(0, predicted_price)

print(f"Predicted Car Price: ${predicted_price:,.2f}")