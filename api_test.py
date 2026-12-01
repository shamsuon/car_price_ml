import requests

url = "http://127.0.0.1:5000/predict"

car = {
    "year": 2020,
    "manufacturer": "honda",
    "model": "civic",
    "condition": "excellent",
    "cylinders": "4 cylinders",
    "fuel": "gas",
    "odometer": 30000,
    "title_status": "clean",
    "transmission": "automatic",
    "drive": "fwd",
    "type": "sedan",
    "paint_color": "black",
    "state": "ca",
}

response = requests.post(url, json=car)

print("Status Code:", response.status_code)
print("Response:", response.json())