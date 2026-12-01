
from text_parser import parse_car_message, get_missing_fields
from predictor import predict_price


messages = [
    "عايز اعرف سعر تويوتا كامري 2018",

    "عايز اعرف سعر تويوتا كامري 2018 وماشية 60 ألف في California",
]


for message in messages:
    car_data = parse_car_message(message)
    missing_fields = get_missing_fields(car_data)

    print("\nMessage:", message)

    if missing_fields:
        print("Missing fields:", missing_fields)
        print("We need more information.")
        continue

    print("All required information is available.")

    predicted_price = predict_price(car_data)

    print(f"Predicted price: ${predicted_price:,.2f}")
from text_parser import parse_car_message

message = "لا، قصدي العربية ماشية 80 ألف"

car_data = parse_car_message(message)

print("Message:", message)
print("Extracted data:", car_data)
print("Odometer:", car_data.get("odometer"))