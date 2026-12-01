from context_manager import prepare_context


current_data = {
    "year": 2020,
    "manufacturer": "toyota",
    "model": "camry",
    "condition": "excellent",
    "cylinders": "4 cylinders",
    "fuel": "gas",
    "odometer": 80000,
    "title_status": "clean",
    "transmission": "automatic",
    "drive": "fwd",
    "type": "sedan",
    "paint_color": "white",
    "state": "ca",
}

new_data = {
    "year": 2022,
    "odometer": None,
    "manufacturer": None,
    "model": None,
    "condition": None,
    "cylinders": None,
    "fuel": None,
    "title_status": None,
    "transmission": None,
    "drive": None,
    "type": None,
    "paint_color": None,
    "state": None,
}


# ==========================================
# UPDATE
# ==========================================

result = prepare_context(
    "UPDATE",
    current_data,
    new_data,
)

print("UPDATE:")
print("Working data:", result["working_data"])
print("Should update:", result["should_update"])
print()


# ==========================================
# HYPOTHETICAL
# ==========================================

result = prepare_context(
    "HYPOTHETICAL",
    current_data,
    new_data,
)

print("HYPOTHETICAL:")
print("Scenario data:", result["working_data"])
print("Original data:", result["updated_context"])
print("Should update:", result["should_update"])
print()


# ==========================================
# COMPARE
# ==========================================

result = prepare_context(
    "COMPARE",
    current_data,
    new_data,
)

print("COMPARE:")
print("Original data:", result["working_data"])
print("Comparison data:", result["comparison_data"])
print("Should update:", result["should_update"])
print()


# ==========================================
# QUESTION
# ==========================================

result = prepare_context(
    "QUESTION",
    current_data,
    {}, 
)

print("QUESTION:")
print("Working data:", result["working_data"])
print("Should update:", result["should_update"])
from context_manager import extract_comparison_options


print()
print("COMPARISON EXTRACTION:")

message = "قارن بين موديل 2020 وموديل 2022"

options = extract_comparison_options(message)

print("Message:", message)
print("Options:", options)

from context_manager import (
    extract_comparison_options,
    build_comparison_contexts,
)


print()
print("COMPARISON CONTEXTS:")

current_data = {
    "year": 2020,
    "manufacturer": "toyota",
    "model": "camry",
    "condition": "excellent",
    "cylinders": "4 cylinders",
    "fuel": "gas",
    "odometer": 80000,
    "title_status": "clean",
    "transmission": "automatic",
    "drive": "fwd",
    "type": "sedan",
    "paint_color": "white",
    "state": "ca",
}

message = "قارن بين موديل 2020 وموديل 2022"

options = extract_comparison_options(message)

contexts = build_comparison_contexts(
    current_data,
    options,
)

for index, context in enumerate(contexts, start=1):
    print(f"Option {index}:")
    print(context)

print()
print("Original data:")
print(current_data)
from predictor import predict_price


print()
print("COMPARISON PREDICTIONS:")

for index, context in enumerate(contexts, start=1):
    predicted_price = predict_price(context)

    print(
        f"Option {index}: "
        f"year={context['year']} "
        f"price=${predicted_price:,.2f}"
    )