from flask import Flask, request, jsonify
import joblib
import pandas as pd
import uuid

from nlp.text_parser import parse_car_message, get_missing_fields
from nlp.predictor import predict_price

from nlp.context_manager import (
    detect_intent,
    prepare_context,
    extract_comparison_options,
    build_comparison_contexts,
)


app = Flask(__name__)
conversations = {}

model = joblib.load("car_price_model.joblib")


@app.route("/")
def home():
    return {
        "message": "Car Price Prediction API is running!"
    }


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    car = pd.DataFrame([data])

    predicted_price = model.predict(car)[0]
    predicted_price = max(0, predicted_price)

    return jsonify({
        "predicted_price": round(float(predicted_price), 2)
    })


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()

    if not data or not isinstance(data, dict):
        return jsonify({
            "error": "Invalid JSON data"
        }), 400

    message = data.get("message", "").strip()

    if not message:
        return jsonify({
            "error": "Message is required"
        }), 400

    # Detect user's intent
    intent = detect_intent(message)

    # Extract car information from the message
    new_car_data = parse_car_message(message)

    # Get or create conversation ID
    conversation_id = data.get("conversation_id")

    if not conversation_id:
        conversation_id = str(uuid.uuid4())

        # Initialize conversation with extracted data
        conversations[conversation_id] = new_car_data.copy()

    elif conversation_id not in conversations:
        return jsonify({
            "error": "Conversation not found"
        }), 404

    # Get current conversation context
    current_car_data = conversations[conversation_id]

    # --------------------------------------------------
    # UPDATE
    # --------------------------------------------------

    if intent == "UPDATE":

        context = prepare_context(
            intent=intent,
            current_data=current_car_data,
            new_data=new_car_data,
        )

        working_data = context["working_data"]

        # Save updated context permanently
        conversations[conversation_id] = context["updated_context"]

        missing_fields = get_missing_fields(working_data)

        if missing_fields:
            missing_text = " و".join(missing_fields)

            return jsonify({
                "conversation_id": conversation_id,
                "intent": intent,
                "message": (
                    f"محتاج اعرف منك {missing_text} "
                    f"عشان اقدر احسب سعر العربية"
                ),
                "car": working_data,
                "missing_fields": missing_fields,
                "predicted_price": None,
            })

        predicted_price = predict_price(working_data)

        return jsonify({
            "conversation_id": conversation_id,
            "intent": intent,
            "message": (
                f"السعر المتوقع للعربية حوالي "
                f"${predicted_price:,.2f}"
            ),
            "car": working_data,
            "missing_fields": [],
            "predicted_price": predicted_price,
        })

    # --------------------------------------------------
    # HYPOTHETICAL
    # --------------------------------------------------

    if intent == "HYPOTHETICAL":

        context = prepare_context(
            intent=intent,
            current_data=current_car_data,
            new_data=new_car_data,
        )

        scenario_data = context["working_data"]

        missing_fields = get_missing_fields(scenario_data)

        if missing_fields:
            missing_text = " و".join(missing_fields)

            return jsonify({
                "conversation_id": conversation_id,
                "intent": intent,
                "message": (
                    f"السيناريو ده ناقصه {missing_text} "
                    f"عشان اقدر احسب السعر"
                ),
                "car": scenario_data,
                "original_car": current_car_data,
                "missing_fields": missing_fields,
                "predicted_price": None,
                "context_updated": False,
            })

        predicted_price = predict_price(scenario_data)

        return jsonify({
            "conversation_id": conversation_id,
            "intent": intent,
            "message": (
                f"لو العربية كانت بالمواصفات دي، "
                f"السعر المتوقع حوالي ${predicted_price:,.2f}"
            ),
            "car": scenario_data,
            "original_car": current_car_data,
            "missing_fields": [],
            "predicted_price": predicted_price,
            "context_updated": False,
        })

       # COMPARE
    if intent == "COMPARE":
        comparison_options = extract_comparison_options(message)

        if len(comparison_options) < 2:
            return jsonify({
                "conversation_id": conversation_id,
                "intent": intent,
                "message": "محتاج تحددلي اختيارين على الأقل عشان اقدر اعمل المقارنة",
                "car": current_car_data,
                "comparison_options": comparison_options,
                "predicted_price": None,
            }), 400

        comparison_contexts = build_comparison_contexts(
            current_data=current_car_data,
            comparison_options=comparison_options,
        )

        comparison_results = []

        for index, comparison_car in enumerate(comparison_contexts, start=1):
            missing_fields = get_missing_fields(comparison_car)

            if missing_fields:
                comparison_results.append({
                    "option": index,
                    "car": comparison_car,
                    "missing_fields": missing_fields,
                    "predicted_price": None,
                })
                continue

            predicted_price = predict_price(comparison_car)

            comparison_results.append({
                "option": index,
                "car": comparison_car,
                "missing_fields": [],
                "predicted_price": predicted_price,
            })

        # Check whether all options have valid predictions
        valid_results = [
            result
            for result in comparison_results
            if result["predicted_price"] is not None
        ]

        comparison_message = "دي نتائج المقارنة"

        price_difference = None
        higher_price_option = None

        if len(valid_results) >= 2:
            first_price = valid_results[0]["predicted_price"]
            second_price = valid_results[1]["predicted_price"]

            price_difference = round(
                abs(first_price - second_price),
                2
            )

            if first_price > second_price:
                higher_price_option = valid_results[0]["option"]
            elif second_price > first_price:
                higher_price_option = valid_results[1]["option"]

            if higher_price_option is not None:
                comparison_message = (
                    f"العربية رقم {higher_price_option} أغلى بحوالي "
                    f"${price_difference:,.2f}"
                )
            else:
                comparison_message = "العربيتين ليهم نفس السعر المتوقع"

        return jsonify({
            "conversation_id": conversation_id,
            "intent": intent,
            "message": comparison_message,
            "original_car": current_car_data,
            "comparison_options": comparison_results,
            "price_difference": price_difference,
            "higher_price_option": higher_price_option,
            "context_updated": False,
        })
    # --------------------------------------------------
    # QUESTION
    # --------------------------------------------------

    if intent == "QUESTION":

        missing_fields = get_missing_fields(current_car_data)

        if missing_fields:
            missing_text = " و".join(missing_fields)

            return jsonify({
                "conversation_id": conversation_id,
                "intent": intent,
                "message": (
                    f"لسه ناقصني {missing_text} "
                    f"عشان اقدر اجاوبك بدقة"
                ),
                "car": current_car_data,
                "missing_fields": missing_fields,
                "predicted_price": None,
                "context_updated": False,
            })

        predicted_price = predict_price(current_car_data)

        return jsonify({
            "conversation_id": conversation_id,
            "intent": intent,
            "message": (
                f"السعر المتوقع للعربية حاليا "
                f"حوالي ${predicted_price:,.2f}"
            ),
            "car": current_car_data,
            "missing_fields": [],
            "predicted_price": predicted_price,
            "context_updated": False,
        })

    # --------------------------------------------------
    # Unknown intent
    # --------------------------------------------------

    return jsonify({
        "error": "Unsupported intent"
    }), 400


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )