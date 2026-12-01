# Car Price Prediction ML

A machine learning project for predicting used car prices based on vehicle specifications and user-provided natural language input.

## Project Overview

The project predicts the expected price of used vehicles using a trained machine learning model.

It also provides a natural-language chat API that allows users to describe a car in Arabic or English and interact with the system through follow-up messages.

### Main Features

- Used car price prediction
- Natural language car information extraction
- Arabic and English input support
- Conversation context management
- Missing information detection
- Car specification updates
- Hypothetical price scenarios
- Price comparison between multiple cars
- Flask REST API

---

## Machine Learning Model

The project uses:

- **HistGradientBoostingRegressor**
- **scikit-learn**
- **pandas**
- **joblib**

The trained model is stored in:

```text
car_price_model.joblib
```

### Model Performance

Current evaluation results:

| Metric | Result |
|---|---:|
| Samples | 283,401 |
| Training samples | 226,720 |
| Testing samples | 56,681 |
| MAE | $4,249.89 |
| RMSE | $7,087.26 |
| R² | 0.7980 |

The model predicts prices in **USD**.

---

## Input Features

The model uses the following vehicle features:

```text
year
manufacturer
model
condition
cylinders
fuel
odometer
title_status
transmission
drive
type
paint_color
state
```

---

## Natural Language Processing

The NLP layer extracts vehicle information from user messages.

For example:

```text
عايز اعرف سعر تويوتا كامري 2018 وماشية 60 ألف في California
```

The parser extracts information such as:

```json
{
  "manufacturer": "toyota",
  "model": "camry",
  "year": 2018,
  "odometer": 60000,
  "state": "ca"
}
```

If required information is missing, the API asks the user for it.

For example:

```text
عايز اعرف سعر تويوتا كامري 2018
```

The system detects that mileage and state are missing.

---

## Conversation Context

The API maintains a conversation context using `conversation_id`.

For example:

### First message

```text
عايز اعرف سعر تويوتا كامري 2018 وماشية 60 ألف في California
```

The system returns a `conversation_id`.

### Follow-up message

```text
لا، خليها موديل 2020
```

The system updates the existing car information while keeping the previous information.

---

## Supported Intents

The conversation manager currently supports four intents:

### UPDATE

Used when the user wants to modify the current car information.

Examples:

```text
خليها 2020
```

```text
غير الولاية لتكساس
```

```text
خلي الفتيس اوتوماتيك
```

---

### HYPOTHETICAL

Used for temporary scenarios without changing the original conversation context.

Example:

```text
طب لو كانت 2022 بدل 2020؟
```

The system calculates the hypothetical price while preserving the original car data.

---

### COMPARE

Used to compare multiple vehicles.

Example:

```text
قارن بين كامري 2020 ماشية 50 ألف وكامري 2022 ماشية 80 ألف
```

The system creates independent contexts for each option and predicts the price of each vehicle.

---

### QUESTION

Used when the user asks about the current vehicle or its predicted price.

Example:

```text
كام سعر العربية؟
```

---

## Project Structure

```text
car_price_ml/
│
├── app.py
├── car_price_model.joblib
├── requirements.txt
├── .gitignore
│
├── train.py
├── preprocess.py
├── clean_data.py
├── inspect_data.py
├── price_analysis.py
├── test_model.py
├── api_test.py
│
└── nlp/
    ├── text_parser.py
    ├── predictor.py
    └── context_manager.py
```

### Dataset

The original dataset is:

```text
vehicles.csv
```

The dataset is **not stored in the Git repository** because of its large size.

The dataset must be placed in the project root:

```text
car_price_ml/
├── app.py
├── vehicles.csv
├── car_price_model.joblib
└── ...
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/shamsuon/car_price_ml.git
```

Enter the project directory:

```bash
cd car_price_ml
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Place the `vehicles.csv` dataset in the project root.

---

## Running the API

Start the Flask server:

```bash
python app.py
```

The API runs on:

```text
http://127.0.0.1:5000
```

---

## API Endpoints

### GET `/`

Checks whether the API is running.

Example:

```text
GET http://127.0.0.1:5000/
```

Expected response:

```json
{
  "message": "Car Price Prediction API is running!"
}
```

---

### POST `/predict`

Predicts the price directly from structured vehicle data.

Example request:

```json
{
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
  "state": "ca"
}
```

---

### POST `/chat`

Accepts natural-language vehicle descriptions.

Example:

```json
{
  "message": "عايز اعرف سعر تويوتا كامري 2018 وماشية 60 ألف في California"
}
```

Example response:

```json
{
  "conversation_id": "example-id",
  "intent": "UPDATE",
  "predicted_price": 20354.51,
  "missing_fields": []
}
```

For follow-up messages, send the returned `conversation_id`:

```json
{
  "message": "لا، خليها موديل 2020",
  "conversation_id": "example-id"
}
```

---

## Comparison Example

Request:

```json
{
  "message": "قارن بين كامري 2020 ماشية 50 ألف وكامري 2022 ماشية 80 ألف",
  "conversation_id": "example-id"
}
```

The API returns separate predictions for both vehicles and calculates the price difference.

---

## Requirements

The main dependencies are:

```text
Flask
pandas
scikit-learn
joblib
requests
```

Exact versions are specified in:

```text
requirements.txt
```

---

## Important Notes

- Prices are predictions and should not be considered exact market prices.
- The model was trained on historical used-vehicle listings.
- Prediction accuracy depends on the quality and completeness of the provided vehicle information.
- `vehicles.csv` is required by the current NLP parser.
- Conversation data is currently stored in memory and is lost when the Flask application restarts.
- The trained model is already included in the repository, so retraining is not required to run the API.

---

## Team Setup

For a new team member:

```bash
git clone https://github.com/shamsuon/car_price_ml.git
cd car_price_ml
python -m pip install -r requirements.txt
```

Then place:

```text
vehicles.csv
```

in the project root and run:

```bash
python app.py
```

The API is then ready to use.

---

## Project Status

Current implementation includes:

- Machine learning model
- Model training pipeline
- Price prediction
- NLP text parsing
- Missing field detection
- Conversation context
- Intent detection
- UPDATE handling
- HYPOTHETICAL scenarios
- COMPARE functionality
- QUESTION handling
- Flask REST API
- API testing
- Dependency management