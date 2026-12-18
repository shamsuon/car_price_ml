# Car Price & Type ML

A machine-learning project for predicting used car prices (regression) and vehicle body types (classification) using both Gradient Boosting and Neural Networks.

## Project Structure

```text
car_price_ml/
├── Dataset/                   # Raw & harmonized external datasets (ignored in Git)
│   ├── vehicles.csv
│   └── external/
├── data/                      # Data fetching, inspection, cleaning & feature engineering
│   ├── features.py
│   ├── fetch_external.py
│   ├── inspect_data.py
│   ├── price_analysis.py
│   ├── clean_data.py
│   └── preprocess.py
├── models/
│   ├── price_gb/              # Price regression (HistGradientBoostingRegressor)
│   │   ├── train.py
│   │   ├── test.py
│   │   └── model.joblib
│   ├── price_nn/              # Price regression (MLPRegressor Neural Network)
│   │   ├── train.py
│   │   ├── test.py
│   │   └── model.joblib
│   ├── type_gb/               # Vehicle-type classification (HistGradientBoostingClassifier)
│   │   ├── train.py
│   │   ├── test.py
│   │   └── model.joblib
│   └── type_nn/               # Vehicle-type classification (MLPClassifier Neural Network)
│       ├── train.py
│       ├── test.py
│       └── model.joblib
├── ACCURACY.md                # Held-out evaluation metrics for all 4 models
└── README.md
```

## Setup

Place `vehicles.csv` inside `Dataset/`. Optionally fetch and harmonize external datasets:

```bash
python data/fetch_external.py
```

## Data Utilities

```bash
python data/inspect_data.py
python data/price_analysis.py
python data/clean_data.py
python data/preprocess.py
```

## Train & Test Models

```bash
# 1. Price Regression (Gradient Boosting)
python models/price_gb/train.py
python models/price_gb/test.py

# 2. Price Regression (Neural Network)
python models/price_nn/train.py
python models/price_nn/test.py

# 3. Vehicle Type Classification (Gradient Boosting)
python models/type_gb/train.py
python models/type_gb/test.py

# 4. Vehicle Type Classification (Neural Network)
python models/type_nn/train.py
python models/type_nn/test.py
```
