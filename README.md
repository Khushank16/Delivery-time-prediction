# 🛵 Food Delivery Time Predictor

A Streamlit web app that predicts how many minutes a food order will take to reach the customer, using a Random Forest Regressor trained on historical delivery data.

**Live demo:** https://delivery-time-prediction-gza87ayapid4o2fxqg76jp.streamlit.app

## Features

- Enter order details and get an estimated delivery time in minutes
- Speed label (Fast / Typical / Slow) based on the training data
- Likely range, taken from the spread of predictions across the forest's trees
- Estimated arrival time if the order is placed now
- **What-if chart** showing how delivery time changes with distance
- **Feature importance** chart showing what the model relies on
- **Data explorer** with average delivery time by weather, traffic, time of day and vehicle

## Input features

| Feature | Type | Description |
|---|---|---|
| `Distance_km` | Numeric | Distance between restaurant and customer |
| `Weather` | Categorical | Clear, Windy, Foggy, Rainy, Snowy |
| `Traffic_Level` | Categorical | Low, Medium, High |
| `Time_of_Day` | Categorical | Morning, Afternoon, Evening, Night |
| `Vehicle_Type` | Categorical | Bike, Scooter, Car |
| `Preparation_Time_min` | Numeric | Time the restaurant takes to prepare the order |
| `Courier_Experience_yrs` | Numeric | Courier's experience in years |

**Target:** `Delivery_Time_min`. `Order_ID` is not used because it is only an identifier.

## Model

- Algorithm: `RandomForestRegressor` (scikit-learn)
- Hyperparameters: `n_estimators=700`, `max_depth=20`, `min_samples_split=5`, `min_samples_leaf=4`
- Categorical columns are encoded with saved `LabelEncoder` objects (`label_encoders.pkl`)
- Dataset: 1,000 orders (`Food_Delivery_Times.csv`)

## Project structure

```
delivery-time-prediction/
├── app.py                        # Streamlit app
├── best_delivery_rf_model.pkl    # Trained Random Forest model
├── label_encoders.pkl            # Fitted label encoders
├── Food_Delivery_Times.csv       # Dataset (used for charts and stats)
├── requirements.txt              # Python dependencies
└── README.md
```

## Run locally

```bash
git clone git@github.com:khushank16/delivery-time-prediction.git
cd delivery-time-prediction
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push the repo to GitHub with all files listed above.
2. On [share.streamlit.io](https://share.streamlit.io), click **Create app** and select this repo, branch `main`, file `app.py`.
3. Under **Advanced settings**, set **Python version to 3.12**.
4. Click **Deploy**.

## Important notes

- The model was saved with **scikit-learn 1.6.1**, so `requirements.txt` pins that version. Loading it with a different version can cause warnings or different results.
- The model is only reliable inside the range of the training data: distance 0.5–20 km, preparation time 5–30 min, courier experience 0–10 years.
- The "likely range" is a rough spread across trees, not a formal prediction interval.
- Predictions are estimates and should be treated as a guide.

## Tech stack

Python · Streamlit · scikit-learn · pandas · NumPy · Altair · joblib
