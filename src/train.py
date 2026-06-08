from data_preprocessing import load_and_preprocess_data
from model import get_models
from evaluate import evaluate_model

import joblib

(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    scaler,
    feature_names
) = load_and_preprocess_data(
    "../data/station_day.csv"
)

models = get_models()

best_model = None
best_r2 = -999

for name, model in models.items():

    model.fit(X_train, y_train)

    r2, mae, rmse = evaluate_model(
        model,
        X_val,
        y_val
    )

    print(f"\n{name}")
    print(f"R2: {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    if r2 > best_r2:
        best_r2 = r2
        best_model = model

print("\nBest Model Selected!")

joblib.dump(
    best_model,
    "../models/best_model.pkl"
)

joblib.dump(
    scaler,
    "../models/scaler.pkl"
)

print("Model Saved Successfully!")