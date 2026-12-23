import os
import joblib
import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================================
# Load Test Data
# ==========================================================

X_test = np.load("X_test.npy")
y_test = np.load("y_test.npy")

# ==========================================================
# Load Target Scaler
# ==========================================================

scaler = joblib.load("results/target_scaler.pkl")

# ==========================================================
# Models
# ==========================================================

model_files = {
    "LSTM": "results/LSTM.keras",
    "GRU": "results/GRU.keras",
    "CNN_LSTM": "results/CNN_LSTM.keras",
    "Proposed": "results/Proposed.keras"
}

results = []

# ==========================================================
# Evaluate Models
# ==========================================================

for model_name, model_path in model_files.items():

    if not os.path.exists(model_path):
        print(f"{model_name} not found.")
        continue

    print(f"\nEvaluating {model_name}")

    model = load_model(model_path)

    pred = model.predict(X_test, verbose=0)

    # ------------------------------------------
    # Combine outputs
    # ------------------------------------------

    pred_all = np.column_stack([
        pred[0].flatten(),
        pred[1].flatten(),
        pred[2].flatten()
    ])

    # ------------------------------------------
    # Convert back to original units
    # ------------------------------------------

    pred_all = scaler.inverse_transform(pred_all)
    true_all = scaler.inverse_transform(y_test)

    soc_true = true_all[:, 0]
    soh_true = true_all[:, 1]
    rul_true = true_all[:, 2]

    soc_pred = pred_all[:, 0]
    soh_pred = pred_all[:, 1]
    rul_pred = pred_all[:, 2]

    results.append({

        "Model": model_name,

        "SOC_MAE": mean_absolute_error(soc_true, soc_pred),
        "SOC_RMSE": np.sqrt(mean_squared_error(soc_true, soc_pred)),
        "SOC_R2": r2_score(soc_true, soc_pred),

        "SOH_MAE": mean_absolute_error(soh_true, soh_pred),
        "SOH_RMSE": np.sqrt(mean_squared_error(soh_true, soh_pred)),
        "SOH_R2": r2_score(soh_true, soh_pred),

        "RUL_MAE": mean_absolute_error(rul_true, rul_pred),
        "RUL_RMSE": np.sqrt(mean_squared_error(rul_true, rul_pred)),
        "RUL_R2": r2_score(rul_true, rul_pred)

    })

# ==========================================================
# Save Results
# ==========================================================

results_df = pd.DataFrame(results)

print("\n")
print(results_df)

results_df.to_csv(
    "results/comparison_results.csv",
    index=False
)

print("\nComparison table saved.")

print("\n===============================")
print("Best Model (SOC)")
print("===============================")
print(results_df.sort_values("SOC_RMSE").head(1))

print("\n===============================")
print("Best Model (SOH)")
print("===============================")
print(results_df.sort_values("SOH_RMSE").head(1))

print("\n===============================")
print("Best Model (RUL)")
print("===============================")
print(results_df.sort_values("RUL_RMSE").head(1))

print("\nEvaluation Completed Successfully.")