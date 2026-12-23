import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ======================
# Load Data
# ======================

X_test = np.load("X_test.npy")
y_test = np.load("y_test.npy")

# ======================
# Load Model
# ======================

model = load_model(
    "Q1_Battery_Digital_Twin.keras"
)

# ======================
# Predict
# ======================

pred = model.predict(X_test)

soc_pred = pred[0].flatten()
soh_pred = pred[1].flatten()
rul_pred = pred[2].flatten()

soc_true = y_test[:,0]
soh_true = y_test[:,1]
rul_true = y_test[:,2]

# ======================
# Metrics
# ======================

results = {

"SOC_MAE":
mean_absolute_error(
soc_true,
soc_pred
),

"SOC_RMSE":
np.sqrt(
mean_squared_error(
soc_true,
soc_pred
)
),

"SOC_R2":
r2_score(
soc_true,
soc_pred
),

"SOH_MAE":
mean_absolute_error(
soh_true,
soh_pred
),

"SOH_RMSE":
np.sqrt(
mean_squared_error(
soh_true,
soh_pred
)
),

"SOH_R2":
r2_score(
soh_true,
soh_pred
),

"RUL_MAE":
mean_absolute_error(
rul_true,
rul_pred
),

"RUL_RMSE":
np.sqrt(
mean_squared_error(
rul_true,
rul_pred
)
),

"RUL_R2":
r2_score(
rul_true,
rul_pred
)

}

df = pd.DataFrame([results])

print(df)

df.to_csv(
"evaluation_results.csv",
index=False
)

print("Results saved")