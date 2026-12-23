import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

X_test = np.load("X_test.npy")
y_test = np.load("y_test.npy")

model = load_model("GRU.keras")

pred = model.predict(X_test)

soc_pred = pred[0].flatten()
soh_pred = pred[1].flatten()
rul_pred = pred[2].flatten()

soc_true = y_test[:,0]
soh_true = y_test[:,1]
rul_true = y_test[:,2]

results = {

"SOC_RMSE":
np.sqrt(mean_squared_error(soc_true,soc_pred)),

"SOH_RMSE":
np.sqrt(mean_squared_error(soh_true,soh_pred)),

"RUL_RMSE":
np.sqrt(mean_squared_error(rul_true,rul_pred)),

"SOC_MAE":
mean_absolute_error(soc_true,soc_pred),

"SOH_MAE":
mean_absolute_error(soh_true,soh_pred),

"RUL_MAE":
mean_absolute_error(rul_true,rul_pred),

"SOC_R2":
r2_score(soc_true,soc_pred),

"SOH_R2":
r2_score(soh_true,soh_pred),

"RUL_R2":
r2_score(rul_true,rul_pred)

}

print(pd.DataFrame([results]))