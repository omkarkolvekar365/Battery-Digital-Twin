import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model


X_test=np.load("X_test.npy")
y_test=np.load("y_test.npy")

model=load_model(
"Q1_Battery_Digital_Twin.keras"
)

pred=model.predict(X_test)

soc_pred=pred[0].flatten()
soh_pred=pred[1].flatten()
rul_pred=pred[2].flatten()

soc_true=y_test[:,0]
soh_true=y_test[:,1]
rul_true=y_test[:,2]


# ==========================
# SOC
# ==========================

plt.figure(figsize=(10,5))

plt.plot(
soc_true[:1000],
label="True"
)

plt.plot(
soc_pred[:1000],
label="Predicted"
)

plt.title(
"SOC Prediction"
)

plt.legend()

plt.savefig(
"soc_prediction.png",
dpi=300,
bbox_inches="tight"
)

plt.close()


# ==========================
# SOH
# ==========================

plt.figure(figsize=(10,5))

plt.plot(
soh_true,
label="True"
)

plt.plot(
soh_pred,
label="Predicted"
)

plt.title(
"SOH Prediction"
)

plt.legend()

plt.savefig(
"soh_prediction.png",
dpi=300,
bbox_inches="tight"
)

plt.close()


# ==========================
# RUL
# ==========================

plt.figure(figsize=(10,5))

plt.plot(
rul_true,
label="True"
)

plt.plot(
rul_pred,
label="Predicted"
)

plt.title(
"RUL Prediction"
)

plt.legend()

plt.savefig(
"rul_prediction.png",
dpi=300,
bbox_inches="tight"
)

plt.close()

print("All figures saved")