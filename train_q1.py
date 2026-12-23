import pandas as pd
import numpy as np

from sequence_generator_v2 import create_sequences
from model import build_model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

df=pd.read_csv(
"battery_dataset.csv"
)



train=df[
df.battery.isin(
[
"B0005",
"B0006",
"B0007"
]
)
]


test=df[
df.battery=="B0018"
]



X_train,y_train=create_sequences(train)

X_test,y_test=create_sequences(test)

from sklearn.preprocessing import MinMaxScaler

target_scaler = MinMaxScaler()

y_train = target_scaler.fit_transform(y_train)
y_test = target_scaler.transform(y_test)

# Save scaler for evaluation/dashboard
np.save("target_min.npy", target_scaler.data_min_)
np.save("target_max.npy", target_scaler.data_max_)



np.save(
"X_test.npy",
X_test
)

np.save(
"y_test.npy",
y_test
)



print("Train:",X_train.shape)

print("Test:",X_test.shape)



model=build_model()
checkpoint = ModelCheckpoint(
    "results/Proposed.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)



history=model.fit(

X_train,

[
y_train[:,0],
y_train[:,1],
y_train[:,2]
],


validation_data=(

X_test,

[
y_test[:,0],
y_test[:,1],
y_test[:,2]
]

),


epochs=50,

batch_size=64,
callbacks=[checkpoint, early_stop]

)



model.save(
"Q1_Battery_Digital_Twin.keras"
)


print("MODEL SAVED")