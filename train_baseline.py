import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler

from sequence_generator_v2 import create_sequences

from cnn_lstm_model import build_cnn_lstm_model
# from gru_model import build_gru_model
# from cnn_lstm_model import build_cnn_lstm_model


MODEL_NAME = "CNN_LSTM"


df = pd.read_csv(
    "battery_dataset.csv"
)

train = df[
    df.battery.isin(
        ["B0005","B0006","B0007"]
    )
]

test = df[
    df.battery=="B0018"
]


X_train,y_train=create_sequences(train)
X_test,y_test=create_sequences(test)


scaler = MinMaxScaler()

y_train = scaler.fit_transform(y_train)
y_test = scaler.transform(y_test)


model = build_cnn_lstm_model()

history = model.fit(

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

    epochs=30,
    batch_size=64

)

model.save(
    f"{MODEL_NAME}.keras"
)