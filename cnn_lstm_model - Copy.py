import tensorflow as tf

from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.models import Model


def build_cnn_lstm_model(
        window_size=60,
        features=4
):

    inputs = Input(
        shape=(window_size, features)
    )

    # CNN Feature Extraction
    x = Conv1D(
        filters=64,
        kernel_size=3,
        activation="relu",
        padding="same"
    )(inputs)

    x = MaxPooling1D(
        pool_size=2
    )(x)

    # LSTM
    x = LSTM(
        64,
        return_sequences=False
    )(x)

    # Dense Layer
    x = Dense(
        128,
        activation="relu"
    )(x)

    x = Dropout(
        0.2
    )(x)

    # Output Heads
    soc = Dense(
        1,
        name="SOC"
    )(x)

    soh = Dense(
        1,
        name="SOH"
    )(x)

    rul = Dense(
        1,
        name="RUL"
    )(x)

    # Model
    model = Model(
        inputs=inputs,
        outputs=[soc, soh, rul]
    )

    # Compile
    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=3e-4,
            clipnorm=1.0
        ),

        loss={
            "SOC": "mse",
            "SOH": "mse",
            "RUL": "mse"
        },

        metrics={
            "SOC": ["mae"],
            "SOH": ["mae"],
            "RUL": ["mae"]
        }

    )

    return model