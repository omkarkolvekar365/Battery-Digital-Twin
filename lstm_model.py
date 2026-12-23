import tensorflow as tf

from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.models import Model


def build_lstm_model(
        window_size=60,
        features=4
):

    # ============================================
    # Input Layer
    # ============================================

    inputs = Input(
        shape=(window_size, features)
    )

    # ============================================
    # LSTM Feature Extraction
    # ============================================

    x = LSTM(
        units=64,
        return_sequences=False
    )(inputs)

    # ============================================
    # Shared Dense Layer
    # ============================================

    x = Dense(
        128,
        activation="relu"
    )(x)

    x = Dropout(
        0.20
    )(x)

    # ============================================
    # SOC Output
    # ============================================

    soc = Dense(
        1,
        name="SOC"
    )(x)

    # ============================================
    # SOH Output
    # ============================================

    soh = Dense(
        1,
        name="SOH"
    )(x)

    # ============================================
    # RUL Output
    # ============================================

    rul = Dense(
        1,
        name="RUL"
    )(x)

    # ============================================
    # Build Model
    # ============================================

    model = Model(

        inputs=inputs,

        outputs=[

            soc,

            soh,

            rul

        ]

    )

    # ============================================
    # Compile Model
    # ============================================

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