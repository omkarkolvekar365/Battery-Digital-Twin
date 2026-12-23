import tensorflow as tf

from tensorflow.keras.layers import (
    Input,
    GRU,
    Dense,
    Dropout
)

from tensorflow.keras.models import Model


def build_gru_model(
        window_size=60,
        features=4
):

    # =====================================================
    # Input Layer
    # =====================================================

    inputs = Input(
        shape=(window_size, features)
    )

    # =====================================================
    # GRU Feature Extraction
    # =====================================================

    x = GRU(
        64,
        return_sequences=False
    )(inputs)

    # =====================================================
    # Shared Dense Layer
    # =====================================================

    x = Dense(
        128,
        activation="relu"
    )(x)

    x = Dropout(
        0.20
    )(x)

    # =====================================================
    # SOC Branch
    # =====================================================

    soc = Dense(
        1,
        name="SOC"
    )(x)

    # =====================================================
    # SOH Branch
    # =====================================================

    soh = Dense(
        1,
        name="SOH"
    )(x)

    # =====================================================
    # RUL Branch
    # =====================================================

    rul = Dense(
        1,
        name="RUL"
    )(x)

    # =====================================================
    # Model
    # =====================================================

    model = Model(

        inputs=inputs,

        outputs=[
            soc,
            soh,
            rul
        ]

    )

    # =====================================================
    # Compile
    # =====================================================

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

        loss_weights={

            "SOC": 1.0,

            "SOH": 1.0,

            "RUL": 1.0

        },

        metrics={

            "SOC": ["mae"],

            "SOH": ["mae"],

            "RUL": ["mae"]

        }

    )

    return model