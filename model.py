import tensorflow as tf

from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    Bidirectional,
    LSTM,
    Dense,
    Dropout,
    MultiHeadAttention,
    LayerNormalization,
    Add
)

from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2


def build_model(window_size=60, features=4):

    inputs = Input(shape=(window_size, features))

    # =====================================================
    # CNN Feature Extraction
    # =====================================================

    x = Conv1D(
        filters=64,
        kernel_size=3,
        padding="same",
        activation="relu",
        kernel_regularizer=l2(1e-4)
    )(inputs)

    x = MaxPooling1D(pool_size=2)(x)

    # =====================================================
    # First BiLSTM
    # =====================================================

    bilstm = Bidirectional(

        LSTM(
            64,
            return_sequences=True,
            dropout=0.2,
            recurrent_dropout=0.1
        )

    )(x)

    # =====================================================
    # Multi-Head Attention
    # =====================================================

    attention = MultiHeadAttention(

        num_heads=4,

        key_dim=32,

        dropout=0.1

    )

    attn = attention(
        bilstm,
        bilstm
    )

    # =====================================================
    # Residual Connection
    # =====================================================

    x = Add()([
        bilstm,
        attn
    ])

    x = LayerNormalization()(x)

    # =====================================================
    # Second BiLSTM
    # =====================================================

    x = Bidirectional(

        LSTM(
            32,
            dropout=0.2,
            recurrent_dropout=0.1
        )

    )(x)

    # =====================================================
    # Shared Representation
    # =====================================================

    shared = Dense(

        128,

        activation="relu",

        kernel_regularizer=l2(1e-4)

    )(x)

    shared = Dropout(0.30)(shared)

    # =====================================================
    # SOC Branch
    # =====================================================

    soc = Dense(

        64,

        activation="relu",

        kernel_regularizer=l2(1e-4)

    )(shared)

    soc = Dropout(0.20)(soc)

    soc_output = Dense(
        1,
        name="SOC"
    )(soc)

    # =====================================================
    # SOH Branch
    # =====================================================

    soh = Dense(

        64,

        activation="relu",

        kernel_regularizer=l2(1e-4)

    )(shared)

    soh = Dropout(0.20)(soh)

    soh_output = Dense(
        1,
        name="SOH"
    )(soh)

    # =====================================================
    # RUL Branch
    # =====================================================

    rul = Dense(

        128,

        activation="relu",

        kernel_regularizer=l2(1e-4)

    )(shared)

    rul = Dropout(0.30)(rul)

    rul = Dense(

        64,

        activation="relu",

        kernel_regularizer=l2(1e-4)

    )(rul)

    rul_output = Dense(
        1,
        name="RUL"
    )(rul)

    # =====================================================
    # Model
    # =====================================================

    model = Model(

        inputs=inputs,

        outputs=[

            soc_output,

            soh_output,

            rul_output

        ]

    )

    # =====================================================
    # Compile
    # =====================================================

    optimizer = tf.keras.optimizers.Adam(

        learning_rate=3e-4,

        clipnorm=1.0

    )

    model.compile(

        optimizer=optimizer,

        loss={

            "SOC": "mse",

            "SOH": "mse",

            "RUL": "mse"

        },

        loss_weights={

            "SOC": 1.3,

            "SOH": 1.3,

            "RUL": 1.0

        },

        metrics={

            "SOC": ["mae"],

            "SOH": ["mae"],

            "RUL": ["mae"]

        }

    )

    return model