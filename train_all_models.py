import os
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

from sequence_generator_v2 import create_sequences

from lstm_model import build_lstm_model
from gru_model import build_gru_model
from cnn_lstm_model import build_cnn_lstm_model
from model import build_model


# ==========================================================
# Create Results Folder
# ==========================================================

os.makedirs("results", exist_ok=True)


# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 60)
print("Loading Dataset")
print("=" * 60)

df = pd.read_csv("battery_dataset.csv")

train = df[df["battery"].isin([
    "B0005",
    "B0006",
    "B0007"
])]

test = df[df["battery"] == "B0018"]

print(f"Training Samples : {len(train)}")
print(f"Testing Samples  : {len(test)}")


# ==========================================================
# Sequence Generation
# ==========================================================

print("\nCreating Sequences...")

X_train, y_train = create_sequences(train)
X_test, y_test = create_sequences(test)

print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)

num_features = X_train.shape[2]

print("Detected Features :", num_features)


# ==========================================================
# Normalize Targets
# ==========================================================

target_scaler = MinMaxScaler()

y_train = target_scaler.fit_transform(y_train)
y_test = target_scaler.transform(y_test)


# ==========================================================
# Save Target Scaler
# ==========================================================

joblib.dump(
    target_scaler,
    "results/target_scaler.pkl"
)

print("Target scaler saved.")


# ==========================================================
# Save Train/Test Arrays
# ==========================================================

np.save("X_train.npy", X_train)
np.save("y_train.npy", y_train)

np.save("X_test.npy", X_test)
np.save("y_test.npy", y_test)


# ==========================================================
# Models
# ==========================================================

models = {

    "LSTM": build_lstm_model(features=num_features),

    "GRU": build_gru_model(features=num_features),

    "CNN_LSTM": build_cnn_lstm_model(features=num_features),

    "Proposed": build_model(features=num_features)

}


# ==========================================================
# Train All Models
# ==========================================================

for name, model in models.items():

    print("\n" + "=" * 60)
    print(f"Training {name}")
    print("=" * 60)

    # --------------------------------------------
    # Fresh callbacks for every model
    # --------------------------------------------

    early_stop = EarlyStopping(

        monitor="val_loss",

        patience=10,

        restore_best_weights=True,

        verbose=1

    )

    reduce_lr = ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=5,

        min_lr=1e-6,

        verbose=1

    )

    checkpoint = ModelCheckpoint(

        filepath=f"results/{name}_best.keras",

        monitor="val_loss",

        save_best_only=True,

        save_weights_only=False,

        verbose=1

    )

    # --------------------------------------------
    # Train
    # --------------------------------------------

    history = model.fit(

        X_train,

        [

            y_train[:, 0],

            y_train[:, 1],

            y_train[:, 2]

        ],

        validation_data=(

            X_test,

            [

                y_test[:, 0],

                y_test[:, 1],

                y_test[:, 2]

            ]

        ),

        epochs=50,

        batch_size=64,

        callbacks=[

            early_stop,

            reduce_lr,

            checkpoint

        ],

        verbose=1

    )

    # --------------------------------------------
    # Save Final Model
    # --------------------------------------------

    model.save(

        f"results/{name}.keras"

    )

    # --------------------------------------------
    # Save History
    # --------------------------------------------

    pd.DataFrame(

        history.history

    ).to_csv(

        f"results/{name}_history.csv",

        index=False

    )

    print(f"{name} Training Complete")



print("\n")
print("=" * 60)
print("ALL MODELS TRAINED SUCCESSFULLY")
print("=" * 60)