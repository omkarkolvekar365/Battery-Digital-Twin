import numpy as np

from sklearn.model_selection import train_test_split

from model import build_model



X = np.load(
    "X_seq.npy"
)


y = np.load(
    "y_seq.npy"
)



X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42

)



model = build_model()



model.summary()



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


    epochs=50,

    batch_size=64

)



model.save(
    "battery_digital_twin_model.keras"
)



print("MODEL SAVED")