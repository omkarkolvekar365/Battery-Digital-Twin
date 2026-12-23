import numpy as np

from sequence_generator import create_sequences



X = np.load(
    "X_data.npy"
)


y = np.load(
    "y_data.npy"
)



X_seq, y_seq = create_sequences(
    X,
    y,
    window_size=60
)



np.save(
    "X_seq.npy",
    X_seq
)


np.save(
    "y_seq.npy",
    y_seq
)



print("Sequence Created")

print(X_seq.shape)

print(y_seq.shape)