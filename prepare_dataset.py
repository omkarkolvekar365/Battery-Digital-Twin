import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler

from data_loader import extract_discharge_cycles
from soc_calculator import calculate_soc
from soh_calculator import calculate_soh
from rul_calculator import calculate_rul
from preprocessing.physics_features import add_physics_features



DATA_PATH = r"C:\Users\Administrator\OneDrive\Documents\Battery Digital Twin v2\Battery-Data-Set-main"



battery_files = [

    "B0005.mat",
    "B0006.mat",
    "B0007.mat",
    "B0018.mat"

]



all_data = []



for file in battery_files:


    print("Processing:", file)


    path = DATA_PATH + "\\" + file



    df = extract_discharge_cycles(path)



    # SOC

    df = calculate_soc(df)



    # SOH

    soh_df = calculate_soh(df)



    # RUL

    rul_df = calculate_rul(soh_df)



    # merge health information

    df = df.merge(

        rul_df[['cycle','SOH','RUL']],

        on='cycle',

        how='left'

    )

# -------------------------
# Physics-informed Features
# -------------------------
    df = add_physics_features(df)
    print("\nColumns after physics features:")
    print(df.columns.tolist())
# battery id

    df["battery"] = file.replace(".mat","")



    all_data.append(df)



# Combine all batteries

dataset = pd.concat(
    all_data,
    ignore_index=True
)



print("\nFinal Dataset")

print(dataset.head())

print(dataset.shape)



features = [

    'voltage',
    'current',
    'temperature',
    'SOC',

    # Physics-informed features
    'Power',
    'Energy',
    'dV_dt',
    'dI_dt',
    'dT_dt',
    'Resistance',
    'Voltage_MA',
    'Current_MA'

]


targets = [

    'SOC',
    'SOH',
    'RUL'

]



X = dataset[features].values
print("\nDataset Columns:")
print(dataset.columns.tolist())

y = dataset[targets].values



# scaling

scaler_X = MinMaxScaler()

scaler_y = MinMaxScaler()



X = scaler_X.fit_transform(X)

y = scaler_y.fit_transform(y)



np.save(
    "X_data.npy",
    X
)


np.save(
    "y_data.npy",
    y
)



dataset.to_csv(
    "battery_dataset.csv",
    index=False
)



print("\nSaved:")
print("X_data.npy")
print("y_data.npy")
print("battery_dataset.csv")


print(X.shape)

print(y.shape)