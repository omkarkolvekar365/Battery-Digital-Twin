import numpy as np
import pandas as pd


def create_sequences(df, window=60):

    X = []
    y = []

    for battery in df.battery.unique():

        temp = df[df.battery == battery]

        features = temp[
            [
                "voltage",
                "current",
                "temperature",
                "SOC",
                "Power",
                "Energy",
                "dV_dt",
                "dI_dt",
                "dT_dt",
                "Resistance",
                "Voltage_MA",
                "Current_MA"
            ]
        ].values

        targets = temp[
            [
                "SOC",
                "SOH",
                "RUL"
            ]
        ].values

        for i in range(len(features) - window):

            X.append(
                features[i:i + window]
            )

            y.append(
                targets[i + window]
            )

    return np.array(X), np.array(y)