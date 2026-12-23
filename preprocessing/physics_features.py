import numpy as np
import pandas as pd


def add_physics_features(df):
    """
    Add physics-informed features to the battery dataset.

    Required columns:
        voltage
        current
        temperature
        time
    """

    df = df.copy()

    # -------------------------
    # Time Difference
    # -------------------------
    dt = df["time"].diff().fillna(1)

    # -------------------------
    # Instantaneous Power
    # -------------------------
    df["Power"] = df["voltage"] * df["current"]

    # -------------------------
    # Cumulative Energy
    # -------------------------
    df["Energy"] = (df["Power"] * dt).cumsum()

    # -------------------------
    # Voltage Gradient
    # -------------------------
    df["dV_dt"] = df["voltage"].diff() / dt

    # -------------------------
    # Current Gradient
    # -------------------------
    df["dI_dt"] = df["current"].diff() / dt

    # -------------------------
    # Temperature Gradient
    # -------------------------
    df["dT_dt"] = df["temperature"].diff() / dt

    # -------------------------
    # Internal Resistance Estimate
    # -------------------------
    df["Resistance"] = (
        df["voltage"] /
        (np.abs(df["current"]) + 1e-6)
    )

    # -------------------------
    # Moving Average Voltage
    # -------------------------
    df["Voltage_MA"] = (
        df["voltage"]
        .rolling(window=10, min_periods=1)
        .mean()
    )

    # -------------------------
    # Moving Average Current
    # -------------------------
    df["Current_MA"] = (
        df["current"]
        .rolling(window=10, min_periods=1)
        .mean()
    )

    # Remove NaN / Inf
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.bfill(inplace=True)
    df.ffill(inplace=True)

    return df