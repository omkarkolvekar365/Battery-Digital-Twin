import numpy as np
import pandas as pd


def calculate_soh(df):

    cycle_capacity = []


    for cycle in df["cycle"].unique():

        cycle_data = df[df["cycle"] == cycle]


        current = cycle_data["current"].values
        time = cycle_data["time"].values


        capacity = np.sum(
            abs(current[:-1]) *
            np.diff(time)
        ) / 3600


        cycle_capacity.append(
            [cycle, capacity]
        )


    capacity_df = pd.DataFrame(
        cycle_capacity,
        columns=[
            "cycle",
            "capacity_Ah"
        ]
    )


    initial_capacity = capacity_df["capacity_Ah"].max()


    capacity_df["SOH"] = (
        capacity_df["capacity_Ah"]
        /
        initial_capacity
    )


    return capacity_df