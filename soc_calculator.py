import numpy as np


def calculate_soc(df, capacity=2.0):

    df = df.copy()

    soc_list = []


    for cycle in df["cycle"].unique():

        cycle_data = df[df["cycle"] == cycle].copy()


        soc = 1.0


        previous_time = cycle_data.iloc[0]["time"]


        for _, row in cycle_data.iterrows():


            current_time = row["time"]


            dt = current_time - previous_time


            current = row["current"]


            # Convert current from A to Ah

            delta_soc = (abs(current) * dt) / (capacity * 3600)


            soc = soc - delta_soc


            if soc < 0:
                soc = 0


            soc_list.append(soc)


            previous_time = current_time



    df["SOC"] = np.array(soc_list)


    return df