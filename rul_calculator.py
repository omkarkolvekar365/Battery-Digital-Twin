import pandas as pd



def calculate_rul(soh_df):


    df = soh_df.copy()


    max_cycle = df["cycle"].max()


    df["RUL"] = (
        max_cycle -
        df["cycle"]
    )


    return df