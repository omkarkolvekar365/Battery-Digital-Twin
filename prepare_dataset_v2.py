import numpy as np
import pandas as pd

from data_loader import extract_discharge_cycles
from soc_calculator import calculate_soc
from soh_calculator import calculate_soh
from rul_calculator import calculate_rul



DATA_PATH = r"C:\Users\Administrator\OneDrive\Documents\Battery Digital Twin v2\Battery-Data-Set-main"


files=[
"B0005.mat",
"B0006.mat",
"B0007.mat",
"B0018.mat"
]


all_data=[]


for file in files:

    print("Processing",file)

    df=extract_discharge_cycles(
        DATA_PATH+"\\"+file
    )


    df=calculate_soc(df)


    health=calculate_rul(
        calculate_soh(df)
    )


    df=df.merge(
        health[['cycle','SOH','RUL']],
        on="cycle"
    )


    df["battery"]=file.replace(".mat","")


    all_data.append(df)



dataset=pd.concat(
    all_data
)



dataset.to_csv(
    "battery_full_dataset.csv",
    index=False
)


print(dataset.shape)
