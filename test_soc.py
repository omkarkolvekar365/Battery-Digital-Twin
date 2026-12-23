from data_loader import extract_discharge_cycles
from soc_calculator import calculate_soc


path = r"C:\Users\Administrator\OneDrive\Documents\Battery Digital Twin v2\Battery-Data-Set-main\B0005.mat"



df = extract_discharge_cycles(path)


df = calculate_soc(df)


print(df.head())


print(df[['SOC']].describe())