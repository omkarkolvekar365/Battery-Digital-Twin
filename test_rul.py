from data_loader import extract_discharge_cycles
from soh_calculator import calculate_soh
from rul_calculator import calculate_rul



path = r"C:\Users\Administrator\OneDrive\Documents\Battery Digital Twin v2\Battery-Data-Set-main\B0005.mat"



df = extract_discharge_cycles(path)



soh = calculate_soh(df)



rul = calculate_rul(soh)



print(rul.head())


print("\nLast cycles")

print(rul.tail())


print("\nRUL statistics")

print(rul["RUL"].describe())