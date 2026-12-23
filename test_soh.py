from data_loader import extract_discharge_cycles
from soh_calculator import calculate_soh


path = r"C:\Users\Administrator\OneDrive\Documents\Battery Digital Twin v2\Battery-Data-Set-main\B0005.mat"


df = extract_discharge_cycles(path)


soh = calculate_soh(df)


print(soh.head())


print("\nLast cycles:")

print(soh.tail())


print("\nSOH statistics")

print(soh["SOH"].describe())