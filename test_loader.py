from data_loader import extract_discharge_cycles


path = r"C:\Users\Administrator\OneDrive\Documents\Battery Digital Twin v2\Battery-Data-Set-main\B0005.mat"


df = extract_discharge_cycles(path)


print(df.head())

print("\nDataset Shape:")
print(df.shape)