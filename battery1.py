import scipy.io
import numpy as np
import pandas as pd



mat = scipy.io.loadmat("C:\Users\Administrator\OneDrive\Documents\Battery Digital Twin v2\Battery-Data-Set-main\B0005.mat")

battery = mat[list(mat.keys())[-1]]

print(battery)