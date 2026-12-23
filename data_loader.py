import scipy.io
import numpy as np
import pandas as pd


class BatteryDataLoader:

    def __init__(self, path):
        self.path = path

    def load(self):

        mat = scipy.io.loadmat(self.path)

        battery = mat[list(mat.keys())[-1]]

        return battery


def extract_discharge_cycles(mat_path):

    mat = scipy.io.loadmat(mat_path)

    battery = mat['B0005'] if 'B0005' in mat else \
              mat['B0006'] if 'B0006' in mat else \
              mat['B0007'] if 'B0007' in mat else \
              mat['B0018']

    cycles = battery[0, 0]['cycle'][0]

    records = []

    for cycle_num, cycle in enumerate(cycles):

        try:

            cycle_type = cycle['type'][0]

            if cycle_type != 'discharge':
                continue

            data = cycle['data'][0, 0]

            voltage = data['Voltage_measured'][0]
            current = data['Current_measured'][0]
            temp = data['Temperature_measured'][0]
            time = data['Time'][0]

            for i in range(len(voltage)):

                records.append([
                    cycle_num,
                    voltage[i],
                    current[i],
                    temp[i],
                    time[i]
                ])

        except:
            continue

    df = pd.DataFrame(
        records,
        columns=[
            'cycle',
            'voltage',
            'current',
            'temperature',
            'time'
        ]
    )

    return df