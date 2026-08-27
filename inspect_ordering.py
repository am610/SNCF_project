import pandas as pd
import numpy as np

def inspect_ordering():
    X_train = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/x_train.csv")
    y_train = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/y_train.csv")
    X_train['p0q0'] = y_train['p0q0']

    print("--- SAMPLE DATE & GARE ---")
    d0 = X_train['date'].iloc[0]
    g0 = X_train['gare'].iloc[0]

    sub = X_train[(X_train['date'] == d0) & (X_train['gare'] == g0)].copy()
    print(f"Number of rows for date {d0} and gare {g0}: {len(sub)}")
    print(sub[['train', 'arret', 'p2q0', 'p3q0', 'p4q0', 'p0q2', 'p0q3', 'p0q4', 'p0q0']].head(15))

if __name__ == "__main__":
    inspect_ordering()
