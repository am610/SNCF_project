import pandas as pd
import numpy as np

def explore():
    X_train = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/x_train.csv")
    y_train = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/y_train.csv")
    X_train['p0q0'] = y_train['p0q0']

    # Let's inspect multiple trains and dates
    print("Checking p2q0 vs previous trains at same gare and date...")
    # Select a date and a gare with many trains
    d = X_train['date'].iloc[0]
    g = X_train['gare'].iloc[0]

    df_sg = X_train[(X_train['date'] == d) & (X_train['gare'] == g)].copy()
    print(f"Station {g} on date {d}: {len(df_sg)} trains")
    df_sg['p0q0_lag1_train'] = df_sg['p0q0'].shift(1)
    df_sg['p0q0_lag2_train'] = df_sg['p0q0'].shift(2)
    df_sg['p0q0_lag3_train'] = df_sg['p0q0'].shift(3)
    df_sg['p0q0_lag4_train'] = df_sg['p0q0'].shift(4)

    print(df_sg[['train', 'arret', 'p0q0', 'p0q0_lag2_train', 'p2q0', 'p0q0_lag3_train', 'p3q0', 'p0q0_lag4_train', 'p4q0']].head(15))

    match_p2 = (df_sg['p0q0_lag2_train'] == df_sg['p2q0']).mean()
    match_p3 = (df_sg['p0q0_lag3_train'] == df_sg['p3q0']).mean()
    match_p4 = (df_sg['p0q0_lag4_train'] == df_sg['p4q0']).mean()
    print(f"\nFor station {g} on {d}:")
    print(f"Match p2q0 with shift(2): {match_p2*100:.2f}%")
    print(f"Match p3q0 with shift(3): {match_p3*100:.2f}%")
    print(f"Match p4q0 with shift(4): {match_p4*100:.2f}%")

if __name__ == "__main__":
    explore()
