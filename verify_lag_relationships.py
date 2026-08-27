import pandas as pd
import numpy as np

def verify_lags():
    X_train = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/x_train.csv")
    y_train = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/y_train.csv")
    X_train['p0q0'] = y_train['p0q0']

    # Test 1: Check p0q1 (if we look at p0q2, p0q3, p0q4 for a train)
    print("Checking train-level station sequence for train 0 (VBXNMF)...")
    sub = X_train[X_train['train'] == 'VBXNMF'].sort_values('arret')
    print(sub[['arret', 'gare', 'p0q4', 'p0q3', 'p0q2', 'p0q0']])

    # Test 2: Can we find p0q1 by looking at the target p0q0 of previous stop (s-1)?
    # For stop arret i, previous stop is arret i-1 (or index i-1 for the same train).
    sub['p0q0_lag1'] = sub['p0q0'].shift(1)
    sub['p0q0_lag2'] = sub['p0q0'].shift(2)
    sub['p0q0_lag3'] = sub['p0q0'].shift(3)
    sub['p0q0_lag4'] = sub['p0q0'].shift(4)

    print("\nComparing shifted targets vs p0q2, p0q3, p0q4:")
    print(sub[['arret', 'p0q0', 'p0q0_lag1', 'p0q0_lag2', 'p0q2', 'p0q0_lag3', 'p0q3', 'p0q0_lag4', 'p0q4']])

    # Check across many trains
    print("\nTesting exact match of shift(2) with p0q2 across 1000 trains...")
    sample_trains = X_train['train'].unique()[:1000]
    sub_all = X_train[X_train['train'].isin(sample_trains)].sort_values(['train', 'arret'])
    sub_all['target_lag2'] = sub_all.groupby('train')['p0q0'].shift(2)
    valid = sub_all.dropna(subset=['target_lag2', 'p0q2'])
    match_rate = (valid['target_lag2'] == valid['p0q2']).mean()
    print(f"Match rate between groupby('train')['p0q0'].shift(2) and p0q2: {match_rate*100:.2f}%")

if __name__ == "__main__":
    verify_lags()
