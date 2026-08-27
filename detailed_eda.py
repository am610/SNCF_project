import pandas as pd
import numpy as np

def detailed_eda():
    X_train = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/x_train.csv")
    y_train = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/y_train.csv")
    X_test = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/x_test.csv")
    y_sample = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/y_sample.csv")

    print("--- Y_SAMPLE HEAD ---")
    print(y_sample.head())

    print("\n--- SAMPLE SUBMISSION COLUMNS & INDEX ---")
    print(y_sample.columns.tolist())

    print("\n--- TRAIN CODES OVERLAP ---")
    trains_in_train = set(X_train['train'].unique())
    trains_in_test = set(X_test['train'].unique())
    overlap = trains_in_train.intersection(trains_in_test)
    print(f"Unique trains in train set: {len(trains_in_train)}")
    print(f"Unique trains in test set: {len(trains_in_test)}")
    print(f"Overlap of train codes: {len(overlap)} ({len(overlap)/len(trains_in_test)*100:.2f}% of test trains seen in train)")

    print("\n--- GARE CODES OVERLAP ---")
    gares_in_train = set(X_train['gare'].unique())
    gares_in_test = set(X_test['gare'].unique())
    g_overlap = gares_in_train.intersection(gares_in_test)
    print(f"Unique gares in train set: {len(gares_in_train)}")
    print(f"Unique gares in test set: {len(gares_in_test)}")
    print(f"Gares in test not in train: {gares_in_test - gares_in_train}")

    print("\n--- ARRET DISTRIBUTION ---")
    print("Train arret values:", sorted(X_train['arret'].unique()))
    print("Test arret values:", sorted(X_test['arret'].unique()))

    print("\n--- INSPECT SINGLE TRAIN ON A SINGLE DATE IN TRAIN SET ---")
    sample_date = X_train['date'].iloc[0]
    sample_train = X_train['train'].iloc[0]
    sub = X_train[(X_train['date'] == sample_date) & (X_train['train'] == sample_train)].sort_values('arret')
    print(f"Date: {sample_date}, Train: {sample_train}")
    print(sub[['arret', 'gare', 'p2q0', 'p3q0', 'p4q0', 'p0q2', 'p0q3', 'p0q4']])

if __name__ == "__main__":
    detailed_eda()
