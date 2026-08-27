import pandas as pd
import numpy as np

def eda():
    train_path = "/Users/ayan/Programs/SNCF_project/data/x_train.csv"
    y_path = "/Users/ayan/Programs/SNCF_project/data/y_train.csv"
    test_path = "/Users/ayan/Programs/SNCF_project/data/x_test.csv"
    sample_path = "/Users/ayan/Programs/SNCF_project/data/y_sample.csv"

    print("Loading data...")
    X_train = pd.read_csv(train_path)
    y_train = pd.read_csv(y_path)
    X_test = pd.read_csv(test_path)
    y_sample = pd.read_csv(sample_path)

    print("\n--- DATA SHAPES ---")
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_sample shape: {y_sample.shape}")

    print("\n--- X_TRAIN HEAD ---")
    print(X_train.head(10))

    print("\n--- X_TEST HEAD ---")
    print(X_test.head(10))

    print("\n--- Y_TRAIN HEAD & SUMMARY ---")
    print(y_train.head(10))
    print(y_train.describe())

    print("\n--- X_TRAIN COLUMNS & MISSING VALUES ---")
    print(X_train.isnull().sum())

    print("\n--- X_TEST COLUMNS & MISSING VALUES ---")
    print(X_test.isnull().sum())

    print("\n--- X_TRAIN DATA TYPES ---")
    print(X_train.dtypes)

    print("\n--- X_TEST DATA TYPES ---")
    print(X_test.dtypes)

    print("\n--- UNIQUE COUNTS IN X_TRAIN ---")
    for col in X_train.columns:
        print(f"{col}: {X_train[col].nunique()} unique values")

    print("\n--- UNIQUE COUNTS IN X_TEST ---")
    for col in X_test.columns:
        print(f"{col}: {X_test[col].nunique()} unique values")

    print("\n--- DATE RANGES ---")
    if 'date' in X_train.columns:
        print(f"X_train date range: {X_train['date'].min()} to {X_train['date'].max()}")
        print(f"X_test date range: {X_test['date'].min()} to {X_test['date'].max()}")

    print("\n--- COLUMNS DIFFERENCE (X_test vs X_train) ---")
    diff_cols = set(X_test.columns) - set(X_train.columns)
    print(f"Extra columns in X_test: {diff_cols}")

if __name__ == "__main__":
    eda()
