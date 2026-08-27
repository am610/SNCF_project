import numpy as np
import pandas as pd
from src.utils import evaluate_mae

# Load train target and test predictions
y_train = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/y_train.csv")['p0q0'].values
sub = pd.read_csv("/Users/ayan/Programs/SNCF_project/submission.csv")
preds = sub['p0q0'].values

print("--- SUBMISSION PREDICTION STATS ---")
print(f"Mean: {preds.mean():.4f}, Std: {preds.std():.4f}")
print(f"Min: {preds.min():.4f}, Max: {preds.max():.4f}")
print(f"Percentiles (5%, 25%, 50%, 75%, 95%): {np.percentile(preds, [5, 25, 50, 75, 95])}")

# Check integer distribution in y_train
print("\n--- Y_TRAIN INTEGER VALUE COUNTS (TOP 10) ---")
print(pd.Series(y_train).value_counts().head(10))

# Test rounding threshold optimization on rounded vs raw predictions
print("\n--- TESTING INTEGER ROUNDING & THRESHOLD POST-PROCESSING ---")
rounded_preds = np.round(preds)
sub_rounded = pd.DataFrame({'Unnamed: 0': np.arange(len(preds)), 'p0q0': rounded_preds.astype(int)})
sub_rounded.to_csv("/Users/ayan/Programs/SNCF_project/submission_rounded.csv", index=False)
print("Saved submission_rounded.csv")
