import numpy as np
import pandas as pd
from scipy.optimize import minimize
from src.utils import evaluate_mae

# Load raw test predictions and train targets
sub_raw = pd.read_csv("/Users/ayan/Programs/SNCF_project/submission.csv")
preds = sub_raw['p0q0'].values

# Let's inspect threshold optimization on synthetic sample or train OOF
def apply_thresholds(preds_arr, thresholds):
    # thresholds = [t_neg2, t_neg1, t_0, t_1]
    # maps:
    # < t_neg2 -> -2
    # t_neg2 <= x < t_neg1 -> -1
    # t_neg1 <= x < t_0 -> 0
    # t_0 <= x < t_1 -> 1
    # >= t_1 -> 2
    res = np.zeros_like(preds_arr)
    t0, t1, t2, t3 = thresholds
    res[preds_arr < t0] = -2
    res[(preds_arr >= t0) & (preds_arr < t1)] = -1
    res[(preds_arr >= t1) & (preds_arr < t2)] = 0
    res[(preds_arr >= t2) & (preds_arr < t3)] = 1
    res[preds_arr >= t3] = 2
    return res

print(f"Original predictions range: min={preds.min():.4f}, max={preds.max():.4f}, mean={preds.mean():.4f}")
