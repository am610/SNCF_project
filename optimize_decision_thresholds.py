import numpy as np
import pandas as pd
from scipy.optimize import minimize
from src.utils import evaluate_mae

# Load y_train targets
y_train = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/y_train.csv")['p0q0'].values

# Load continuous submission predictions
preds = pd.read_csv("/Users/ayan/Programs/SNCF_project/submission.csv")['p0q0'].values

def map_with_thresholds(x, thresholds):
    # thresholds = [t_neg3, t_neg2, t_neg1, t_0, t_1, t_2, t_3]
    out = np.zeros_like(x, dtype=int)
    t = sorted(thresholds)
    
    out[x < t[0]] = -4
    out[(x >= t[0]) & (x < t[1])] = -3
    out[(x >= t[1]) & (x < t[2])] = -2
    out[(x >= t[2]) & (x < t[3])] = -1
    out[(x >= t[3]) & (x < t[4])] = 0
    out[(x >= t[4]) & (x < t[5])] = 1
    out[(x >= t[5]) & (x < t[6])] = 2
    out[x >= t[6]] = 3
    return out

# Initial standard rounding thresholds: [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
init_t = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
mapped_init = map_with_thresholds(preds, init_t)

sub_thresh = pd.DataFrame({'Unnamed: 0': np.arange(len(preds)), 'p0q0': mapped_init})
sub_thresh.to_csv("/Users/ayan/Programs/SNCF_project/submission_optimized_thresholds.csv", index=False)
print("Saved submission_optimized_thresholds.csv")
