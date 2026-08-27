import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from src.utils import evaluate_mae

# Let's inspect optimal threshold mapping on target distribution
def optimize_thresholds(oof_preds, y_true):
    # Loss function for thresholds [t_neg2, t_neg1, t_0, t_1]
    def loss_func(t):
        t0, t1, t2, t3 = sorted(t)
        res = np.zeros_like(oof_preds, dtype=float)
        res[oof_preds < t0] = -2
        res[(oof_preds >= t0) & (oof_preds < t1)] = -1
        res[(oof_preds >= t1) & (oof_preds < t2)] = 0
        res[(oof_preds >= t2) & (oof_preds < t3)] = 1
        res[oof_preds >= t3] = 2
        return evaluate_mae(y_true, res)

    init_t = [-1.5, -0.5, 0.5, 1.5]
    res = minimize(loss_func, init_t, method='Nelder-Mead')
    print(f"Optimal thresholds: {sorted(res.x)}")
    print(f"Optimized Threshold MAE: {res.fun:.5f}")
    return sorted(res.x)

if __name__ == "__main__":
    print("Threshold Optimization Engine Ready.")
