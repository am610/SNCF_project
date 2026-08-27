import numpy as np
from scipy.optimize import minimize
from typing import List, Tuple
from src.utils import evaluate_mae

class EnsembleOptimizer:
    """
    Finds optimal convex blending weights for multiple model predictions
    to minimize Mean Absolute Error (MAE).
    """
    def __init__(self):
        self.weights = None

    def fit(self, oof_preds: List[np.ndarray], y_true: np.ndarray) -> np.ndarray:
        n_models = len(oof_preds)

        def loss_func(weights):
            weights = np.array(weights)
            weights = weights / np.sum(weights)
            blend = np.zeros_like(y_true, dtype=np.float64)
            for w, pred in zip(weights, oof_preds):
                blend += w * pred
            return evaluate_mae(y_true, blend)

        init_weights = [1.0 / n_models] * n_models
        bounds = [(0.0, 1.0)] * n_models
        constraints = ({'type': 'eq', 'fun': lambda w: 1.0 - np.sum(w)})

        res = minimize(loss_func, init_weights, method='SLSQP', bounds=bounds, constraints=constraints)
        self.weights = res.x / np.sum(res.x)
        print(f"[EnsembleOptimizer] Optimal weights: {dict(enumerate(np.round(self.weights, 4)))}")
        print(f"[EnsembleOptimizer] Optimized Ensemble OOF MAE: {res.fun:.5f}")
        return self.weights

    def predict(self, test_preds: List[np.ndarray]) -> np.ndarray:
        if self.weights is None:
            raise ValueError("EnsembleOptimizer must be fit before calling predict.")
        blend = np.zeros_like(test_preds[0], dtype=np.float64)
        for w, pred in zip(self.weights, test_preds):
            blend += w * pred
        return blend


class ThresholdOptimizer:
    """
    Optimizes asymmetric decision boundaries [t_neg3, t_neg2, t_neg1, t_0, t_1, t_2]
    to map continuous float predictions to discrete integer targets {-3, -2, -1, 0, 1, 2, 3}.
    """
    def __init__(self):
        self.thresholds = None

    def map_predictions(self, preds: np.ndarray, thresholds: List[float]) -> np.ndarray:
        t = sorted(thresholds)
        out = np.zeros_like(preds, dtype=float)
        out[preds < t[0]] = -3
        out[(preds >= t[0]) & (preds < t[1])] = -2
        out[(preds >= t[1]) & (preds < t[2])] = -1
        out[(preds >= t[2]) & (preds < t[3])] = 0
        out[(preds >= t[3]) & (preds < t[4])] = 1
        out[(preds >= t[4]) & (preds < t[5])] = 2
        out[preds >= t[5]] = 3
        return out

    def fit(self, oof_preds: np.ndarray, y_true: np.ndarray) -> List[float]:
        def loss_func(t):
            mapped = self.map_predictions(oof_preds, t)
            return evaluate_mae(y_true, mapped)

        init_t = [-2.5, -1.5, -0.5, 0.45, 1.5, 2.5]
        res = minimize(loss_func, init_t, method='Nelder-Mead')
        self.thresholds = sorted(res.x)
        print(f"[ThresholdOptimizer] Optimal decision thresholds: {np.round(self.thresholds, 4)}")
        print(f"[ThresholdOptimizer] Post-Processed OOF MAE: {res.fun:.5f}")
        return self.thresholds

    def transform(self, test_preds: np.ndarray) -> np.ndarray:
        if self.thresholds is None:
            return np.round(test_preds)
        return self.map_predictions(test_preds, self.thresholds)
