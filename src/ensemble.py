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
        """
        Finds non-negative weights summing to 1 that minimize MAE.
        Args:
            oof_preds: List of OOF prediction arrays [pred_lgb, pred_xgb, pred_cat]
            y_true: True target values array
        """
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
        """Applies learned ensemble weights to test predictions."""
        if self.weights is None:
            raise ValueError("EnsembleOptimizer must be fit before calling predict.")
        blend = np.zeros_like(test_preds[0], dtype=np.float64)
        for w, pred in zip(self.weights, test_preds):
            blend += w * pred
        return blend
