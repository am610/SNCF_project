import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from typing import List, Dict, Tuple, Any

class LGBMForecaster:
    """Optimized LightGBM model wrapper for MAE L1 loss."""
    def __init__(self, params: Dict[str, Any] = None):
        default_params = {
            'objective': 'regression_l1',
            'metric': 'mae',
            'n_estimators': 1500,
            'learning_rate': 0.04,
            'num_leaves': 95,
            'max_depth': -1,
            'min_child_samples': 20,
            'subsample': 0.85,
            'subsample_freq': 1,
            'colsample_bytree': 0.85,
            'reg_alpha': 0.05,
            'reg_lambda': 0.5,
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1
        }
        if params:
            default_params.update(params)
        self.params = default_params
        self.model = LGBMRegressor(**self.params)

    def fit(self, X_train, y_train, X_val, y_val, categorical_features=None, early_stopping_rounds=100):
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[]
        )
        return self

    def predict(self, X):
        return self.model.predict(X)


class XGBForecaster:
    """Optimized XGBoost model wrapper for MAE loss."""
    def __init__(self, params: Dict[str, Any] = None):
        default_params = {
            'objective': 'reg:absoluteerror',
            'eval_metric': 'mae',
            'n_estimators': 1500,
            'learning_rate': 0.04,
            'max_depth': 8,
            'subsample': 0.85,
            'colsample_bytree': 0.85,
            'reg_alpha': 0.05,
            'reg_lambda': 0.5,
            'tree_method': 'hist',
            'random_state': 42,
            'n_jobs': -1
        }
        if params:
            default_params.update(params)
        self.params = default_params
        self.model = XGBRegressor(**self.params)

    def fit(self, X_train, y_train, X_val, y_val, categorical_features=None, early_stopping_rounds=100):
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        return self

    def predict(self, X):
        return self.model.predict(X)


class CatBoostForecaster:
    """Optimized CatBoost model wrapper for MAE loss."""
    def __init__(self, params: Dict[str, Any] = None):
        default_params = {
            'loss_function': 'MAE',
            'eval_metric': 'MAE',
            'iterations': 1500,
            'learning_rate': 0.04,
            'depth': 7,
            'l2_leaf_reg': 2.0,
            'thread_count': -1,
            'random_seed': 42,
            'verbose': 0
        }
        if params:
            default_params.update(params)
        self.params = default_params
        self.model = CatBoostRegressor(**self.params)

    def fit(self, X_train, y_train, X_val, y_val, categorical_features=None, early_stopping_rounds=100):
        self.model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=early_stopping_rounds,
            verbose=False
        )
        return self

    def predict(self, X):
        return self.model.predict(X)
