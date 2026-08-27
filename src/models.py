import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from typing import List, Dict, Tuple, Any

class LGBMForecaster:
    """LightGBM model wrapper optimized for MAE L1 loss."""
    def __init__(self, params: Dict[str, Any] = None):
        default_params = {
            'objective': 'regression_l1',
            'metric': 'mae',
            'n_estimators': 1200,
            'learning_rate': 0.05,
            'num_leaves': 63,
            'max_depth': -1,
            'min_child_samples': 30,
            'subsample': 0.8,
            'subsample_freq': 1,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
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
    """XGBoost model wrapper optimized for MAE absolute error loss."""
    def __init__(self, params: Dict[str, Any] = None):
        default_params = {
            'objective': 'reg:absoluteerror',
            'eval_metric': 'mae',
            'n_estimators': 1200,
            'learning_rate': 0.05,
            'max_depth': 8,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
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
    """CatBoost model wrapper optimized for MAE loss."""
    def __init__(self, params: Dict[str, Any] = None):
        default_params = {
            'loss_function': 'MAE',
            'eval_metric': 'MAE',
            'iterations': 1200,
            'learning_rate': 0.05,
            'depth': 7,
            'l2_leaf_reg': 3.0,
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
