import os
import numpy as np
import pandas as pd
from typing import List, Tuple, Generator

def evaluate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculates Mean Absolute Error (MAE)."""
    return float(np.mean(np.abs(y_true - y_pred)))

class TimeBasedCVSplitter:
    """
    Chronological (Out-of-Time) Expanding Window Cross-Validation Splitter.
    Ensures validation folds are strictly future relative to training folds,
    directly mimicking real-world deployment and the test set evaluation structure.
    """
    def __init__(self, n_splits: int = 5, min_train_ratio: float = 0.5):
        self.n_splits = n_splits
        self.min_train_ratio = min_train_ratio

    def split(self, df: pd.DataFrame, date_col: str = 'date_dt') -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generates train and validation index arrays chronologically.
        """
        unique_dates = np.sort(df[date_col].unique())
        n_dates = len(unique_dates)
        min_train_idx = int(n_dates * self.min_train_ratio)
        val_block_size = (n_dates - min_train_idx) // self.n_splits

        for fold in range(self.n_splits):
            train_end_idx = min_train_idx + fold * val_block_size
            val_end_idx = train_end_idx + val_block_size if fold < self.n_splits - 1 else n_dates

            train_dates = unique_dates[:train_end_idx]
            val_dates = unique_dates[train_end_idx:val_end_idx]

            train_mask = df[date_col].isin(train_dates)
            val_mask = df[date_col].isin(val_dates)

            train_indices = np.where(train_mask)[0]
            val_indices = np.where(val_mask)[0]

            yield train_indices, val_indices

def save_submission(predictions: np.ndarray, output_path: str = "/Users/ayan/Programs/SNCF_project/submission.csv"):
    """
    Formats and saves final test set predictions matching y_sample.csv format.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sub = pd.DataFrame({
        'Unnamed: 0': np.arange(len(predictions)),
        'p0q0': predictions
    })
    sub.to_csv(output_path, index=False)
    print(f"[Utils] Successfully saved submission to {output_path} ({len(sub)} rows).")
    return sub

def validate_submission(output_path: str = "/Users/ayan/Programs/SNCF_project/submission.csv", expected_len: int = 20657) -> bool:
    """
    Verifies that the generated submission CSV conforms strictly to ENS Challenge requirements.
    """
    if not os.path.exists(output_path):
        print(f"[ERROR] Submission file {output_path} does not exist!")
        return False

    df_sub = pd.read_csv(output_path)
    if len(df_sub) != expected_len:
        print(f"[ERROR] Expected {expected_len} rows, got {len(df_sub)}")
        return False

    if list(df_sub.columns) != ['Unnamed: 0', 'p0q0']:
        print(f"[ERROR] Invalid columns: {df_sub.columns.tolist()}")
        return False

    if df_sub['p0q0'].isnull().sum() > 0:
        print("[ERROR] Submission contains NaN target values!")
        return False

    print(f"[Utils] Submission validation PASSED! Sample head:\n{df_sub.head()}")
    return True
