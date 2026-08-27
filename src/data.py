import os
import pandas as pd
import numpy as np

class DataLoader:
    """
    DataLoader for SNCF Transilien Waiting Time Forecasting (ENS Challenge 166).
    Handles reading raw dataset CSV files, memory optimization, and dataset alignment.
    """
    def __init__(self, data_dir: str = "/Users/ayan/Programs/SNCF_project/data"):
        self.data_dir = data_dir
        self.x_train_path = os.path.join(data_dir, "x_train.csv")
        self.y_train_path = os.path.join(data_dir, "y_train.csv")
        self.x_test_path = os.path.join(data_dir, "x_test.csv")
        self.y_sample_path = os.path.join(data_dir, "y_sample.csv")

    def optimize_memory(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimizes numerical data types to reduce RAM footprint."""
        for col in df.columns:
            col_type = df[col].dtype
            if col_type == 'float64':
                df[col] = df[col].astype('float32')
            elif col_type == 'int64':
                c_min, c_max = df[col].min(), df[col].max()
                if c_min >= 0 and c_max <= 65535:
                    df[col] = df[col].astype('uint16')
                elif c_min >= -32768 and c_max <= 32767:
                    df[col] = df[col].astype('int16')
                elif c_min >= -2147483648 and c_max <= 2147483647:
                    df[col] = df[col].astype('int32')
        return df

    def load_data(self):
        """
        Loads train and test datasets.
        Returns:
            df_train: DataFrame combining X_train and target p0q0
            df_test: DataFrame for X_test
            y_sample: Sample submission DataFrame template
        """
        print(f"[DataLoader] Reading datasets from {self.data_dir}...")
        X_train = pd.read_csv(self.x_train_path)
        y_train = pd.read_csv(self.y_train_path)
        X_test = pd.read_csv(self.x_test_path)
        y_sample = pd.read_csv(self.y_sample_path)

        # Remove redundant index columns if present
        for col in ['Unnamed: 0.1', 'Unnamed: 0']:
            if col in X_train.columns:
                X_train = X_train.drop(columns=[col])
            if col in X_test.columns:
                X_test = X_test.drop(columns=[col])
            if col in y_train.columns:
                y_train = y_train.drop(columns=[col])

        # Attach target column p0q0 to training set
        X_train['p0q0'] = y_train['p0q0'].values

        # Ensure date columns are formatted as datetime
        X_train['date_dt'] = pd.to_datetime(X_train['date'])
        X_test['date_dt'] = pd.to_datetime(X_test['date'])

        # Memory optimization
        X_train = self.optimize_memory(X_train)
        X_test = self.optimize_memory(X_test)

        print(f"[DataLoader] Train dataset shape: {X_train.shape}")
        print(f"[DataLoader] Test dataset shape: {X_test.shape}")
        return X_train, X_test, y_sample
