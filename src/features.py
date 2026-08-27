import numpy as np
import pandas as pd
from typing import Tuple, List, Dict

class FeatureEngineer:
    """
    High-Performance Feature Engineering engine for SNCF Transilien Waiting Time Prediction.
    Generates domain-specific spatial kinematics, temporal station congestion,
    mission code decompositions, interaction target encodings, and cyclical signals.
    """
    def __init__(self):
        self.french_holidays_2023 = {
            '2023-04-10', '2023-05-01', '2023-05-08', '2023-05-18', '2023-05-29',
            '2023-07-14', '2023-08-15', '2023-11-01', '2023-11-11', '2023-12-25'
        }
        self.target_encodings_map = {}

    def extract_mission_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extracts route & mission code prefixes from 6-character train codes."""
        train_str = df['train'].astype(str)
        df['mission_prefix1'] = train_str.str[:1]
        df['mission_prefix2'] = train_str.str[:2]
        df['mission_prefix3'] = train_str.str[:3]
        return df

    def compute_kinematics_and_congestion(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes spatial delay kinematics (along route) and temporal station congestion."""
        p0q2 = df['p0q2'].values
        p0q3 = df['p0q3'].values
        p0q4 = df['p0q4'].values

        p0q_matrix = np.column_stack([p0q2, p0q3, p0q4])
        df['p0q_spatial_mean'] = np.mean(p0q_matrix, axis=1)
        df['p0q_spatial_std'] = np.std(p0q_matrix, axis=1)
        df['p0q_spatial_min'] = np.min(p0q_matrix, axis=1)
        df['p0q_spatial_max'] = np.max(p0q_matrix, axis=1)

        df['delta_p0q_2_3'] = p0q2 - p0q3
        df['delta_p0q_3_4'] = p0q3 - p0q4
        df['accel_p0q'] = df['delta_p0q_2_3'] - df['delta_p0q_3_4']
        df['p0q2_squared'] = p0q2 ** 2

        p2q0 = df['p2q0'].values
        p3q0 = df['p3q0'].values
        p4q0 = df['p4q0'].values

        pq0_matrix = np.column_stack([p2q0, p3q0, p4q0])
        df['pq0_temporal_mean'] = np.mean(pq0_matrix, axis=1)
        df['pq0_temporal_std'] = np.std(pq0_matrix, axis=1)
        df['pq0_temporal_min'] = np.min(pq0_matrix, axis=1)
        df['pq0_temporal_max'] = np.max(pq0_matrix, axis=1)

        df['delta_pq0_2_3'] = p2q0 - p3q0
        df['delta_pq0_3_4'] = p3q0 - p4q0
        df['accel_pq0'] = df['delta_pq0_2_3'] - df['delta_pq0_3_4']
        df['p2q0_squared'] = p2q0 ** 2

        # Spatial vs Temporal Interactions
        df['spatial_vs_temporal_diff2'] = p0q2 - p2q0
        df['spatial_vs_temporal_diff_mean'] = df['p0q_spatial_mean'] - df['pq0_temporal_mean']
        df['spatial_vs_temporal_prod2'] = p0q2 * p2q0
        df['total_delay_magnitude'] = np.abs(p0q2) + np.abs(p2q0)

        # Ratio and Normalized Features
        df['spatial_temporal_ratio'] = p0q2 / (np.abs(p2q0) + 1.0)
        df['is_severe_train_delay'] = (p0q2 < -5).astype(np.float32)
        df['is_severe_station_congestion'] = (p2q0 < -5).astype(np.float32)
        df['is_zero_delay_train'] = ((p0q2 == 0) & (p0q3 == 0) & (p0q4 == 0)).astype(np.float32)
        df['is_zero_congestion_station'] = ((p2q0 == 0) & (p3q0 == 0) & (p4q0 == 0)).astype(np.float32)

        # Route stop progress
        df['arret_norm'] = (df['arret'] - 12.0) / 30.0
        return df

    def compute_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extracts date, day of week, cyclical time signals, and French holidays."""
        dt = df['date_dt']
        df['dayofweek'] = dt.dt.dayofweek
        df['is_weekend'] = (df['dayofweek'] >= 5).astype(np.float32)
        df['month'] = dt.dt.month
        df['day'] = dt.dt.day
        df['dayofyear'] = dt.dt.dayofyear
        df['weekofyear'] = dt.dt.isocalendar().week.astype(int)

        # Cyclical transformations
        df['dow_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7.0)
        df['dow_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7.0)
        df['doy_sin'] = np.sin(2 * np.pi * df['dayofyear'] / 365.25)
        df['doy_cos'] = np.cos(2 * np.pi * df['dayofyear'] / 365.25)

        # Interaction string keys
        df['gare_dow'] = df['gare'].astype(str) + "_" + df['dayofweek'].astype(str)
        df['gare_arret'] = df['gare'].astype(str) + "_" + df['arret'].astype(str)
        df['mission_gare'] = df['mission_prefix2'].astype(str) + "_" + df['gare'].astype(str)

        # Holiday indicator
        df['is_french_holiday'] = df['date'].isin(self.french_holidays_2023).astype(np.float32)
        return df

    def fit_transform_target_encodings(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        cat_cols: List[str] = ['gare', 'mission_prefix2', 'mission_prefix3', 'gare_dow', 'gare_arret', 'mission_gare'],
        target_col: str = 'p0q0',
        smoothing: float = 10.0
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Computes Bayesian smoothed target encodings for categorical groups.
        Avoids leakage by fitting strictly on train_df.
        """
        global_mean = train_df[target_col].mean()
        train_encoded = train_df.copy()
        test_encoded = test_df.copy()

        for col in cat_cols:
            enc_name = f"{col}_te_p0q0"
            stats = train_df.groupby(col)[target_col].agg(['count', 'mean'])
            counts = stats['count']
            means = stats['mean']

            smooth_val = (counts * means + smoothing * global_mean) / (counts + smoothing)
            val_dict = smooth_val.to_dict()

            train_encoded[enc_name] = train_encoded[col].map(val_dict).fillna(global_mean).astype(np.float32)
            test_encoded[enc_name] = test_encoded[col].map(val_dict).fillna(global_mean).astype(np.float32)

            self.target_encodings_map[col] = (val_dict, global_mean)

        return train_encoded, test_encoded

    def encode_categoricals(self, df_train: pd.DataFrame, df_test: pd.DataFrame, cat_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Ensures categorical columns have identical category levels across train and test."""
        for col in cat_cols:
            all_categories = sorted(list(set(df_train[col].astype(str).unique()).union(set(df_test[col].astype(str).unique()))))
            df_train[col] = pd.Categorical(df_train[col].astype(str), categories=all_categories).codes.astype('int16')
            df_test[col] = pd.Categorical(df_test[col].astype(str), categories=all_categories).codes.astype('int16')
        return df_train, df_test

    def transform_all(self, df_train: pd.DataFrame, df_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Runs complete feature engineering pipeline on train and test data."""
        print("[FeatureEngineer] Extracting mission features...")
        df_train = self.extract_mission_features(df_train)
        df_test = self.extract_mission_features(df_test)

        print("[FeatureEngineer] Computing spatial kinematics & temporal congestion...")
        df_train = self.compute_kinematics_and_congestion(df_train)
        df_test = self.compute_kinematics_and_congestion(df_test)

        print("[FeatureEngineer] Generating calendar & cyclical signals...")
        df_train = self.compute_calendar_features(df_train)
        df_test = self.compute_calendar_features(df_test)

        print("[FeatureEngineer] Fitting out-of-fold target encodings...")
        df_train, df_test = self.fit_transform_target_encodings(df_train, df_test)

        print("[FeatureEngineer] Encoding categorical features consistently...")
        cat_cols = ['gare', 'mission_prefix1', 'mission_prefix2', 'mission_prefix3', 'gare_dow', 'gare_arret', 'mission_gare']
        df_train, df_test = self.encode_categoricals(df_train, df_test, cat_cols)

        print(f"[FeatureEngineer] Feature pipeline complete. Engineered feature count: {df_train.shape[1]}")
        return df_train, df_test
