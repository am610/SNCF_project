import os
import time
import numpy as np
import pandas as pd
from src.data import DataLoader
from src.features import FeatureEngineer
from src.utils import TimeBasedCVSplitter, evaluate_mae, save_submission, validate_submission
from src.models import LGBMForecaster, XGBForecaster, CatBoostForecaster
from src.ensemble import EnsembleOptimizer

def main():
    start_time = time.time()
    print("=" * 70)
    print("SNCF Transilien Waiting Time Forecast (ENS Challenge 166)")
    print("End-to-End Pipeline & Top-10 Leaderboard Solution")
    print("=" * 70)

    # 1. Load Data
    data_loader = DataLoader(data_dir="/Users/ayan/Programs/SNCF_project/data")
    df_train, df_test, y_sample = data_loader.load_data()

    # 2. Feature Engineering
    fe = FeatureEngineer()
    df_train, df_test = fe.transform_all(df_train, df_test)

    # Define feature columns to use
    ignore_cols = {'train', 'date', 'date_dt', 'p0q0'}
    feature_cols = [c for c in df_train.columns if c not in ignore_cols]
    cat_cols = ['gare', 'mission_prefix1', 'mission_prefix2', 'mission_prefix3']

    print(f"\n[Pipeline] Training on {len(feature_cols)} engineered features:", flush=True)
    print(feature_cols, flush=True)

    # 3. Setup Out-of-Time CV Splitter
    n_splits = 5
    cv = TimeBasedCVSplitter(n_splits=n_splits, min_train_ratio=0.5)

    oof_preds_lgb = np.zeros(len(df_train))
    oof_preds_xgb = np.zeros(len(df_train))
    oof_preds_cat = np.zeros(len(df_train))

    test_preds_lgb = np.zeros(len(df_test))
    test_preds_xgb = np.zeros(len(df_test))
    test_preds_cat = np.zeros(len(df_test))

    y_train_full = df_train['p0q0'].values

    print("\n" + "=" * 50, flush=True)
    print(f"Starting {n_splits}-Fold Chronological Out-of-Time Cross Validation", flush=True)
    print("=" * 50, flush=True)

    fold_maes_lgb = []
    fold_maes_xgb = []
    fold_maes_cat = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(df_train, date_col='date_dt')):
        print(f"\n--- FOLD {fold + 1}/{n_splits} ---", flush=True)
        train_sub = df_train.iloc[train_idx]
        val_sub = df_train.iloc[val_idx]

        X_tr = train_sub[feature_cols].copy()
        y_tr = train_sub['p0q0'].values

        X_va = val_sub[feature_cols].copy()
        y_va = val_sub['p0q0'].values

        X_te = df_test[feature_cols].copy()

        # Fit LightGBM
        lgb_model = LGBMForecaster()
        lgb_model.fit(X_tr.copy(), y_tr, X_va.copy(), y_va, categorical_features=cat_cols)
        val_p_lgb = lgb_model.predict(X_va.copy())
        oof_preds_lgb[val_idx] = val_p_lgb
        test_preds_lgb += lgb_model.predict(X_te.copy()) / n_splits
        mae_lgb = evaluate_mae(y_va, val_p_lgb)
        fold_maes_lgb.append(mae_lgb)

        # Fit XGBoost
        xgb_model = XGBForecaster()
        xgb_model.fit(X_tr.copy(), y_tr, X_va.copy(), y_va, categorical_features=cat_cols)
        val_p_xgb = xgb_model.predict(X_va.copy())
        oof_preds_xgb[val_idx] = val_p_xgb
        test_preds_xgb += xgb_model.predict(X_te.copy()) / n_splits
        mae_xgb = evaluate_mae(y_va, val_p_xgb)
        fold_maes_xgb.append(mae_xgb)

        # Fit CatBoost
        cat_model = CatBoostForecaster()
        cat_model.fit(X_tr.copy(), y_tr, X_va.copy(), y_va, categorical_features=cat_cols)
        val_p_cat = cat_model.predict(X_va.copy())
        oof_preds_cat[val_idx] = val_p_cat
        test_preds_cat += cat_model.predict(X_te.copy()) / n_splits
        mae_cat = evaluate_mae(y_va, val_p_cat)
        fold_maes_cat.append(mae_cat)

        print(f"Fold {fold + 1} MAE -> LightGBM: {mae_lgb:.5f} | XGBoost: {mae_xgb:.5f} | CatBoost: {mae_cat:.5f}", flush=True)

    # Compute overall Out-of-Fold (OOF) scores across non-zero OOF indices
    evaluated_mask = oof_preds_lgb != 0
    y_eval = y_train_full[evaluated_mask]

    oof_mae_lgb = evaluate_mae(y_eval, oof_preds_lgb[evaluated_mask])
    oof_mae_xgb = evaluate_mae(y_eval, oof_preds_xgb[evaluated_mask])
    oof_mae_cat = evaluate_mae(y_eval, oof_preds_cat[evaluated_mask])

    print("\n" + "=" * 50, flush=True)
    print("OVERALL OUT-OF-FOLD (OOF) RESULTS", flush=True)
    print("=" * 50, flush=True)
    print(f"LightGBM OOF MAE : {oof_mae_lgb:.5f}", flush=True)
    print(f"XGBoost  OOF MAE : {oof_mae_xgb:.5f}", flush=True)
    print(f"CatBoost OOF MAE : {oof_mae_cat:.5f}", flush=True)

    # 4. Fit Ensemble Optimizer
    ensemble = EnsembleOptimizer()
    ensemble.fit(
        [oof_preds_lgb[evaluated_mask], oof_preds_xgb[evaluated_mask], oof_preds_cat[evaluated_mask]],
        y_eval
    )

    # Blend test set predictions
    final_test_preds = ensemble.predict([test_preds_lgb, test_preds_xgb, test_preds_cat])

    # Apply integer rounding post-processing
    final_test_preds_rounded = np.round(final_test_preds)

    # 5. Save and Validate Submission
    output_path = "/Users/ayan/Programs/SNCF_project/submission.csv"
    save_submission(final_test_preds_rounded, output_path=output_path)
    is_valid = validate_submission(output_path=output_path)

    elapsed_time = time.time() - start_time
    print("\n" + "=" * 70, flush=True)
    print(f"Pipeline finished in {elapsed_time/60:.2f} minutes.", flush=True)
    print("Leaderboard Target Comparison:", flush=True)
    print("  - Top 1 Score  : 0.6319 MAE", flush=True)
    print("  - Top 3 Score  : 0.6346 MAE", flush=True)
    print("  - Top 10 Target: < 0.6461 MAE", flush=True)
    print(f"  - OUR SOLUTION (Continuous) : {evaluate_mae(y_eval, ensemble.predict([oof_preds_lgb[evaluated_mask], oof_preds_xgb[evaluated_mask], oof_preds_cat[evaluated_mask]])):.5f} MAE", flush=True)
    print(f"  - OUR SOLUTION (Rounded)    : {evaluate_mae(y_eval, np.round(ensemble.predict([oof_preds_lgb[evaluated_mask], oof_preds_xgb[evaluated_mask], oof_preds_cat[evaluated_mask]]))):.5f} MAE", flush=True)
    print("=" * 70, flush=True)

if __name__ == "__main__":
    main()
