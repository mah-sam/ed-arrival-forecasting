"""
03_expanding_window.py
Expanding-window cross-validation for Ridge + LightGBM.
Addresses reviewer concern about single 14-day test window validity.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb

from src.data_processing import load_and_aggregate_data
from src.feature_engineering import create_features, get_feature_columns
from src.evaluation import calculate_all_metrics
from src.models import get_ridge_model, get_lgbm_model
from src.utils import load_config, setup_logging, set_all_seeds


def main():
    setup_logging()
    config = load_config("config.yaml")
    seed = config['project']['seed']
    penalty = config['evaluation']['asymmetric_loss_penalty']

    output_dir = Path(config['paths']['outputs_dir']) / 'expanding_window'
    output_dir.mkdir(parents=True, exist_ok=True)

    windows = config['expanding_window']['windows']
    models_to_run = config['expanding_window']['models']
    target_col = config['data_processing']['target_column']

    # Load and feature-engineer full dataset once
    df_raw = load_and_aggregate_data(config)
    df = create_features(df_raw, config)
    feature_cols = get_feature_columns(df, target_col)

    results = []

    for win_idx, window in enumerate(windows):
        train_end = window['train_end']
        test_end = window['test_end']
        label = window['label']

        logging.info("=" * 60)
        logging.info(f"WINDOW {win_idx + 1}: {label}")
        logging.info("=" * 60)

        train_df = df[df.index < train_end]
        test_df = df[(df.index >= train_end) & (df.index < test_end)]

        if len(train_df) < 100 or len(test_df) < 10:
            logging.warning(f"Insufficient data for window '{label}', skipping.")
            continue

        X_train = train_df[feature_cols]
        y_train = train_df[target_col]
        X_test = test_df[feature_cols]
        y_test = test_df[target_col]

        logging.info(f"  Train: {len(train_df)}, Test: {len(test_df)}")

        for model_name in models_to_run:
            set_all_seeds(seed)
            logging.info(f"  Training {model_name}...")

            if model_name == 'Ridge':
                model = get_ridge_model({'alpha': 1.0})
                model.fit(X_train, y_train)
                preds = model.predict(X_test)

            elif model_name == 'LightGBM':
                fixed = config['models']['LightGBM'].get('fixed_params', {})
                params = {
                    'n_estimators': 1000,
                    'learning_rate': 0.05,
                    'num_leaves': 50,
                    'max_depth': 10,
                    'min_child_samples': 20,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8,
                    **fixed,
                }
                params['verbose'] = -1
                val_split = int(len(X_train) * 0.85)
                X_tr, X_vl = X_train.iloc[:val_split], X_train.iloc[val_split:]
                y_tr, y_vl = y_train.iloc[:val_split], y_train.iloc[val_split:]

                # Two-phase training: Phase 1 -- early stopping on internal split
                phase1 = get_lgbm_model(params)
                phase1.fit(
                    X_tr, y_tr,
                    eval_set=[(X_vl, y_vl)],
                    callbacks=[
                        lgb.early_stopping(50, verbose=False),
                        lgb.log_evaluation(period=0),
                    ],
                    eval_metric='rmse',
                )
                best_iteration = phase1.best_iteration_

                # Phase 2 -- refit on full training set for best_iteration rounds
                phase2_params = {**params, 'n_estimators': best_iteration}
                model = get_lgbm_model(phase2_params)
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
            else:
                continue

            metrics = calculate_all_metrics(y_test.values, preds, penalty)
            results.append({
                'Window': label,
                'Window_Index': win_idx + 1,
                'Train_End': train_end,
                'Test_End': test_end,
                'Train_Size': len(train_df),
                'Test_Size': len(test_df),
                'Model': model_name,
                **metrics,
            })
            logging.info(f"    MAE={metrics['MAE']:.3f}, RMSE={metrics['RMSE']:.3f}, "
                         f"AUCt={metrics['AUCt']:.3f}")

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / 'expanding_window_results.csv', index=False)
    logging.info(f"\nExpanding window results saved: {len(results_df)} rows")
    logging.info(f"\n{results_df.to_string()}")

    # ===================================================================
    # PLOT
    # ===================================================================
    if len(results_df) > 0:
        metrics_to_plot = ['MAE', 'RMSE', 'AUCt']
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        for ax, metric in zip(axes, metrics_to_plot):
            for model_name in models_to_run:
                subset = results_df[results_df['Model'] == model_name]
                ax.plot(range(1, len(subset) + 1), subset[metric], 'o-',
                        label=model_name, markersize=8)
            ax.set_xlabel('Window')
            ax.set_ylabel(metric)
            ax.set_title(f'{metric} Across Expanding Windows')
            ax.set_xticks(range(1, len(windows) + 1))
            ax.set_xticklabels([w['label'].split(',')[1].strip() for w in windows],
                               rotation=15, ha='right')
            ax.legend()
            ax.grid(True, alpha=0.3)

        fig.suptitle('Expanding-Window Cross-Validation', fontsize=14)
        fig.tight_layout()
        fig.savefig(output_dir / 'expanding_window_plot.png', dpi=300)
        plt.close(fig)

    logging.info("Expanding window evaluation complete.")


if __name__ == '__main__':
    main()
