"""
02_ablation.py
Feature ablation study: 10 configurations x Ridge + LightGBM.
Addresses reviewer concern about 183 features vs ~7K samples overfitting.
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


def train_ridge_simple(X_train, y_train, X_test, y_test, seed):
    """Train Ridge with default alpha=1.0 for fast ablation (no HPO)."""
    set_all_seeds(seed)
    model = get_ridge_model({'alpha': 1.0})
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return preds, model


def train_lgbm_simple(X_train, y_train, X_test, y_test, seed, config):
    """Train LightGBM with reasonable defaults for fast ablation (no HPO)."""
    set_all_seeds(seed)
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
    return preds, model


def main():
    setup_logging()
    config = load_config("config.yaml")
    seed = config['project']['seed']
    penalty = config['evaluation']['asymmetric_loss_penalty']

    output_dir = Path(config['paths']['outputs_dir']) / 'ablation'
    output_dir.mkdir(parents=True, exist_ok=True)

    ablation_configs = config['ablation']['configs']
    ablation_models = config['ablation']['models']

    # Load raw data once
    df_raw = load_and_aggregate_data(config)
    target_col = config['data_processing']['target_column']
    split_date = config['splitting']['test_split_date']

    # Load Ridge feature importance for top-k config
    ridge_importance_path = Path(config['paths']['outputs_dir']) / 'ridge_feature_importance.csv'
    top_features = None
    if ridge_importance_path.exists():
        importance = pd.read_csv(ridge_importance_path, index_col=0)
        if importance.columns[0] != 'importance':
            importance.columns = ['importance']
        importance = importance[importance.index.notna()]
        top_features = importance.head(50).index.tolist()
        logging.info(f"Loaded top-50 features from Ridge importance")

    results = []

    for cfg_idx, abl_cfg in enumerate(ablation_configs):
        cfg_name = abl_cfg['name']
        enabled_groups = abl_cfg.get('enabled_groups', None)
        lag_days = abl_cfg.get('lag_days', 30)
        top_k = abl_cfg.get('top_k_features', None)

        logging.info("=" * 60)
        logging.info(f"ABLATION CONFIG {cfg_idx + 1}/10: {cfg_name}")
        logging.info("=" * 60)

        # Determine feature subset
        feature_subset = None
        if top_k and top_features:
            feature_subset = top_features[:top_k]

        # Create features with this config
        try:
            df = create_features(
                df_raw.copy(), config,
                enabled_groups=enabled_groups,
                lag_days_override=lag_days if lag_days != 30 else None,
                feature_subset=feature_subset,
            )
        except Exception as e:
            logging.error(f"Feature engineering failed for '{cfg_name}': {e}")
            continue

        feature_cols = get_feature_columns(df, target_col)
        n_features = len(feature_cols)
        logging.info(f"  Features: {n_features}")

        # Split
        train_df = df[df.index < split_date]
        test_df = df[df.index >= split_date]

        if len(train_df) < 100 or len(test_df) < 10:
            logging.warning(f"  Insufficient data for '{cfg_name}', skipping.")
            continue

        X_train = train_df[feature_cols]
        y_train = train_df[target_col]
        X_test = test_df[feature_cols]
        y_test = test_df[target_col]

        for model_name in ablation_models:
            logging.info(f"  Training {model_name}...")

            try:
                if model_name == 'Ridge':
                    preds, _ = train_ridge_simple(X_train, y_train, X_test, y_test, seed)
                elif model_name == 'LightGBM':
                    preds, _ = train_lgbm_simple(X_train, y_train, X_test, y_test, seed, config)
                else:
                    continue

                metrics = calculate_all_metrics(y_test.values, preds, penalty)
                results.append({
                    'Config': cfg_name,
                    'Config_Index': cfg_idx + 1,
                    'Model': model_name,
                    'N_Features': n_features,
                    **metrics,
                })
                logging.info(f"    MAE={metrics['MAE']:.3f}, RMSE={metrics['RMSE']:.3f}, "
                             f"AUCt={metrics['AUCt']:.3f}")

            except Exception as e:
                logging.error(f"    {model_name} failed: {e}")

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / 'ablation_results.csv', index=False)
    logging.info(f"\nAblation results saved: {len(results_df)} rows")
    logging.info(f"\n{results_df.to_string()}")

    # ===================================================================
    # PLOTS
    # ===================================================================
    if len(results_df) > 0:
        for model_name in ablation_models:
            subset = results_df[results_df['Model'] == model_name].copy()
            if subset.empty:
                continue

            fig, axes = plt.subplots(1, 3, figsize=(18, 6))

            for ax, metric in zip(axes, ['MAE', 'RMSE', 'AUCt']):
                bars = ax.barh(subset['Config'], subset[metric], color='steelblue', alpha=0.8)
                ax.set_xlabel(metric)
                ax.set_title(f'{model_name} — {metric}')
                ax.grid(True, axis='x', alpha=0.3)

                # Highlight baseline (full features)
                if len(bars) > 0:
                    bars[0].set_color('tab:green')
                    bars[0].set_alpha(1.0)

            fig.suptitle(f'Feature Ablation Study — {model_name}', fontsize=14)
            fig.tight_layout()
            fig.savefig(output_dir / f'ablation_{model_name}.png', dpi=300)
            plt.close(fig)

    logging.info("Ablation study complete.")


if __name__ == '__main__':
    main()
