"""
01_sensitivity.py
Sensitivity analysis on asymmetric penalty factor P.
Phase 1: Recompute metrics on existing predictions for all P values.
Phase 2: Retrain Ridge and LightGBM with different training-P values.
"""
import logging
import json
from pathlib import Path
from functools import partial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from hyperopt import Trials, fmin, hp, tpe, STATUS_OK
from sklearn.model_selection import TimeSeriesSplit

from src.data_processing import load_and_aggregate_data
from src.feature_engineering import create_features, get_feature_columns
from src.evaluation import (
    calculate_all_metrics, calculate_asymmetric_rmse, calculate_auct
)
from src.models import get_ridge_model, get_lgbm_model
from src.utils import load_config, setup_logging, set_all_seeds


def make_asymmetric_mse_lgbm(penalty):
    """Factory that returns a LightGBM-compatible objective function."""
    def _objective(y_true, y_pred):
        residual = y_true - y_pred
        grad = -2.0 * residual * np.where(residual > 0, penalty, 1.0)
        hess = 2.0 * np.where(residual > 0, penalty, 1.0)
        return grad, hess
    return _objective


def build_search_space(space_config):
    """Converts config search space dict to hyperopt hp objects."""
    space = {}
    for param_name, spec in space_config.items():
        dist = spec['dist']
        if dist == 'loguniform':
            space[param_name] = hp.loguniform(param_name, spec['low'], spec['high'])
        elif dist == 'uniform':
            space[param_name] = hp.uniform(param_name, spec['low'], spec['high'])
        elif dist == 'quniform':
            space[param_name] = hp.quniform(param_name, spec['low'], spec['high'], spec['q'])
        elif dist == 'choice':
            space[param_name] = hp.choice(param_name, spec['options'])
    return space


def main():
    setup_logging()
    config = load_config("config.yaml")
    seed = config['project']['seed']
    penalty_values = config['sensitivity']['penalty_values']
    retrain_models = config['sensitivity']['retrain_models']
    default_penalty = config['evaluation']['asymmetric_loss_penalty']

    output_dir = Path(config['paths']['outputs_dir']) / 'sensitivity'
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = Path(config['paths']['outputs_dir']) / 'predictions'

    # ===================================================================
    # PHASE 1: Recompute metrics on saved predictions for all P values
    # ===================================================================
    logging.info("=" * 60)
    logging.info("PHASE 1: Evaluation sensitivity (recompute, no retraining)")
    logging.info("=" * 60)

    # ARIMA is excluded from the paper, so it is also excluded from the
    # sensitivity-analysis outputs used to populate the paper's figures.
    models = ['SeasonalNaive', 'ETS', 'Ridge', 'LightGBM', 'TCN', 'LSTM']
    models = [m for m in models if (pred_dir / f'{m}_test_predictions.csv').exists()]
    eval_results = []

    for model_name in models:
        pred_file = pred_dir / f'{model_name}_test_predictions.csv'
        if not pred_file.exists():
            logging.warning(f"Skipping {model_name}: predictions not found")
            continue

        pred_df = pd.read_csv(pred_file, index_col=0)
        y_true = pred_df['y_true'].values
        y_pred = pred_df['y_pred'].values

        for p in penalty_values:
            asym_rmse = calculate_asymmetric_rmse(y_true, y_pred, penalty=p)
            auct = calculate_auct(y_true, y_pred)
            eval_results.append({
                'Model': model_name,
                'Penalty_P': p,
                'AsymRMSE': asym_rmse,
                'AUCt': auct,
            })

    eval_df = pd.DataFrame(eval_results)
    eval_df.to_csv(output_dir / 'evaluation_sensitivity.csv', index=False)
    logging.info(f"Evaluation sensitivity saved: {len(eval_df)} rows")

    # ===================================================================
    # PHASE 2: Retrain Ridge and LightGBM with different training P
    # ===================================================================
    logging.info("=" * 60)
    logging.info("PHASE 2: Training sensitivity (retrain with different P)")
    logging.info("=" * 60)

    # Load data
    df_raw = load_and_aggregate_data(config)
    df = create_features(df_raw, config)
    target_col = config['data_processing']['target_column']
    feature_cols = get_feature_columns(df, target_col)

    split_date = config['splitting']['test_split_date']
    train_df = df[df.index < split_date]
    test_df = df[df.index >= split_date]
    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    max_evals = config['models']['hpo']['max_evals']
    train_results = []

    for train_p in penalty_values:
        logging.info(f"\n--- Training with P={train_p} ---")

        for model_name in retrain_models:
            set_all_seeds(seed)
            logging.info(f"  Retraining {model_name} with training P={train_p}")

            if model_name == 'Ridge':
                space = build_search_space(config['models']['Ridge']['search_space'])
                trials = Trials()

                def obj_ridge(params, X_train=X_train, y_train=y_train):
                    tscv = TimeSeriesSplit(n_splits=config['models']['hpo']['cv_splits'])
                    losses = []
                    for tr_idx, val_idx in tscv.split(X_train):
                        model = get_ridge_model(params)
                        model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
                        preds = model.predict(X_train.iloc[val_idx])
                        res = y_train.iloc[val_idx].values - preds
                        w = np.where(res > 0, train_p, 1.0)
                        losses.append(np.mean(w * res ** 2))
                    return {'loss': np.mean(losses), 'status': STATUS_OK}

                fmin(obj_ridge, space, algo=tpe.suggest, max_evals=max_evals,
                     trials=trials, rstate=np.random.default_rng(seed), show_progressbar=False)

                best = {k: v[0] for k, v in trials.best_trial['misc']['vals'].items()}
                model = get_ridge_model(best)
                model.fit(X_train, y_train)
                preds = model.predict(X_test)

            elif model_name == 'LightGBM':
                import lightgbm as lgb
                space = build_search_space(config['models']['LightGBM']['search_space'])
                trials = Trials()
                early_stop = config['models']['hpo']['hpo_trial_params']['LightGBM']['early_stopping_rounds']

                def obj_lgbm(params, X_train=X_train, y_train=y_train):
                    p = params.copy()
                    for k in ['n_estimators', 'num_leaves', 'max_depth', 'min_child_samples']:
                        if k in p:
                            p[k] = int(p[k])
                    p.update(config['models']['LightGBM'].get('fixed_params', {}))
                    p['verbose'] = -1
                    tscv = TimeSeriesSplit(n_splits=config['models']['hpo']['cv_splits'])
                    losses = []
                    for tr_idx, val_idx in tscv.split(X_train):
                        m = get_lgbm_model(p)
                        m.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx],
                              eval_set=[(X_train.iloc[val_idx], y_train.iloc[val_idx])],
                              callbacks=[lgb.early_stopping(early_stop, verbose=False),
                                         lgb.log_evaluation(period=0)],
                              eval_metric='rmse')
                        pred = m.predict(X_train.iloc[val_idx])
                        res = y_train.iloc[val_idx].values - pred
                        w = np.where(res > 0, train_p, 1.0)
                        losses.append(np.mean(w * res ** 2))
                    return {'loss': np.mean(losses), 'status': STATUS_OK}

                fmin(obj_lgbm, space, algo=tpe.suggest, max_evals=max_evals,
                     trials=trials, rstate=np.random.default_rng(seed), show_progressbar=False)

                best = {k: v[0] for k, v in trials.best_trial['misc']['vals'].items()}
                for k in ['n_estimators', 'num_leaves', 'max_depth', 'min_child_samples']:
                    if k in best:
                        best[k] = int(best[k])
                best.update(config['models']['LightGBM'].get('fixed_params', {}))
                final_cfg = config['finalization']['final_training_params']['LightGBM']
                best['n_estimators'] = final_cfg['n_estimators']
                best['objective'] = make_asymmetric_mse_lgbm(train_p)
                best['verbose'] = -1

                # Two-phase final training (matches main pipeline):
                # Phase 1 -- fit on 85% with early stopping to find best_iteration
                val_split = int(len(X_train) * 0.85)
                X_tr, X_vl = X_train.iloc[:val_split], X_train.iloc[val_split:]
                y_tr, y_vl = y_train.iloc[:val_split], y_train.iloc[val_split:]

                phase1 = get_lgbm_model(best)
                phase1.fit(X_tr, y_tr,
                           eval_set=[(X_vl, y_vl)],
                           eval_metric='rmse',
                           callbacks=[lgb.early_stopping(final_cfg['early_stopping_rounds'], verbose=False),
                                      lgb.log_evaluation(period=0)])
                best_iteration = phase1.best_iteration_

                # Phase 2 -- refit on full training set for best_iteration rounds
                phase2_params = {**best, 'n_estimators': best_iteration}
                model = get_lgbm_model(phase2_params)
                model.fit(X_train, y_train)
                preds = model.predict(X_test)

            # Evaluate at ALL penalty levels
            for eval_p in penalty_values:
                metrics = calculate_all_metrics(y_test.values, preds, penalty=eval_p)
                train_results.append({
                    'Model': model_name,
                    'Training_P': train_p,
                    'Eval_P': eval_p,
                    **metrics,
                })

    train_df_out = pd.DataFrame(train_results)
    train_df_out.to_csv(output_dir / 'training_sensitivity.csv', index=False)

    # ===================================================================
    # PLOTS
    # ===================================================================
    logging.info("Generating sensitivity plots...")

    # Plot 1: Evaluation sensitivity (AsymRMSE vs P for each model)
    fig, ax = plt.subplots(figsize=(10, 6))
    for model_name in eval_df['Model'].unique():
        subset = eval_df[eval_df['Model'] == model_name]
        ax.plot(subset['Penalty_P'], subset['AsymRMSE'], 'o-', label=model_name)
    ax.set_xlabel('Penalty Factor (P)')
    ax.set_ylabel('Asymmetric RMSE')
    ax.set_title('Evaluation Sensitivity: AsymRMSE vs Penalty Factor')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / 'evaluation_sensitivity_plot.png', dpi=300)
    plt.close(fig)

    # Plot 2: Training sensitivity (retrained models)
    if len(train_results) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for idx, model_name in enumerate(retrain_models):
            ax = axes[idx]
            subset = train_df_out[
                (train_df_out['Model'] == model_name) &
                (train_df_out['Training_P'] == train_df_out['Eval_P'])
            ]
            ax.plot(subset['Training_P'], subset['AsymRMSE'], 'o-', label='AsymRMSE', color='tab:red')
            ax.plot(subset['Training_P'], subset['MAE'], 's-', label='MAE', color='tab:blue')
            ax.set_xlabel('Training Penalty (P)')
            ax.set_ylabel('Metric Value')
            ax.set_title(f'{model_name}: Training Sensitivity')
            ax.legend()
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / 'training_sensitivity_plot.png', dpi=300)
        plt.close(fig)

    logging.info("Sensitivity analysis complete.")


if __name__ == '__main__':
    main()
