"""
00_train_all_models.py
Retrains ALL 6 models from scratch with seed=42.
Saves predictions, metrics, and best hyperparameters.
"""
import json
import logging
import os
import sys
from pathlib import Path
from functools import partial

import numpy as np
import pandas as pd
from hyperopt import Trials, fmin, hp, tpe, STATUS_OK
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler

from src.data_processing import load_and_aggregate_data
from src.feature_engineering import create_features, get_feature_columns
from src.evaluation import calculate_all_metrics
from src.models import (
    get_ridge_model, get_lgbm_model, get_tcn_model,
    fit_ets, predict_ets,
)
from src.utils import load_config, setup_logging, set_all_seeds, create_hybrid_sequences


# ===================================================================
# LOSS FUNCTIONS
# ===================================================================

def asymmetric_mse_lgbm(y_true, y_pred, penalty):
    """Custom asymmetric MSE loss for LightGBM (gradient + hessian)."""
    residual = y_true - y_pred
    grad = -2.0 * residual * np.where(residual > 0, penalty, 1.0)
    hess = 2.0 * np.where(residual > 0, penalty, 1.0)
    return grad, hess


def make_asymmetric_mse_lgbm(penalty):
    """Factory that returns a LightGBM-compatible objective function."""
    def _objective(y_true, y_pred):
        residual = y_true - y_pred
        grad = -2.0 * residual * np.where(residual > 0, penalty, 1.0)
        hess = 2.0 * np.where(residual > 0, penalty, 1.0)
        return grad, hess
    return _objective


def make_asymmetric_mse_keras(penalty):
    """Factory for Keras asymmetric MSE loss with given penalty."""
    import tensorflow as tf

    def asymmetric_mse_keras(y_true, y_pred):
        residual = y_true - y_pred
        loss = tf.reduce_mean(
            tf.square(residual) * tf.where(residual > 0, penalty, 1.0), axis=-1
        )
        return loss

    return asymmetric_mse_keras


# ===================================================================
# HPO OBJECTIVE FUNCTIONS
# ===================================================================

def objective_ridge(params, X_train, y_train, config, penalty):
    tscv = TimeSeriesSplit(n_splits=config['models']['hpo']['cv_splits'])
    fold_losses = []
    for train_idx, val_idx in tscv.split(X_train):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
        model = get_ridge_model(params)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        residual = y_val.values - preds
        weights = np.where(residual > 0, penalty, 1.0)
        fold_losses.append(np.mean(weights * (residual ** 2)))
    return {'loss': np.mean(fold_losses), 'status': STATUS_OK}


def objective_lgbm(params, X_train, y_train, config, penalty):
    import lightgbm as lgb
    params = params.copy()
    for key in ['n_estimators', 'num_leaves', 'max_depth', 'min_child_samples']:
        if key in params:
            params[key] = int(params[key])

    fixed = config['models']['LightGBM'].get('fixed_params', {})
    params.update(fixed)

    tscv = TimeSeriesSplit(n_splits=config['models']['hpo']['cv_splits'])
    fold_losses = []
    early_stop = config['models']['hpo']['hpo_trial_params']['LightGBM']['early_stopping_rounds']

    for train_idx, val_idx in tscv.split(X_train):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        # Use custom asymmetric loss as LightGBM objective
        custom_obj = make_asymmetric_mse_lgbm(penalty)
        params['objective'] = custom_obj
        params['verbose'] = -1
        model = get_lgbm_model(params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric='rmse',
            callbacks=[
                lgb.early_stopping(early_stop, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        del params['objective']  # Remove callable before next iteration
        del params['verbose']
        preds = model.predict(X_val)
        residual = y_val.values - preds
        weights = np.where(residual > 0, penalty, 1.0)
        fold_losses.append(np.mean(weights * (residual ** 2)))
    return {'loss': np.mean(fold_losses), 'status': STATUS_OK}


def objective_tcn(params, X_train_seq, X_train_static, y_train_seq,
                  config, penalty, n_static_features):
    import tensorflow as tf

    params_clean = {
        'nb_filters': int(params['nb_filters']),
        'kernel_size': int(params['kernel_size']),
        'dilations': params['dilations'],
        'tcn_dropout_rate': params['tcn_dropout_rate'],
        'dense_dropout_rate': params['dense_dropout_rate'],
        'learning_rate': params['learning_rate'],
    }

    loss_fn = make_asymmetric_mse_keras(penalty)
    model = get_tcn_model(config, params_clean, n_static_features, loss_fn=loss_fn)

    n = len(y_train_seq)
    split_idx = int(n * 0.85)
    X_seq_tr, X_seq_val = X_train_seq[:split_idx], X_train_seq[split_idx:]
    X_st_tr, X_st_val = X_train_static[:split_idx], X_train_static[split_idx:]
    y_tr, y_val = y_train_seq[:split_idx], y_train_seq[split_idx:]

    trial_params = config['models']['hpo']['hpo_trial_params']['TCN']
    model.fit(
        [X_seq_tr, X_st_tr], y_tr,
        validation_data=([X_seq_val, X_st_val], y_val),
        epochs=trial_params['epochs'],
        batch_size=64,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                patience=trial_params['early_stopping_patience'],
                restore_best_weights=True, verbose=0
            )
        ],
        verbose=0,
    )
    val_preds = model.predict([X_seq_val, X_st_val], verbose=0).flatten()
    residual = y_val - val_preds
    weights = np.where(residual > 0, penalty, 1.0)
    val_loss = np.mean(weights * (residual ** 2))

    tf.keras.backend.clear_session()
    return {'loss': val_loss, 'status': STATUS_OK}


# ===================================================================
# SEARCH SPACE BUILDER
# ===================================================================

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
        else:
            raise ValueError(f"Unknown distribution: {dist}")
    return space


# ===================================================================
# MAIN
# ===================================================================

def main():
    setup_logging()
    config = load_config("config.yaml")
    seed = config['project']['seed']
    set_all_seeds(seed)
    penalty = config['evaluation']['asymmetric_loss_penalty']

    output_dir = Path(config['paths']['outputs_dir'])
    pred_dir = output_dir / 'predictions'
    pred_dir.mkdir(parents=True, exist_ok=True)

    # --- Load and process data ---
    logging.info("=" * 60)
    logging.info("STEP 1: Data Loading and Feature Engineering")
    logging.info("=" * 60)
    df_raw = load_and_aggregate_data(config)
    df = create_features(df_raw, config)

    target_col = config['data_processing']['target_column']
    feature_cols = get_feature_columns(df, target_col)

    # --- Chronological split ---
    split_date = config['splitting']['test_split_date']
    train_df = df[df.index < split_date]
    test_df = df[df.index >= split_date]
    logging.info(f"Train: {len(train_df)} samples, Test: {len(test_df)} samples")

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    max_evals = config['models']['hpo']['max_evals']
    all_metrics = {}
    best_params = {}

    # =================================================================
    # MODEL 1: Seasonal Naive
    # =================================================================
    logging.info("=" * 60)
    logging.info("MODEL: SeasonalNaive")
    logging.info("=" * 60)

    seasonal_period = 168  # 1 week in hours
    y_pred_naive = []
    for t in test_df.index:
        lookback_time = t - pd.Timedelta(hours=seasonal_period)
        if lookback_time in df_raw.index:
            y_pred_naive.append(float(df_raw.loc[lookback_time, target_col]))
        else:
            y_pred_naive.append(np.nan)

    naive_pred_df = pd.DataFrame({
        'y_true': y_test.values,
        'y_pred': y_pred_naive,
    }, index=test_df.index)
    naive_pred_df.dropna(inplace=True)

    naive_pred_df.to_csv(pred_dir / 'SeasonalNaive_test_predictions.csv')
    all_metrics['SeasonalNaive'] = calculate_all_metrics(
        naive_pred_df['y_true'].values, naive_pred_df['y_pred'].values, penalty
    )
    best_params['SeasonalNaive'] = {'seasonal_period': seasonal_period}
    logging.info(f"SeasonalNaive metrics: {all_metrics['SeasonalNaive']}")

    # =================================================================
    # MODEL: ETS
    # =================================================================
    logging.info("=" * 60)
    logging.info("MODEL: ETS")
    logging.info("=" * 60)

    try:
        ets_model = fit_ets(train_series_raw, config)
        ets_preds = predict_ets(ets_model, n_test)

        ets_pred_df = pd.DataFrame({
            'y_true': test_series_raw.values[:len(ets_preds)],
            'y_pred': ets_preds,
        }, index=test_series_raw.index[:len(ets_preds)])
        ets_pred_df.to_csv(pred_dir / 'ETS_test_predictions.csv')

        all_metrics['ETS'] = calculate_all_metrics(
            ets_pred_df['y_true'].values, ets_pred_df['y_pred'].values, penalty
        )
        best_params['ETS'] = {
            'trend': config['models']['ETS']['trend'],
            'seasonal': config['models']['ETS']['seasonal'],
            'seasonal_periods': config['models']['ETS']['seasonal_periods'],
            'aic': float(ets_model.aic) if hasattr(ets_model, 'aic') else None,
        }
        logging.info(f"ETS metrics: {all_metrics['ETS']}")
    except Exception as e:
        logging.error(f"ETS failed: {e}")
        all_metrics['ETS'] = {'error': str(e)}
        best_params['ETS'] = {'error': str(e)}

    # =================================================================
    # MODEL 4: Ridge Regression (with HPO)
    # =================================================================
    logging.info("=" * 60)
    logging.info("MODEL: Ridge (HPO)")
    logging.info("=" * 60)

    ridge_space = build_search_space(config['models']['Ridge']['search_space'])
    ridge_trials = Trials()
    ridge_obj = partial(objective_ridge, X_train=X_train, y_train=y_train,
                        config=config, penalty=penalty)
    set_all_seeds(seed)
    fmin(ridge_obj, ridge_space, algo=tpe.suggest, max_evals=max_evals,
         trials=ridge_trials, rstate=np.random.default_rng(seed), show_progressbar=False)

    ridge_best = ridge_trials.best_trial['result']
    ridge_best_params = {k: v[0] for k, v in ridge_trials.best_trial['misc']['vals'].items()}
    logging.info(f"Ridge best params: {ridge_best_params}")

    ridge_model = get_ridge_model(ridge_best_params)
    ridge_model.fit(X_train, y_train)
    ridge_preds = ridge_model.predict(X_test)

    ridge_pred_df = pd.DataFrame({
        'y_true': y_test.values,
        'y_pred': ridge_preds,
    }, index=test_df.index)
    ridge_pred_df.to_csv(pred_dir / 'Ridge_test_predictions.csv')

    all_metrics['Ridge'] = calculate_all_metrics(y_test.values, ridge_preds, penalty)
    best_params['Ridge'] = ridge_best_params

    # Save Ridge feature importance for ablation config 10
    ridge_importance = pd.Series(
        np.abs(ridge_model.coef_), index=feature_cols
    ).sort_values(ascending=False)
    ridge_importance.name = 'importance'
    ridge_importance.index.name = 'feature'
    ridge_importance.to_csv(output_dir / 'ridge_feature_importance.csv')
    logging.info(f"Ridge metrics: {all_metrics['Ridge']}")

    # =================================================================
    # MODEL 5: LightGBM (with HPO)
    # =================================================================
    logging.info("=" * 60)
    logging.info("MODEL: LightGBM (HPO)")
    logging.info("=" * 60)

    lgbm_space = build_search_space(config['models']['LightGBM']['search_space'])
    lgbm_trials = Trials()
    lgbm_obj = partial(objective_lgbm, X_train=X_train, y_train=y_train,
                       config=config, penalty=penalty)
    set_all_seeds(seed)
    fmin(lgbm_obj, lgbm_space, algo=tpe.suggest, max_evals=max_evals,
         trials=lgbm_trials, rstate=np.random.default_rng(seed), show_progressbar=False)

    lgbm_best_params = {k: v[0] for k, v in lgbm_trials.best_trial['misc']['vals'].items()}
    for key in ['n_estimators', 'num_leaves', 'max_depth', 'min_child_samples']:
        if key in lgbm_best_params:
            lgbm_best_params[key] = int(lgbm_best_params[key])

    fixed = config['models']['LightGBM'].get('fixed_params', {})
    lgbm_final_params = {**lgbm_best_params, **fixed}

    # ==== FINAL TRAINING — TWO-PHASE PROTOCOL ====
    # Phase 1: Fit on 85% of X_train, use last 15% as an internal validation
    # set for early stopping. Record the best_iteration.
    # Phase 2: Refit on 100% of X_train for exactly `best_iteration` rounds
    # (no early stopping), so the final model uses all available training data.
    final_cfg = config['finalization']['final_training_params']['LightGBM']
    lgbm_final_params['n_estimators'] = final_cfg['n_estimators']

    val_split = int(len(X_train) * 0.85)
    X_train_phase1, X_val = X_train.iloc[:val_split], X_train.iloc[val_split:]
    y_train_phase1, y_val = y_train.iloc[:val_split], y_train.iloc[val_split:]

    import lightgbm as lgb
    lgbm_final_params['objective'] = make_asymmetric_mse_lgbm(penalty)
    lgbm_final_params['verbose'] = -1

    # --- Phase 1: early stopping on internal validation split ---
    lgbm_phase1 = get_lgbm_model(lgbm_final_params)
    lgbm_phase1.fit(
        X_train_phase1, y_train_phase1,
        eval_set=[(X_val, y_val)],
        eval_metric='rmse',
        callbacks=[
            lgb.early_stopping(final_cfg['early_stopping_rounds'], verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )
    lgbm_best_iteration = lgbm_phase1.best_iteration_
    logging.info(f"LightGBM Phase 1 best_iteration: {lgbm_best_iteration}")

    # --- Phase 2: retrain on full X_train for best_iteration rounds ---
    lgbm_phase2_params = {**lgbm_final_params, 'n_estimators': lgbm_best_iteration}
    lgbm_model = get_lgbm_model(lgbm_phase2_params)
    lgbm_model.fit(X_train, y_train)
    logging.info(f"LightGBM Phase 2 fitted on full training set "
                 f"({len(X_train)} samples) for {lgbm_best_iteration} rounds")

    lgbm_preds = lgbm_model.predict(X_test)

    lgbm_pred_df = pd.DataFrame({
        'y_true': y_test.values,
        'y_pred': lgbm_preds,
    }, index=test_df.index)
    lgbm_pred_df.to_csv(pred_dir / 'LightGBM_test_predictions.csv')

    all_metrics['LightGBM'] = calculate_all_metrics(y_test.values, lgbm_preds, penalty)
    best_params['LightGBM'] = lgbm_best_params
    logging.info(f"LightGBM metrics: {all_metrics['LightGBM']}")

    # =================================================================
    # MODEL 6: TCN (with HPO)
    # =================================================================
    logging.info("=" * 60)
    logging.info("MODEL: TCN (HPO)")
    logging.info("=" * 60)
    import tensorflow as tf

    seq_len = config['models']['TCN']['architecture']['sequence_length']

    # Scale data for TCN
    scaler = MinMaxScaler()
    train_scaled = train_df.copy()
    test_scaled = test_df.copy()
    all_cols = feature_cols + [target_col]
    train_scaled[all_cols] = scaler.fit_transform(train_df[all_cols])
    test_scaled[all_cols] = scaler.transform(test_df[all_cols])

    X_train_seq, X_train_static, y_train_seq = create_hybrid_sequences(
        train_scaled, target_col, feature_cols, seq_len
    )
    # Prepend the last seq_len rows of training data so TCN can predict
    # from the very first test hour (using training tail as lookback window)
    test_with_lookback = pd.concat([train_scaled.iloc[-seq_len:], test_scaled])
    X_test_seq, X_test_static, y_test_seq = create_hybrid_sequences(
        test_with_lookback, target_col, feature_cols, seq_len
    )

    n_static = X_train_static.shape[1]

    tcn_space = build_search_space(config['models']['TCN']['search_space'])
    tcn_trials = Trials()
    tcn_obj = partial(objective_tcn, X_train_seq=X_train_seq,
                      X_train_static=X_train_static, y_train_seq=y_train_seq,
                      config=config, penalty=penalty, n_static_features=n_static)
    tcn_max_evals = config['models']['hpo'].get('tcn_max_evals', max_evals)
    set_all_seeds(seed)
    fmin(tcn_obj, tcn_space, algo=tpe.suggest, max_evals=tcn_max_evals,
         trials=tcn_trials, rstate=np.random.default_rng(seed), show_progressbar=False)

    tcn_best_vals = tcn_trials.best_trial['misc']['vals']
    # Resolve hp.choice indices back to actual values
    tcn_search = config['models']['TCN']['search_space']
    tcn_best_params = {}
    for k, v in tcn_best_vals.items():
        val = v[0]
        if k in tcn_search and tcn_search[k]['dist'] == 'choice':
            tcn_best_params[k] = tcn_search[k]['options'][int(val)]
        else:
            tcn_best_params[k] = val

    for k in ['nb_filters', 'kernel_size']:
        if k in tcn_best_params:
            tcn_best_params[k] = int(tcn_best_params[k])

    logging.info(f"TCN best params: {tcn_best_params}")

    # ==== FINAL TCN TRAINING — TWO-PHASE PROTOCOL ====
    # Phase 1: fit on 85% of training sequences with early stopping on the
    # last 15% to discover the best epoch. Phase 2: retrain from scratch on
    # 100% of training sequences for exactly best_epoch epochs (no early
    # stopping), mirroring the Kaggle/M-competition "refit on full data"
    # protocol applied uniformly to LightGBM, TCN, and LSTM.
    final_tcn_cfg = config['finalization']['final_training_params']['TCN']
    n_train = len(y_train_seq)
    split_idx = int(n_train * 0.85)

    # --- Phase 1: early stopping on internal validation split ---
    set_all_seeds(seed)
    loss_fn = make_asymmetric_mse_keras(penalty)
    tcn_phase1 = get_tcn_model(config, tcn_best_params, n_static, loss_fn=loss_fn)

    es_cb = tf.keras.callbacks.EarlyStopping(
        patience=final_tcn_cfg['early_stopping_patience'],
        restore_best_weights=True, verbose=1
    )
    tcn_phase1.fit(
        [X_train_seq[:split_idx], X_train_static[:split_idx]], y_train_seq[:split_idx],
        validation_data=(
            [X_train_seq[split_idx:], X_train_static[split_idx:]],
            y_train_seq[split_idx:]
        ),
        epochs=final_tcn_cfg['epochs'],
        batch_size=final_tcn_cfg['batch_size'],
        callbacks=[es_cb],
        verbose=1,
    )
    # Determine best_epoch. If early stopping triggered, es_cb.best_epoch is
    # available in TF >= 2.10; fall back to stopped_epoch - patience otherwise.
    best_epoch = getattr(es_cb, 'best_epoch', None)
    if best_epoch is None or best_epoch == 0:
        if es_cb.stopped_epoch > 0:
            best_epoch = max(1, es_cb.stopped_epoch - final_tcn_cfg['early_stopping_patience'])
        else:
            best_epoch = final_tcn_cfg['epochs']
    # best_epoch is 0-indexed in TF, add 1 to get the number of epochs
    tcn_best_epoch_count = int(best_epoch) + 1 if hasattr(es_cb, 'best_epoch') else int(best_epoch)
    logging.info(f"TCN Phase 1 best_epoch: {tcn_best_epoch_count}")

    # --- Phase 2: refit on 100% of training sequences for best_epoch epochs ---
    set_all_seeds(seed)
    tcn_model = get_tcn_model(config, tcn_best_params, n_static, loss_fn=loss_fn)
    tcn_model.fit(
        [X_train_seq, X_train_static], y_train_seq,
        epochs=tcn_best_epoch_count,
        batch_size=final_tcn_cfg['batch_size'],
        verbose=1,
    )
    logging.info(f"TCN Phase 2 fitted on full training sequences "
                 f"({len(y_train_seq)} samples) for {tcn_best_epoch_count} epochs")

    tcn_preds_scaled = tcn_model.predict([X_test_seq, X_test_static], verbose=0).flatten()

    # Inverse-transform predictions: we need to reconstruct the full array
    # to inverse-transform just the target column
    target_idx = all_cols.index(target_col)
    dummy = np.zeros((len(tcn_preds_scaled), len(all_cols)))
    dummy[:, target_idx] = tcn_preds_scaled
    tcn_preds = scaler.inverse_transform(dummy)[:, target_idx]

    dummy_true = np.zeros((len(y_test_seq), len(all_cols)))
    dummy_true[:, target_idx] = y_test_seq
    tcn_true = scaler.inverse_transform(dummy_true)[:, target_idx]

    # Align index — with lookback prepend, TCN now covers the full test set
    tcn_test_index = test_df.index[:len(tcn_preds)]

    tcn_pred_df = pd.DataFrame({
        'y_true': tcn_true,
        'y_pred': tcn_preds,
    }, index=tcn_test_index)
    tcn_pred_df.to_csv(pred_dir / 'TCN_test_predictions.csv')

    all_metrics['TCN'] = calculate_all_metrics(tcn_true, tcn_preds, penalty)
    best_params['TCN'] = tcn_best_params
    logging.info(f"TCN metrics: {all_metrics['TCN']}")

    tf.keras.backend.clear_session()

    # =================================================================
    # SAVE CONSOLIDATED RESULTS
    # =================================================================
    logging.info("=" * 60)
    logging.info("Saving consolidated results...")
    logging.info("=" * 60)

    # Metrics table
    metrics_df = pd.DataFrame(all_metrics).T
    metrics_df.index.name = 'Model'
    metrics_df.to_csv(output_dir / 'model_metrics.csv')
    logging.info(f"\n{metrics_df.to_string()}")

    # Best hyperparameters (convert numpy types for JSON)
    def convert_for_json(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    serializable_params = {}
    for model_name, params in best_params.items():
        serializable_params[model_name] = {
            k: convert_for_json(v) for k, v in params.items()
        }

    with open(output_dir / 'best_hyperparameters.json', 'w') as f:
        json.dump(serializable_params, f, indent=2)

    logging.info("All models trained and results saved successfully.")
    logging.info(f"Predictions: {pred_dir}")
    logging.info(f"Metrics: {output_dir / 'model_metrics.csv'}")
    logging.info(f"Best params: {output_dir / 'best_hyperparameters.json'}")


if __name__ == '__main__':
    main()
