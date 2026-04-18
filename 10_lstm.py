"""
10_lstm.py

Hybrid LSTM baseline, added as an additional deep learning comparison
alongside the TCN. This script is self-contained and follows the same
pipeline as the other models: Bayesian HPO (TPE) with time-series CV,
chronological train/val split for early stopping, and final evaluation on
the held-out test set. Results are merged into the existing output files
(model_metrics.csv, predictions directory, best_hyperparameters.json) so
that the downstream scripts (statistical_tests, confusion_matrix, paper
tables) can pick LSTM up without modification.

Usage:
    ./venv/Scripts/python.exe 10_lstm.py
"""
import json
import logging
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from hyperopt import Trials, fmin, hp, tpe, STATUS_OK
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler

from src.data_processing import load_and_aggregate_data
from src.feature_engineering import create_features, get_feature_columns
from src.evaluation import calculate_all_metrics
from src.models import get_lstm_model
from src.utils import load_config, setup_logging, set_all_seeds, create_hybrid_sequences


def make_asymmetric_mse_keras(penalty):
    """Factory for Keras asymmetric MSE loss with given penalty."""
    def asymmetric_mse_keras(y_true, y_pred):
        residual = y_true - y_pred
        loss = tf.reduce_mean(
            tf.square(residual) * tf.where(residual > 0, penalty, 1.0), axis=-1
        )
        return loss
    return asymmetric_mse_keras


def build_search_space(space_config):
    """Converts config search space dict to hyperopt hp objects."""
    space = {}
    for name, spec in space_config.items():
        dist = spec['dist']
        if dist == 'loguniform':
            space[name] = hp.loguniform(name, spec['low'], spec['high'])
        elif dist == 'uniform':
            space[name] = hp.uniform(name, spec['low'], spec['high'])
        elif dist == 'quniform':
            space[name] = hp.quniform(name, spec['low'], spec['high'], spec['q'])
        elif dist == 'choice':
            space[name] = hp.choice(name, spec['options'])
    return space


def objective_lstm(params, X_train_seq, X_train_static, y_train_seq,
                   config, penalty, n_static_features):
    """HPO objective: train LSTM on a chronological 85/15 split of the
    training sequences and return the asymmetric MSE on the validation tail."""
    params_clean = {
        'lstm_units': int(params['lstm_units']),
        'num_layers': int(params['num_layers']),
        'lstm_dropout_rate': params['lstm_dropout_rate'],
        'dense_dropout_rate': params['dense_dropout_rate'],
        'learning_rate': params['learning_rate'],
    }

    loss_fn = make_asymmetric_mse_keras(penalty)
    model = get_lstm_model(config, params_clean, n_static_features, loss_fn=loss_fn)

    n = len(y_train_seq)
    split_idx = int(n * 0.85)
    X_seq_tr, X_seq_val = X_train_seq[:split_idx], X_train_seq[split_idx:]
    X_st_tr, X_st_val = X_train_static[:split_idx], X_train_static[split_idx:]
    y_tr, y_val = y_train_seq[:split_idx], y_train_seq[split_idx:]

    trial_params = config['models']['hpo']['hpo_trial_params']['LSTM']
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
    loss = float(np.mean(weights * residual ** 2))

    tf.keras.backend.clear_session()
    return {'loss': loss, 'status': STATUS_OK}


def main():
    setup_logging()
    config = load_config("config.yaml")
    seed = config['project']['seed']
    penalty = config['evaluation']['asymmetric_loss_penalty']
    max_evals = config['models']['hpo']['max_evals']

    output_dir = Path(config['paths']['outputs_dir'])
    pred_dir = output_dir / 'predictions'
    pred_dir.mkdir(parents=True, exist_ok=True)

    logging.info("=" * 60)
    logging.info("MODEL: LSTM (HPO)")
    logging.info("=" * 60)

    # ------------------------------------------------------------------
    # Load and prepare data (same pipeline as 00_train_all_models.py)
    # ------------------------------------------------------------------
    df_raw = load_and_aggregate_data(config)
    df = create_features(df_raw, config)
    target_col = config['data_processing']['target_column']
    feature_cols = get_feature_columns(df, target_col)

    split_date = config['splitting']['test_split_date']
    train_df = df[df.index < split_date]
    test_df = df[df.index >= split_date]

    seq_len = config['models']['LSTM']['architecture']['sequence_length']

    scaler = MinMaxScaler()
    train_scaled = train_df.copy()
    test_scaled = test_df.copy()
    all_cols = feature_cols + [target_col]
    train_scaled[all_cols] = scaler.fit_transform(train_df[all_cols])
    test_scaled[all_cols] = scaler.transform(test_df[all_cols])

    X_train_seq, X_train_static, y_train_seq = create_hybrid_sequences(
        train_scaled, target_col, feature_cols, seq_len
    )
    # Prepend last seq_len rows of training so LSTM can predict from the
    # very first test hour (uses training tail as the lookback window).
    test_with_lookback = pd.concat([train_scaled.iloc[-seq_len:], test_scaled])
    X_test_seq, X_test_static, y_test_seq = create_hybrid_sequences(
        test_with_lookback, target_col, feature_cols, seq_len
    )

    n_static = X_train_static.shape[1]

    # ------------------------------------------------------------------
    # Bayesian hyperparameter optimization
    # ------------------------------------------------------------------
    lstm_space = build_search_space(config['models']['LSTM']['search_space'])
    lstm_trials = Trials()
    lstm_obj = partial(objective_lstm, X_train_seq=X_train_seq,
                       X_train_static=X_train_static, y_train_seq=y_train_seq,
                       config=config, penalty=penalty, n_static_features=n_static)
    lstm_max_evals = config['models']['hpo'].get('lstm_max_evals', max_evals)
    set_all_seeds(seed)
    fmin(lstm_obj, lstm_space, algo=tpe.suggest, max_evals=lstm_max_evals,
         trials=lstm_trials, rstate=np.random.default_rng(seed),
         show_progressbar=False)

    lstm_best_vals = lstm_trials.best_trial['misc']['vals']
    lstm_search = config['models']['LSTM']['search_space']
    lstm_best_params = {}
    for k, v in lstm_best_vals.items():
        val = v[0]
        if k in lstm_search and lstm_search[k]['dist'] == 'choice':
            lstm_best_params[k] = lstm_search[k]['options'][int(val)]
        else:
            lstm_best_params[k] = val

    for k in ['lstm_units', 'num_layers']:
        if k in lstm_best_params:
            lstm_best_params[k] = int(lstm_best_params[k])

    logging.info(f"LSTM best params: {lstm_best_params}")

    # ------------------------------------------------------------------
    # Final training — TWO-PHASE PROTOCOL (identical to TCN and LightGBM).
    # Phase 1: fit on 85% of training sequences with early stopping on the
    # last 15% to discover the best epoch. Phase 2: retrain from scratch on
    # 100% of training sequences for exactly best_epoch epochs (no early
    # stopping). This ensures all iterative models are trained on the full
    # training set under a uniformly determined training budget.
    # ------------------------------------------------------------------
    final_cfg = config['finalization']['final_training_params']['LSTM']
    n_train = len(y_train_seq)
    split_idx = int(n_train * 0.85)

    # --- Phase 1: early stopping on internal validation split ---
    set_all_seeds(seed)
    loss_fn = make_asymmetric_mse_keras(penalty)
    lstm_phase1 = get_lstm_model(config, lstm_best_params, n_static, loss_fn=loss_fn)

    es_cb = tf.keras.callbacks.EarlyStopping(
        patience=final_cfg['early_stopping_patience'],
        restore_best_weights=True, verbose=1
    )
    lstm_phase1.fit(
        [X_train_seq[:split_idx], X_train_static[:split_idx]],
        y_train_seq[:split_idx],
        validation_data=(
            [X_train_seq[split_idx:], X_train_static[split_idx:]],
            y_train_seq[split_idx:]
        ),
        epochs=final_cfg['epochs'],
        batch_size=final_cfg['batch_size'],
        callbacks=[es_cb],
        verbose=1,
    )
    best_epoch = getattr(es_cb, 'best_epoch', None)
    if best_epoch is None or best_epoch == 0:
        if es_cb.stopped_epoch > 0:
            best_epoch = max(1, es_cb.stopped_epoch - final_cfg['early_stopping_patience'])
        else:
            best_epoch = final_cfg['epochs']
    lstm_best_epoch_count = int(best_epoch) + 1 if hasattr(es_cb, 'best_epoch') else int(best_epoch)
    logging.info(f"LSTM Phase 1 best_epoch: {lstm_best_epoch_count}")

    # --- Phase 2: refit on 100% of training sequences for best_epoch epochs ---
    set_all_seeds(seed)
    lstm_model = get_lstm_model(config, lstm_best_params, n_static, loss_fn=loss_fn)
    lstm_model.fit(
        [X_train_seq, X_train_static], y_train_seq,
        epochs=lstm_best_epoch_count,
        batch_size=final_cfg['batch_size'],
        verbose=1,
    )
    logging.info(f"LSTM Phase 2 fitted on full training sequences "
                 f"({len(y_train_seq)} samples) for {lstm_best_epoch_count} epochs")

    lstm_preds_scaled = lstm_model.predict(
        [X_test_seq, X_test_static], verbose=0
    ).flatten()

    # Inverse transform just the target column
    target_idx = all_cols.index(target_col)
    dummy = np.zeros((len(lstm_preds_scaled), len(all_cols)))
    dummy[:, target_idx] = lstm_preds_scaled
    lstm_preds = scaler.inverse_transform(dummy)[:, target_idx]

    dummy_true = np.zeros((len(y_test_seq), len(all_cols)))
    dummy_true[:, target_idx] = y_test_seq
    lstm_true = scaler.inverse_transform(dummy_true)[:, target_idx]

    lstm_test_index = test_df.index[:len(lstm_preds)]
    pred_df = pd.DataFrame(
        {'y_true': lstm_true, 'y_pred': lstm_preds},
        index=lstm_test_index,
    )
    pred_df.to_csv(pred_dir / 'LSTM_test_predictions.csv')
    logging.info(f"LSTM predictions saved: {pred_dir / 'LSTM_test_predictions.csv'}")

    # ------------------------------------------------------------------
    # Compute metrics and merge into model_metrics.csv
    # ------------------------------------------------------------------
    lstm_metrics = calculate_all_metrics(lstm_true, lstm_preds, penalty)
    logging.info(f"LSTM metrics: {lstm_metrics}")

    metrics_path = output_dir / 'model_metrics.csv'
    if metrics_path.exists():
        metrics_df = pd.read_csv(metrics_path, index_col=0)
    else:
        metrics_df = pd.DataFrame()

    metrics_df.loc['LSTM'] = pd.Series(lstm_metrics)
    metrics_df.to_csv(metrics_path)
    logging.info(f"Updated metrics file: {metrics_path}")

    # ------------------------------------------------------------------
    # Merge best hyperparameters
    # ------------------------------------------------------------------
    hparams_path = output_dir / 'best_hyperparameters.json'
    if hparams_path.exists():
        with open(hparams_path) as f:
            hparams = json.load(f)
    else:
        hparams = {}
    hparams['LSTM'] = lstm_best_params
    with open(hparams_path, 'w') as f:
        json.dump(hparams, f, indent=2)
    logging.info(f"Updated hyperparameters file: {hparams_path}")

    tf.keras.backend.clear_session()
    logging.info("LSTM training complete.")


if __name__ == '__main__':
    main()
