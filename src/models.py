import logging
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Concatenate, Dropout, LSTM
from tensorflow.keras.models import Model
from tcn import TCN
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from typing import Dict, Any


# ===================================================================
# TABULAR MODELS
# ===================================================================

def get_ridge_model(params: Dict[str, Any]) -> Ridge:
    """Instantiates a Ridge Regression model."""
    logging.info(f"Instantiating Ridge with params: {params}")
    return Ridge(**params)


def get_lgbm_model(params: Dict[str, Any]) -> LGBMRegressor:
    """Instantiates a LightGBM Regressor."""
    logging.info(f"Instantiating LightGBM with params: {params}")
    return LGBMRegressor(**params)


# ===================================================================
# CLASSICAL TIME SERIES MODELS
# ===================================================================

def fit_arima(train_series, config: dict):
    """
    Fits an ARIMA model using pmdarima auto_arima.
    Returns the fitted model.
    """
    import pmdarima as pm

    seasonal = config['models']['ARIMA']['seasonal']
    m = config['models']['ARIMA']['seasonal_period']

    # Fit on last 2000 hours (~83 days) to keep SARIMA tractable
    # SARIMA with m=24 on >5000 points causes OOM
    max_train_len = 2000
    if len(train_series) > max_train_len:
        logging.info(f"Trimming training series from {len(train_series)} to last {max_train_len} for ARIMA tractability")
        train_series = train_series.iloc[-max_train_len:]

    logging.info(f"Fitting auto_arima (seasonal={seasonal}, m={m}, n={len(train_series)})...")
    model = pm.auto_arima(
        train_series,
        seasonal=seasonal,
        m=m,
        stepwise=True,
        suppress_warnings=True,
        error_action='ignore',
        max_order=5,
        max_p=3, max_q=3,
        max_P=1, max_Q=1,
        max_d=2, max_D=1,
        trace=False,
        n_jobs=1,
    )
    logging.info(f"ARIMA order: {model.order}, seasonal_order: {model.seasonal_order}")
    return model


def predict_arima(model, n_periods: int) -> np.ndarray:
    """Generates n_periods forecasts from a fitted ARIMA model."""
    preds = model.predict(n_periods=n_periods)
    return np.array(preds)


def fit_ets(train_series, config: dict):
    """
    Fits an ETS (Exponential Smoothing) model.
    Returns the fitted model.
    """
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    sp = config['models']['ETS']['seasonal_periods']
    trend = config['models']['ETS']['trend']
    seasonal = config['models']['ETS']['seasonal']

    logging.info(f"Fitting ETS (trend={trend}, seasonal={seasonal}, sp={sp})...")
    model = ExponentialSmoothing(
        train_series,
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=sp,
        initialization_method='estimated',
    ).fit(optimized=True)
    logging.info("ETS model fitted successfully.")
    return model


def predict_ets(model, n_periods: int) -> np.ndarray:
    """Generates n_periods forecasts from a fitted ETS model."""
    preds = model.forecast(n_periods)
    return np.array(preds)


# ===================================================================
# DEEP LEARNING MODELS
# ===================================================================

def get_tcn_model(config: Dict[str, Any], hpo_params: Dict[str, Any],
                  n_static_features: int, loss_fn=None) -> Model:
    """Builds and compiles the hybrid TCN model."""
    tcn_arch_config = config['models']['TCN']['architecture']

    nb_filters = int(hpo_params.get('nb_filters', 32))
    kernel_size = int(hpo_params.get('kernel_size', 3))
    dilations = hpo_params.get('dilations', [1, 2, 4, 8])
    tcn_dropout_rate = hpo_params.get('tcn_dropout_rate', 0.1)
    dense_dropout_rate = hpo_params.get('dense_dropout_rate', 0.2)
    learning_rate = hpo_params.get('learning_rate', 0.001)
    sequence_length = tcn_arch_config['sequence_length']

    logging.info(f"Building Hybrid TCN: filters={nb_filters}, kernel={kernel_size}, "
                 f"dilations={dilations}, seq_len={sequence_length}")

    sequential_input = Input(shape=(sequence_length, 1), name='sequential_input')
    static_input = Input(shape=(n_static_features,), name='static_input')

    tcn_layer = TCN(
        nb_filters=nb_filters,
        kernel_size=kernel_size,
        dilations=dilations,
        padding='causal',
        use_skip_connections=True,
        dropout_rate=tcn_dropout_rate,
        return_sequences=False,
        name='tcn_block'
    )(sequential_input)

    static_features = Dense(units=16, activation='relu', name='static_feature_processor')(static_input)
    combined = Concatenate(name='concatenate_branches')([tcn_layer, static_features])
    x = Dropout(dense_dropout_rate)(combined)

    for layer_params in tcn_arch_config['post_concat_dense_layers']:
        x = Dense(units=layer_params['units'], activation=layer_params['activation'])(x)

    output = Dense(1, name='output')(x)

    model = Model(inputs=[sequential_input, static_input], outputs=output, name='Hybrid_TCN')

    if loss_fn is None:
        loss_fn = 'mse'

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=loss_fn)

    return model


def get_lstm_model(config: Dict[str, Any], hpo_params: Dict[str, Any],
                   n_static_features: int, loss_fn=None) -> Model:
    """Builds and compiles a hybrid LSTM model mirroring the TCN hybrid
    architecture: a recurrent branch over the raw arrival sequence concatenated
    with a dense branch over the static engineered features.
    """
    lstm_arch_config = config['models']['LSTM']['architecture']

    lstm_units = int(hpo_params.get('lstm_units', 64))
    num_layers = int(hpo_params.get('num_layers', 1))
    lstm_dropout_rate = hpo_params.get('lstm_dropout_rate', 0.1)
    dense_dropout_rate = hpo_params.get('dense_dropout_rate', 0.2)
    learning_rate = hpo_params.get('learning_rate', 0.001)
    sequence_length = lstm_arch_config['sequence_length']

    logging.info(f"Building Hybrid LSTM: units={lstm_units}, layers={num_layers}, "
                 f"seq_len={sequence_length}")

    sequential_input = Input(shape=(sequence_length, 1), name='sequential_input')
    static_input = Input(shape=(n_static_features,), name='static_input')

    x_seq = sequential_input
    for i in range(num_layers):
        return_sequences = (i < num_layers - 1)
        x_seq = LSTM(
            units=lstm_units,
            return_sequences=return_sequences,
            dropout=lstm_dropout_rate,
            name=f'lstm_layer_{i + 1}'
        )(x_seq)

    static_features = Dense(units=16, activation='relu', name='static_feature_processor')(static_input)
    combined = Concatenate(name='concatenate_branches')([x_seq, static_features])
    x = Dropout(dense_dropout_rate)(combined)

    for layer_params in lstm_arch_config['post_concat_dense_layers']:
        x = Dense(units=layer_params['units'], activation=layer_params['activation'])(x)

    output = Dense(1, name='output')(x)

    model = Model(inputs=[sequential_input, static_input], outputs=output, name='Hybrid_LSTM')

    if loss_fn is None:
        loss_fn = 'mse'

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=loss_fn)

    return model
