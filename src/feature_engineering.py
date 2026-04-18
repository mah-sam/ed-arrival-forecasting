import pandas as pd
import numpy as np
import holidays
import logging
from typing import List, Optional


def create_features(
    df: pd.DataFrame,
    config: dict,
    enabled_groups: Optional[List[str]] = None,
    lag_days_override: Optional[int] = None,
    feature_subset: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Orchestrates feature creation with optional group toggling for ablation.

    Args:
        df: DataFrame with DatetimeIndex and target column.
        config: Project configuration dictionary.
        enabled_groups: List of groups to enable. Options:
            'cyclical', 'event', 'structured_lags', 'volatility', 'immediate_lags_only'
            If None, reads from config (all enabled by default).
        lag_days_override: Override days_back_to_scan (for ablation lag window experiments).
            Use 0 to disable structured lags entirely (only immediate 1-3h if applicable).
        feature_subset: If provided, filter final features to only these column names
            (for top-k feature ablation). Target column is always kept.

    Returns:
        DataFrame with engineered features, NaN rows dropped.
    """
    logging.info("--- Starting Feature Engineering ---")

    fe_config = config['feature_engineering']
    target_col = config['data_processing']['target_column']

    # Determine which groups to create
    if enabled_groups is None:
        # Read from config defaults
        groups = set()
        if fe_config['cyclical_features']['enabled']:
            groups.add('cyclical')
        if fe_config['event_features']['enabled']:
            groups.add('event')
        if fe_config['structured_lags']['enabled']:
            groups.add('structured_lags')
        if fe_config['volatility_lags']['enabled']:
            groups.add('volatility')
    else:
        groups = set(enabled_groups)

    logging.info(f"Enabled feature groups: {groups}")

    feature_dfs = [df]

    # --- Cyclical features ---
    if 'cyclical' in groups:
        cyclical_features = _create_cyclical_features(df, fe_config['cyclical_features']['attributes'])
        feature_dfs.append(cyclical_features)

    # --- Event features ---
    if 'event' in groups:
        event_features = _create_event_features(df, fe_config['event_features'])
        feature_dfs.append(event_features)

    # --- Structured lags ---
    if 'structured_lags' in groups:
        lag_config = fe_config['structured_lags'].copy()
        if lag_days_override is not None:
            lag_config['days_back_to_scan'] = lag_days_override
        structured_lags = _create_structured_lags(df, target_col, lag_config)
        feature_dfs.append(structured_lags)
    elif 'immediate_lags_only' in groups:
        # Only create lags 1, 2, 3 — no daily lookback
        immediate_lags = _create_immediate_lags(df, target_col)
        feature_dfs.append(immediate_lags)

    # --- Volatility lags ---
    if 'volatility' in groups:
        volatility_lags = _create_volatility_lags(df, target_col, fe_config['volatility_lags'])
        feature_dfs.append(volatility_lags)

    # Concatenate all
    logging.info(f"Concatenating {len(feature_dfs)} feature groups...")
    df_featured = pd.concat(feature_dfs, axis=1)

    # Handle duplicates from concat
    df_featured = df_featured.loc[:, ~df_featured.columns.duplicated()]

    # Cleanup
    initial_rows = len(df_featured)
    df_featured.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_featured.dropna(inplace=True)
    final_rows = len(df_featured)
    logging.info(f"Dropped {initial_rows - final_rows} rows due to NaNs.")

    # Apply feature subset filter (for top-k ablation)
    if feature_subset is not None:
        keep_cols = [target_col] + [c for c in feature_subset if c in df_featured.columns and c != target_col]
        missing = [c for c in feature_subset if c not in df_featured.columns]
        if missing:
            logging.warning(f"Feature subset: {len(missing)} requested features not found.")
        df_featured = df_featured[keep_cols]

    logging.info(f"Final feature set: {df_featured.shape[1]} columns, {df_featured.shape[0]} rows.")
    logging.info("--- Feature Engineering Complete ---")

    return df_featured


def get_feature_columns(df: pd.DataFrame, target_col: str) -> List[str]:
    """Returns all columns except the target column."""
    return [c for c in df.columns if c != target_col]


def _create_cyclical_features(df: pd.DataFrame, attributes: List[str]) -> pd.DataFrame:
    """Sine/cosine transforms for temporal attributes."""
    logging.info(f"Creating cyclical features for: {attributes}")
    periods = {
        'hour': 24, 'dayofweek': 7, 'dayofmonth': 31,
        'dayofyear': 366, 'month': 12, 'weekofyear': 53
    }
    new_features = {}
    for attr in attributes:
        if attr in periods:
            if attr == 'weekofyear':
                values = df.index.isocalendar().week.astype(float)
            else:
                values = getattr(df.index, attr)
            new_features[f'{attr}_sin'] = np.sin(2 * np.pi * values / periods[attr])
            new_features[f'{attr}_cos'] = np.cos(2 * np.pi * values / periods[attr])
    return pd.DataFrame(new_features, index=df.index)


def _create_event_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Binary indicators for holidays and weekends."""
    logging.info(f"Creating event features for country '{config['country_code']}'...")
    new_features = {}
    try:
        years = df.index.year.unique()
        country_holidays = holidays.CountryHoliday(config['country_code'], years=years)
        holiday_dates = pd.to_datetime(list(country_holidays.keys()))
        new_features['is_holiday'] = df.index.normalize().isin(holiday_dates).astype(int)
    except Exception as e:
        logging.error(f"Could not create holiday features: {e}. Defaulting to 0.")
        new_features['is_holiday'] = 0
    new_features['is_weekend'] = df.index.dayofweek.isin(config['weekend_days']).astype(int)
    return pd.DataFrame(new_features, index=df.index)


def _create_immediate_lags(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Creates only immediate lags (1, 2, 3 hours)."""
    logging.info("Creating immediate lags only (1, 2, 3 hours).")
    new_cols = {}
    for lag in [1, 2, 3]:
        new_cols[f'lag_{lag}h'] = df[target].shift(lag)
    return pd.DataFrame(new_cols, index=df.index)


def _create_structured_lags(df: pd.DataFrame, target: str, config: dict) -> pd.DataFrame:
    """Creates structured autoregressive lags: immediate + daily lookback."""
    days_back = config['days_back_to_scan']
    window = config['hours_window_per_day']
    logging.info(f"Creating structured lags: {days_back} days back, {window}-hour window.")

    lags_to_create = [1, 2, 3]  # Immediate lags always included

    for day in range(1, days_back + 1):
        base_lag = day * 24
        for hour_offset in range(window):
            lags_to_create.append(base_lag + hour_offset)

    new_cols = {}
    for lag in sorted(set(lags_to_create)):
        new_cols[f'lag_{lag}h'] = df[target].shift(lag)

    logging.info(f"Created {len(new_cols)} structured lag features.")
    return pd.DataFrame(new_cols, index=df.index)


def _create_volatility_lags(df: pd.DataFrame, target: str, config: dict) -> pd.DataFrame:
    """Creates lagged first and second-order differences."""
    n_lags = config['n_diff_lags']
    logging.info(f"Creating {n_lags} first and second-order volatility lags.")

    diff1 = df[target].diff(1)
    diff2 = diff1.diff(1)

    new_cols = {}
    for i in range(1, n_lags + 1):
        new_cols[f'lag_diff1_{i}h'] = diff1.shift(i)
        new_cols[f'lag_diff2_{i}h'] = diff2.shift(i)

    return pd.DataFrame(new_cols, index=df.index)
