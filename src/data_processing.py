import pandas as pd
import logging
from pathlib import Path


def load_and_aggregate_data(config: dict) -> pd.DataFrame:
    """
    Loads raw patient registration data, parses timestamps, aggregates
    into an hourly time series, and saves the processed result.
    """
    logging.info("--- Starting Data Loading and Aggregation ---")

    raw_data_path = Path(config['paths']['raw_data_dir']) / config['paths']['raw_filename']
    processed_data_path = Path(config['paths']['processed_data_dir']) / config['paths']['processed_filename']
    processed_data_path.parent.mkdir(parents=True, exist_ok=True)

    logging.info(f"Loading raw data from: {raw_data_path}")
    df = pd.read_csv(raw_data_path)
    logging.info(f"Successfully loaded {len(df)} raw records.")

    date_col = 'Date'
    time_col = 'Regestration time'

    logging.info("Parsing and combining date and time columns...")
    datetime_str = df[date_col].astype(str) + ' ' + df[time_col].astype(str)
    datetime_format = "%A, %B %d, %Y %I:%M:%S %p"

    df[config['data_processing']['datetime_column']] = pd.to_datetime(
        datetime_str, format=datetime_format, errors='coerce'
    )

    failed_parses = df[config['data_processing']['datetime_column']].isna().sum()
    if failed_parses > 0:
        logging.warning(f"{failed_parses} rows had invalid date/time formats and will be dropped.")
        df.dropna(subset=[config['data_processing']['datetime_column']], inplace=True)

    df.set_index(config['data_processing']['datetime_column'], inplace=True)
    df.sort_index(inplace=True)
    logging.info(f"Data indexed. Time range: {df.index.min()} to {df.index.max()}")

    freq = config['data_processing']['aggregation_period']
    target_col = config['data_processing']['target_column']
    id_col_to_count = 'patient ID'

    logging.info(f"Aggregating data to '{freq}' frequency...")
    df_agg = df[id_col_to_count].resample(freq).count().to_frame(name=target_col)

    if df.shape[0] != df_agg[target_col].sum():
        logging.warning("Mismatch between total raw counts and sum of aggregated counts.")
    else:
        logging.info("Aggregation count check passed.")

    logging.info(f"Saving processed data to: {processed_data_path}")
    df_agg.to_parquet(processed_data_path)
    logging.info("--- Data Loading and Aggregation Complete ---")

    return df_agg
