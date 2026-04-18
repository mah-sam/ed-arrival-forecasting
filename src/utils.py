import yaml
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import random
import os


def set_all_seeds(seed_value: int = 42):
    """Sets random seeds for python, numpy, and tensorflow for reproducibility."""
    os.environ['PYTHONHASHSEED'] = str(seed_value)
    random.seed(seed_value)
    np.random.seed(seed_value)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed_value)
        logging.info(f'TensorFlow random seed set to {seed_value}.')
    except ImportError:
        logging.info('TensorFlow not found, skipping TF seed setting.')
    logging.info(f'Global random seeds set to {seed_value}.')


def load_config(config_path: str = "config.yaml") -> dict:
    """Loads a YAML configuration file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logging.info("Configuration file loaded successfully.")
        return config
    except FileNotFoundError:
        logging.error(f"Configuration file not found at: {config_path}")
        sys.exit(1)
    except Exception as e:
        logging.error(f"Error loading configuration file: {e}")
        sys.exit(1)


def setup_logging(log_path: str = None):
    """Sets up logging to console and optionally to a file."""
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_path:
        log_dir = Path(log_path).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path))

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers,
        force=True
    )


def create_hybrid_sequences(data: pd.DataFrame, target_col: str, static_cols: list, sequence_length: int):
    """
    Creates sequences for the hybrid TCN model using vectorized operations.
    Returns (X_seq, X_static, y) arrays.
    """
    logging.info("Creating hybrid sequences with vectorized operations...")

    target_data = data[target_col].values
    static_data = data[static_cols].values

    num_samples = len(data) - sequence_length

    from numpy.lib.stride_tricks import sliding_window_view
    X_seq_2d = sliding_window_view(target_data[:-1], window_shape=sequence_length)
    X_seq = X_seq_2d.astype(np.float32).reshape(num_samples, sequence_length, 1)
    X_static = static_data[sequence_length:sequence_length + num_samples].astype(np.float32)
    y = target_data[sequence_length:sequence_length + num_samples].astype(np.float32)

    logging.info(f"Created sequences: X_seq={X_seq.shape}, X_static={X_static.shape}, y={y.shape}")

    return X_seq, X_static, y
