import numpy as np
import logging
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict


def calculate_standard_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculates MAE, RMSE, and R-squared."""
    metrics = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred)
    }
    logging.info(f"Standard metrics: {metrics}")
    return metrics


def calculate_auct(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Average Undercount: mean of positive residuals (under-predictions only)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    residual = y_true - y_pred
    undercounts = residual[residual > 0]
    if len(undercounts) == 0:
        return 0.0
    return float(np.mean(undercounts))


def calculate_asymmetric_mse(y_true: np.ndarray, y_pred: np.ndarray, penalty: float = 2.0) -> float:
    """Asymmetric MSE: penalizes underpredictions by factor `penalty`."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    residual = y_true - y_pred
    weights = np.where(residual > 0, penalty, 1.0)
    return float(np.mean(weights * (residual ** 2)))


def calculate_asymmetric_rmse(y_true: np.ndarray, y_pred: np.ndarray, penalty: float = 2.0) -> float:
    """Square root of asymmetric MSE."""
    return float(np.sqrt(calculate_asymmetric_mse(y_true, y_pred, penalty)))


def calculate_directional_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Directional error metrics: under/over prediction percentages and mean errors."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    residual = y_true - y_pred

    under_mask = residual > 0
    over_mask = residual < 0
    n_total = len(residual)

    return {
        'underpredict_pct': float(np.sum(under_mask) / n_total * 100),
        'overpredict_pct': float(np.sum(over_mask) / n_total * 100),
        'mean_underpredict_error': float(np.mean(residual[under_mask])) if np.sum(under_mask) > 0 else 0.0,
        'mean_overpredict_error': float(np.mean(np.abs(residual[over_mask]))) if np.sum(over_mask) > 0 else 0.0,
    }


def calculate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, penalty: float = 2.0) -> Dict[str, float]:
    """Calculates all metrics in one call. Returns a flat dictionary."""
    metrics = calculate_standard_metrics(y_true, y_pred)
    metrics['AUCt'] = calculate_auct(y_true, y_pred)
    metrics['AsymMSE'] = calculate_asymmetric_mse(y_true, y_pred, penalty)
    metrics['AsymRMSE'] = calculate_asymmetric_rmse(y_true, y_pred, penalty)
    metrics.update(calculate_directional_metrics(y_true, y_pred))
    return metrics
