"""
04_prediction_intervals.py
Conformal prediction intervals for Ridge model.
Addresses reviewer request for uncertainty estimation.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data_processing import load_and_aggregate_data
from src.feature_engineering import create_features, get_feature_columns
from src.models import get_ridge_model
from src.utils import load_config, setup_logging, set_all_seeds


def main():
    setup_logging()
    config = load_config("config.yaml")
    seed = config['project']['seed']
    set_all_seeds(seed)

    output_dir = Path(config['paths']['outputs_dir']) / 'prediction_intervals'
    output_dir.mkdir(parents=True, exist_ok=True)

    pi_config = config['prediction_intervals']
    calibration_days = pi_config['calibration_days']
    confidence_levels = pi_config['confidence_levels']

    target_col = config['data_processing']['target_column']
    split_date = config['splitting']['test_split_date']

    # Load and prepare data
    df_raw = load_and_aggregate_data(config)
    df = create_features(df_raw, config)
    feature_cols = get_feature_columns(df, target_col)

    train_df = df[df.index < split_date]
    test_df = df[df.index >= split_date]

    # Split training into proper-train and calibration
    cal_cutoff = train_df.index[-1] - pd.Timedelta(days=calibration_days)
    proper_train = train_df[train_df.index <= cal_cutoff]
    cal_df = train_df[train_df.index > cal_cutoff]

    logging.info(f"Proper training: {len(proper_train)}, Calibration: {len(cal_df)}, Test: {len(test_df)}")

    X_proper = proper_train[feature_cols]
    y_proper = proper_train[target_col]
    X_cal = cal_df[feature_cols]
    y_cal = cal_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    # Train Ridge on proper training set
    model = get_ridge_model({'alpha': 1.0})
    model.fit(X_proper, y_proper)

    # Compute nonconformity scores on calibration set
    cal_preds = model.predict(X_cal)
    cal_residuals = np.abs(y_cal.values - cal_preds)
    logging.info(f"Calibration residual stats: mean={cal_residuals.mean():.3f}, "
                 f"std={cal_residuals.std():.3f}, max={cal_residuals.max():.3f}")

    # Compute quantiles for each confidence level
    test_preds = model.predict(X_test)

    results_data = {
        'timestamp': test_df.index,
        'y_true': y_test.values,
        'y_pred': test_preds,
    }

    coverage_results = []

    for level in confidence_levels:
        alpha = 1 - level
        # Conformal quantile (finite-sample correction)
        n_cal = len(cal_residuals)
        q_level = np.ceil((1 - alpha) * (n_cal + 1)) / n_cal
        q_level = min(q_level, 1.0)
        q = np.quantile(cal_residuals, q_level)

        lower = test_preds - q
        upper = test_preds + q

        results_data[f'lower_{int(level*100)}'] = lower
        results_data[f'upper_{int(level*100)}'] = upper

        # Coverage
        in_interval = (y_test.values >= lower) & (y_test.values <= upper)
        coverage = np.mean(in_interval)
        avg_width = np.mean(upper - lower)

        coverage_results.append({
            'Confidence_Level': f'{int(level*100)}%',
            'Quantile_Width': q,
            'Coverage': coverage,
            'Avg_Interval_Width': avg_width,
            'N_Test': len(y_test),
        })
        logging.info(f"{int(level*100)}% CI: width={q:.2f}, coverage={coverage:.3f}, "
                     f"avg_width={avg_width:.2f}")

    # Save results
    intervals_df = pd.DataFrame(results_data)
    intervals_df.to_csv(output_dir / 'intervals.csv', index=False)

    coverage_df = pd.DataFrame(coverage_results)
    coverage_df.to_csv(output_dir / 'coverage_summary.csv', index=False)

    # ===================================================================
    # PLOT: Time series with prediction intervals
    # ===================================================================
    fig, ax = plt.subplots(figsize=(16, 6))

    x = range(len(test_preds))
    ax.plot(x, y_test.values, 'k-', label='Actual', linewidth=1.0, alpha=0.8)
    ax.plot(x, test_preds, 'b-', label='Ridge Prediction', linewidth=1.0, alpha=0.8)

    colors = ['#3498db', '#85c1e9']
    for i, level in enumerate(sorted(confidence_levels)):
        lower = results_data[f'lower_{int(level*100)}']
        upper = results_data[f'upper_{int(level*100)}']
        ax.fill_between(x, lower, upper, alpha=0.2, color=colors[i % len(colors)],
                        label=f'{int(level*100)}% PI')

    ax.set_xlabel('Test Sample Index')
    ax.set_ylabel('Patient Arrivals')
    ax.set_title('Ridge Regression Predictions with Conformal Prediction Intervals')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / 'prediction_intervals_plot.png', dpi=300)
    plt.close(fig)

    # Zoomed view (first 72 hours = 3 days)
    n_zoom = min(72, len(test_preds))
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(range(n_zoom), y_test.values[:n_zoom], 'ko-', label='Actual',
            linewidth=1.0, markersize=3)
    ax.plot(range(n_zoom), test_preds[:n_zoom], 'b-', label='Ridge Prediction',
            linewidth=1.0)

    for i, level in enumerate(sorted(confidence_levels)):
        lower = results_data[f'lower_{int(level*100)}'][:n_zoom]
        upper = results_data[f'upper_{int(level*100)}'][:n_zoom]
        ax.fill_between(range(n_zoom), lower, upper, alpha=0.2, color=colors[i % len(colors)],
                        label=f'{int(level*100)}% PI')

    ax.set_xlabel('Hours')
    ax.set_ylabel('Patient Arrivals')
    ax.set_title('Prediction Intervals — First 72 Hours (Zoomed)')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / 'prediction_intervals_zoomed.png', dpi=300)
    plt.close(fig)

    logging.info("Prediction intervals complete.")


if __name__ == '__main__':
    main()
