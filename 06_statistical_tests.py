"""
06_statistical_tests.py
Comprehensive statistical tests across all 6 models.
DM test, Wilcoxon, paired t-test, Friedman, bootstrap CIs, normality, Levene's.
"""
import logging
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from src.utils import load_config, setup_logging


def diebold_mariano_test(errors1, errors2, h=1):
    """
    Diebold-Mariano test for equal predictive accuracy.
    Uses squared errors as loss differential.
    Returns (DM statistic, p-value, better_model: 1 or 2 or 'tie').
    """
    d = errors1 ** 2 - errors2 ** 2
    n = len(d)
    mean_d = np.mean(d)

    # Autocovariance correction (Newey-West style)
    gamma_0 = np.var(d, ddof=1)
    gamma_sum = 0
    for lag in range(1, h + 1):
        gamma_lag = np.mean((d[lag:] - mean_d) * (d[:-lag] - mean_d))
        gamma_sum += gamma_lag

    var_d = (gamma_0 + 2 * gamma_sum) / n

    if var_d <= 0:
        return 0.0, 1.0, 'tie'

    dm_stat = mean_d / np.sqrt(var_d)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

    if p_value < 0.05:
        better = 1 if dm_stat > 0 else 2
    else:
        better = 'tie'

    return dm_stat, p_value, better


def bootstrap_ci(y_true, y_pred, metric_fn, n_bootstrap=1000, ci=0.95, seed=42):
    """Bootstrap confidence interval for a metric."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_values = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_values.append(metric_fn(y_true[idx], y_pred[idx]))
    alpha = (1 - ci) / 2
    return np.percentile(boot_values, [alpha * 100, (1 - alpha) * 100])


def main():
    setup_logging()
    config = load_config("config.yaml")
    penalty = config['evaluation']['asymmetric_loss_penalty']

    output_dir = Path(config['paths']['outputs_dir']) / 'statistical_tests'
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = Path(config['paths']['outputs_dir']) / 'predictions'

    # ARIMA is excluded from the paper, so it is also excluded from the
    # statistical-test outputs used to populate the paper's tables.
    models = ['SeasonalNaive', 'ETS', 'Ridge', 'LightGBM', 'TCN', 'LSTM']
    models = [m for m in models if (pred_dir / f'{m}_test_predictions.csv').exists()]

    # Load all predictions
    predictions = {}
    for model_name in models:
        pred_file = pred_dir / f'{model_name}_test_predictions.csv'
        if pred_file.exists():
            df = pd.read_csv(pred_file, index_col=0, parse_dates=True)
            predictions[model_name] = df
            logging.info(f"Loaded {model_name}: {len(df)} samples")

    if len(predictions) < 2:
        logging.error("Need at least 2 models with predictions.")
        return

    # Find common time index across all models
    common_index = None
    for name, df in predictions.items():
        idx = set(df.index)
        common_index = idx if common_index is None else common_index.intersection(idx)

    common_index = sorted(common_index)
    n_common = len(common_index)
    logging.info(f"Common samples across all models: {n_common}")

    # Align all predictions to common index
    aligned = {}
    for name, df in predictions.items():
        aligned[name] = df.loc[common_index]

    model_names = list(aligned.keys())

    # ===================================================================
    # 1. NORMALITY TESTS (on residuals)
    # ===================================================================
    logging.info("=" * 40 + " Normality Tests " + "=" * 40)
    normality_results = []
    for name in model_names:
        residuals = aligned[name]['y_true'].values - aligned[name]['y_pred'].values

        sw_stat, sw_p = stats.shapiro(residuals[:5000])  # Shapiro limited to 5000
        ks_stat, ks_p = stats.kstest(residuals, 'norm',
                                      args=(np.mean(residuals), np.std(residuals)))
        dagostino_stat, dagostino_p = stats.normaltest(residuals)

        normality_results.append({
            'Model': name,
            'Shapiro_W': sw_stat, 'Shapiro_p': sw_p,
            'KS_stat': ks_stat, 'KS_p': ks_p,
            'DAgostino_stat': dagostino_stat, 'DAgostino_p': dagostino_p,
            'Residual_Mean': np.mean(residuals),
            'Residual_Std': np.std(residuals),
        })

    norm_df = pd.DataFrame(normality_results)
    norm_df.to_csv(output_dir / 'normality_tests.csv', index=False)
    logging.info(f"\n{norm_df.to_string()}")

    # ===================================================================
    # 2. HOMOSCEDASTICITY (Levene's test)
    # ===================================================================
    logging.info("=" * 40 + " Levene's Test " + "=" * 40)
    abs_errors_list = []
    for name in model_names:
        abs_err = np.abs(aligned[name]['y_true'].values - aligned[name]['y_pred'].values)
        abs_errors_list.append(abs_err)

    levene_stat, levene_p = stats.levene(*abs_errors_list)
    logging.info(f"Levene's test: W={levene_stat:.4f}, p={levene_p:.6f}")

    levene_df = pd.DataFrame([{
        'Test': "Levene's",
        'Statistic': levene_stat,
        'p_value': levene_p,
        'Significant': levene_p < 0.05,
    }])
    levene_df.to_csv(output_dir / 'levene_test.csv', index=False)

    # ===================================================================
    # 3. PAIRWISE COMPARISONS (DM, Wilcoxon, paired t-test)
    # ===================================================================
    logging.info("=" * 40 + " Pairwise Comparisons " + "=" * 40)
    pairwise_results = []

    for m1, m2 in combinations(model_names, 2):
        errors1 = np.abs(aligned[m1]['y_true'].values - aligned[m1]['y_pred'].values)
        errors2 = np.abs(aligned[m2]['y_true'].values - aligned[m2]['y_pred'].values)

        # Diebold-Mariano
        dm_stat, dm_p, dm_better = diebold_mariano_test(errors1, errors2)

        # Wilcoxon signed-rank
        try:
            wilcox_stat, wilcox_p = stats.wilcoxon(errors1, errors2)
        except ValueError:
            wilcox_stat, wilcox_p = np.nan, np.nan

        # Paired t-test
        t_stat, t_p = stats.ttest_rel(errors1, errors2)

        better_model = m1 if np.mean(errors1) < np.mean(errors2) else m2

        pairwise_results.append({
            'Model_1': m1,
            'Model_2': m2,
            'DM_Statistic': dm_stat,
            'DM_p_value': dm_p,
            'DM_Significant': dm_p < 0.05,
            'Wilcoxon_Statistic': wilcox_stat,
            'Wilcoxon_p_value': wilcox_p,
            'Wilcoxon_Significant': wilcox_p < 0.05 if not np.isnan(wilcox_p) else False,
            'Paired_t_Statistic': t_stat,
            'Paired_t_p_value': t_p,
            'Paired_t_Significant': t_p < 0.05,
            'Better_Model': better_model,
            'Mean_AbsErr_M1': np.mean(errors1),
            'Mean_AbsErr_M2': np.mean(errors2),
        })

    pairwise_df = pd.DataFrame(pairwise_results)
    pairwise_df.to_csv(output_dir / 'pairwise_tests.csv', index=False)
    logging.info(f"\n{pairwise_df[['Model_1', 'Model_2', 'DM_Statistic', 'DM_p_value', 'DM_Significant', 'Better_Model']].to_string()}")

    # ===================================================================
    # 4. FRIEDMAN TEST (overall comparison)
    # ===================================================================
    logging.info("=" * 40 + " Friedman Test " + "=" * 40)
    abs_errors_matrix = np.column_stack(abs_errors_list)
    friedman_stat, friedman_p = stats.friedmanchisquare(*[abs_errors_matrix[:, i] for i in range(abs_errors_matrix.shape[1])])

    # Mean ranks
    ranks = np.apply_along_axis(stats.rankdata, 1, abs_errors_matrix)
    mean_ranks = ranks.mean(axis=0)

    friedman_results = {
        'Friedman_Chi2': friedman_stat,
        'Friedman_p_value': friedman_p,
        'Friedman_Significant': friedman_p < 0.05,
    }
    for i, name in enumerate(model_names):
        friedman_results[f'Mean_Rank_{name}'] = mean_ranks[i]

    friedman_df = pd.DataFrame([friedman_results])
    friedman_df.to_csv(output_dir / 'friedman_test.csv', index=False)
    logging.info(f"Friedman: chi2={friedman_stat:.4f}, p={friedman_p:.6f}")
    for i, name in enumerate(model_names):
        logging.info(f"  {name}: mean_rank={mean_ranks[i]:.3f}")

    # ===================================================================
    # 5. BOOTSTRAP CONFIDENCE INTERVALS
    # ===================================================================
    logging.info("=" * 40 + " Bootstrap CIs " + "=" * 40)
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    def rmse(yt, yp):
        return np.sqrt(mean_squared_error(yt, yp))

    def asym_rmse(yt, yp):
        res = yt - yp
        w = np.where(res > 0, penalty, 1.0)
        return np.sqrt(np.mean(w * res ** 2))

    bootstrap_results = []
    for name in model_names:
        yt = aligned[name]['y_true'].values
        yp = aligned[name]['y_pred'].values

        for metric_name, metric_fn in [('MAE', mean_absolute_error), ('RMSE', rmse), ('AsymRMSE', asym_rmse)]:
            point_est = metric_fn(yt, yp)
            ci_low, ci_high = bootstrap_ci(yt, yp, metric_fn, n_bootstrap=1000)
            bootstrap_results.append({
                'Model': name,
                'Metric': metric_name,
                'Point_Estimate': point_est,
                'CI_Lower_95': ci_low,
                'CI_Upper_95': ci_high,
            })

    bootstrap_df = pd.DataFrame(bootstrap_results)
    bootstrap_df.to_csv(output_dir / 'bootstrap_ci.csv', index=False)
    logging.info(f"\n{bootstrap_df.to_string()}")

    logging.info("All statistical tests complete.")


if __name__ == '__main__':
    main()
