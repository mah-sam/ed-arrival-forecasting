"""
08_generate_paper_tables.py
Consolidates all experiment outputs into paper-ready tables and figures.
"""
import logging
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.utils import load_config, setup_logging


def main():
    setup_logging()
    config = load_config("config.yaml")

    output_dir = Path(config['paths']['outputs_dir'])
    tables_dir = output_dir / 'tables'
    figures_dir = output_dir / 'figures'
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ===================================================================
    # TABLE 1: Main Results (6 models x all metrics)
    # ===================================================================
    logging.info("Generating Table 1: Main Results")
    metrics_file = output_dir / 'model_metrics.csv'
    if metrics_file.exists():
        metrics_df = pd.read_csv(metrics_file, index_col=0)
        # Select key columns for paper
        paper_cols = ['MAE', 'RMSE', 'R2', 'AUCt', 'AsymRMSE', 'underpredict_pct', 'overpredict_pct']
        available_cols = [c for c in paper_cols if c in metrics_df.columns]
        table1 = metrics_df[available_cols].round(3)
        table1.to_csv(tables_dir / 'table1_main_results.csv')
        logging.info(f"\n{table1.to_string()}")

        # Create visual table
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.axis('off')
        table = ax.table(
            cellText=table1.values,
            colLabels=table1.columns,
            rowLabels=table1.index,
            cellLoc='center',
            loc='center',
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)
        fig.suptitle('Table 1: Comprehensive Performance Metrics on Test Set', fontsize=12)
        fig.tight_layout()
        fig.savefig(figures_dir / 'table1_main_results.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

    # ===================================================================
    # TABLE 2: Best Hyperparameters
    # ===================================================================
    logging.info("Generating Table 2: Best Hyperparameters")
    params_file = output_dir / 'best_hyperparameters.json'
    if params_file.exists():
        with open(params_file) as f:
            best_params = json.load(f)

        rows = []
        for model, params in best_params.items():
            for param, value in params.items():
                rows.append({'Model': model, 'Parameter': param, 'Value': str(value)})
        params_df = pd.DataFrame(rows)
        params_df.to_csv(tables_dir / 'table2_best_hyperparameters.csv', index=False)

    # ===================================================================
    # TABLE 3: Diebold-Mariano Pairwise Tests
    # ===================================================================
    logging.info("Generating Table 3: DM Test Results")
    dm_file = output_dir / 'statistical_tests' / 'pairwise_tests.csv'
    if dm_file.exists():
        dm_df = pd.read_csv(dm_file)
        dm_summary = dm_df[['Model_1', 'Model_2', 'DM_Statistic', 'DM_p_value',
                            'DM_Significant', 'Better_Model']].copy()
        dm_summary['DM_Statistic'] = dm_summary['DM_Statistic'].round(3)
        dm_summary['DM_p_value'] = dm_summary['DM_p_value'].apply(
            lambda x: f'{x:.2e}' if x < 0.001 else f'{x:.4f}'
        )
        dm_summary.to_csv(tables_dir / 'table3_dm_tests.csv', index=False)
        logging.info(f"\n{dm_summary.to_string()}")

    # ===================================================================
    # TABLE 4: Bootstrap Confidence Intervals
    # ===================================================================
    logging.info("Generating Table 4: Bootstrap CIs")
    boot_file = output_dir / 'statistical_tests' / 'bootstrap_ci.csv'
    if boot_file.exists():
        boot_df = pd.read_csv(boot_file)
        boot_df = boot_df.round(3)
        boot_df['CI'] = boot_df.apply(
            lambda r: f"[{r['CI_Lower_95']:.2f}, {r['CI_Upper_95']:.2f}]", axis=1
        )
        boot_pivot = boot_df.pivot(index='Model', columns='Metric', values='CI')
        boot_pivot.to_csv(tables_dir / 'table4_bootstrap_ci.csv')
        logging.info(f"\n{boot_pivot.to_string()}")

    # ===================================================================
    # TABLE 5: Sensitivity Analysis Summary
    # ===================================================================
    logging.info("Generating Table 5: Sensitivity Analysis")
    eval_sens_file = output_dir / 'sensitivity' / 'evaluation_sensitivity.csv'
    if eval_sens_file.exists():
        eval_sens = pd.read_csv(eval_sens_file)
        sens_pivot = eval_sens.pivot(index='Model', columns='Penalty_P', values='AsymRMSE')
        sens_pivot.columns = [f'P={p}' for p in sens_pivot.columns]
        sens_pivot = sens_pivot.round(3)
        sens_pivot.to_csv(tables_dir / 'table5_sensitivity.csv')
        logging.info(f"\n{sens_pivot.to_string()}")

    train_sens_file = output_dir / 'sensitivity' / 'training_sensitivity.csv'
    if train_sens_file.exists():
        train_sens = pd.read_csv(train_sens_file)
        # Show matched P (train_p == eval_p)
        matched = train_sens[train_sens['Training_P'] == train_sens['Eval_P']]
        if len(matched) > 0:
            matched_pivot = matched.pivot(index='Model', columns='Training_P', values='MAE')
            matched_pivot.columns = [f'P={p}' for p in matched_pivot.columns]
            matched_pivot = matched_pivot.round(3)
            matched_pivot.to_csv(tables_dir / 'table5b_training_sensitivity.csv')

    # ===================================================================
    # TABLE 6: Ablation Study Summary
    # ===================================================================
    logging.info("Generating Table 6: Ablation Study")
    ablation_file = output_dir / 'ablation' / 'ablation_results.csv'
    if ablation_file.exists():
        abl_df = pd.read_csv(ablation_file)
        abl_summary = abl_df[['Config', 'Model', 'N_Features', 'MAE', 'RMSE', 'AUCt']].round(3)
        abl_summary.to_csv(tables_dir / 'table6_ablation.csv', index=False)
        logging.info(f"\n{abl_summary.to_string()}")

    # ===================================================================
    # TABLE 7: Expanding Window Results
    # ===================================================================
    logging.info("Generating Table 7: Expanding Window")
    ew_file = output_dir / 'expanding_window' / 'expanding_window_results.csv'
    if ew_file.exists():
        ew_df = pd.read_csv(ew_file)
        ew_summary = ew_df[['Window', 'Model', 'Train_Size', 'Test_Size',
                            'MAE', 'RMSE', 'AUCt']].round(3)
        ew_summary.to_csv(tables_dir / 'table7_expanding_window.csv', index=False)
        logging.info(f"\n{ew_summary.to_string()}")

    # ===================================================================
    # TABLE 8: Prediction Interval Coverage
    # ===================================================================
    logging.info("Generating Table 8: Prediction Intervals")
    pi_file = output_dir / 'prediction_intervals' / 'coverage_summary.csv'
    if pi_file.exists():
        pi_df = pd.read_csv(pi_file)
        pi_df.to_csv(tables_dir / 'table8_prediction_intervals.csv', index=False)
        logging.info(f"\n{pi_df.to_string()}")

    # ===================================================================
    # FIGURE: Model Comparison Bar Chart (main results)
    # ===================================================================
    logging.info("Generating main comparison figure")
    if metrics_file.exists():
        metrics_df = pd.read_csv(metrics_file, index_col=0)
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        for ax, metric in zip(axes, ['MAE', 'RMSE', 'R2', 'AUCt']):
            if metric not in metrics_df.columns:
                continue
            values = metrics_df[metric]
            colors = ['tab:green' if v == values.min() else 'steelblue'
                      for v in values] if metric != 'R2' else \
                     ['tab:green' if v == values.max() else 'steelblue'
                      for v in values]
            ax.bar(metrics_df.index, values, color=colors, alpha=0.8)
            ax.set_ylabel(metric)
            ax.set_title(metric)
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, axis='y', alpha=0.3)

        fig.suptitle('Model Performance Comparison', fontsize=14)
        fig.tight_layout()
        fig.savefig(figures_dir / 'model_comparison.png', dpi=300)
        plt.close(fig)

    # ===================================================================
    # SUMMARY LOG
    # ===================================================================
    logging.info("=" * 60)
    logging.info("PAPER TABLES GENERATED:")
    for f in sorted(tables_dir.glob('*.csv')):
        logging.info(f"  {f.name}")
    logging.info("PAPER FIGURES GENERATED:")
    for f in sorted(figures_dir.glob('*.png')):
        logging.info(f"  {f.name}")
    logging.info("=" * 60)


if __name__ == '__main__':
    main()
