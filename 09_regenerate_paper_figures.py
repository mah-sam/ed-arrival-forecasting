"""
09_regenerate_paper_figures.py
Regenerates publication-quality figures from the new 6-model predictions.
Replaces stale figures from the original 4-model submission.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from src.utils import load_config, setup_logging


def main():
    setup_logging()
    config = load_config("config.yaml")

    pred_dir = Path(config['paths']['outputs_dir']) / 'predictions'
    fig_dir = Path(config['paths']['outputs_dir']) / 'paper_figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Paper includes 6 models. ARIMA is excluded from the paper per user decision.
    models_ordered = ['SeasonalNaive', 'ETS', 'LightGBM', 'LSTM', 'TCN', 'Ridge']
    colors = {
        'SeasonalNaive': '#ff7f0e',
        'ETS': '#9467bd',
        'Ridge': '#1f77b4',
        'LightGBM': '#2ca02c',
        'TCN': '#e377c2',
        'LSTM': '#17becf',
    }

    # Load all predictions
    predictions = {}
    for name in models_ordered:
        f = pred_dir / f'{name}_test_predictions.csv'
        if f.exists():
            df = pd.read_csv(f, index_col=0, parse_dates=True)
            predictions[name] = df
            logging.info(f"Loaded {name}: {len(df)} samples")

    # ===================================================================
    # FIGURE 1: Temporal comparison (zoomed, first 7 days = 168 hours)
    # ===================================================================
    logging.info("Generating temporal comparison figure...")

    # Use Ridge as reference for actual values and time index
    ref = predictions['Ridge']
    n_hours = min(168, len(ref))

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(range(n_hours), ref['y_true'].values[:n_hours],
            'k-', linewidth=1.5, label='Actual', zorder=10)

    for name in models_ordered:
        if name not in predictions:
            continue
        df = predictions[name]
        # Align to same time range
        n = min(n_hours, len(df))
        ax.plot(range(n), df['y_pred'].values[:n],
                color=colors[name], linewidth=0.9, alpha=0.8, label=name)

    ax.set_xlabel('Hours from Start of Test Period', fontsize=11)
    ax.set_ylabel('Patient Arrivals', fontsize=11)
    ax.set_title('Model Predictions vs. Actual Arrivals (First 7 Days of Test Period)', fontsize=12)
    ax.legend(loc='upper right', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.2)
    ax.set_xlim(0, n_hours)
    fig.tight_layout()
    fig.savefig(fig_dir / 'temporal_comparison_zoomed.png', dpi=300)
    plt.close(fig)
    logging.info("  Saved temporal_comparison_zoomed.png")

    # ===================================================================
    # FIGURE 2: Model comparison bar chart (all 6 models)
    # ===================================================================
    logging.info("Generating model comparison bar chart...")

    metrics_file = Path(config['paths']['outputs_dir']) / 'model_metrics.csv'
    if metrics_file.exists():
        metrics_df = pd.read_csv(metrics_file, index_col=0)
        # Reorder
        plot_order = [m for m in models_ordered if m in metrics_df.index]
        metrics_df = metrics_df.loc[plot_order]

        fig, axes = plt.subplots(1, 4, figsize=(18, 5))
        bar_colors = [colors.get(m, 'steelblue') for m in plot_order]

        for ax, metric in zip(axes, ['MAE', 'RMSE', 'R2', 'AsymRMSE']):
            if metric not in metrics_df.columns:
                continue
            values = metrics_df[metric]
            bars = ax.bar(range(len(plot_order)), values, color=bar_colors, alpha=0.85,
                          edgecolor='white', linewidth=0.5)

            # Highlight best
            if metric == 'R2':
                best_idx = values.values.argmax()
            else:
                best_idx = values.values.argmin()
            bars[best_idx].set_edgecolor('black')
            bars[best_idx].set_linewidth(2)

            ax.set_xticks(range(len(plot_order)))
            ax.set_xticklabels(plot_order, rotation=35, ha='right', fontsize=9)
            ax.set_ylabel(metric, fontsize=11)
            ax.set_title(metric, fontsize=12)
            ax.grid(True, axis='y', alpha=0.2)

            # Value labels on bars
            for i, v in enumerate(values):
                ax.text(i, v + (values.max() - values.min()) * 0.02,
                        f'{v:.2f}', ha='center', va='bottom', fontsize=8)

        fig.suptitle('Model Performance Comparison (6 Models)', fontsize=13, y=1.02)
        fig.tight_layout()
        fig.savefig(fig_dir / 'model_comparison_metrics.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        logging.info("  Saved model_comparison_metrics.png")

    # ===================================================================
    # FIGURE 2b: Evaluation sensitivity (AsymRMSE vs penalty P)
    # ===================================================================
    logging.info("Generating evaluation sensitivity plot...")

    sens_file = Path(config['paths']['outputs_dir']) / 'sensitivity' / 'evaluation_sensitivity.csv'
    if sens_file.exists():
        sens_df = pd.read_csv(sens_file)
        # Filter out ARIMA (excluded from paper)
        sens_df = sens_df[sens_df['Model'] != 'ARIMA']

        fig, ax = plt.subplots(figsize=(10, 6))
        for name in models_ordered:
            subset = sens_df[sens_df['Model'] == name]
            if subset.empty:
                continue
            ax.plot(subset['Penalty_P'], subset['AsymRMSE'],
                    'o-', color=colors[name], linewidth=2,
                    markersize=7, label=name)

        ax.set_xlabel('Penalty Factor (P)', fontsize=12)
        ax.set_ylabel('Asymmetric RMSE', fontsize=12)
        ax.set_title('Evaluation Sensitivity: AsymRMSE vs Penalty Factor', fontsize=13)
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / 'evaluation_sensitivity_plot.png', dpi=300)
        plt.close(fig)
        logging.info("  Saved evaluation_sensitivity_plot.png")

    # ===================================================================
    # FIGURE 3: Ridge feature importance (from new run)
    # ===================================================================
    logging.info("Generating Ridge feature importance figure...")

    importance_file = Path(config['paths']['outputs_dir']) / 'ridge_feature_importance.csv'
    if importance_file.exists():
        importance = pd.read_csv(importance_file, index_col=0)
        if importance.columns[0] != 'importance':
            importance.columns = ['importance']
        # Drop any rows with NaN index or zero importance (header artifacts)
        importance = importance[importance.index.notna() & (importance['importance'] > 0)]
        top15 = importance.head(15).iloc[::-1]  # Reverse for horizontal bar

        fig, ax = plt.subplots(figsize=(8, 6))
        bars = ax.barh(range(len(top15)), top15['importance'].values,
                       color='#1f77b4', alpha=0.85, edgecolor='white')
        ax.set_yticks(range(len(top15)))
        ax.set_yticklabels(top15.index, fontsize=9)
        ax.set_xlabel('Absolute Coefficient Magnitude', fontsize=11)
        ax.set_title('Top 15 Features by Ridge Regression Coefficient Magnitude', fontsize=12)
        ax.grid(True, axis='x', alpha=0.2)
        fig.tight_layout()
        fig.savefig(fig_dir / 'Ridge_feature_importance.png', dpi=300)
        plt.close(fig)
        logging.info("  Saved Ridge_feature_importance.png")

    # ===================================================================
    # Copy to revised/figures/
    # ===================================================================
    revised_fig_dir = Path('../revised/figures').resolve()
    if revised_fig_dir.exists():
        import shutil
        figures_to_copy = [
            'temporal_comparison_zoomed.png',
            'model_comparison_metrics.png',
            'Ridge_feature_importance.png',
            'evaluation_sensitivity_plot.png',
        ]
        for fname in figures_to_copy:
            src = fig_dir / fname
            if src.exists():
                shutil.copy2(src, revised_fig_dir / fname)
                logging.info(f"  Copied {fname} to {revised_fig_dir}")
    else:
        logging.warning(f"revised/figures directory not found at {revised_fig_dir}")

    logging.info("All paper figures regenerated.")


if __name__ == '__main__':
    main()
