"""
05_confusion_matrix.py
Binned confusion matrix for all 6 models.
Bins arrivals into Low/Medium/High based on test set terciles.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

from src.utils import load_config, setup_logging


def main():
    setup_logging()
    config = load_config("config.yaml")

    output_dir = Path(config['paths']['outputs_dir']) / 'confusion_matrices'
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = Path(config['paths']['outputs_dir']) / 'predictions'

    # ARIMA is excluded from the paper, so it is excluded from the confusion
    # matrix supplementary material as well to keep the figure set consistent.
    models = ['SeasonalNaive', 'ETS', 'Ridge', 'LightGBM', 'TCN', 'LSTM']
    models = [m for m in models if (pred_dir / f'{m}_test_predictions.csv').exists()]

    # First pass: determine bin edges from all actual values
    all_actuals = []
    for model_name in models:
        pred_file = pred_dir / f'{model_name}_test_predictions.csv'
        if pred_file.exists():
            df = pd.read_csv(pred_file, index_col=0)
            all_actuals.extend(df['y_true'].values.tolist())

    if not all_actuals:
        logging.error("No prediction files found. Run 00_train_all_models.py first.")
        return

    all_actuals = np.array(all_actuals)
    q33 = np.percentile(all_actuals, 33.33)
    q66 = np.percentile(all_actuals, 66.67)
    logging.info(f"Bin edges: Low < {q33:.1f}, Medium {q33:.1f}-{q66:.1f}, High > {q66:.1f}")

    bin_labels = ['Low', 'Medium', 'High']

    def to_bin(values):
        return pd.cut(values, bins=[-np.inf, q33, q66, np.inf], labels=bin_labels)

    # Generate confusion matrix for each model
    summary_rows = []

    fig_all, axes_all = plt.subplots(2, 3, figsize=(18, 12))
    axes_flat = axes_all.flatten()

    for idx, model_name in enumerate(models):
        pred_file = pred_dir / f'{model_name}_test_predictions.csv'
        if not pred_file.exists():
            logging.warning(f"Skipping {model_name}: predictions not found")
            continue

        df = pd.read_csv(pred_file, index_col=0)
        y_true = df['y_true'].values
        y_pred = df['y_pred'].values

        true_bins = to_bin(y_true)
        pred_bins = to_bin(y_pred)

        cm = confusion_matrix(true_bins, pred_bins, labels=bin_labels)
        cm_pct = cm.astype(float) / cm.sum() * 100

        # Per-model plot
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=bin_labels, yticklabels=bin_labels)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(f'{model_name} — Confusion Matrix')
        fig.tight_layout()
        fig.savefig(output_dir / f'{model_name}_confusion_matrix.png', dpi=300)
        plt.close(fig)

        # Add to combined figure
        if idx < len(axes_flat):
            ax = axes_flat[idx]
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                        xticklabels=bin_labels, yticklabels=bin_labels)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            ax.set_title(model_name)

        # Classification metrics
        report = classification_report(true_bins, pred_bins, labels=bin_labels,
                                       output_dict=True, zero_division=0)
        accuracy = np.trace(cm) / cm.sum()

        summary_rows.append({
            'Model': model_name,
            'Accuracy': accuracy,
            'Low_Precision': report.get('Low', {}).get('precision', 0),
            'Low_Recall': report.get('Low', {}).get('recall', 0),
            'Medium_Precision': report.get('Medium', {}).get('precision', 0),
            'Medium_Recall': report.get('Medium', {}).get('recall', 0),
            'High_Precision': report.get('High', {}).get('precision', 0),
            'High_Recall': report.get('High', {}).get('recall', 0),
        })

    fig_all.suptitle(f'Confusion Matrices (bins: Low < {q33:.0f}, Med {q33:.0f}-{q66:.0f}, High > {q66:.0f})',
                     fontsize=14)
    fig_all.tight_layout()
    fig_all.savefig(output_dir / 'all_confusion_matrices.png', dpi=300)
    plt.close(fig_all)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / 'confusion_matrix_summary.csv', index=False)
    logging.info(f"\n{summary_df.to_string()}")
    logging.info("Confusion matrix analysis complete.")


if __name__ == '__main__':
    main()
