# Hourly Emergency Department Arrival Forecasting

Source code for the manuscript **"Predicting Emergency Department Patient Arrivals at Hospitals Using Machine Learning Techniques"** (Alenezi, Sameh, Aljohani, Alharbi).

This repository contains the complete pipeline for training, tuning, evaluating, and analysing six forecasting models on hourly ED arrival counts: Seasonal Naive, Exponential Smoothing (ETS), Ridge Regression, LightGBM, a hybrid Temporal Convolutional Network (TCN), and a hybrid Long Short-Term Memory (LSTM) network.

## Data availability

The hourly arrival count dataset used in the study **is not included** in this repository due to patient privacy and institutional data-use restrictions. The dataset consists of de-identified, aggregated hourly counts with no patient-level identifiers, but cannot be publicly redistributed. Researchers interested in replicating the analysis on the original data may contact the corresponding author; replication on other hourly ED arrival datasets is straightforward by placing a CSV with a `timestamp` index and an `arrival_count` column at the path referenced in `config.yaml`.

## Repository structure

```
.
├── 00_train_all_models.py        # Main pipeline: train & tune all 6 models
├── 01_sensitivity.py             # Sensitivity analysis across penalty P
├── 02_ablation.py                # 10-configuration feature ablation
├── 03_expanding_window.py        # Expanding-window cross-validation
├── 04_prediction_intervals.py    # Conformal prediction intervals
├── 05_confusion_matrix.py        # Binned tercile (Low/Med/High) classification
├── 06_statistical_tests.py       # DM / Wilcoxon / t-test / Friedman / bootstrap
├── 07_leakage_verification.py    # Programmatic feature-leakage checks
├── 08_generate_paper_tables.py   # Consolidate tables for the manuscript
├── 09_regenerate_paper_figures.py
├── 10_lstm.py                    # Hybrid LSTM training (parallel to TCN in 00)
├── run_all.py                    # Single entry point for the full pipeline
├── config.yaml                   # All hyperparameter search spaces & settings
├── requirements.txt              # Pinned Python dependencies
└── src/
    ├── data_processing.py        # Load + aggregate raw data to hourly
    ├── feature_engineering.py    # 183-feature construction
    ├── models.py                 # Model factories (Ridge/LGBM/TCN/LSTM)
    ├── evaluation.py             # Metrics (MAE, RMSE, AsymRMSE, AUCt, R²)
    └── utils.py                  # Seeding, sequence building, config loading
```

## Setup

Requires Python 3.11+ (tested with 3.13 and TensorFlow 2.21).

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

GPU acceleration is used automatically if a CUDA-capable TensorFlow build is detected; otherwise training falls back to CPU.

## Running the pipeline

Place your raw data CSV at the location given in `config.yaml → paths.raw_data_dir`. The CSV should contain either a single `timestamp` column with hourly resolution plus an `arrival_count` column, or the fields expected by `src/data_processing.py::load_and_aggregate_data`.

Run the full pipeline:

```bash
python run_all.py
```

Run an individual stage:

```bash
python run_all.py --only 00      # train all 6 models
python run_all.py --from 02      # resume from ablation onwards
```

Expected total runtime on a single CUDA GPU (RTX-class): ~10–11 hours with `max_evals: 100`. Reduce `max_evals` in `config.yaml` for quicker experimentation.

## Reproducibility

- Fixed random seed (`42`) propagated through NumPy, Python's `random`, and TensorFlow.
- Adam optimizer, batch size 64, for TCN and LSTM.
- Fixed sequence length of 168 hours (one week) for sequential inputs.
- Two-phase training protocol for LightGBM/TCN/LSTM: Phase 1 fits on the first 85% of the training set with early stopping on the remaining 15% to determine the optimal training budget; Phase 2 retrains from scratch on the full training set for exactly that budget.

## Outputs

`run_all.py` writes results under `output/`:

- `model_metrics.csv`, `best_hyperparameters.json` — main results and selected hyperparameters
- `statistical_tests/` — DM, bootstrap CIs, Wilcoxon, paired t-test, Friedman
- `sensitivity/`, `ablation/`, `expanding_window/`, `prediction_intervals/`, `confusion_matrices/` — per-analysis outputs
- `tables/` — manuscript tables as CSVs
- `paper_figures/` — figures used in the manuscript

Per-row prediction files (`output/predictions/`) and the raw-resolution conformal intervals file (`output/prediction_intervals/intervals.csv`) are excluded from version control by `.gitignore` because they contain the per-timestamp ground-truth series.

## Citation

If you use this code, please cite the manuscript:

```
Alenezi, A., Sameh, M., Aljohani, M., & Alharbi, H. (2025).
Predicting Emergency Department Patient Arrivals at Hospitals Using Machine Learning Techniques.
```

(BibTeX and DOI will be added upon publication.)

## License

MIT License — see [LICENSE](LICENSE).
