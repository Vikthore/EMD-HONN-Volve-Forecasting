# EMD-HONN Volve Forecasting

> **Purpose**  
> Accurate, uncertainty-aware **daily oil production** forecasts for the Volve field using a **hybrid EMD-HONN** pipeline. Benchmarked against ARIMA and Random Forest. One command runs data → features → training → evaluation → plots.

---

## Table of Contents

- [What’s Included](#whats-included)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Data Inputs & Schema](#data-inputs--schema)
- [Configuration Guide](#configuration-guide)
  - [configs/data.yaml](#configsdatasyaml)
  - [configs/features.yaml](#configsfeaturesyaml)
  - [configs/model.yaml](#configsmodelyaml)
  - [configs/pso.yaml](#configspsoyaml)
  - [configs/eval.yaml](#configsevalyaml)
- [End-to-End Pipeline](#end-to-end-pipeline)
- [Modeling Details](#modeling-details)
  - [EMD Decomposition](#emd-decomposition)
  - [Feature Engineering](#feature-engineering)
  - [HONN Forecaster](#honn-forecaster)
  - [Uncertainty (MC-Dropout)](#uncertainty-mc-dropout)
  - [Cross-Validation Protocol](#cross-validation-protocol)
- [Results (Representative)](#results-representative)
- [Artifacts & Where to Look](#artifacts--where-to-look)
- [Deployment Guide](#deployment-guide)
  - [Batch (Recommended)](#batch-recommended)
  - [Near-Real-Time (Optional)](#near-real-time-optional)
- [Plots & Diagnostics](#plots--diagnostics)
- [Troubleshooting](#troubleshooting)
- [Reproducibility](#reproducibility)
- [Extending the Work](#extending-the-work)
- [Scope Alignment](#scope-alignment)
- [License & Attribution](#license--attribution)

---

## What’s Included

- **Ingest**: robust parsing of Volve raw CSV → daily field-level series with unified columns.
- **Signal Decomposition**: **EMD** into IMF1–IMF4 + RESIDUAL.
- **Feature Engineering (lean)**: oil-rate lags & rolling stats, short-lag IMFs, ratios.
- **Models**: **HONN** (Higher-Order Neural Network) with **MC-dropout** intervals; **ARIMA** baseline; **RandomForest** baseline.
- **Validation**: expanding-window CV; metrics: **MAE, RMSE, sMAPE, MAPE, wMAPE**, and **90% coverage**.
- **Plots**: history match, residual **ACF/PACF + Ljung–Box**, feature correlations, (optional) permutation importance.
- **Deployability**: deterministic point forecasts + probabilistic bands. Reproducible configs and saved scalers.

---

## Repository Structure

```
volve-emd-honn/
├─ configs/
│  ├─ data.yaml            # paths to raw, interim, processed artifacts
│  ├─ features.yaml        # feature spec (lags/windows/IMF lags, horizon)
│  ├─ model.yaml           # HONN training config + toggles
│  ├─ pso.yaml             # PSO switching (optional; disabled by default)
│  └─ eval.yaml            # evaluation/report options
├─ data/
│  ├─ raw/                 # put volve.csv here
│  ├─ interim/             # field_daily.csv (ingested)
│  └─ processed/           # emd_components.csv, features_*.npz
├─ src/
│  ├─ data/                # ingest + EMD
│  │  ├─ ingest.py
│  │  └─ emd_decompose.py
│  ├─ features/
│  │  └─ build.py          # builds X, Y, dates + feature_names (NPZ)
│  ├─ models/
│  │  └─ honn.py           # HONN definition
│  ├─ training/
│  │  ├─ train_honn.py     # HONN training (deterministic mean + MC intervals)
│  │  ├─ train_baselines.py # RF / ARIMA
│  │  ├─ evaluate.py       # leaderboard aggregator
│  │  └─ infer_next14.py   # produce next-14d forecast CSV
│  ├─ visualization/
│  │  ├─ plot_history.py
│  │  ├─ plot_residuals.py
│  │  ├─ plot_feature_corr.py
│  │  └─ plot_importance.py
│  └─ utils/
│     ├─ io.py             # YAML loader, ensure_parent
│     ├─ metrics.py        # MAE, RMSE, sMAPE, MAPE, wMAPE, coverage
│     └─ time_splits.py    # expanding splits
├─ artifacts/
│  ├─ models/              # honn_best.pt
│  ├─ reports/             # metrics, leaderboard, plots, forecast CSVs
│  └─ configs/             # frozen model.yaml used during training
└─ scripts/
   ├─ run_all.sh           # end-to-end pipeline
   └─ run_plots.sh         # plot bundle
```

---

## Quick Start

### 1) Environment

Python **3.11+** (CPU-only is fine). Example with conda:

```bash
conda create -n emd-py312 python=3.12 -y
conda activate emd-py312
# If PyTorch is missing:
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
# Install other deps if you maintain a requirements.txt
# python -m pip install -r requirements.txt
```

### 2) Data

Place **`volve.csv`** into `data/raw/` and confirm paths in `configs/data.yaml`.

---

## Data Inputs & Schema

Expected raw columns (field-level aggregation will be handled by `ingest.py`):

- **DATEPRD** (or `date`) — production date
- **BORE_OIL_VOL, BORE_GAS_VOL, BORE_WAT_VOL** — daily volumes
- **ON_STREAM_HRS** — hours on stream (optional; used to derive `uptime`)
- Optional sensors: pressures/temps/choke, etc. (ignored in lean build unless enabled)

Unified output from ingest (`data/interim/field_daily.csv`):
- `date` (UTC), `oil_rate`, `gas_rate`, `water_rate`, `gor`, `wc`, optional `uptime`

> The ingest module aligns different Volve schemas and normalizes column names.

---

## Configuration Guide

### configs/data.yaml

```yaml
paths:
  raw_csv: data/raw/volve.csv
  field_daily_csv: data/interim/field_daily.csv
  emd_csv: data/processed/emd_components.csv
  features_npz: data/processed/features_h14_k28.npz
```

### configs/features.yaml

```yaml
horizon_days: 14
lags: 28                 # oil_rate lags 1..28
roll_windows: [3, 7, 14]
std_windows:  [7, 14]
imf_lags: 2              # short-lag IMFs (1..2)
# Optional small-lag auxiliaries can be toggled in build.py if desired:
# aux_lag: 7
```

### configs/model.yaml

```yaml
splits:
  n_splits: 3
  min_train_frac: 0.60

model:
  hidden1: 512
  hidden2: 256
  dropout: 0.10
  activation: gelu
  lr: 0.0003
  weight_decay: 0.00025
  batch_size: 64
  epochs: 600
  patience: 60
  loss: huber

  mc_dropout_T: 75
  mc_inference: false     # deterministic mean for point forecast
  lr_scheduler: true      # ReduceLROnPlateau on original-scale MAE

seed: 42
device: auto
```

### configs/pso.yaml

```yaml
enabled: false
# If enabling later, define search ranges for hidden sizes, dropout, lr, etc.
```

### configs/eval.yaml

```yaml
report:
  save_leaderboard: true
  save_history_plot: true
  save_residuals: true
  save_corr: true
```

---

## End-to-End Pipeline

**One command (Linux/Mac/WSL/Git Bash):**

```bash
bash scripts/run_all.sh
```

**Manual step-by-step:**

```bash
# 1) Ingest → daily field CSV
python -m src.data.ingest --config configs/data.yaml

# 2) EMD decomposition
python -m src.data.emd_decompose --config configs/data.yaml

# 3) Feature build
python -m src.features.build --data configs/data.yaml --feat configs/features.yaml

# 4) Train HONN
python -m src.training.train_honn --data configs/data.yaml --feat configs/features.yaml --model configs/model.yaml --pso configs/pso.yaml --eval configs/eval.yaml

# 5) Train baselines
python -m src.training.train_baselines --data configs/data.yaml --feat configs/features.yaml --eval configs/eval.yaml

# 6) Leaderboard
python -m src.training.evaluate --eval configs/eval.yaml

# 7) Plots bundle (optional)
bash scripts/run_plots.sh

# 8) Next-14-day forecast (using saved best model)
python -m src.training.infer_next14
```

> **Windows note:** If `bash` isn’t available, run each `python -m ...` command from PowerShell or CMD.

---

## Modeling Details

### EMD Decomposition

Empirical Mode Decomposition splits the non-stationary oil rate signal into **IMF1–IMF4** (increasingly lower-frequency modes) and a **RESIDUAL** trend. We use these as additional regressors (base values + short lags).

- Output: `data/processed/emd_components.csv` with columns `IMF1..IMF4`, `RESIDUAL` and `date`.

### Feature Engineering

Lean, high-signal feature set (preserves sample size, reduces overfit):

- **Lags**: `oil_rate_lag1..28`
- **Rolling stats**: `oil_rate_roll{3,7,14}`, `oil_rate_std{7,14}`
- **EMD**: `IMF1..IMF4`, `RESIDUAL`, plus short lags `*_lag1..2`
- **Ratios**: `gor`, `wc` (interpolated)
- (Optional) **Aux**: `gas_rate_lag1..7`, `water_rate_lag1..7`, `uptime_lag1..7`

The builder outputs an NPZ with `X`, `Y`, `dates`, and `feature_names`:

- `X`: shape `(N, D)` — features
- `Y`: shape `(N, H)` — multi-horizon targets for next `H=horizon_days`
- `dates`: aligned timestamps
- `feature_names`: exact column order used in training

### HONN Forecaster

A compact Higher-Order Neural Network with two hidden layers and **polynomial interaction blocks** (implemented inside `src/models/honn.py`). Training uses **AdamW** + **Huber loss**; early stopping and the LR scheduler are driven by **original-scale MAE**.

### Uncertainty (MC-Dropout)

- **Point forecast**: deterministic forward pass (**dropout OFF**) for the mean → best MAE.
- **Prediction intervals**: keep dropout **ON** at inference and sample `T=75` times → empirical 5th–95th percentiles.

### Cross-Validation Protocol

- **Expanding window** with `n_splits=3`, `min_train_frac=0.60`.
- Same splits for HONN, RF, ARIMA for apples-to-apples comparison.
- Metrics are computed on the **original scale**.

---

## Results (Representative)

Expanding 3-fold CV on daily field series (recent runs; numbers vary slightly by seed/feature toggles):

| Model        |   MAE |   RMSE | sMAPE |  MAPE | wMAPE |
|--------------|------:|-------:|------:|------:|------:|
| **HONN**     | ~311  |  ~454  | ~18.2 | ~23.6 | **~11.5%** |
| RandomForest | ~307  |  ~436  | ~17.1 | ~20.3 | –     |
| ARIMA        | ~713  |  ~806  | ~38.8 | ~48.5 | –     |

- HONN is competitive on MAE and provides **uncertainty bands** for operational decision-making.
- RF is a close challenger on MAE; ARIMA trails.
- See `artifacts/reports/leaderboard.csv` for your exact run.

---

## Artifacts & Where to Look

- **Model bundle**: `artifacts/models/honn_best.pt` (weights + scalers + resolved config)
- **Metrics**:
  - `artifacts/reports/metrics_honn.csv`
  - `artifacts/reports/metrics_rf.csv`
  - `artifacts/reports/metrics_arima.csv`
  - `artifacts/reports/leaderboard.csv`
- **Forecasts**:
  - `artifacts/reports/forecast_last_fold_honn.json` (CV fold sample)
  - `artifacts/reports/forecast_next14.csv` (production-style output)
- **Plots**:
  - `history_match_honn.png`
  - `acf.png`, `pacf.png`, `ljungbox.csv`
  - `feature_corr_clustermap.png`, `feature_corr_triangle.png`, `feature_corr_matrix.csv`
  - `perm_importance.png` (if run)

---

## Deployment Guide

### Batch (Recommended)

1. Nightly scheduler (Cron/Airflow):
   - Append yesterday’s production row(s) to the data store.
   - Build features for the last window (same transforms as training).
   - Run `python -m src.training.infer_next14`.
   - Publish `forecast_next14.csv` to analytics/BI.

2. Dashboards: display point forecast and **90% bands**; alert if observed falls outside band.

**Compute**: CPU-only is fine (1–2 vCPU, 2–4 GB RAM).

### Near-Real-Time (Optional)

- Maintain last feature window in memory; on new tick, update features and run a deterministic forward pass for the mean. Sample MC only if you need updated intervals.

---

## Plots & Diagnostics

- **History match**: compares fitted predictions to historical observations.
- **Residuals**: ACF/PACF + **Ljung–Box** to flag autocorrelation (operationally expected; documented).
- **Feature correlations**: train-slice Spearman; quota-based selection for family balance; triangle view for readability.
- **Permutation importance**: optional post-hoc diagnostic for feature influence.

All plots are saved to `artifacts/reports/` by `scripts/run_plots.sh`.

---

## Troubleshooting

- **YAML UnicodeDecodeError (cp1252 / smart quotes)**: keep configs in UTF-8 with straight quotes. `src/utils/io.py` loads safely, but corrupted files from Word/Excel can fail.
- **`FileNotFoundError: data\raw\volve.xlsx`**: set `paths.raw_csv` → `data/raw/volve.csv`.
- **`KeyError: 'BORE_OIL_VOL'`**: your CSV schema differs; rely on `ingest.py` to map/rename to `oil_rate` et al.
- **`pandas PerformanceWarning: fragmented frame`**: the builder batches new columns to avoid fragmentation; safe to ignore on latest.
- **`KeyError: 'uptime'`**: uptime is optional; guards exist. If you add uptime lags, wrap with `if "uptime" in df.columns:`.
- **PyTorch install issues**: use CPU wheel index above or `conda install pytorch-cpu`. No GPU needed.

---

## Reproducibility

- Seeds fixed (`seed: 42`) and deterministic algorithms where feasible.
- Training config persisted to `artifacts/configs/model.yaml`.
- Feature names stored inside the NPZ (`feature_names`) ensure column order parity.
- Leaderboard aggregates identical splits across models.

---

## Extending the Work

- **Stacked model**: simple mean of HONN & RF predictions often shaves MAE further.
- **Feature variants**: enable small-lag `gas_rate`/`water_rate`/`uptime`; rolling stats for IMFs.
- **PSO**: set `enabled: true` in `configs/pso.yaml` to explore automated sweeps (optional).
- **Per-well models**: replicate pipeline per well, aggregate to field.
- **Drift monitoring**: track wMAPE and coverage over time in production.

---

## Scope Alignment

**Main Objective:** Hybrid **EMD-HONN** workflow with uncertainty for oil forecasting → **Delivered**  
**Specifics:**  
- **EMD preprocessing** and IMF isolation → **Delivered** (`emd_components.csv`)  
- **HONN-oriented features**: lags, rolling stats, short-lag IMFs, ratios → **Delivered** (`features_*.npz`)  
- **EMD-HONN with MC-dropout**; PSO optional (disabled by default for speed) → **Delivered**  
- **Benchmarking vs ARIMA/RF** with MAE/RMSE/MAPE → **Delivered** (`leaderboard.csv`)  
- **History matching & residual diagnostics**; feature importance → **Delivered**  
- **Deployable workflow**: saved model + scalers + configs; inference script → **Delivered**

---

## License & Attribution

- Volve dataset by **Equinor** (adhere to the dataset’s license terms).  
- Project code license: *(add your preferred license here)*.

**Citation**  
> *EMD-HONN Forecasting for Volve Field*. A hybrid empirical mode decomposition + higher-order neural network forecaster with MC-dropout uncertainty, validated against ARIMA and RandomForest baselines. 2025.
