#!/usr/bin/env bash
set -euo pipefail

# Resolve repo root (so you can run from anywhere)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY=${PYTHON:-python}
step() { echo -e "\n=== [$1] $2 ==="; }

step 1 "Ingest raw → field_daily"
$PY -m src.data.ingest --config configs/data.yaml

step 2 "EMD decomposition"
$PY -m src.emd.decompose --config configs/data.yaml --emd configs/emd.yaml

step 3 "Build features"
$PY -m src.features.build --data configs/data.yaml --feat configs/features.yaml

# Conditionally run PSO if enabled in configs/pso.yaml
PSO_ENABLED=$($PY - <<'PY'
import yaml
try:
    print(1 if yaml.safe_load(open("configs/pso.yaml")).get("enabled", False) else 0)
except Exception:
    print(0)
PY
)
if [[ "$PSO_ENABLED" == "1" ]]; then
  step 4 "PSO tuning (HONN hyperparams)"
  $PY -m src.optim.pso_tune --data configs/data.yaml --feat configs/features.yaml --model configs/model.yaml --pso configs/pso.yaml
  PSO_NOTE=" (tuned)"
else
  step 4 "PSO skipped (disabled)"
  PSO_NOTE=""
fi

step 5 "Train HONN${PSO_NOTE}"
$PY -m src.training.train_honn --data configs/data.yaml --feat configs/features.yaml --model configs/model.yaml --pso configs/pso.yaml --eval configs/eval.yaml

step 6 "Train baselines"
$PY -m src.training.train_baselines --data configs/data.yaml --feat configs/features.yaml --eval configs/eval.yaml

step 7 "Evaluate leaderboard"
$PY -m src.training.evaluate --eval configs/eval.yaml || true
if [[ -f artifacts/reports/leaderboard.csv ]]; then
  echo -e "\nLeaderboard:"
  $PY - <<'PY'
import pandas as pd
try:
    df=pd.read_csv('artifacts/reports/leaderboard.csv')
    print(df.to_string(index=False))
except Exception as e:
    print(" (could not print leaderboard:", e, ")")
PY
fi

step 8 "History match plot"
$PY -m src.training.plot_history || true

step 9 "Residual diagnostics (ACF/PACF + Ljung–Box)"
$PY -m src.training.residuals || true

step 10 "Permutation importance"
$PY -m src.training.perm_importance || true

step 11 "Next-14-day forecast"
$PY -m src.training.infer_next14 || true

echo -e "\n✅ All done. Key artifacts in artifacts/reports/ and artifacts/models/."
