#!/usr/bin/env bash
set -euo pipefail
PY=${PYTHON:-python}

echo "[P1] History match"
$PY -m src.visualization.plot_history || true

echo "[P2] Next 14-day forecast"
$PY -m src.visualization.plot_next14 || true

echo "[P3] Residual diagnostics"
$PY -m src.visualization.plot_residuals || true

echo "[P3.5] Compute permutation importance (if missing)"
if [ ! -f artifacts/reports/perm_importance.csv ]; then
  $PY -m src.training.perm_importance || true
fi

echo "[P4] Permutation importance"
$PY -m src.visualization.plot_perm_importance || true

echo "[P5] EMD components"
$PY -m src.visualization.plot_emd_components || true

echo "[P6] Feature correlation heatmap"
$PY -m src.visualization.plot_feature_corr || true

echo "[P7] Leaderboard bar"
$PY -m src.visualization.plot_leaderboard || true

echo "All plots saved under artifacts/reports/."
