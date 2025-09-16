# src/training/evaluate.py
import argparse
import json
import numpy as np
import pandas as pd

from ..utils.metrics import wmape, mape_bounded

def agg(path: str) -> dict:
    df = pd.read_csv(path)
    take = ['MAE','RMSE','sMAPE','MAPE']
    out = {k: float(df[k].mean()) for k in take if k in df.columns}
    # include new metrics if present in the per-fold CSVs
    if 'wMAPE' in df.columns:
        out['wMAPE'] = float(df['wMAPE'].mean())
    if 'MAPE_b200' in df.columns:
        out['MAPE_b200'] = float(df['MAPE_b200'].mean())
    out['n_folds'] = int(len(df))
    return out

def agg_from_forecast(json_path: str) -> dict:
    """
    Fallback: compute wMAPE and MAPE_b200 from a saved last-fold forecast JSON.
    This does NOT change MAE/RMSE, only fills the two new metrics when missing.
    """
    try:
        j = json.load(open(json_path))
        y  = np.array(j['y_true'])[:, 0]          # t+1 only if multi-horizon saved; else adjust as needed
        yh = np.array(j['y_hat_mean'])[:, 0]
        return {
            'wMAPE': float(wmape(y, yh)),
            'MAPE_b200': float(mape_bounded(y, yh, eps=200.0)),
        }
    except Exception:
        return {}

def main(args):
    rows = []

    # HONN
    hon = agg('artifacts/reports/metrics_honn.csv')
    # If new metrics missing, fill from last-fold forecast
    if 'wMAPE' not in hon or 'MAPE_b200' not in hon:
        hon.update({k:v for k,v in agg_from_forecast('artifacts/reports/forecast_last_fold_honn.json').items()
                    if k not in hon})
    rows.append({'model': 'HONN', **hon})

    # RF (optional)
    try:
        rf = agg('artifacts/reports/metrics_rf.csv')
        rows.append({'model': 'RandomForest', **rf})
    except Exception:
        pass

    # ARIMA (optional)
    try:
        ar = agg('artifacts/reports/metrics_arima.csv')
        rows.append({'model': 'ARIMA', **ar})
    except Exception:
        pass

    out = pd.DataFrame(rows).sort_values('MAE')
    out.to_csv('artifacts/reports/leaderboard.csv', index=False)
    print(out)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', required=True)
    main(ap.parse_args())
