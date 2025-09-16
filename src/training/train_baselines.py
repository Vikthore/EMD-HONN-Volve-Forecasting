import argparse, csv, json
import numpy as np
import pandas as pd
from ..utils.io import load_yaml, ensure_parent
from ..utils.time_splits import expanding_splits
from ..utils.metrics import mae, rmse, smape, mape
from ..models.baselines import forecast_arima, fit_random_forest
from sklearn.preprocessing import StandardScaler

def main(args):
    data_cfg = load_yaml(args.data)
    feat_cfg = load_yaml(args.feat)
    eval_cfg = load_yaml(args.eval)
    npz = np.load(data_cfg['paths']['features_npz'], allow_pickle=True)
    X, Y, dates = npz['X'], npz['Y'], npz['dates']

    results_rf = []
    results_arima = []
    for fid, (tr, va, te) in enumerate(expanding_splits(len(dates), 3, 0.6), 1):
        # Random Forest on same features, predict horizon=1 only then tile (simple baseline)
        scaler = StandardScaler().fit(X[tr])
        Xtr = scaler.transform(X[tr]); Xte = scaler.transform(X[te])
        from sklearn.ensemble import RandomForestRegressor
        rf = fit_random_forest(Xtr, Y[tr][:,0])
        yhat1 = rf.predict(Xte)
        # naive extension to H steps (repeat last yhat1)
        H = Y.shape[1]
        yhat_rf = np.tile(yhat1.reshape(-1,1), (1,H))
        r_rf = {
            'fold': fid, 'MAE': mae(Y[te], yhat_rf), 'RMSE': rmse(Y[te], yhat_rf),
            'sMAPE': smape(Y[te], yhat_rf), 'MAPE': mape(Y[te], yhat_rf)
        }
        results_rf.append(r_rf)

        # ARIMA on univariate oil_rate; refit on train end; forecast H
        field = pd.read_csv(data_cfg['paths']['field_daily_csv'], parse_dates=['date']).sort_values('date')
        y_series = field['oil_rate'].values
        # Approximate alignment: use history length up to train end analog
        H = Y.shape[1]
        fc = forecast_arima(y_series[: (len(y_series) - (len(dates) - te.start)) ], horizon=H)
        # Tile fc to length of test window
        yhat_arima = np.tile(fc.reshape(1,-1), (te.stop - te.start, 1))
        r_ar = {
            'fold': fid, 'MAE': mae(Y[te], yhat_arima), 'RMSE': rmse(Y[te], yhat_arima),
            'sMAPE': smape(Y[te], yhat_arima), 'MAPE': mape(Y[te], yhat_arima)
        }
        results_arima.append(r_ar)

    # Save
    ensure_parent('artifacts/reports/metrics_rf.csv')
    with open('artifacts/reports/metrics_rf.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results_rf[0].keys()))
        w.writeheader(); w.writerows(results_rf)

    ensure_parent('artifacts/reports/metrics_arima.csv')
    with open('artifacts/reports/metrics_arima.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results_arima[0].keys()))
        w.writeheader(); w.writerows(results_arima)

    print('Baselines complete. Metrics saved to artifacts/reports/metrics_{rf,arima}.csv')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--feat', required=True)
    ap.add_argument('--eval', required=True)
    main(ap.parse_args())
