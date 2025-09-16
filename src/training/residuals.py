import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from pathlib import Path

pred = json.load(open("artifacts/reports/forecast_last_fold_honn.json"))
dates = pd.to_datetime(pred["dates"])
y    = np.array(pred["y_true"])[:,0]      # horizon-1
yhat = np.array(pred["y_hat_mean"])[:,0]
res  = y - yhat
s = pd.Series(res, index=dates)

# Ljung–Box (lags 20)
lb = acorr_ljungbox(s.dropna(), lags=[10,20], return_df=True)
print(lb)

# Plots
fig1 = plt.figure(figsize=(10,4)); plot_acf(s.dropna(), lags=40, ax=plt.gca()); plt.title("Residuals ACF")
fig2 = plt.figure(figsize=(10,4)); plot_pacf(s.dropna(), lags=40, ax=plt.gca()); plt.title("Residuals PACF")
Path("artifacts/reports").mkdir(parents=True, exist_ok=True)
fig1.tight_layout(); fig1.savefig("artifacts/reports/residuals_acf.png", dpi=160)
fig2.tight_layout(); fig2.savefig("artifacts/reports/residuals_pacf.png", dpi=160)
print("Saved ACF/PACF plots and Ljung–Box stats.")
