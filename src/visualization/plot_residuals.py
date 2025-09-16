# src/visualization/plot_residuals.py
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from pathlib import Path

sns.set_theme(context="talk", style="whitegrid")

# Load last-fold predictions (t+1 horizon)
j = json.load(open("artifacts/reports/forecast_last_fold_honn.json"))
dates = pd.to_datetime(j["dates"])
y = np.array(j["y_true"])[:, 0]
yhat = np.array(j["y_hat_mean"])[:, 0]
res = pd.Series(y - yhat, index=dates).dropna()

# --- Summary stats & Ljung-Box ---
lb = acorr_ljungbox(res, lags=[10, 20], return_df=True)
p10 = (
    float(lb.loc[10, "lb_pvalue"]) if 10 in lb.index else float(lb.iloc[0]["lb_pvalue"])
)
p20 = (
    float(lb.loc[20, "lb_pvalue"])
    if 20 in lb.index
    else float(lb.iloc[-1]["lb_pvalue"])
)

summary = (
    f"Residual diagnostics (t+1):\n"
    f"- Mean error: {res.mean():.2f}\n"
    f"- Std of error: {res.std():.2f}\n"
    f"- Ljung–Box p(10): {p10:.3g} | p(20): {p20:.3g} "
    f"(p<0.05 ⇒ residual autocorrelation is statistically significant)\n"
)

Path("artifacts/reports").mkdir(parents=True, exist_ok=True)
with open("artifacts/reports/residuals_summary.txt", "w", encoding="utf-8") as f:
    f.write(summary)

# --- Plot 1: Residual series with labels ---
fig, ax = plt.subplots(figsize=(12, 4))
sns.lineplot(x=res.index, y=res.values, ax=ax)
ax.axhline(0, color="black", linewidth=1)
ax.set(
    title="Forecast Errors Over Time (t+1 horizon)",
    xlabel="Date",
    ylabel="Error (actual − forecast, stb/d)",
)
fig.tight_layout()
fig.savefig("artifacts/reports/residuals_series.png", dpi=160)

# --- Plot 2: ACF with plain-English labeling ---
fig = plt.figure(figsize=(14, 5))
plot_acf(res, lags=40, ax=plt.gca())
plt.title("Residual Autocorrelation — What patterns remain in the errors?")
plt.xlabel("Lag (days)")
plt.ylabel("Autocorrelation (strength of repeated error)")
# Caption
plt.figtext(
    0.5,
    -0.1,
    "Bars show how today’s error relates to errors ‘k’ days earlier. "
    "Shaded band ≈ range expected from random noise; bars outside it ⇒ leftover pattern.",
    ha="center",
    fontsize=10,
)
plt.tight_layout()
plt.savefig("artifacts/reports/residuals_acf.png", dpi=160, bbox_inches="tight")

# --- Plot 3: PACF (direct dependence at lag k) ---
fig = plt.figure(figsize=(14, 5))
plot_pacf(res, lags=40, ax=plt.gca(), method="ywm")
plt.title("Residual Partial Autocorrelation — Direct link to lag k")
plt.xlabel("Lag (days)")
plt.ylabel("Partial autocorrelation")
plt.figtext(
    0.5,
    -0.1,
    "PACF isolates the direct relationship with lag k (controlling for shorter lags).",
    ha="center",
    fontsize=10,
)
plt.tight_layout()
plt.savefig("artifacts/reports/residuals_pacf.png", dpi=160, bbox_inches="tight")

print(summary)
print("Saved residual plots and summary under artifacts/reports/.")
