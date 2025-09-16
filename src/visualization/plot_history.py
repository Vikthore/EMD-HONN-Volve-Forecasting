import json, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path

sns.set_theme(context="talk", style="whitegrid")

j = json.load(open("artifacts/reports/forecast_last_fold_honn.json"))
dates = pd.to_datetime(j["dates"])
y_true = pd.DataFrame(j["y_true"], index=dates).iloc[:, 0]
y_mean = pd.DataFrame(j["y_hat_mean"], index=dates).iloc[:, 0]
y_lo = pd.DataFrame(j["y_p05"], index=dates).iloc[:, 0]
y_hi = pd.DataFrame(j["y_p95"], index=dates).iloc[:, 0]

fig, ax = plt.subplots(figsize=(12, 5))
sns.lineplot(x=y_true.index, y=y_true.values, ax=ax, label="Actual")
sns.lineplot(x=y_mean.index, y=y_mean.values, ax=ax, label="HONN mean")
ax.fill_between(y_lo.index, y_lo.values, y_hi.values, alpha=0.2, label="90% PI")
ax.set(
    title="History Match — HONN (Last Fold, t+1)",
    xlabel="Date",
    ylabel="Oil rate (stb/d)",
)
ax.legend()
Path("artifacts/reports").mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig("artifacts/reports/history_match_honn.png", dpi=160)
print("Saved artifacts/reports/history_match_honn.png")
