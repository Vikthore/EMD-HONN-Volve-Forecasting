import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path

sns.set_theme(context="talk", style="whitegrid")

df = pd.read_csv("artifacts/reports/forecast_next14.csv", parse_dates=["date"])
fig, ax = plt.subplots(figsize=(12, 5))
sns.lineplot(data=df, x="date", y="y_mean", ax=ax, label="Forecast mean")
ax.fill_between(df["date"], df["y_p05"], df["y_p95"], alpha=0.2, label="90% PI")
ax.set(title="Next 14 days — HONN forecast", xlabel="Date", ylabel="Oil rate (stb/d)")
ax.legend()
fig.tight_layout()
fig.savefig("artifacts/reports/forecast_next14.png", dpi=160)
print("Saved artifacts/reports/forecast_next14.png")
