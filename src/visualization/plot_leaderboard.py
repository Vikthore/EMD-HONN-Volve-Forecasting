import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
sns.set_theme(context="talk", style="whitegrid")

df = pd.read_csv("artifacts/reports/leaderboard.csv")
fig, ax = plt.subplots(figsize=(8,5))
sns.barplot(data=df, x="model", y="MAE", ax=ax)
ax.set(title="Leaderboard — MAE (lower is better)", xlabel="", ylabel="MAE")
fig.tight_layout(); fig.savefig("artifacts/reports/leaderboard_mae.png", dpi=160)
print("Saved artifacts/reports/leaderboard_mae.png")
