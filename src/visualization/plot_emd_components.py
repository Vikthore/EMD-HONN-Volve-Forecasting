import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path

sns.set_theme(context="talk", style="whitegrid")

emd = (
    pd.read_csv("data/processed/emd_components.csv", parse_dates=["date"])
    .set_index("date")
    .sort_index()
)
field = (
    pd.read_csv("data/interim/field_daily.csv", parse_dates=["date"])
    .set_index("date")
    .sort_index()
)
series = field["oil_rate"].reindex(emd.index)

cols = [c for c in emd.columns if c.startswith("IMF")] + ["RESIDUAL"]
n = len(cols) + 1
fig, axes = plt.subplots(n, 1, figsize=(12, 2.2 * n), sharex=True)

sns.lineplot(x=series.index, y=series.values, ax=axes[0])
axes[0].set_title("Original oil_rate")
for i, c in enumerate(cols, 1):
    sns.lineplot(x=emd.index, y=emd[c].values, ax=axes[i])
    axes[i].set_title(c)

axes[-1].set_xlabel("Date")
Path("artifacts/reports").mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig("artifacts/reports/emd_components.png", dpi=160)
print("Saved artifacts/reports/emd_components.png")
