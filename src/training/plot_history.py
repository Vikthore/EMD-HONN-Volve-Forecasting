import json, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path

pred_path = Path("artifacts/reports/forecast_last_fold_honn.json")
field_csv = Path("data/interim/field_daily.csv")
out_png = Path("artifacts/reports/history_match_honn.png")

j = json.load(open(pred_path))
df = pd.read_csv(field_csv, parse_dates=["date"]).set_index("date").sort_index()

dates = pd.to_datetime(j["dates"])
y_true = pd.DataFrame(j["y_true"], index=dates).iloc[
    :, 0
]  # horizon-1 truth series per row
y_mean = pd.DataFrame(j["y_hat_mean"], index=dates).iloc[:, 0]
y_lo = pd.DataFrame(j["y_p05"], index=dates).iloc[:, 0]
y_hi = pd.DataFrame(j["y_p95"], index=dates).iloc[:, 0]

plt.figure(figsize=(10, 5))
plt.plot(y_true.index, y_true.values, label="Actual")
plt.plot(y_mean.index, y_mean.values, label="HONN Mean")
plt.fill_between(y_lo.index, y_lo.values, y_hi.values, alpha=0.2, label="90% PI")
plt.title("History Match — HONN (Last Fold, Horizon t+1)")
plt.xlabel("Date")
plt.ylabel("Oil rate (stb/d)")
plt.legend()
out_png.parent.mkdir(parents=True, exist_ok=True)
plt.tight_layout()
plt.savefig(out_png, dpi=160)
print(f"Saved {out_png}")
