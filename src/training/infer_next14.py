# src/training/infer_next14.py
import json, torch, numpy as np, pandas as pd
from pathlib import Path
from ..models.honn import HONN
from ..utils.io import load_yaml

def to1d(x):
    return np.asarray(x, dtype="float32").reshape(-1)

# Load bundle + features
bundle = torch.load("artifacts/models/honn_best.pt", map_location="cpu")
cfg = load_yaml("configs/data.yaml")
npz = np.load(cfg["paths"]["features_npz"], allow_pickle=True)
X, dates = npz["X"], npz["dates"]

# Build model
H = int(np.asarray(bundle["y_mu"]).shape[-1])
mcfg = bundle["config"]["model"]
model = HONN(
    in_dim=X.shape[1], out_dim=H,
    hidden1=int(mcfg["hidden1"]),
    hidden2=int(mcfg["hidden2"]),
    dropout=float(mcfg["dropout"]),
    activation=mcfg.get("activation","gelu"),
)
model.load_state_dict(bundle["state_dict"])

# Normalize last sample
x = X[-1:].astype("float32")
x_mu, x_sd = np.asarray(bundle["x_mu"]), np.asarray(bundle["x_sd"])
x_n = (x - x_mu) / x_sd

# MC-dropout inference
model.train()
T = int(mcfg.get("mc_dropout_T", 100))
yh = []
with torch.no_grad():
    xt = torch.from_numpy(x_n)
    for _ in range(T):
        yh.append(model(xt).numpy())
yh = np.stack(yh, axis=0)            # (T, 1, H)
ymean_z = yh.mean(axis=0)[0]          # (H,)
ylo_z   = np.percentile(yh, 5,  axis=0)[0]
yhi_z   = np.percentile(yh, 95, axis=0)[0]

# Denormalize to original units
y_mu = np.asarray(bundle["y_mu"])     # (1, H)
y_sd = np.asarray(bundle["y_sd"])     # (1, H)
y_mean = to1d(ymean_z * y_sd + y_mu)
y_lo   = to1d(ylo_z   * y_sd + y_mu)
y_hi   = to1d(yhi_z   * y_sd + y_mu)

# Dates for the next H days (start = last observed date)
field = pd.read_csv(cfg["paths"]["field_daily_csv"], parse_dates=["date"]).sort_values("date")
start = field["date"].iloc[-1]
future = pd.date_range(start=start + pd.Timedelta(days=1), periods=H, freq="D")

out = pd.DataFrame({
    "date": future,
    "y_mean": y_mean,
    "y_p05": y_lo,
    "y_p95": y_hi,
})
Path("artifacts/reports").mkdir(parents=True, exist_ok=True)
out.to_csv("artifacts/reports/forecast_next14.csv", index=False)
print("Saved artifacts/reports/forecast_next14.csv")
