import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from ..utils.io import load_yaml, ensure_parent

# ---------- helpers (batch-add to avoid fragmentation) ----------
def add_lags(df, cols, L):
    new = {}
    for c in cols:
        s = df[c]
        for k in range(1, L + 1):
            new[f"{c}_lag{k}"] = s.shift(k)
    return df.join(pd.DataFrame(new, index=df.index)) if new else df

def add_rolling(df, cols, means=(3,7,14), stds=(7,14)):
    new = {}
    for c in cols:
        s = df[c]
        for w in means:
            new[f"{c}_roll{w}"] = s.rolling(w, min_periods=max(2, w//2)).mean()
        for w in stds:
            new[f"{c}_std{w}"] = s.rolling(w, min_periods=max(2, w//2)).std()
    return df.join(pd.DataFrame(new, index=df.index)) if new else df

def add_imf_short_lags(df, imf_cols, K=2):
    new = {}
    for c in imf_cols:
        s = df[c]
        for k in range(1, K + 1):
            new[f"{c}_lag{k}"] = s.shift(k)
    return df.join(pd.DataFrame(new, index=df.index)) if new else df

def build_targets(df, target_col, H):
    Y = [df[target_col].shift(-h).to_numpy() for h in range(1, H + 1)]
    return np.vstack(Y).T

def _exists(df, cols):
    return [c for c in cols if c in df.columns]

# ---------- main ----------
def build_features(data_cfg, feat_cfg):
    paths = data_cfg["paths"]
    field_csv = paths["field_daily_csv"]
    emd_csv   = paths["emd_csv"]

    df_field = pd.read_csv(field_csv, parse_dates=["date"]).sort_values("date")
    df_emd   = pd.read_csv(emd_csv,   parse_dates=["date"]).sort_values("date")
    df = pd.merge(df_field, df_emd, on="date", how="inner").reset_index(drop=True)

    # Uptime proxy & basic ratios; forward-fill to avoid mass row-drops
    if "prod_hrs" in df.columns:
        df["uptime"] = (df["prod_hrs"] / 24.0).clip(0.0, 1.0)
    for c in _exists(df, ["gor","wc","uptime"]):
        df[c] = df[c].interpolate(limit_direction="both").ffill().bfill()

    # IMF columns present
    imf_cols = [c for c in df.columns if c.startswith("IMF") or c == "RESIDUAL"]

    # --- params (lean) ---
    H = int(feat_cfg.get("horizon_days", 14))
    L = int(feat_cfg.get("lags", 28))
    roll_windows = list(map(int, feat_cfg.get("roll_windows", [3,7,14])))
    std_windows  = list(map(int, feat_cfg.get("std_windows",  [7,14])))
    imf_lags     = int(feat_cfg.get("imf_lags", 2))   # NEW: keep small

    # --- features (lean) ---
    # 1) oil_rate lags + rolling stats
    df = add_lags(df, ["oil_rate"], L)
    df = add_rolling(df, ["oil_rate"], means=roll_windows, stds=std_windows)
    # Add short memory for gas & water (small, high-signal)
    df = add_lags(df, ["gas_rate", "water_rate"], 7)
    if "uptime" in df.columns:
        df = add_lags(df, ["uptime"], 7)

    # 2) IMF1..IMF4 + RESIDUAL + their short lags
    keep_imfs = [c for c in imf_cols if c in ["IMF1","IMF2","IMF3","IMF4","RESIDUAL"]]
    df = add_imf_short_lags(df, keep_imfs, K=imf_lags)

    # 3) Raw gor/wc/uptime
    base_cols = _exists(df, ["gor","wc","uptime"])

    # Assemble feature list explicitly
    raw_feature_cols = []
    raw_feature_cols += [c for c in df.columns if c.startswith("oil_rate_lag")]
    raw_feature_cols += [c for c in df.columns if c.startswith("gas_rate_lag") or c.startswith("water_rate_lag")]
    raw_feature_cols += [c for c in df.columns if c.startswith("uptime_lag")]

    raw_feature_cols += [f"oil_rate_roll{w}" for w in roll_windows if f"oil_rate_roll{w}" in df.columns]
    raw_feature_cols += [f"oil_rate_std{w}"  for w in std_windows  if f"oil_rate_std{w}"  in df.columns]
    raw_feature_cols += keep_imfs
    raw_feature_cols += [f"{c}_lag{k}" for c in keep_imfs for k in range(1, imf_lags+1) if f"{c}_lag{k}" in df.columns]
    raw_feature_cols += base_cols
    raw_feature_cols = list(dict.fromkeys([c for c in raw_feature_cols if c in df.columns]))

    X_all = df[raw_feature_cols].to_numpy(dtype="float32")
    feature_names = list(raw_feature_cols)

    # Targets & alignment mask (drop only head/tail implied by lags/horizon)
    Y = build_targets(df, "oil_rate", H).astype("float32")

    # Head drop = max(L, max roll window, imf_lags)
    head_drop = max(L, max(roll_windows + std_windows), imf_lags)
    tail_drop = H
    n = len(df)
    valid = np.zeros(n, dtype=bool)
    valid[head_drop:n-tail_drop] = True

    # Any remaining NaNs (should be very few) → fill with column medians before masking
    col_med = np.nanmedian(X_all[valid], axis=0)
    inds = np.where(np.isnan(X_all))
    if inds[0].size:
        X_all[inds] = np.take(col_med, inds[1])

    X = X_all[valid].astype("float32")
    Y = Y[valid].astype("float32")
    dates = df.loc[valid, "date"].to_numpy()

    return X, Y, dates, feature_names

def main(args):
    data_cfg = load_yaml(args.data)
    feat_cfg = load_yaml(args.feat)
    X, Y, dates, names = build_features(data_cfg, feat_cfg)
    out_path = data_cfg["paths"]["features_npz"]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, X=X, Y=Y, dates=dates, feature_names=np.array(names, dtype=object))
    print(f"Features saved to {out_path}: X {X.shape}, Y {Y.shape}, cols {len(names)}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--feat", required=True)
    main(ap.parse_args())
