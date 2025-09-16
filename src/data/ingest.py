import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from ..utils.io import load_yaml, ensure_parent


def read_any(path, sheet=None):
    path = Path(path)
    if path.suffix.lower() in [".xlsx", ".xls"]:
        # Default to the first sheet if none specified
        df = pd.read_excel(path, sheet_name=0 if sheet is None else sheet)
        # Safety: if a dict somehow comes back, take the first sheet
        if isinstance(df, dict):
            df = next(iter(df.values()))
        return df
    return pd.read_csv(path)


def _coerce_numeric(df, cols):
    """Force numeric dtype; strip thousands separators, spaces, odd unicode."""
    for c in cols:
        if c in df.columns:
            s = df[c].astype(str)
            s = s.str.replace(r"[,\s\u2009\u00A0]", "", regex=True).str.replace(
                "\u2212", "-", regex=False
            )  # minus sign
            df[c] = pd.to_numeric(s, errors="coerce")
    return df


def guarded_rates(df, min_prod_hrs=1.0):
    df = df.copy()
    ph = "prod_hrs"  # standardized name after rename()
    for rate_name, vol_col in [
        ("oil_rate", "oil_vol"),
        ("gas_rate", "gas_vol"),
        ("water_rate", "water_vol"),
    ]:
        num = df[vol_col] * 24.0
        den = df[ph]
        mask = (den >= float(min_prod_hrs)) & den.notna() & df[vol_col].notna()
        df[rate_name] = np.where(mask, num / den, np.nan)
        df[rate_name] = df[rate_name].clip(lower=0.0)
    # derived
    df["gor"] = df["gas_rate"] / df["oil_rate"]
    df["wc"] = df["water_rate"] / (df["water_rate"] + df["oil_rate"])
    return df


def mad_clip(s, k=5.0):
    med = s.median()
    mad = (s - med).abs().median()
    if not np.isfinite(mad) or mad == 0:
        return s
    lo, hi = med - 1.4826 * k * mad, med + 1.4826 * k * mad
    return s.clip(lower=lo, upper=hi)


def per_well_daily(df, cols, rules):
    # standardize names
    df = df.rename(
        columns={
            cols["date"]: "date",
            cols["well_name"]: "well_name",
            cols["well_type"]: "well_type",
            cols["prod_hrs"]: "prod_hrs",
            cols["bhp"]: "bhp",
            cols.get("bht", cols["bhp"]): "bht",
            cols["dp_tubing"]: "dp_tubing",
            cols["thp"]: "thp",
            cols["tht"]: "tht",
            cols["choke_size_percentage"]: "choke_size_percentage",
            cols["oil_vol"]: "oil_vol",
            cols["gas_vol"]: "gas_vol",
            cols["water_vol"]: "water_vol",
        }
    )
    # Force numeric dtypes before any arithmetic
    num_cols = [
        "oil_vol",
        "gas_vol",
        "water_vol",
        "prod_hrs",
        "bhp",
        "bht",
        "dp_tubing",
        "thp",
        "tht",
        "choke_size_percentage",
    ]
    df = _coerce_numeric(df, num_cols)
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"])
    # filter producers (OP)
    keep_type = rules.get("keep_well_type", None)
    if keep_type is not None and "well_type" in df.columns:
        df = df[df["well_type"] == keep_type]

    # compute rates with guards
    df = guarded_rates(df, min_prod_hrs=rules.get("min_prod_hrs", 1.0))

    # drop rows with no oil_rate
    df = df.dropna(subset=["oil_rate"])
    # calendarize per well
    out = []
    tz = rules.get("tz", "UTC")
    for well, g in df.groupby("well_name", dropna=True):
        g = g.sort_values("date").set_index("date")
        g = g[~g.index.duplicated(keep="first")]  # drop duplicates same day
        # resample daily
        g = g.resample("D").first()
        # short-gap fill only for rates
        limit = int(rules.get("ff_limit_days", 2))
        for c in ["oil_rate", "gas_rate", "water_rate"]:
            if c in g.columns:
                g[c] = g[c].interpolate(limit=limit, limit_direction="both")
                g[c] = mad_clip(g[c], k=float(rules.get("outlier_mad_k", 5.0)))
                g[c] = g[c].clip(lower=0.0)
        g["well_name"] = well
        out.append(g.reset_index())
    dfd = pd.concat(out, ignore_index=True).sort_values("date")
    return dfd


def field_aggregate(dfd, rules):
    # sum rates across wells, mean for others
    rates = dfd.groupby("date")[["oil_rate", "gas_rate", "water_rate"]].sum(min_count=1)
    others = dfd.groupby("date")[
        ["gor", "wc", "choke_size_percentage", "thp", "tht", "dp_tubing", "bhp", "bht"]
    ].mean()
    field = rates.join(others, how="outer")
    # require minimum data presence
    ok = rates["oil_rate"].notna()
    field = field[ok]
    field = field.sort_index()
    return field.reset_index()


def main(args):
    cfg = load_yaml(args.config)
    src = cfg["paths"]["source"]
    cols = cfg["columns"]
    rules = cfg["rules"]
    df = read_any(src)
    dfd = per_well_daily(df, cols, rules)
    field = field_aggregate(dfd, rules)
    out_csv = cfg["paths"]["field_daily_csv"]
    ensure_parent(out_csv)
    field.to_csv(out_csv, index=False)
    print(f"Saved field-level daily to {out_csv} with {len(field)} rows.")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args())
